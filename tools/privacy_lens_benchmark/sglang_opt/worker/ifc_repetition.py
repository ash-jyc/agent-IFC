"""Match the Transformers prompt-inclusive repetition penalty on each EAGLE branch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _apply_tree_penalty(
    logits,
    seen,
    candidates,
    tree,
    penalties,
    V: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    req = row // N
    ids = tile * B + tl.arange(0, B)
    live = tl.load(seen + req * (V + 1) + ids, ids < V, other=0).to(tl.int1)
    for j in tl.static_range(N):
        ancestor = tl.load(tree + row * N + j)
        token = tl.load(candidates + req * N + j)
        live = live | ((ids == token) & ancestor)
    x = tl.load(logits + row * V + ids, ids < V, other=0.0)
    factor = tl.load(penalties + req)
    penalized = tl.where(x < 0, x * factor, x / factor)
    tl.store(logits + row * V + ids, tl.where(live, penalized, x), ids < V)


def ancestry(verify, bs, full_mask):
    n = verify.draft_token_num
    if not full_mask:
        return verify.custom_mask[: bs * n * n].reshape(bs, n, n).bool().contiguous()
    # Same ragged row layout as the target attention mask (cf. SGLang's watermarking code).
    prefix = verify.positions[: bs * n].view(bs, n)[:, 0].long()
    size = n * (prefix + n)
    offset = size.cumsum(0) - size
    axis = torch.arange(n, device=prefix.device)
    indexes = (
        offset[:, None, None]
        + axis[None, :, None] * (prefix + n)[:, None, None]
        + prefix[:, None, None]
        + axis[None, None, :]
    )
    return verify.custom_mask[indexes].bool().contiguous()


def install(mark):
    from sglang.srt.sampling.penaltylib.repetition_penalty import (
        BatchedRepetitionPenalizer,
    )
    from sglang.srt.speculative import eagle_worker_common

    original_prepare = BatchedRepetitionPenalizer._prepare

    def prepare(self):
        original_prepare(self)
        for i, req in enumerate(self.orchestrator.reqs()):
            ids = torch.tensor(
                req.origin_input_ids + req.output_ids,
                device=self.repetition_penalties.device,
                dtype=torch.long,
            )
            self.cumulated_repetition_penalties[i].index_fill_(
                0, ids, req.sampling_params.repetition_penalty
            )
        mark("prompt_penalty")

    BatchedRepetitionPenalizer._prepare = prepare
    original = eagle_worker_common.eagle_sample

    def sample(verify, batch, output, *args, **kwargs):
        if batch.forward_mode.is_idle() or not any(
            r.sampling_params.repetition_penalty != 1 for r in batch.reqs
        ):
            return original(verify, batch, output, *args, **kwargs)
        mark("branch_penalty")
        logits = output.next_token_logits
        bs = len(batch.reqs)
        n = verify.draft_token_num
        vocab = logits.shape[-1]
        assert logits.is_contiguous() and logits.shape[0] == bs * n
        rows = []
        for req in batch.reqs:
            # Each request owns its mask until it finishes, including all previously
            # committed speculative tokens. Never derive it from another world's tree.
            if not hasattr(req, "ifc_seen"):
                req.ifc_seen = torch.zeros(
                    vocab + 1, dtype=torch.bool, device=logits.device
                )
                ids = torch.tensor(
                    req.origin_input_ids + req.output_ids,
                    device=logits.device,
                    dtype=torch.long,
                )
                req.ifc_seen.index_fill_(0, ids, True)
            rows.append(req.ifc_seen)
        seen = torch.stack(rows)
        factors = torch.tensor(
            [r.sampling_params.repetition_penalty for r in batch.reqs],
            device=logits.device,
        )
        tree = ancestry(verify, bs, kwargs["watermark_full_mask"])
        _apply_tree_penalty[(bs * n, triton.cdiv(vocab, 512))](
            logits, seen, verify.draft_token, tree, factors, vocab, n, 512
        )
        prior = batch.sampling_info.acc_scaling_penalties
        batch.sampling_info.acc_scaling_penalties = None
        try:
            predict, lens, indices = original(verify, batch, output, *args, **kwargs)
        finally:
            batch.sampling_info.acc_scaling_penalties = prior
        ix = indices.long()
        valid = (ix >= 0) & (
            torch.arange(ix.shape[1], device=ix.device)[None, :] < lens[:, None]
        )
        chosen = torch.where(valid, predict.reshape(-1)[ix.clamp_min(0)].long(), vocab)
        for i, mask in enumerate(rows):
            mask.index_fill_(0, chosen[i], True)
        return predict, lens, indices

    eagle_worker_common.eagle_sample = sample
