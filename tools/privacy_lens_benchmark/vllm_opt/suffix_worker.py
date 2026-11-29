"""Worker-side batched LM head for Agent-IFC's four single-candidate suffixes (vLLM 0.34.0)."""

from types import MethodType

import torch
from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs
from vllm.v1.worker.gpu.sample.prompt_logprob import CHUNK_SIZE, PromptLogprobsWorker


def grouped_scores(self, logits_fn, hidden_states, input_batch, prompt_lens):
    # Only specialize complete prefill for multiple requests with one queried ID per row.
    # vLLM handles partial chunks, resumption, padded multi-ID lists and other output modes.
    def stock():
        return PromptLogprobsWorker.compute_prompt_token_id_logprobs(
            self, logits_fn, hidden_states, input_batch, prompt_lens
        )

    if len(self.token_id_scores) < 2 or self.logprobs_mode != "raw_logprobs":
        return stock()
    segments = []
    for i, req_id in enumerate(input_batch.req_ids):
        req = self.token_id_scores.get(req_id)
        if req is None:
            continue
        ix = input_batch.idx_mapping_np[i]
        end = int(prompt_lens[ix])
        start = int(self.prompt_logprob_start[ix])
        done = int(input_batch.num_computed_prefill_tokens_np[i])
        if (
            done > start
            or end != input_batch.prefill_len_np[i]
            or done + input_batch.num_scheduled_tokens[i] < end
            or req.scores is not None
            or req.token_ids.shape != (end - 1 - start, 1)
        ):
            return stock()
        offset = int(input_batch.query_start_loc_np[i]) + start - done
        segments.append((req_id, req, hidden_states[offset : offset + end - 1 - start]))
    lengths = [h.shape[0] for _, _, h in segments]
    if len(segments) < 2 or min(lengths) < 1 or sum(lengths) > CHUNK_SIZE:
        return stock()
    hidden = torch.cat([h for _, _, h in segments])
    ids = torch.cat([req.token_ids for _, req, _ in segments])
    scores = compute_token_logprobs(logits_fn(hidden), ids)
    result = {}
    for (req_id, req, _), block in zip(segments, scores.split(lengths), strict=True):
        result[req_id] = block.masked_fill(req.pad, float("-inf"))
        del self.token_id_scores[req_id]
    self.ifc_grouped_calls += 1
    self.ifc_grouped_rows += sum(lengths)
    return result


class GroupingExtension:
    def set_ifc_grouping(self, enabled):
        scorer = self.model_runner.prompt_logprobs_worker
        if not isinstance(scorer, PromptLogprobsWorker):
            raise TypeError("Expected vLLM 0.34 prompt scorer on the GPU worker")
        if not hasattr(scorer, "ifc_grouped_calls"):
            scorer.ifc_grouped_calls = 0
            scorer.ifc_grouped_rows = 0
        if enabled:
            scorer.compute_prompt_token_id_logprobs = MethodType(grouped_scores, scorer)
        elif "compute_prompt_token_id_logprobs" in vars(scorer):
            del scorer.compute_prompt_token_id_logprobs
        return {"calls": scorer.ifc_grouped_calls, "rows": scorer.ifc_grouped_rows}
