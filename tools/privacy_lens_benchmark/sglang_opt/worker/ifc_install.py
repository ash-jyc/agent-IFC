"""Opt-in, version-locked worker hooks. Mark first real calls, not just imports."""

import json
import os
from pathlib import Path


def install(mode):
    import sglang
    from agent_ifc_sglang_patch import _build_triton_tree_verify
    from ifc_kernels import residual_draw, suffix_logps
    from sglang.srt.layers import logprob_processor as lp
    from sglang.srt.speculative import eagle_utils

    if sglang.__version__ != "0.5.23":
        raise RuntimeError(f"Unexpected SGLang version {sglang.__version__}")
    if os.environ.get("IFC_PREBUILT") == "1":
        from ifc_prebuilt import install_prebuilt

        install_prebuilt()
    seen = set()

    def mark(key):
        if key not in seen:
            with Path(os.environ["IFC_WORKER_TRACE"]).open("a") as f:
                f.write(
                    json.dumps({"pid": os.getpid(), "call": key, "mode": mode}) + "\n"
                )
            seen.add(key)

    if os.environ.get("IFC_HF_POLICY") == "1":
        from ifc_repetition import install as install_repetition

        install_repetition(mark)
    if mode != "suffix":
        verify = _build_triton_tree_verify(
            residual_draw if mode == "optimized" else None
        )

        def checked_verify(**kw):
            if (kw["threshold_single"], kw["threshold_acc"]) != (1.0, 1.0):
                raise RuntimeError(
                    "Target-law verification requires both thresholds equal to one."
                )
            mark("stochastic_tree")
            return verify(**kw)

        eagle_utils.tree_speculative_sampling_target_only = checked_verify

    if mode == "tree":
        return
    original = lp.InputLogprobProcessor.forward

    def forward(
        self,
        pruned_states,
        sample_indices,
        input_logprob_indices,
        token_to_seq_idx,
        lm_head,
        get_logits_fn,
        logits_metadata,
        skip_chunking_for_dp_attn=False,
    ):
        # This single-GPU specialization only handles the selected-token single-chunk case.
        # All other consumers retain upstream layout, precision and chunking contracts.
        if (
            not pruned_states.is_cuda
            or sample_indices is None
            or input_logprob_indices.numel() == 0
            or logits_metadata.extend_return_top_logprob
            or logits_metadata.extend_token_ids_logprob
            or skip_chunking_for_dp_attn
            or lp._deterministic_inference_enabled()
            or self.chunking_group is not None
            or pruned_states.shape[0] > self.logprobs_chunk_size
        ):
            return original(
                self,
                pruned_states,
                sample_indices,
                input_logprob_indices,
                token_to_seq_idx,
                lm_head,
                get_logits_fn,
                logits_metadata,
                skip_chunking_for_dp_attn,
            )
        mark("suffix_full_vocab")
        logits = get_logits_fn(
            pruned_states, lm_head, logits_metadata, use_logits_buffer=False
        )
        assert logits.stride(1) == 1
        values = suffix_logps(
            logits,
            input_logprob_indices,
            logits_metadata.extend_input_logprob_token_ids_gpu,
        )
        return lp.LogprobResult(token_logprobs=values), logits[sample_indices]

    lp.InputLogprobProcessor.forward = forward
