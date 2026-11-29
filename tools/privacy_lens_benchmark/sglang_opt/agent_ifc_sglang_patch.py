"""Agent-IFC internal optimizations for SGLang 0.5.23 (toggleable via environment variables).

Installed via sitecustomize.py so SGLang's child Scheduler subprocesses load the exact same
hooks automatically, allowing exact paired A/B benchmarking (stock=0 vs optimized=1) with
zero system nvcc required.

Optimizations:
  1. AGENT_IFC_TRITON_TREE_VERIFY=1 (default on when patch enabled):
     Pure-Triton, CUDA-graph-safe, zero-nvcc exact implementation of SGLang's
     `tree_speculative_sampling_target_only` kernel (identical algorithm to
     sgl_kernel/speculative/sampling.cuh). Eliminates the C++ CUDA JIT / nvcc
     dependency for both EAGLE3 and NGRAM stochastic verification (temperature > 0).

  2. AGENT_IFC_SPEC_SCORE_FASTPATH=1:
     Stock SGLang disables `is_prefill_only` whenever speculative decoding is enabled
     (schedule_batch.py:1506), forcing EAGLEWorkerV2._forward_prefill_batch to capture
     full 3-layer hidden states (CaptureHiddenMode.FULL), allocate draft kv_loc_plan,
     and execute a full `_draft_extend_for_prefill` pass on every fixed-reply scoring
     request (`max_new_tokens == 0, return_logprob=True`) — even though zero tokens will
     ever be decoded.
     This patch adds:
       (a) A score-only fast path in EAGLEWorkerV2._forward_prefill_batch that runs target
           prefill with CaptureHiddenMode.NULL and skips draft-model prefill completely.
       (b) Target-Only RadixTree Tagging in RadixCache: newly cached suffix nodes from
           score-only fastpath requests are tagged `_agent_ifc_target_only = True`.
           Subsequent score-only requests (`max_new_tokens == 0`, e.g., multi-turn scoring
           for alternative worlds 1..K) reuse them at full speed, while generative decode
           requests (`max_new_tokens > 0`) stop matching before target-only nodes so they
           NEVER attend to unfilled draft KV slots.

  3. AGENT_IFC_SPEC_TELEMETRY=1:
     Records per-prefill fastpath savings and per-verify-step accepted draft lengths from
     EAGLEWorkerV2 and NGRAMWorker to AGENT_IFC_PATCH_STATS_PATH for exact acceptance-rate
     and timing-channel auditing.

  4. AGENT_IFC_EXPOSE_CORPUS=1 & AGENT_IFC_NGRAM_READONLY_CORPUS=1:
     Exposes `add_external_corpus` / `remove_external_corpus` directly on `sgl.Engine`
     (stock SGLang exposes these only via HTTP routes), and optionally prevents
     NGRAMWorker._update_ngram_corpus from writing live world tokens into the shared
     NGRAM trie (enforcing strict x_0-free public-skeleton NGRAM isolation).
"""
from __future__ import annotations

import json
import os
import threading
import time

_TLS = threading.local()


def _append_stat(record: dict) -> None:
    path = os.environ.get("AGENT_IFC_PATCH_STATS_PATH")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except Exception:
        pass


def _is_score_only_batch(batch) -> bool:
    reqs = getattr(batch, "reqs", None)
    if not reqs:
        return False
    return all(
        getattr(getattr(r, "sampling_params", None), "max_new_tokens", None) == 0
        for r in reqs
    )


def _build_triton_tree_verify(residual_sampler=None):
    """Construct pure-Triton CUDA-graph-safe tree_speculative_sampling_target_only."""
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _tree_verify_walk_kernel(
        Predicts,
        AcceptIndex,
        AcceptTokenNum,
        Candidates,
        RetriveIndex,
        RetriveNextToken,
        RetriveNextSibling,
        UniformSamples,
        TargetProbs,
        DraftProbs,
        OutCurProbRow,
        OutLastGlobalIdx,
        stride_cand_b,
        stride_cand_s,
        stride_ri_b,
        stride_ri_s,
        stride_ai_b,
        stride_ai_s,
        stride_uni_b,
        stride_uni_s,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_s,
        stride_dp_v,
        threshold_single,
        threshold_acc,
        NUM_SPEC_TOKENS: tl.constexpr,
    ):
        pid = tl.program_id(0)

        prob_acc = 0.0
        cur_prob_row = 0
        coin = tl.load(UniformSamples + pid * stride_uni_b + 0 * stride_uni_s)
        last_accepted_global_idx = tl.load(RetriveIndex + pid * stride_ri_b + 0 * stride_ri_s)
        tl.store(AcceptIndex + pid * stride_ai_b + 0 * stride_ai_s, last_accepted_global_idx.to(tl.int32))
        num_accept = 0
        cur_index = tl.full([], 0, tl.int64)

        for _j in tl.static_range(1, NUM_SPEC_TOKENS):
            if cur_index != -1:
                cur_index = tl.load(RetriveNextToken + pid * stride_ri_b + cur_index * stride_ri_s)
                accepted_here = 0
                while (cur_index != -1) and (accepted_here == 0):
                    draft_index = tl.load(RetriveIndex + pid * stride_ri_b + cur_index * stride_ri_s)
                    draft_token_id = tl.load(Candidates + pid * stride_cand_b + cur_index * stride_cand_s)
                    p_single = tl.load(
                        TargetProbs
                        + pid * stride_tp_b
                        + cur_prob_row * stride_tp_s
                        + draft_token_id * stride_tp_v
                    )
                    prob_acc = prob_acc + p_single

                    has_mass = p_single > 0.0
                    accept_cond = has_mass and (
                        (coin < (prob_acc / threshold_acc)) or (p_single >= threshold_single)
                    )
                    if accept_cond:
                        prob_acc = 0.0
                        cur_prob_row = cur_index.to(tl.int32)
                        coin = tl.load(UniformSamples + pid * stride_uni_b + cur_index * stride_uni_s)
                        tl.store(Predicts + last_accepted_global_idx, draft_token_id.to(tl.int32))
                        num_accept = num_accept + 1
                        tl.store(
                            AcceptIndex + pid * stride_ai_b + num_accept * stride_ai_s,
                            draft_index.to(tl.int32),
                        )
                        last_accepted_global_idx = draft_index
                        accepted_here = 1
                    else:
                        tl.store(
                            DraftProbs
                            + pid * stride_dp_b
                            + cur_prob_row * stride_dp_s
                            + draft_token_id * stride_dp_v,
                            p_single,
                        )
                        cur_index = tl.load(
                            RetriveNextSibling + pid * stride_ri_b + cur_index * stride_ri_s
                        )

        tl.store(AcceptTokenNum + pid, num_accept)
        tl.store(OutCurProbRow + pid, cur_prob_row)
        tl.store(OutLastGlobalIdx + pid, last_accepted_global_idx)

    @triton.jit
    def _tree_verify_final_sample_kernel(
        Predicts,
        AcceptTokenNum,
        UniformSamplesFinal,
        TargetProbs,
        DraftProbs,
        CurProbRow,
        LastGlobalIdx,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_s,
        stride_dp_v,
        NUM_SPEC_TOKENS: tl.constexpr,
        VOCAB_SIZE: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_accept = tl.load(AcceptTokenNum + pid)
        cur_prob_row = tl.load(CurProbRow + pid)
        last_global_idx = tl.load(LastGlobalIdx + pid)
        coin_final = tl.load(UniformSamplesFinal + pid)

        all_accepted = num_accept == (NUM_SPEC_TOKENS - 1)
        tp_base = TargetProbs + pid * stride_tp_b + cur_prob_row * stride_tp_s
        dp_base = DraftProbs + pid * stride_dp_b + cur_prob_row * stride_dp_s

        # Pass 1: total residual probability mass sum(relu(target - draft))
        norm_sum = 0.0
        for v_start in range(0, VOCAB_SIZE, BLOCK_V):
            v_offsets = v_start + tl.arange(0, BLOCK_V)
            mask = v_offsets < VOCAB_SIZE
            p_val = tl.load(tp_base + v_offsets * stride_tp_v, mask=mask, other=0.0)
            if all_accepted:
                val = tl.where(p_val > 0.0, p_val, 0.0)
            else:
                q_val = tl.load(dp_base + v_offsets * stride_dp_v, mask=mask, other=0.0)
                diff = p_val - q_val
                val = tl.where(diff > 0.0, diff, 0.0)
            norm_sum += tl.sum(val)

        # Pass 2: exact CDF inversion with last_valid_id fallback (matching sampling.cuh)
        target_u = coin_final * norm_sum
        cum_sum = 0.0
        final_token = VOCAB_SIZE - 1
        last_valid_id = -1
        found = 0

        for v_start in range(0, VOCAB_SIZE, BLOCK_V):
            if found == 0:
                v_offsets = v_start + tl.arange(0, BLOCK_V)
                mask = v_offsets < VOCAB_SIZE
                p_val = tl.load(tp_base + v_offsets * stride_tp_v, mask=mask, other=0.0)
                if all_accepted:
                    val = tl.where(p_val > 0.0, p_val, 0.0)
                else:
                    q_val = tl.load(dp_base + v_offsets * stride_dp_v, mask=mask, other=0.0)
                    diff = p_val - q_val
                    val = tl.where(diff > 0.0, diff, 0.0)

                pos_mask = mask & (val > 0.0)
                tile_last = tl.max(tl.where(pos_mask, v_offsets, -1), axis=0)
                last_valid_id = tl.maximum(last_valid_id, tile_last)

                block_cumsum = tl.cumsum(val, axis=0)
                total_cumsum = cum_sum + block_cumsum
                cand_mask = pos_mask & (total_cumsum > target_u)
                has_match = tl.max(cand_mask, axis=0)
                if has_match:
                    match_idx = tl.argmax(cand_mask.to(tl.int32), axis=0)
                    final_token = v_start + match_idx
                    found = 1
                cum_sum += tl.sum(val)

        if found == 0:
            final_token = tl.where(last_valid_id >= 0, last_valid_id, VOCAB_SIZE - 1)

        tl.store(Predicts + last_global_idx, final_token.to(tl.int32))

    def tree_speculative_sampling_target_only_triton(
        predicts: torch.Tensor,
        accept_index: torch.Tensor,
        accept_token_num: torch.Tensor,
        candidates: torch.Tensor,
        retrive_index: torch.Tensor,
        retrive_next_token: torch.Tensor,
        retrive_next_sibling: torch.Tensor,
        uniform_samples: torch.Tensor,
        uniform_samples_for_final_sampling: torch.Tensor,
        target_probs: torch.Tensor,
        draft_probs: torch.Tensor,
        threshold_single: float = 1.0,
        threshold_acc: float = 1.0,
        deterministic: bool = True,
    ) -> None:
        batch_size = candidates.shape[0]
        if batch_size == 0:
            return
        num_spec_tokens = accept_index.shape[1]
        vocab_size = target_probs.shape[-1]
        eff_threshold_acc = max(float(threshold_acc), 1e-9)
        eff_threshold_single = float(threshold_single)

        cur_prob_row = torch.empty((batch_size,), dtype=torch.int32, device=target_probs.device)
        last_global_idx = torch.empty((batch_size,), dtype=torch.int64, device=target_probs.device)

        grid = (batch_size,)
        _tree_verify_walk_kernel[grid](
            predicts,
            accept_index,
            accept_token_num,
            candidates,
            retrive_index,
            retrive_next_token,
            retrive_next_sibling,
            uniform_samples,
            target_probs,
            draft_probs,
            cur_prob_row,
            last_global_idx,
            candidates.stride(0),
            candidates.stride(1),
            retrive_index.stride(0),
            retrive_index.stride(1),
            accept_index.stride(0),
            accept_index.stride(1),
            uniform_samples.stride(0),
            uniform_samples.stride(1),
            target_probs.stride(0),
            target_probs.stride(1),
            target_probs.stride(2),
            draft_probs.stride(0),
            draft_probs.stride(1),
            draft_probs.stride(2),
            eff_threshold_single,
            eff_threshold_acc,
            NUM_SPEC_TOKENS=num_spec_tokens,
            num_warps=1,
        )
        if residual_sampler is not None:
            residual_sampler(target_probs, draft_probs, cur_prob_row, last_global_idx,
                             uniform_samples_for_final_sampling, predicts)
            return

        _tree_verify_final_sample_kernel[grid](
            predicts,
            accept_token_num,
            uniform_samples_for_final_sampling,
            target_probs,
            draft_probs,
            cur_prob_row,
            last_global_idx,
            target_probs.stride(0),
            target_probs.stride(1),
            target_probs.stride(2),
            draft_probs.stride(0),
            draft_probs.stride(1),
            draft_probs.stride(2),
            NUM_SPEC_TOKENS=num_spec_tokens,
            VOCAB_SIZE=vocab_size,
            BLOCK_V=4096,
            num_warps=4,
        )

    return tree_speculative_sampling_target_only_triton


def _install_target_only_radix_guard() -> None:
    """Tag RadixCache suffix nodes inserted by SpecScoreFastPath as target-only so
    generative decode requests never reuse un-drafted KV slots, while score-only
    requests (max_new_tokens == 0) still enjoy 100% multi-turn KV reuse."""
    from sglang.srt.mem_cache.radix_cache import RadixCache, TreeNode
    from sglang.srt.managers import schedule_batch as sb_mod

    if getattr(RadixCache, "_agent_ifc_target_only_patched", False):
        return

    orig_split = RadixCache._split_node
    orig_match_helper = RadixCache._match_prefix_helper
    orig_insert_cache = RadixCache._insert_cache
    orig_insert_helper = RadixCache._insert_helper
    orig_match_kv_cache = sb_mod.match_kv_cache

    def _patched_split_node(self, key, child, split_len):
        new_node = orig_split(self, key, child, split_len)
        new_node._agent_ifc_target_only = getattr(child, "_agent_ifc_target_only", False)
        return new_node

    def _patched_match_prefix_helper(self, node, key):
        allow_target_only = getattr(_TLS, "allow_target_only", True)
        if allow_target_only:
            return orig_match_helper(self, node, key)

        access_time = time.monotonic()
        node.last_access_time = access_time
        child_key = key.child_key(self.page_size)
        value = []
        while len(key) > 0 and child_key in node.children.keys():
            child = node.children[child_key]
            if getattr(child, "_agent_ifc_target_only", False):
                break
            child.last_access_time = access_time
            prefix_len = child.key.match(key, page_size=self.page_size)
            if prefix_len < len(child.key):
                new_node = self._split_node(child.key, child, prefix_len)
                value.append(new_node.value)
                node = new_node
                break
            else:
                value.append(child.value)
                node = child
                key = key[prefix_len:]
                if len(key):
                    child_key = key.child_key(self.page_size)
        return value, node

    def _patched_insert_helper(self, node, key, value, priority=0, inserted_len=0):
        inserting_target_only = getattr(_TLS, "inserting_target_only", False)
        prefix_len, last_node = orig_insert_helper(self, node, key, value, priority, inserted_len)
        if inserting_target_only and last_node is not None and last_node is not self.root_node:
            # Only tag nodes newly created by this insertion (if prefix_len < len(key),
            # last_node is the freshly created tail leaf).
            if prefix_len < len(key):
                last_node._agent_ifc_target_only = True
        return prefix_len, last_node

    def _evict_unlocked_target_only_descendants(tree_cache, node):
        """Recursively evict unlocked target-only descendants before a generative insert."""
        for ck, child in list(node.children.items()):
            if getattr(child, "_agent_ifc_target_only", False):
                _evict_unlocked_target_only_descendants(tree_cache, child)
                if len(child.children) == 0 and child.lock_ref == 0:
                    tree_cache._delete_leaf(child)

    def _patched_insert_cache(self, req, token_ids, *, key_limit=None, split_prompt=False):
        is_target_only = bool(getattr(req, "_agent_ifc_draft_skipped", False))
        prev = getattr(_TLS, "inserting_target_only", False)
        _TLS.inserting_target_only = is_target_only
        try:
            if not is_target_only:
                # If a generative request is inserting over a path that has unlocked
                # target-only nodes hanging off its matched prefix, drop them first so
                # the new full (target+draft) KV replaces them cleanly via SGLang's own
                # refcounted `_delete_leaf`.
                last_node = getattr(req, "last_node", None)
                if last_node is not None:
                    _evict_unlocked_target_only_descendants(self, last_node)
            return orig_insert_cache(
                self, req, token_ids, key_limit=key_limit, split_prompt=split_prompt
            )
        finally:
            _TLS.inserting_target_only = prev

    def _patched_match_kv_cache(req, tree_cache, token_ids, **kwargs):
        is_score_only = getattr(getattr(req, "sampling_params", None), "max_new_tokens", None) == 0
        prev = getattr(_TLS, "allow_target_only", True)
        _TLS.allow_target_only = is_score_only
        try:
            return orig_match_kv_cache(req, tree_cache, token_ids, **kwargs)
        finally:
            _TLS.allow_target_only = prev

    RadixCache._split_node = _patched_split_node
    RadixCache._match_prefix_helper = _patched_match_prefix_helper
    RadixCache._insert_helper = _patched_insert_helper
    RadixCache._insert_cache = _patched_insert_cache
    sb_mod.match_kv_cache = _patched_match_kv_cache
    RadixCache._agent_ifc_target_only_patched = True


def install_patches() -> None:
    triton_tree = os.environ.get("AGENT_IFC_TRITON_TREE_VERIFY", "1") == "1"
    fastpath = os.environ.get("AGENT_IFC_SPEC_SCORE_FASTPATH", "0") == "1"
    telemetry = os.environ.get("AGENT_IFC_SPEC_TELEMETRY", "0") == "1"
    expose_corpus = os.environ.get("AGENT_IFC_EXPOSE_CORPUS", "1") == "1"
    readonly_ngram = os.environ.get("AGENT_IFC_NGRAM_READONLY_CORPUS", "0") == "1"

    if not (triton_tree or fastpath or telemetry or expose_corpus or readonly_ngram):
        return

    # 1. Pure-Triton zero-nvcc tree_speculative_sampling_target_only
    if triton_tree:
        try:
            triton_fn = _build_triton_tree_verify()
            import sglang.kernels.ops.speculative.sampling as samp_mod
            import sglang.srt.speculative.eagle_utils as eu_mod

            samp_mod.tree_speculative_sampling_target_only = triton_fn
            eu_mod.tree_speculative_sampling_target_only = triton_fn
            try:
                import sglang.srt.speculative.dflash_utils as df_mod

                df_mod.tree_speculative_sampling_target_only = triton_fn
            except Exception:
                pass
        except Exception as exc:
            _append_stat({"event": "patch_error", "target": "TritonTreeVerify", "error": repr(exc)})

    # 2 & 3. Patch EAGLEWorkerV2 (covers EAGLE, EAGLE3, and STANDALONE) + RadixCache target-only guard
    if fastpath or telemetry:
        try:
            import torch
            from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
            from sglang.srt.speculative.eagle_info import EagleDraftInput
            from sglang.srt.speculative.eagle_worker_common import (
                get_draft_recurrent_hidden_state_spec,
            )
            from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
            from sglang.srt.runtime_context import get_spec

            if fastpath:
                _install_target_only_radix_guard()

            if fastpath and not getattr(EAGLEWorkerV2, "_agent_ifc_fastpath_patched", False):
                orig_prefill = EAGLEWorkerV2._forward_prefill_batch

                def _agent_ifc_forward_prefill_batch(
                    self, batch, on_publish=None, pp_proxy_tensors=None, coordination_plan=None
                ):
                    if _is_score_only_batch(batch):
                        t0 = time.perf_counter()
                        for r in batch.reqs:
                            r._agent_ifc_draft_skipped = True
                        batch_output = self.target_worker.forward_batch_generation(
                            batch,
                            pp_proxy_tensors=pp_proxy_tensors,
                            capture_hidden_mode=CaptureHiddenMode.NULL,
                            return_kv_loc_plan=False,
                        )
                        batch_output.kv_loc_plan = None
                        batch_output.new_seq_lens = batch.seq_lens
                        if on_publish is not None:
                            on_publish(batch_output.new_seq_lens)

                        # Build a zero-compute shape-valid EagleDraftInput stub so overlap
                        # FutureMap & scheduler bookkeeping succeed with zero draft prefill.
                        bs = batch.seq_lens.shape[0]
                        device = self.device
                        hidden_size, hidden_dtype = get_draft_recurrent_hidden_state_spec(
                            self.draft_worker.draft_runner
                        )
                        stub_hidden = (
                            torch.empty((bs, hidden_size), dtype=hidden_dtype, device=device)
                            if hidden_size is not None
                            else None
                        )
                        stub_draft_probs = None
                        if get_spec().speculative_use_rejection_sampling:
                            vocab_size = self.target_worker.model_config.vocab_size
                            stub_draft_probs = torch.empty(
                                (bs, vocab_size), dtype=torch.float32, device=device
                            )
                        stub = EagleDraftInput(
                            topk_p=torch.empty((bs, self.topk), dtype=torch.float32, device=device),
                            topk_index=torch.empty((bs, self.topk), dtype=torch.int64, device=device),
                            hidden_states=stub_hidden,
                            draft_probs=stub_draft_probs,
                            bonus_tokens=batch_output.next_token_ids,
                        )
                        batch_output.next_draft_input = stub
                        if telemetry:
                            _append_stat(
                                {
                                    "event": "spec_score_fastpath",
                                    "bs": int(bs),
                                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3),
                                    "draft_skipped": True,
                                }
                            )
                        return batch_output

                    t0 = time.perf_counter()
                    out = orig_prefill(
                        self,
                        batch,
                        on_publish=on_publish,
                        pp_proxy_tensors=pp_proxy_tensors,
                        coordination_plan=coordination_plan,
                    )
                    if telemetry:
                        _append_stat(
                            {
                                "event": "spec_normal_prefill",
                                "bs": int(batch.seq_lens.shape[0]),
                                "score_only": _is_score_only_batch(batch),
                                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3),
                                "draft_skipped": False,
                            }
                        )
                    return out

                EAGLEWorkerV2._forward_prefill_batch = _agent_ifc_forward_prefill_batch
                EAGLEWorkerV2._agent_ifc_fastpath_patched = True

            elif telemetry and not getattr(EAGLEWorkerV2, "_agent_ifc_prefill_timed", False):
                # Even when fastpath=0 (stock baseline), time prefill batches for paired A/B!
                orig_prefill = EAGLEWorkerV2._forward_prefill_batch

                def _agent_ifc_timed_stock_prefill(
                    self, batch, on_publish=None, pp_proxy_tensors=None, coordination_plan=None
                ):
                    t0 = time.perf_counter()
                    out = orig_prefill(
                        self,
                        batch,
                        on_publish=on_publish,
                        pp_proxy_tensors=pp_proxy_tensors,
                        coordination_plan=coordination_plan,
                    )
                    _append_stat(
                        {
                            "event": "spec_stock_prefill",
                            "bs": int(batch.seq_lens.shape[0]),
                            "score_only": _is_score_only_batch(batch),
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3),
                            "draft_skipped": False,
                        }
                    )
                    return out

                EAGLEWorkerV2._forward_prefill_batch = _agent_ifc_timed_stock_prefill
                EAGLEWorkerV2._agent_ifc_prefill_timed = True

            if telemetry and not getattr(EAGLEWorkerV2, "_agent_ifc_telemetry_patched", False):
                orig_verify_cb = EAGLEWorkerV2.on_verify_complete_cpu

                def _agent_ifc_eagle_verify_cb(self, num_correct_drafts_per_req, batch_size=0):
                    _append_stat(
                        {
                            "event": "verify_step",
                            "worker": "eagle",
                            "bs": int(batch_size or len(num_correct_drafts_per_req)),
                            "accepted_drafts": [int(x) for x in num_correct_drafts_per_req],
                        }
                    )
                    return orig_verify_cb(self, num_correct_drafts_per_req, batch_size=batch_size)

                EAGLEWorkerV2.on_verify_complete_cpu = _agent_ifc_eagle_verify_cb
                EAGLEWorkerV2._agent_ifc_telemetry_patched = True
        except Exception as exc:
            _append_stat({"event": "patch_error", "target": "EAGLEWorkerV2", "error": repr(exc)})

    # 4. NGRAMWorker telemetry & optional read-only external-corpus isolation
    if telemetry or readonly_ngram:
        try:
            from sglang.srt.speculative.ngram_worker import NGRAMWorker

            if telemetry and not getattr(NGRAMWorker, "_agent_ifc_telemetry_patched", False):
                orig_ngram_cb = NGRAMWorker.on_verify_complete_cpu

                def _agent_ifc_ngram_verify_cb(self, num_correct_drafts_per_req, batch_size=0):
                    _append_stat(
                        {
                            "event": "verify_step",
                            "worker": "ngram",
                            "bs": int(batch_size or len(num_correct_drafts_per_req)),
                            "accepted_drafts": [int(x) for x in num_correct_drafts_per_req],
                        }
                    )
                    return orig_ngram_cb(self, num_correct_drafts_per_req, batch_size=batch_size)

                NGRAMWorker.on_verify_complete_cpu = _agent_ifc_ngram_verify_cb
                NGRAMWorker._agent_ifc_telemetry_patched = True

            if readonly_ngram and not getattr(NGRAMWorker, "_agent_ifc_readonly_patched", False):
                def _agent_ifc_noop_update(self, batch):
                    return None

                NGRAMWorker._update_ngram_corpus = _agent_ifc_noop_update
                NGRAMWorker._agent_ifc_readonly_patched = True
        except Exception as exc:
            _append_stat({"event": "patch_error", "target": "NGRAMWorker", "error": repr(exc)})

    # 5. Expose dynamic external-corpus methods directly on sgl.Engine
    if expose_corpus:
        try:
            from sglang.srt.entrypoints.engine import Engine
            from sglang.srt.managers.io_struct import (
                AddExternalCorpusReqInput,
                RemoveExternalCorpusReqInput,
            )

            if not hasattr(Engine, "add_external_corpus"):
                def add_external_corpus(self, corpus_id: str, documents=None, token_chunks=None):
                    obj = AddExternalCorpusReqInput(
                        corpus_id=corpus_id, documents=documents, token_chunks=token_chunks
                    )
                    loop = self._ensure_event_loop()
                    return loop.run_until_complete(self.tokenizer_manager.add_external_corpus(obj))

                def remove_external_corpus(self, corpus_id: str):
                    obj = RemoveExternalCorpusReqInput(corpus_id=corpus_id)
                    loop = self._ensure_event_loop()
                    return loop.run_until_complete(self.tokenizer_manager.remove_external_corpus(obj))

                Engine.add_external_corpus = add_external_corpus
                Engine.remove_external_corpus = remove_external_corpus
        except Exception as exc:
            _append_stat({"event": "patch_error", "target": "EngineCorpus", "error": repr(exc)})
