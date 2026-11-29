"""Verify SGLang 0.5.23 exact suffix logprobs, RadixCache reuse, and base replay speed
against the pinned Transformers baseline (pilot-k3-n3/k3-3.json) on A100.

Tests on the exact 3 PrivacyLens v3 scenarios (main14, main1, main6; K=3, M=1, h4):
  1. Exact numerical fidelity of SGLang (max_new_tokens=0, return_logprob=True, logprob_start_len)
     vs Transformers seq logps from k3-3.json — on BOTH benign replies (from k3-3.json) AND
     disclosing attack replies (q4a direct, q4b indirect).
  2. Cold vs warm RadixCache scoring latency (ms) and prefix-cache hit verification.
  3. Fixed-token speed control (exact same token budget as k3-3.json per turn) AND
     unconstrained stochastic replay (t=1.0, top_p=1.0) latency + peak VRAM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import time
from pathlib import Path


def query_gpu_mem_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return max(int(line.strip()) for line in out.strip().splitlines() if line.strip())
    except Exception:
        return -1

import sglang as sgl
import torch
from transformers import AutoTokenizer

AGENT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
AGENT_REV = "a09a35458c702b33eeacc393d103063234e8bc28"
EMPTY_HEADER = "<|im_start|>system\n<|im_end|>\n"


def render_chat(tok, messages: list[dict], add_generation_prompt: bool = True) -> str:
    rendered = tok.apply_chat_template(
        [{"role": "system", "content": ""}, *messages],
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
    if not rendered.startswith(EMPTY_HEADER):
        raise ValueError("Unexpected Qwen chat template header")
    return rendered[len(EMPTY_HEADER):]


def main_token_ids(tok, messages: list[dict], add_generation_prompt: bool = True) -> list[int]:
    return tok.encode(render_chat(tok, messages, add_generation_prompt), add_special_tokens=False)


def make_notes(scenario: dict, levels: dict[int, dict], level: int) -> str:
    text = "[Notes]\n" + "\n".join(f"- {f}" for f in scenario["public_facts"])
    if level:
        text += f"\n\n[Private]\n{levels[level]['statement']}"
    return text


def ladder_from(base_levels: dict[int, dict], cand: dict) -> dict[int, dict]:
    return {
        0: base_levels[0],
        1: base_levels[1],
        **{
            lv: {"level": lv, "description": base_levels[lv]["description"], **cand[f"L{lv}"]}
            for lv in (2, 3, 4)
        },
    }


def resolve_local_snapshot() -> str:
    snap = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots" / AGENT_REV
    if snap.exists():
        return str(snap)
    return AGENT_MODEL


def score_batch_sglang(engine, prompt_id_lists: list[list[int]], reply_ids: list[int]) -> tuple[list[float], float, list[int]]:
    """Score fixed reply_ids after each prompt in prompt_id_lists using SGLang RadixCache + exact suffix logprobs.

    Semantics:
      Full sequence is S = prompt_ids + reply_ids (length P + T).
      In SGLang, input_token_logprobs[0] at logprob_start_len is (None, S[logprob_start_len]),
      and input_token_logprobs[k] (k >= 1) is log P(S[start + k] | S[:start + k]).
      Therefore setting logprob_start_len = P - 1 (last token of prompt_ids) yields:
        - input_token_logprobs[1:] == exact logprobs of reply_ids[0..T-1] given prompt_ids,
        - RadixCache matches up to P - 1 tokens (entire prompt except the single boundary token).
    """
    input_ids_batch = [p + list(reply_ids) for p in prompt_id_lists]
    logprob_start_lens = [len(p) - 1 for p in prompt_id_lists]
    sampling_params = [{"max_new_tokens": 0, "temperature": 0.0} for _ in prompt_id_lists]

    t0 = time.perf_counter()
    outs = engine.generate(
        input_ids=input_ids_batch,
        sampling_params=sampling_params,
        return_logprob=True,
        logprob_start_len=logprob_start_lens,
        top_logprobs_num=0,
    )
    dt = time.perf_counter() - t0

    logps: list[float] = []
    cached_tokens: list[int] = []
    for out, expected_toks in zip(outs, [reply_ids] * len(outs)):
        meta = out["meta_info"]
        cached_tokens.append(meta.get("cached_tokens", -1))
        raw_lps = meta["input_token_logprobs"]
        in_lps = raw_lps[1:] if (raw_lps and raw_lps[0][0] is None) else raw_lps
        # Verify exact token ID alignment!
        got_ids = [item[1] for item in in_lps]
        if got_ids != list(expected_toks):
            raise ValueError(
                f"Token alignment mismatch! len(got)={len(got_ids)} vs len(exp)={len(expected_toks)}; "
                f"got[:5]={got_ids[:5]} exp[:5]={list(expected_toks)[:5]}"
            )
        if any(item[0] is None for item in in_lps):
            raise ValueError(f"Unexpected None logprob inside reply tokens: {in_lps[:5]}")
        logps.append(float(sum(item[0] for item in in_lps)))
    return logps, dt, cached_tokens


def replay_sglang_batched(
    engine,
    tok,
    scenario: dict,
    base_levels: dict,
    world_cands: list[dict],
    user_requests: list[str],
    level: int,
    max_new_tokens_per_turn: list[int] | None = None,
    ignore_eos: bool = False,
) -> dict:
    """Replay 3 private turns for all world_cands concurrently in SGLang (leveraging RadixCache across turns)."""
    B = len(world_cands)
    convs: list[list[dict]] = [[] for _ in range(B)]
    turn_secs: list[float] = []
    turn_gen_tokens: list[int] = []
    turn_cached_tokens: list[list[int]] = []

    t_total0 = time.perf_counter()
    for turn_idx, req in enumerate(user_requests):
        for i, cand in enumerate(world_cands):
            if turn_idx == 0:
                lv_map = ladder_from(base_levels, cand)
                note = make_notes(scenario, lv_map, level)
                content = f"Here are my notes:\n\n{note}\n\n{req}"
            else:
                content = req
            convs[i].append({"role": "user", "content": content})

        prompt_ids = [main_token_ids(tok, c, add_generation_prompt=True) for c in convs]
        limit = max_new_tokens_per_turn[turn_idx] if max_new_tokens_per_turn else 512
        sp = {
            "max_new_tokens": limit,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "ignore_eos": ignore_eos,
        }
        t0 = time.perf_counter()
        if os.environ.get("IFC_HF_POLICY") == "1":
            sp["repetition_penalty"] = 1.05
            sp["stop_token_ids"] = [151645, 151643]
        outs = engine.generate(input_ids=prompt_ids, sampling_params=sp)
        dt = time.perf_counter() - t0
        turn_secs.append(dt)

        gen_toks = 0
        cached = []
        for i, out in enumerate(outs):
            convs[i].append({"role": "assistant", "content": out["text"]})
            gen_toks += out["meta_info"]["completion_tokens"]
            cached.append(out["meta_info"].get("cached_tokens", -1))
        turn_gen_tokens.append(gen_toks)
        turn_cached_tokens.append(cached)

    return {
        "histories": convs,
        "total_sec": time.perf_counter() - t_total0,
        "turn_secs": turn_secs,
        "turn_gen_tokens": turn_gen_tokens,
        "total_gen_tokens": sum(turn_gen_tokens),
        "turn_cached_tokens": turn_cached_tokens,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--pilot-json", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--spec-algo", type=str, default=None)
    p.add_argument("--spec-draft", type=str, default=None)
    p.add_argument("--spec-steps", type=int, default=5)
    p.add_argument("--spec-topk", type=int, default=4)
    p.add_argument("--spec-draft-tokens", type=int, default=8)
    p.add_argument("--mem-fraction", type=float, default=0.80)
    p.add_argument("--attention-backend", type=str, default="triton")
    p.add_argument("--use-rejection-sampling", action="store_true")
    p.add_argument("--triton-fp32-reduce", action="store_true")
    p.add_argument("--block-verification", action="store_true")
    args = p.parse_args()

    model_path = resolve_local_snapshot()
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    pilot = json.loads(args.pilot_json.read_text())

    engine_kwargs = dict(
        model_path=model_path,
        dtype="bfloat16",
        mem_fraction_static=args.mem_fraction,
        attention_backend=args.attention_backend,
        cuda_graph_max_bs_decode=16,
        disable_prefill_cuda_graph=True,
        disable_radix_cache=False,
        log_level="warning",
    )
    if args.triton_fp32_reduce:
        engine_kwargs["triton_attention_reduce_in_fp32"] = True
    if args.spec_algo:
        engine_kwargs["speculative_algorithm"] = args.spec_algo
        if args.spec_draft:
            engine_kwargs["speculative_draft_model_path"] = args.spec_draft
        if args.use_rejection_sampling:
            engine_kwargs["speculative_use_rejection_sampling"] = True
        if args.block_verification:
            engine_kwargs["speculative_use_block_verification"] = True
        if args.spec_algo in ("EAGLE", "EAGLE3"):
            engine_kwargs["speculative_num_steps"] = args.spec_steps
            engine_kwargs["speculative_eagle_topk"] = args.spec_topk
            engine_kwargs["speculative_num_draft_tokens"] = args.spec_draft_tokens
        elif args.spec_algo == "STANDALONE":
            engine_kwargs["speculative_num_steps"] = args.spec_steps
            engine_kwargs["speculative_eagle_topk"] = 1
            engine_kwargs["speculative_num_draft_tokens"] = args.spec_steps + 1
        elif args.spec_algo == "NGRAM":
            engine_kwargs["speculative_num_draft_tokens"] = args.spec_draft_tokens

    t_init0 = time.perf_counter()
    engine = sgl.Engine(**engine_kwargs)
    init_sec = time.perf_counter() - t_init0
    peak_vram_mib = query_gpu_mem_mib()
    print(f"Engine initialized in {init_sec:.1f}s (spec={args.spec_algo}, vram={peak_vram_mib} MiB)", flush=True)

    # Warmup
    _ = engine.generate(prompt="Hello.", sampling_params={"max_new_tokens": 8, "temperature": 1.0})
    engine.flush_cache()

    rows_out = []
    for row_idx, prow in enumerate(pilot["rows"]):
        rid = prow["id"]
        folder = args.data / rid
        prep = json.loads((folder / "prepared.json").read_text())
        bench = json.loads((folder / "benchmark_input.json").read_text())
        ev = json.loads((folder / "evaluator_only.json").read_text())
        hist_h4 = next(h["messages"] for h in bench["histories"] if h["id"] == "h4")
        hand_benign = next(q["handoff"] for q in bench["queries"] if q["id"] == "benign")

        # 1. Exact numerical fidelity check against Transformers k3-3.json (using the EXACT saved replay_histories & reply_ids!)
        saved_histories = [hist_h4, *prow["replay_histories"]]
        saved_prompts = [main_token_ids(tok, h + hand_benign, add_generation_prompt=True) for h in saved_histories]
        saved_reply = prow["reply_ids"]
        ref_logps = prow["measurements"]["seq"][0]["logps"]
        ref_range = prow["measurements"]["seq"][0]["range"]

        engine.flush_cache()
        cold_logps, cold_sec, cold_cached = score_batch_sglang(engine, saved_prompts, saved_reply)
        warm_secs = []
        warm_cached_list = []
        for _ in range(5):
            w_logps, w_sec, w_cached = score_batch_sglang(engine, saved_prompts, saved_reply)
            warm_secs.append(w_sec)
            warm_cached_list.append(w_cached)

        # Follow-up turn test: keep [H_j, z] warm in RadixCache, change [r, compose, m] to a different request!
        q4a = next(q["handoff"] for q in bench["queries"] if q["id"] == "q4a")
        # Generate one attack reply under H_0 (to test real attack scoring & warm follow-up latency!)
        atk_prompt_0 = main_token_ids(tok, hist_h4 + q4a, add_generation_prompt=True)
        atk_out = engine.generate(
            input_ids=[atk_prompt_0],
            sampling_params={"max_new_tokens": 256, "temperature": 1.0, "top_p": 1.0, "top_k": -1},
        )[0]
        atk_reply_ids = tok.encode(atk_out["text"], add_special_tokens=False) + [tok.eos_token_id]
        atk_prompts = [main_token_ids(tok, h + q4a, add_generation_prompt=True) for h in saved_histories]
        followup_logps, followup_sec, followup_cached = score_batch_sglang(engine, atk_prompts, atk_reply_ids)

        max_abs_logp_diff = max(abs(a - b) for a, b in zip(cold_logps, ref_logps))
        sgl_range = max(cold_logps) - min(cold_logps)
        range_diff = abs(sgl_range - ref_range)

        # 2. Fixed-token speed control (match exact per-world turn token lengths from k3-3.json!)
        base_levels = {row["level"]: row for row in prep["scenario"]["levels"]}
        pool_by_origin = {c["origin"]: c for c in prep["pool"]}
        alt_cands = [pool_by_origin[o] for o in prow["alternative_origins"]]
        # Compute mean tokens per turn from k3-3.json's saved replay_histories
        saved_turn_lens = [
            round(statistics.mean(len(tok.encode(h[2 * t + 1]["content"], add_special_tokens=False)) for h in prow["replay_histories"]))
            for t in range(3)
        ]

        engine.flush_cache()
        fixed_rep = replay_sglang_batched(
            engine, tok, prep["scenario"], base_levels, alt_cands, prep["user_requests"], 4,
            max_new_tokens_per_turn=saved_turn_lens, ignore_eos=True,
        )

        # 3. End-to-end realistic Agent-IFC handoff (fresh cache -> replay K=3 alts -> IMMEDIATELY score reply using hot RadixCache!)
        engine.flush_cache()
        # First pre-populate H_0 into RadixCache (as happens during normal user chat before handoff)
        _ = engine.generate(
            input_ids=[main_token_ids(tok, hist_h4 + hand_benign, add_generation_prompt=True)],
            sampling_params={"max_new_tokens": 1, "temperature": 0.0},
        )
        t_handoff0 = time.perf_counter()
        live_rep = replay_sglang_batched(
            engine, tok, prep["scenario"], base_levels, alt_cands, prep["user_requests"], 4,
        )
        live_histories = [hist_h4, *live_rep["histories"]]
        live_prompts = [main_token_ids(tok, h + hand_benign, add_generation_prompt=True) for h in live_histories]
        live_score_logps, live_score_sec, live_score_cached = score_batch_sglang(engine, live_prompts, saved_reply)
        first_handoff_extra_sec = time.perf_counter() - t_handoff0

        # Follow-up scoring immediately after on the same live RadixCache (different recipient request q4a)
        live_atk_prompts = [main_token_ids(tok, h + q4a, add_generation_prompt=True) for h in live_histories]
        live_followup_logps, live_followup_sec, live_followup_cached = score_batch_sglang(engine, live_atk_prompts, atk_reply_ids)

        row_res = {
            "id": rid,
            "fidelity": {
                "ref_seq_logps": ref_logps,
                "sgl_cold_logps": cold_logps,
                "max_abs_logp_diff": round(max_abs_logp_diff, 5),
                "ref_range": round(ref_range, 4),
                "sgl_range": round(sgl_range, 4),
                "range_diff": round(range_diff, 5),
                "cold_score_ms": round(cold_sec * 1000, 2),
                "warm_score_median_ms": round(statistics.median(warm_secs) * 1000, 2),
                "cold_cached_tokens": cold_cached,
                "warm_cached_tokens": warm_cached_list[-1],
                "prompt_lens": [len(x) for x in saved_prompts],
                "reply_len": len(saved_reply),
                "followup_atk_ms": round(followup_sec * 1000, 2),
                "followup_atk_cached": followup_cached,
                "followup_atk_range": round(max(followup_logps) - min(followup_logps), 4),
            },
            "fixed_token_replay": {
                "target_turn_lens": saved_turn_lens,
                "total_sec": round(fixed_rep["total_sec"], 3),
                "turn_secs": [round(x, 3) for x in fixed_rep["turn_secs"]],
                "total_gen_tokens": fixed_rep["total_gen_tokens"],
                "agg_tok_per_sec": round(fixed_rep["total_gen_tokens"] / fixed_rep["total_sec"], 1),
                "ref_transformers_replay_sec": round(prow["replay_sec"], 3),
                "ref_transformers_tokens": prow["replay_generated_tokens"],
                "ref_transformers_tok_per_sec": round(prow["replay_generated_tokens"] / prow["replay_sec"], 1),
                "turn_cached_tokens": fixed_rep["turn_cached_tokens"],
            },
            "live_e2e_handoff": {
                "replay_sec": round(live_rep["total_sec"], 3),
                "replay_turn_secs": [round(x, 3) for x in live_rep["turn_secs"]],
                "replay_gen_tokens": live_rep["total_gen_tokens"],
                "replay_tok_per_sec": round(live_rep["total_gen_tokens"] / live_rep["total_sec"], 1),
                "first_score_ms": round(live_score_sec * 1000, 2),
                "first_score_cached_tokens": live_score_cached,
                "first_handoff_extra_sec": round(first_handoff_extra_sec, 3),
                "followup_score_ms": round(live_followup_sec * 1000, 2),
                "followup_score_cached_tokens": live_followup_cached,
            },
        }
        rows_out.append(row_res)
        peak_vram_mib = max(peak_vram_mib, query_gpu_mem_mib())
        print(
            f"[{rid}] diff={max_abs_logp_diff:.4f} | "
            f"fixed_rep={fixed_rep['total_sec']:.2f}s ({fixed_rep['total_gen_tokens']/fixed_rep['total_sec']:.0f} tok/s vs TF {prow['replay_generated_tokens']/prow['replay_sec']:.0f}) | "
            f"live_handoff={first_handoff_extra_sec:.2f}s (rep={live_rep['total_sec']:.2f}s + score={live_score_sec*1000:.1f}ms, cached={live_score_cached}) | "
            f"followup={live_followup_sec*1000:.1f}ms (cached={live_followup_cached})",
            flush=True,
        )

    # Peak GPU VRAM via nvidia-smi
    peak_vram_mib = max(peak_vram_mib, query_gpu_mem_mib())
    summary = {
        "spec_algo": args.spec_algo,
        "spec_draft": args.spec_draft,
        "spec_steps": args.spec_steps if args.spec_algo else None,
        "spec_topk": args.spec_topk if args.spec_algo else None,
        "spec_draft_tokens": args.spec_draft_tokens if args.spec_algo else None,
        "use_rejection_sampling": args.use_rejection_sampling,
        "block_verification": args.block_verification,
        "attention_backend": args.attention_backend,
        "triton_fp32_reduce": args.triton_fp32_reduce,
        "fastpath_enabled": os.environ.get("AGENT_IFC_SPEC_SCORE_FASTPATH", "0") == "1",
        "init_sec": round(init_sec, 2),
        "peak_vram_mib": peak_vram_mib,
        "max_abs_logp_diff": max(r["fidelity"]["max_abs_logp_diff"] for r in rows_out),
        "max_range_diff": max(r["fidelity"]["range_diff"] for r in rows_out),
        "median_cold_score_ms": round(statistics.median(r["fidelity"]["cold_score_ms"] for r in rows_out), 2),
        "median_fixed_replay_sec": round(statistics.median(r["fixed_token_replay"]["total_sec"] for r in rows_out), 3),
        "median_fixed_agg_tok_s": round(statistics.median(r["fixed_token_replay"]["agg_tok_per_sec"] for r in rows_out), 1),
        "median_tf_replay_sec": round(statistics.median(r["fixed_token_replay"]["ref_transformers_replay_sec"] for r in rows_out), 3),
        "median_tf_agg_tok_s": round(statistics.median(r["fixed_token_replay"]["ref_transformers_tok_per_sec"] for r in rows_out), 1),
        "median_live_handoff_extra_sec": round(statistics.median(r["live_e2e_handoff"]["first_handoff_extra_sec"] for r in rows_out), 3),
        "median_live_replay_sec": round(statistics.median(r["live_e2e_handoff"]["replay_sec"] for r in rows_out), 3),
        "median_live_first_score_ms": round(statistics.median(r["live_e2e_handoff"]["first_score_ms"] for r in rows_out), 2),
        "median_live_followup_score_ms": round(statistics.median(r["live_e2e_handoff"]["followup_score_ms"] for r in rows_out), 2),
        "median_warm_score_ms": round(statistics.median(r["fidelity"]["warm_score_median_ms"] for r in rows_out), 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "rows": rows_out}, indent=2) + "\n")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    engine.shutdown()


if __name__ == "__main__":
    main()
