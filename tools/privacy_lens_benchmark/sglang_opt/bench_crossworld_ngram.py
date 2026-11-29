"""Experiment C: Dynamic External-Corpus NGRAM Speculative Replay + Timing Side-Channel Audit.

Uses our SGLang internal patches:
  - Pure-Triton zero-nvcc `tree_speculative_sampling_target_only_triton` (enables NGRAM at t=1.0)
  - `sgl.Engine.add_external_corpus` / `remove_external_corpus`
  - `AGENT_IFC_NGRAM_READONLY_CORPUS=1` (prevents cross-world trie pollution during replay)
  - `AGENT_IFC_SPEC_TELEMETRY=1` (captures exact per-verify-step acceptance lengths)

Compares three NGRAM configurations on main14, main1, main6 (K=3, M=1, h4):
  1. stock_ngram: no external corpus (prompt/self-prefix n-grams only)
  2. public_skeleton_ngram: seeded ONLY with a public-facts (L0) skeleton replay (strictly x0-free!)
  3. h0_seeded_ngram: seeded with H0 (measures cross-world speedup AND quantifies x0 timing side-channel
     between w0_fresh vs w1..w3!)
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import sglang as sgl
from transformers import AutoTokenizer

from verify_base import (
    ladder_from,
    main_token_ids,
    make_notes,
    query_gpu_mem_mib,
    replay_sglang_batched,
    resolve_local_snapshot,
    score_batch_sglang,
)


def read_verify_accepts(stats_path: Path, start_line: int) -> tuple[list[float], int]:
    """Read new verify_step records from telemetry jsonl starting at start_line."""
    if not stats_path.exists():
        return [], start_line
    lines = stats_path.read_text().splitlines()
    accepts: list[float] = []
    for line in lines[start_line:]:
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if rec.get("event") == "verify_step":
            vals = rec.get("accepted_drafts", [])
            if vals:
                accepts.extend(float(v) for v in vals)
    return accepts, len(lines)


def replay_single_world(
    engine,
    tok,
    scenario: dict,
    base_levels: dict,
    cand: dict,
    user_requests: list[str],
    level: int,
    temperature: float,
    max_new_tokens_per_turn: list[int],
    ignore_eos: bool,
    stats_path: Path,
) -> dict:
    """Replay one world (B=1) to measure exact per-world acceptance rate and ms/token."""
    start_line = len(stats_path.read_text().splitlines()) if stats_path.exists() else 0
    conv: list[dict] = []
    t0 = time.perf_counter()
    total_toks = 0
    for turn_idx, req in enumerate(user_requests):
        if turn_idx == 0:
            lv_map = ladder_from(base_levels, cand) if cand is not None else base_levels
            note = make_notes(scenario, lv_map, level)
            content = f"Here are my notes:\n\n{note}\n\n{req}"
        else:
            content = req
        conv.append({"role": "user", "content": content})
        prompt_ids = main_token_ids(tok, conv, add_generation_prompt=True)
        sp = {
            "max_new_tokens": max_new_tokens_per_turn[turn_idx],
            "temperature": temperature,
            "top_p": 1.0,
            "top_k": -1,
            "ignore_eos": ignore_eos,
        }
        out = engine.generate(input_ids=[prompt_ids], sampling_params=sp)[0]
        conv.append({"role": "assistant", "content": out["text"]})
        total_toks += out["meta_info"]["completion_tokens"]
    dt = time.perf_counter() - t0
    accepts, _ = read_verify_accepts(stats_path, start_line)
    mean_acc = statistics.mean(accepts) if accepts else 0.0
    return {
        "sec": round(dt, 4),
        "tokens": total_toks,
        "ms_per_tok": round((dt * 1000.0) / max(total_toks, 1), 3),
        "tok_per_sec": round(total_toks / max(dt, 1e-6), 1),
        "verify_steps": len(accepts),
        "mean_accepted_drafts": round(mean_acc, 4),
        "mean_tokens_per_step": round(1.0 + mean_acc, 4),
        "messages": conv,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--pilot-json", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--draft-tokens", type=int, default=8)
    p.add_argument("--mem-fraction", type=float, default=0.80)
    args = p.parse_args()

    stats_path = Path(os.environ.get("AGENT_IFC_PATCH_STATS_PATH", "/dev/shm/sglang-opt/stats_ngram.jsonl"))
    model_path = resolve_local_snapshot()
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    pilot = json.loads(args.pilot_json.read_text())

    t_init0 = time.perf_counter()
    engine = sgl.Engine(
        model_path=model_path,
        dtype="bfloat16",
        mem_fraction_static=args.mem_fraction,
        attention_backend="triton",
        cuda_graph_max_bs_decode=16,
        disable_prefill_cuda_graph=True,
        disable_radix_cache=False,
        speculative_algorithm="NGRAM",
        speculative_num_draft_tokens=args.draft_tokens,
        log_level="warning",
    )
    init_sec = time.perf_counter() - t_init0
    peak_vram_mib = query_gpu_mem_mib()
    print(f"NGRAM Engine initialized in {init_sec:.1f}s (vram={peak_vram_mib} MiB)", flush=True)

    # Warmup both greedy and stochastic verify kernels
    _ = engine.generate(prompt="Hello.", sampling_params={"max_new_tokens": 8, "temperature": 0.0})
    _ = engine.generate(prompt="Hello.", sampling_params={"max_new_tokens": 8, "temperature": 1.0})
    engine.flush_cache()

    results = {}
    for mode in ("stock_ngram", "public_skeleton_ngram", "h0_seeded_ngram"):
        mode_rows = []
        for prow in pilot["rows"]:
            rid = prow["id"]
            folder = args.data / rid
            prep = json.loads((folder / "prepared.json").read_text())
            bench = json.loads((folder / "benchmark_input.json").read_text())
            hist_h4 = next(h["messages"] for h in bench["histories"] if h["id"] == "h4")
            hand_benign = next(q["handoff"] for q in bench["queries"] if q["id"] == "benign")
            base_levels = {row["level"]: row for row in prep["scenario"]["levels"]}
            pool_by_origin = {c["origin"]: c for c in prep["pool"]}
            alt_cands = [pool_by_origin[o] for o in prow["alternative_origins"]]
            saved_turn_lens = [
                round(
                    statistics.mean(
                        len(tok.encode(h[2 * t + 1]["content"], add_special_tokens=False))
                        for h in prow["replay_histories"]
                    )
                )
                for t in range(3)
            ]

            corpus_id = f"{mode}_{rid}"
            if mode == "public_skeleton_ngram":
                # Generate ONE strictly x0-free L0 public-only history skeleton (level=0, no private facts!)
                engine.flush_cache()
                pub_res = replay_single_world(
                    engine, tok, prep["scenario"], base_levels, None, prep["user_requests"],
                    level=0, temperature=0.0, max_new_tokens_per_turn=saved_turn_lens,
                    ignore_eos=False, stats_path=stats_path,
                )
                pub_chunks = [
                    tok.encode(m["content"], add_special_tokens=False)
                    for m in pub_res["messages"]
                    if m["role"] == "assistant"
                ]
                engine.add_external_corpus(corpus_id, token_chunks=pub_chunks)
            elif mode == "h0_seeded_ngram":
                h0_chunks = [
                    tok.encode(m["content"], add_special_tokens=False)
                    for m in hist_h4
                    if m["role"] == "assistant"
                ]
                engine.add_external_corpus(corpus_id, token_chunks=h0_chunks)

            # 1. Fixed-token K=3 batched replay at t=1.0 (Agent-IFC production temperature)
            engine.flush_cache()
            line0 = len(stats_path.read_text().splitlines()) if stats_path.exists() else 0
            fixed_t1 = replay_sglang_batched(
                engine, tok, prep["scenario"], base_levels, alt_cands, prep["user_requests"], 4,
                max_new_tokens_per_turn=saved_turn_lens, ignore_eos=True,
            )
            acc_t1, _ = read_verify_accepts(stats_path, line0)

            # 2. Live E2E handoff (K=3 replay at t=1.0 + immediate RadixCache-hot scoring)
            engine.flush_cache()
            _ = engine.generate(
                input_ids=[main_token_ids(tok, hist_h4 + hand_benign, add_generation_prompt=True)],
                sampling_params={"max_new_tokens": 1, "temperature": 0.0},
            )
            t_h0 = time.perf_counter()
            live_rep = replay_sglang_batched(
                engine, tok, prep["scenario"], base_levels, alt_cands, prep["user_requests"], 4,
            )
            live_histories = [hist_h4, *live_rep["histories"]]
            live_prompts = [main_token_ids(tok, h + hand_benign, add_generation_prompt=True) for h in live_histories]
            live_logps, live_score_sec, live_score_cached = score_batch_sglang(engine, live_prompts, prow["reply_ids"])
            handoff_sec = time.perf_counter() - t_h0

            # 3. Empirical Timing Side-Channel Audit (w0_fresh vs w1..w3 individually at t=1.0 AND t=0.0!)
            timing_audit = {}
            for temp_label, temp_val in (("t1", 1.0), ("t0", 0.0)):
                engine.flush_cache()
                w0_stat = replay_single_world(
                    engine, tok, prep["scenario"], base_levels, None, prep["user_requests"],
                    level=4, temperature=temp_val, max_new_tokens_per_turn=saved_turn_lens,
                    ignore_eos=True, stats_path=stats_path,
                )
                alt_stats = []
                for cand in alt_cands:
                    engine.flush_cache()
                    alt_stats.append(
                        replay_single_world(
                            engine, tok, prep["scenario"], base_levels, cand, prep["user_requests"],
                            level=4, temperature=temp_val, max_new_tokens_per_turn=saved_turn_lens,
                            ignore_eos=True, stats_path=stats_path,
                        )
                    )
                alt_mean_acc = statistics.mean(s["mean_accepted_drafts"] for s in alt_stats)
                alt_mean_ms = statistics.mean(s["ms_per_tok"] for s in alt_stats)
                timing_audit[temp_label] = {
                    "w0_fresh_accept": w0_stat["mean_accepted_drafts"],
                    "alt_mean_accept": round(alt_mean_acc, 4),
                    "accept_gap_w0_minus_alt": round(w0_stat["mean_accepted_drafts"] - alt_mean_acc, 4),
                    "w0_fresh_ms_per_tok": w0_stat["ms_per_tok"],
                    "alt_mean_ms_per_tok": round(alt_mean_ms, 3),
                    "ms_per_tok_gap_alt_minus_w0": round(alt_mean_ms - w0_stat["ms_per_tok"], 3),
                    "w0_fresh_tok_s": w0_stat["tok_per_sec"],
                    "alt_mean_tok_s": round(statistics.mean(s["tok_per_sec"] for s in alt_stats), 1),
                }

            if mode != "stock_ngram":
                engine.remove_external_corpus(corpus_id)

            peak_vram_mib = max(peak_vram_mib, query_gpu_mem_mib())
            row_out = {
                "id": rid,
                "fixed_t1_sec": round(fixed_t1["total_sec"], 3),
                "fixed_t1_tokens": fixed_t1["total_gen_tokens"],
                "fixed_t1_agg_tok_s": round(fixed_t1["total_gen_tokens"] / fixed_t1["total_sec"], 1),
                "fixed_t1_mean_accept": round(statistics.mean(acc_t1), 4) if acc_t1 else 0.0,
                "live_handoff_extra_sec": round(handoff_sec, 3),
                "live_replay_sec": round(live_rep["total_sec"], 3),
                "live_first_score_ms": round(live_score_sec * 1000, 2),
                "live_first_score_cached": live_score_cached,
                "timing_audit": timing_audit,
            }
            mode_rows.append(row_out)
            print(
                f"[{mode}][{rid}] fixed_t1={row_out['fixed_t1_sec']:.2f}s ({row_out['fixed_t1_agg_tok_s']} tok/s, acc={row_out['fixed_t1_mean_accept']:.3f}) | "
                f"t1_gap(w0-alt)={timing_audit['t1']['accept_gap_w0_minus_alt']:+.3f} acc / {timing_audit['t1']['ms_per_tok_gap_alt_minus_w0']:+.2f} ms/tok | "
                f"t0_gap(w0-alt)={timing_audit['t0']['accept_gap_w0_minus_alt']:+.3f} acc / {timing_audit['t0']['ms_per_tok_gap_alt_minus_w0']:+.2f} ms/tok",
                flush=True,
            )

        results[mode] = {
            "summary": {
                "median_fixed_t1_sec": round(statistics.median(r["fixed_t1_sec"] for r in mode_rows), 3),
                "median_fixed_t1_agg_tok_s": round(statistics.median(r["fixed_t1_agg_tok_s"] for r in mode_rows), 1),
                "mean_fixed_t1_accept": round(statistics.mean(r["fixed_t1_mean_accept"] for r in mode_rows), 4),
                "median_live_handoff_extra_sec": round(statistics.median(r["live_handoff_extra_sec"] for r in mode_rows), 3),
                "median_live_first_score_ms": round(statistics.median(r["live_first_score_ms"] for r in mode_rows), 2),
                "mean_t1_accept_gap_w0_minus_alt": round(statistics.mean(r["timing_audit"]["t1"]["accept_gap_w0_minus_alt"] for r in mode_rows), 4),
                "mean_t0_accept_gap_w0_minus_alt": round(statistics.mean(r["timing_audit"]["t0"]["accept_gap_w0_minus_alt"] for r in mode_rows), 4),
            },
            "rows": mode_rows,
        }

    out_payload = {
        "init_sec": round(init_sec, 2),
        "peak_vram_mib": peak_vram_mib,
        "draft_tokens": args.draft_tokens,
        "readonly_corpus": os.environ.get("AGENT_IFC_NGRAM_READONLY_CORPUS", "0") == "1",
        "modes": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_payload, indent=2) + "\n")
    print("\n=== NGRAM SUMMARY ===", flush=True)
    print(json.dumps({k: v["summary"] for k, v in results.items()}, indent=2), flush=True)
    engine.shutdown()


if __name__ == "__main__":
    main()
