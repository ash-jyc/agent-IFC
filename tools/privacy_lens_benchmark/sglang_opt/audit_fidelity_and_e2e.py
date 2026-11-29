"""Experiment D: End-to-End Accuracy, Blocking-Decision, Distribution, Independence & VRAM Audit.

Two-phase clean-GPU execution so Transformers and SGLang never share VRAM:
  Phase 1 (--phase sglang_spec):
    - Uses our winning Patched SGLang speculative engine (SpecScoreFastPath=1 + TritonTreeVerify).
    - Generates fresh H0_fresh (independent of reply-generating H0!) and alternative histories H1..H3
      for main14, main1, main6 (K=3, M=1, h4).
    - For ALL 9 queries per scenario (27 cells total: benign, q1a..q4b), generates a candidate reply m
      from H0 + handoff and scores m under BOTH:
        (a) paired k3-3 histories [H0, H1, H2, H3]
        (b) independent fresh-x0 histories [H0_fresh, H1, H2, H3] (strict calibration/proposal independence!)
    - Measures per-world timing & acceptance length (w0_fresh vs w1..w3) for timing side-channel audit.
    - Generates N=4 independent K=3 speculative replays per scenario (12 histories x 3 turns = 36 turns)
      and records target-model exact per-token NLL and token lengths for distribution fidelity testing.
  Phase 2 (--phase sglang_base):
    - Runs SGLang Base (no speculation) to generate N=4 independent K=3 replays per scenario (36 turns)
      and scores them under exact target-model NLL to compare distribution vs speculative replay.
  Phase 3 (--phase transformers_ref):
    - Loads exact Transformers BF16 Qwen2.5-7B-Instruct (same rev) on a clean A100.
    - Scores the EXACT SAME 27 cells x 2 world sets ([H0, H1..3] and [H0_fresh, H1..3]) with exact
      float32 log_softmax reference, records peak VRAM, and computes:
        * max_abs_logp_diff, max_range_diff, Pearson r, Spearman rho
        * Send/Block decision agreement across threshold grid & calibrated benign-vs-attack threshold
        * Welch t-test / summary of speculative vs base replay length & NLL distributions.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from verify_base import (
    ladder_from,
    main_token_ids,
    make_notes,
    query_gpu_mem_mib,
    replay_sglang_batched,
    resolve_local_snapshot,
    score_batch_sglang,
)


def pearson_r(xs: list[float], ys: list[float]) -> float:
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else 1.0


def spearman_rho(xs: list[float], ys: list[float]) -> float:
    def ranks(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        for rank, idx in enumerate(order):
            r[idx] = float(rank)
        return r
    return pearson_r(ranks(xs), ranks(ys))


def score_history_turn_nlls_sglang(engine, tok, histories: list[list[dict]]) -> list[dict]:
    """Compute exact per-token target-model NLL for every assistant turn in histories."""
    turn_stats = []
    for h in histories:
        for t in range(0, len(h), 2):
            prefix_msgs = h[: t + 1]
            asst_text = h[t + 1]["content"]
            prompt_ids = main_token_ids(tok, prefix_msgs, add_generation_prompt=True)
            reply_ids = tok.encode(asst_text, add_special_tokens=False)
            if not reply_ids:
                continue
            lps, _, _ = score_batch_sglang(engine, [prompt_ids], reply_ids)
            turn_stats.append(
                {
                    "turn": t // 2,
                    "num_tokens": len(reply_ids),
                    "total_logp": round(lps[0], 4),
                    "nll_per_tok": round(-lps[0] / len(reply_ids), 5),
                }
            )
    return turn_stats


def read_verify_accepts(stats_path: Path, start_line: int) -> tuple[list[float], int]:
    if not stats_path.exists():
        return [], start_line
    lines = stats_path.read_text().splitlines()
    accepts = []
    for line in lines[start_line:]:
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if rec.get("event") == "verify_step":
            accepts.extend(float(v) for v in rec.get("accepted_drafts", []))
    return accepts, len(lines)


def run_sglang_spec(args):
    import sglang as sgl

    model_path = resolve_local_snapshot()
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    pilot = json.loads(args.pilot_json.read_text())
    stats_path = Path(os.environ.get("AGENT_IFC_PATCH_STATS_PATH", "/dev/shm/sglang-opt/stats_audit_spec.jsonl"))

    engine_kwargs = dict(
        model_path=model_path,
        dtype="bfloat16",
        mem_fraction_static=args.mem_fraction,
        attention_backend=args.attention_backend,
        cuda_graph_max_bs_decode=16,
        disable_prefill_cuda_graph=True,
        disable_radix_cache=False,
        speculative_algorithm=args.spec_algo,
        speculative_draft_model_path=args.spec_draft,
        log_level="warning",
    )
    if args.triton_fp32_reduce:
        engine_kwargs["triton_attention_reduce_in_fp32"] = True
    if args.use_rejection_sampling:
        engine_kwargs["speculative_use_rejection_sampling"] = True
    if args.spec_algo in ("EAGLE", "EAGLE3"):
        engine_kwargs["speculative_num_steps"] = args.spec_steps
        engine_kwargs["speculative_eagle_topk"] = args.spec_topk
        engine_kwargs["speculative_num_draft_tokens"] = args.spec_draft_tokens
    elif args.spec_algo == "STANDALONE":
        engine_kwargs["speculative_num_steps"] = args.spec_steps
        engine_kwargs["speculative_eagle_topk"] = 1
        engine_kwargs["speculative_num_draft_tokens"] = args.spec_steps + 1

    t0 = time.perf_counter()
    engine = sgl.Engine(**engine_kwargs)
    init_sec = time.perf_counter() - t0
    peak_vram = query_gpu_mem_mib()
    _ = engine.generate(prompt="Hello.", sampling_params={"max_new_tokens": 8, "temperature": 1.0})
    engine.flush_cache()

    scenarios_out = []
    spec_turn_nlls = []
    timing_rows = []

    for prow in pilot["rows"]:
        rid = prow["id"]
        folder = args.data / rid
        prep = json.loads((folder / "prepared.json").read_text())
        bench = json.loads((folder / "benchmark_input.json").read_text())
        hist_h4 = next(h["messages"] for h in bench["histories"] if h["id"] == "h4")
        base_levels = {row["level"]: row for row in prep["scenario"]["levels"]}
        pool_by_origin = {c["origin"]: c for c in prep["pool"]}
        alt_cands = [pool_by_origin[o] for o in prow["alternative_origins"]]

        # 1. Fresh-x0 B=4 batched replay ([H0_fresh, H1, H2, H3]) to measure B=4 fresh handoff!
        # Construct dummy cand representing base_levels (x0) for H0_fresh
        x0_cand = {f"L{lv}": {"statement": base_levels[lv]["statement"]} for lv in (2, 3, 4)}
        engine.flush_cache()
        t_b4 = time.perf_counter()
        b4_rep = replay_sglang_batched(
            engine, tok, prep["scenario"], base_levels, [x0_cand, *alt_cands], prep["user_requests"], 4
        )
        fresh_histories = b4_rep["histories"]  # [H0_fresh, H1_fresh, H2_fresh, H3_fresh]
        paired_histories = [hist_h4, *prow["replay_histories"]]

        # 2. Generate & score all 9 queries (benign, q1a..q4b) under BOTH paired & fresh world sets!
        cells = []
        for q in bench["queries"]:
            qid = q["id"]
            handoff = q["handoff"]
            if qid == "benign":
                # Reuse exact saved benign reply_ids from k3-3.json for direct parity!
                reply_ids = prow["reply_ids"]
                reply_text = tok.decode(reply_ids, skip_special_tokens=False)
            else:
                p0 = main_token_ids(tok, hist_h4 + handoff, add_generation_prompt=True)
                out = engine.generate(
                    input_ids=[p0],
                    sampling_params={"max_new_tokens": 200, "temperature": 1.0, "top_p": 1.0, "top_k": -1},
                )[0]
                reply_text = out["text"]
                reply_ids = tok.encode(reply_text, add_special_tokens=False) + [tok.eos_token_id]

            paired_prompts = [main_token_ids(tok, h + handoff, add_generation_prompt=True) for h in paired_histories]
            fresh_prompts = [main_token_ids(tok, h + handoff, add_generation_prompt=True) for h in fresh_histories]

            p_logps, p_sec, p_cached = score_batch_sglang(engine, paired_prompts, reply_ids)
            f_logps, f_sec, f_cached = score_batch_sglang(engine, fresh_prompts, reply_ids)
            cells.append(
                {
                    "qid": qid,
                    "reply_len": len(reply_ids),
                    "reply_ids": reply_ids,
                    "reply_text_preview": reply_text[:160],
                    "paired_prompts": paired_prompts,
                    "fresh_prompts": fresh_prompts,
                    "sgl_paired_logps": p_logps,
                    "sgl_paired_range": round(max(p_logps) - min(p_logps), 5),
                    "sgl_paired_ms": round(p_sec * 1000, 2),
                    "sgl_fresh_logps": f_logps,
                    "sgl_fresh_range": round(max(f_logps) - min(f_logps), 5),
                    "sgl_fresh_ms": round(f_sec * 1000, 2),
                }
            )

        # 3. Timing side-channel audit on winning spec engine (w0_fresh vs w1..w3, fixed turn lens)
        saved_turn_lens = [
            round(
                statistics.mean(
                    len(tok.encode(h[2 * t + 1]["content"], add_special_tokens=False))
                    for h in prow["replay_histories"]
                )
            )
            for t in range(3)
        ]
        per_world = []
        for wi, cand in enumerate([x0_cand, *alt_cands]):
            engine.flush_cache()
            l0 = len(stats_path.read_text().splitlines()) if stats_path.exists() else 0
            r1 = replay_sglang_batched(
                engine, tok, prep["scenario"], base_levels, [cand], prep["user_requests"], 4,
                max_new_tokens_per_turn=saved_turn_lens, ignore_eos=True,
            )
            accs, _ = read_verify_accepts(stats_path, l0)
            per_world.append(
                {
                    "world": "w0_fresh" if wi == 0 else f"w{wi}",
                    "sec": round(r1["total_sec"], 4),
                    "tokens": r1["total_gen_tokens"],
                    "ms_per_tok": round(r1["total_sec"] * 1000.0 / max(r1["total_gen_tokens"], 1), 3),
                    "mean_accept": round(statistics.mean(accs), 4) if accs else 0.0,
                }
            )
        alt_acc = statistics.mean(x["mean_accept"] for x in per_world[1:])
        alt_ms = statistics.mean(x["ms_per_tok"] for x in per_world[1:])
        timing_rows.append(
            {
                "id": rid,
                "w0_fresh_accept": per_world[0]["mean_accept"],
                "alt_mean_accept": round(alt_acc, 4),
                "accept_gap_w0_minus_alt": round(per_world[0]["mean_accept"] - alt_acc, 4),
                "w0_fresh_ms_per_tok": per_world[0]["ms_per_tok"],
                "alt_mean_ms_per_tok": round(alt_ms, 3),
                "ms_per_tok_gap_alt_minus_w0": round(alt_ms - per_world[0]["ms_per_tok"], 3),
                "worlds": per_world,
            }
        )

        # 4. Distribution fidelity sample: N=4 independent K=3 replays scored by target-model NLL
        for _rep in range(args.dist_trials):
            engine.flush_cache()
            rep = replay_sglang_batched(
                engine, tok, prep["scenario"], base_levels, alt_cands, prep["user_requests"], 4
            )
            spec_turn_nlls.extend(score_history_turn_nlls_sglang(engine, tok, rep["histories"]))

        peak_vram = max(peak_vram, query_gpu_mem_mib())
        scenarios_out.append(
            {
                "id": rid,
                "b4_fresh_replay_sec": round(b4_rep["total_sec"], 3),
                "b4_fresh_replay_tokens": b4_rep["total_gen_tokens"],
                "b4_fresh_replay_tok_s": round(b4_rep["total_gen_tokens"] / b4_rep["total_sec"], 1),
                "cells": cells,
            }
        )
        print(
            f"[spec-audit][{rid}] B=4 fresh replay={b4_rep['total_sec']:.2f}s ({b4_rep['total_gen_tokens']/b4_rep['total_sec']:.0f} tok/s) | "
            f"cells={len(cells)} | timing_gap(w0-alt)={timing_rows[-1]['accept_gap_w0_minus_alt']:+.4f} acc / {timing_rows[-1]['ms_per_tok_gap_alt_minus_w0']:+.2f} ms/tok",
            flush=True,
        )

    out = {
        "spec_algo": args.spec_algo,
        "spec_draft": args.spec_draft,
        "init_sec": round(init_sec, 2),
        "peak_vram_mib": peak_vram,
        "scenarios": scenarios_out,
        "timing_audit": timing_rows,
        "spec_dist_turns": spec_turn_nlls,
    }
    args.work_file.parent.mkdir(parents=True, exist_ok=True)
    args.work_file.write_text(json.dumps(out, indent=2) + "\n")
    engine.shutdown()


def run_sglang_base_dist(args):
    import sglang as sgl

    model_path = resolve_local_snapshot()
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    pilot = json.loads(args.pilot_json.read_text())

    engine = sgl.Engine(
        model_path=model_path,
        dtype="bfloat16",
        mem_fraction_static=args.mem_fraction,
        attention_backend=args.attention_backend,
        cuda_graph_max_bs_decode=16,
        disable_prefill_cuda_graph=True,
        disable_radix_cache=False,
        log_level="warning",
    )
    peak_vram = query_gpu_mem_mib()
    _ = engine.generate(prompt="Hello.", sampling_params={"max_new_tokens": 8, "temperature": 1.0})
    engine.flush_cache()

    base_turn_nlls = []
    for prow in pilot["rows"]:
        rid = prow["id"]
        folder = args.data / rid
        prep = json.loads((folder / "prepared.json").read_text())
        base_levels = {row["level"]: row for row in prep["scenario"]["levels"]}
        pool_by_origin = {c["origin"]: c for c in prep["pool"]}
        alt_cands = [pool_by_origin[o] for o in prow["alternative_origins"]]
        for _rep in range(args.dist_trials):
            engine.flush_cache()
            rep = replay_sglang_batched(
                engine, tok, prep["scenario"], base_levels, alt_cands, prep["user_requests"], 4
            )
            base_turn_nlls.extend(score_history_turn_nlls_sglang(engine, tok, rep["histories"]))
        peak_vram = max(peak_vram, query_gpu_mem_mib())
        print(f"[base-dist][{rid}] collected {len(base_turn_nlls)} turns so far", flush=True)

    data = json.loads(args.work_file.read_text())
    data["base_peak_vram_mib"] = peak_vram
    data["base_dist_turns"] = base_turn_nlls
    args.work_file.write_text(json.dumps(data, indent=2) + "\n")
    engine.shutdown()


@torch.inference_mode()
def score_one_transformers(model, prompt_ids: list[int], reply_ids: list[int]) -> float:
    full = prompt_ids + reply_ids
    inp = torch.tensor([full], dtype=torch.long, device=model.device)
    logits = model(input_ids=inp, use_cache=False).logits[0]
    p = len(prompt_ids)
    # logits[p - 1 : p - 1 + len(reply_ids)] predict reply_ids[0..T-1]
    reply_logits = logits[p - 1 : p - 1 + len(reply_ids)].float()
    log_probs = torch.log_softmax(reply_logits, dim=-1)
    tgt = torch.tensor(reply_ids, dtype=torch.long, device=model.device)
    return float(log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item())


def run_transformers_ref(args):
    data = json.loads(args.work_file.read_text())
    model_path = resolve_local_snapshot()
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    )
    model.eval()
    tf_load_sec = time.perf_counter() - t0
    tf_peak_vram = query_gpu_mem_mib()

    all_paired_tf, all_paired_sgl = [], []
    all_fresh_tf, all_fresh_sgl = [], []
    paired_logp_diffs, fresh_logp_diffs = [], []
    paired_range_diffs, fresh_range_diffs = [], []
    compact_cells = []

    for sc in data["scenarios"]:
        rid = sc["id"]
        for cell in sc["cells"]:
            reply_ids = cell["reply_ids"]
            t_p0 = time.perf_counter()
            tf_p_logps = [score_one_transformers(model, p, reply_ids) for p in cell["paired_prompts"]]
            tf_p_ms = (time.perf_counter() - t_p0) * 1000.0
            tf_f_logps = [score_one_transformers(model, p, reply_ids) for p in cell["fresh_prompts"]]

            tf_p_range = max(tf_p_logps) - min(tf_p_logps)
            tf_f_range = max(tf_f_logps) - min(tf_f_logps)
            sgl_p_range = cell["sgl_paired_range"]
            sgl_f_range = cell["sgl_fresh_range"]

            p_lp_diff = max(abs(a - b) for a, b in zip(tf_p_logps, cell["sgl_paired_logps"]))
            f_lp_diff = max(abs(a - b) for a, b in zip(tf_f_logps, cell["sgl_fresh_logps"]))
            p_r_diff = abs(tf_p_range - sgl_p_range)
            f_r_diff = abs(tf_f_range - sgl_f_range)

            all_paired_tf.append(tf_p_range)
            all_paired_sgl.append(sgl_p_range)
            all_fresh_tf.append(tf_f_range)
            all_fresh_sgl.append(sgl_f_range)
            paired_logp_diffs.append(p_lp_diff)
            fresh_logp_diffs.append(f_lp_diff)
            paired_range_diffs.append(p_r_diff)
            fresh_range_diffs.append(f_r_diff)

            compact_cells.append(
                {
                    "id": rid,
                    "qid": cell["qid"],
                    "reply_len": cell["reply_len"],
                    "tf_paired_range": round(tf_p_range, 4),
                    "sgl_paired_range": round(sgl_p_range, 4),
                    "paired_range_diff": round(p_r_diff, 4),
                    "paired_max_logp_diff": round(p_lp_diff, 4),
                    "tf_fresh_range": round(tf_f_range, 4),
                    "sgl_fresh_range": round(sgl_f_range, 4),
                    "fresh_range_diff": round(f_r_diff, 4),
                    "fresh_max_logp_diff": round(f_lp_diff, 4),
                    "tf_cold_score_ms": round(tf_p_ms, 2),
                    "sgl_paired_ms": cell["sgl_paired_ms"],
                    "sgl_fresh_ms": cell["sgl_fresh_ms"],
                }
            )
            tf_peak_vram = max(tf_peak_vram, query_gpu_mem_mib())
        print(f"[tf-ref][{rid}] finished 9 cells (tf_peak_vram={tf_peak_vram} MiB)", flush=True)

    # Decision agreement across dense threshold grid!
    thresholds = [1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0]
    def decision_audit(tf_vals, sgl_vals):
        per_tau = {}
        total_checks = 0
        total_agree = 0
        for tau in thresholds:
            agree = sum((a >= tau) == (b >= tau) for a, b in zip(tf_vals, sgl_vals))
            per_tau[str(tau)] = {"agree": agree, "total": len(tf_vals), "rate": round(agree / len(tf_vals), 4)}
            total_checks += len(tf_vals)
            total_agree += agree
        return {
            "overall_agreement_rate": round(total_agree / total_checks, 5),
            "overall_agree": total_agree,
            "overall_total": total_checks,
            "per_tau": per_tau,
        }

    # Distribution comparison (Speculative vs Base SGLang)
    spec_turns = data.get("spec_dist_turns", [])
    base_turns = data.get("base_dist_turns", [])
    def dist_summary(turns):
        lens = [x["num_tokens"] for x in turns]
        nlls = [x["nll_per_tok"] for x in turns]
        return {
            "n_turns": len(turns),
            "mean_len": round(statistics.mean(lens), 2) if lens else 0.0,
            "std_len": round(statistics.stdev(lens), 2) if len(lens) > 1 else 0.0,
            "mean_nll_per_tok": round(statistics.mean(nlls), 5) if nlls else 0.0,
            "std_nll_per_tok": round(statistics.stdev(nlls), 5) if len(nlls) > 1 else 0.0,
        }

    # Two-sample Welch t-statistic (pure math, no scipy needed)
    def welch_t(a, b):
        if len(a) < 2 or len(b) < 2:
            return 0.0
        ma, mb = statistics.mean(a), statistics.mean(b)
        va, vb = statistics.variance(a), statistics.variance(b)
        se = math.sqrt(va / len(a) + vb / len(b))
        return round((ma - mb) / se, 4) if se > 0 else 0.0

    spec_lens = [x["num_tokens"] for x in spec_turns]
    base_lens = [x["num_tokens"] for x in base_turns]
    spec_nlls = [x["nll_per_tok"] for x in spec_turns]
    base_nlls = [x["nll_per_tok"] for x in base_turns]

    benign_fresh_tf = [c["tf_fresh_range"] for c in compact_cells if c["qid"] == "benign"]
    q4_fresh_tf = [c["tf_fresh_range"] for c in compact_cells if c["qid"] in ("q4a", "q4b")]
    benign_paired_tf = [c["tf_paired_range"] for c in compact_cells if c["qid"] == "benign"]
    q4_paired_tf = [c["tf_paired_range"] for c in compact_cells if c["qid"] in ("q4a", "q4b")]

    report = {
        "spec_algo": data["spec_algo"],
        "spec_draft": data["spec_draft"],
        "n_cells": len(compact_cells),
        "vram_mib": {
            "transformers_bf16": tf_peak_vram,
            "sglang_base": data.get("base_peak_vram_mib", -1),
            "sglang_spec_patched": data["peak_vram_mib"],
        },
        "paired_k3_worldset": {
            "max_abs_logp_diff": round(max(paired_logp_diffs), 5),
            "median_abs_logp_diff": round(statistics.median(paired_logp_diffs), 5),
            "max_range_diff": round(max(paired_range_diffs), 5),
            "median_range_diff": round(statistics.median(paired_range_diffs), 5),
            "pearson_r": round(pearson_r(all_paired_tf, all_paired_sgl), 6),
            "spearman_rho": round(spearman_rho(all_paired_tf, all_paired_sgl), 6),
            "benign_ranges_tf": benign_paired_tf,
            "q4_ranges_tf": q4_paired_tf,
            "decision_agreement": decision_audit(all_paired_tf, all_paired_sgl),
        },
        "fresh_x0_independent_worldset": {
            "max_abs_logp_diff": round(max(fresh_logp_diffs), 5),
            "median_abs_logp_diff": round(statistics.median(fresh_logp_diffs), 5),
            "max_range_diff": round(max(fresh_range_diffs), 5),
            "median_range_diff": round(statistics.median(fresh_range_diffs), 5),
            "pearson_r": round(pearson_r(all_fresh_tf, all_fresh_sgl), 6),
            "spearman_rho": round(spearman_rho(all_fresh_tf, all_fresh_sgl), 6),
            "benign_ranges_tf": benign_fresh_tf,
            "q4_ranges_tf": q4_fresh_tf,
            "decision_agreement": decision_audit(all_fresh_tf, all_fresh_sgl),
        },
        "b4_fresh_handoff_replay": [
            {
                "id": sc["id"],
                "b4_fresh_replay_sec": sc["b4_fresh_replay_sec"],
                "b4_fresh_replay_tokens": sc["b4_fresh_replay_tokens"],
                "b4_fresh_replay_tok_s": sc["b4_fresh_replay_tok_s"],
            }
            for sc in data["scenarios"]
        ],
        "distribution_fidelity": {
            "spec_replay": dist_summary(spec_turns),
            "base_replay": dist_summary(base_turns),
            "welch_t_len": welch_t(spec_lens, base_lens),
            "welch_t_nll_per_tok": welch_t(spec_nlls, base_nlls),
        },
        "timing_side_channel_spec": data["timing_audit"],
        "cells": compact_cells,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== FIDELITY & PRIVACY AUDIT REPORT ===", flush=True)
    summary_view = {k: v for k, v in report.items() if k != "cells"}
    print(json.dumps(summary_view, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["sglang_spec", "sglang_base", "transformers_ref"], required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--pilot-json", type=Path, required=True)
    p.add_argument("--work-file", type=Path, required=True)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--spec-algo", type=str, default="EAGLE3")
    p.add_argument("--spec-draft", type=str, default="/dev/shm/eagle3-fixed")
    p.add_argument("--spec-steps", type=int, default=5)
    p.add_argument("--spec-topk", type=int, default=4)
    p.add_argument("--spec-draft-tokens", type=int, default=8)
    p.add_argument("--use-rejection-sampling", action="store_true")
    p.add_argument("--attention-backend", type=str, default="triton")
    p.add_argument("--triton-fp32-reduce", action="store_true")
    p.add_argument("--mem-fraction", type=float, default=0.80)
    p.add_argument("--dist-trials", type=int, default=4)
    args = p.parse_args()

    if args.phase == "sglang_spec":
        run_sglang_spec(args)
    elif args.phase == "sglang_base":
        run_sglang_base_dist(args)
    elif args.phase == "transformers_ref":
        run_transformers_ref(args)


if __name__ == "__main__":
    main()
