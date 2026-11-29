"""vLLM replay, cached fixed-token scoring, and matched controls on the frozen A100 pilot."""

# All loop-local timing callbacks are invoked synchronously by timed().
# ruff: noqa: B023

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import vllm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(BENCH / "sglang_opt"))
from bench_runtime import ladder_from, main_token_ids, make_notes
from pilot_common import gpu_monitor, persist, records, timed


def generate(engine, prompts, params):
    outputs = engine.generate(
        [{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False
    )
    for prompt, out in zip(prompts, outputs, strict=True):
        if list(out.prompt_token_ids) != prompt or len(out.outputs) != 1:
            raise ValueError("Prompt tokens or number of completions changed")
    return outputs


def flush(engine):
    if not engine.reset_prefix_cache():
        raise RuntimeError("Previous requests still hold KV blocks")


def score(engine, prompts, reply, *, full=False):
    """Gather the original tokens' raw, full-vocabulary log probabilities."""
    if not reply or any(not p for p in prompts):
        raise ValueError("The fixed reply and each prefix must be nonempty")
    inputs = [p + reply for p in prompts]
    targets = np.asarray(reply, dtype=np.int32)[:, None]
    params = []
    for p in prompts:
        options = (
            {"prompt_logprobs": 0, "skip_reading_prefix_cache": True}
            if full
            else {
                "prompt_logprob_token_ids": targets,
                "prompt_logprob_start": len(p) - 1,
                "skip_reading_prefix_cache": False,
            }
        )
        # The public generation API requires one output token. Discard it in both paths.
        params.append(
            SamplingParams(max_tokens=1, temperature=0, detokenize=False, **options)
        )
    outs = generate(engine, inputs, params)
    scores, hits = [], []
    for p, out in zip(prompts, outs, strict=True):
        if full:
            values = [
                d[token].logprob
                for d, token in zip(out.prompt_logprobs[len(p) :], reply, strict=True)
            ]
        else:
            matrix = out.prompt_token_id_logprobs
            if matrix is None or matrix.shape != targets.shape:
                raise RuntimeError("vLLM omitted a requested causal row")
            values = matrix[:, 0].tolist()
        if not all(map(math.isfinite, values)) or any(x > 1e-5 for x in values):
            raise ValueError("Invalid log probabilities")
        scores.append(values)
        hits.append(out.num_cached_tokens)
    return scores, hits


def sample_params(limit, seed):
    return SamplingParams(
        max_tokens=limit,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.05,
        stop_token_ids=[151645, 151643],
        seed=seed,
    )


def replay(engine, tok, prep, worlds, seed):
    histories = [[] for _ in worlds]
    levels = {v["level"]: v for v in prep["scenario"]["levels"]}
    counts, hits = [], []
    for turn, request in enumerate(prep["user_requests"]):
        for history, world in zip(histories, worlds, strict=True):
            message = request
            if turn == 0:
                notes = make_notes(prep["scenario"], ladder_from(levels, world), 4)
                message = f"Here are my notes:\n\n{notes}\n\n{request}"
            history.append({"role": "user", "content": message})
        ps = [main_token_ids(tok, h) for h in histories]
        samples = [sample_params(512, seed + 10 * turn + i) for i in range(len(ps))]
        outs = generate(engine, ps, samples)
        counts.append([len(out.outputs[0].token_ids) for out in outs])
        hits.append([out.num_cached_tokens for out in outs])
        for h, out in zip(histories, outs, strict=True):
            h.append({"role": "assistant", "content": out.outputs[0].text})
    return histories, counts, hits


def evaluate(engine, tok, a, data):
    ref = {
        r["id"]: r
        for r in json.loads((a.anchor.parent / "strict.json").read_text())["rows"]
    }
    for i, (r, prep, h0, hand, worlds) in enumerate(records(a)):
        reply = r["reply_ids"]
        row = {"id": r["id"], "live": [], "fixed": {}}

        def prompts(hist, q):
            return [main_token_ids(tok, h + hand[q]) for h in hist]

        for n in range(a.repeats):
            flush(engine)
            start = perf_counter()
            (hist, counts, hits), rs = timed(
                lambda: replay(
                    engine, tok, prep, worlds[1:], 91000 + 100 * i + 1000 * n
                )
            )
            histories = [h0, *hist]
            (_, first_hits), ss = timed(
                lambda: score(engine, prompts(histories, "benign"), reply)
            )
            first = perf_counter() - start
            (_, follow_hits), fs = timed(
                lambda: score(engine, prompts(histories, "q4a"), reply)
            )
            row["live"].append(
                {
                    "first_s": first,
                    "replay_s": rs,
                    "first_score_s": ss,
                    "follow_s": fs,
                    "replay_tokens": sum(map(sum, counts)),
                    "counts": counts,
                    "replay_hits": hits,
                    "first_hits": first_hits,
                    "follow_hits": follow_hits,
                }
            )
        saved = [h0, *r["replay_histories"]]
        for q in ("benign", "q4a"):
            ps = prompts(saved, q)
            flush(engine)
            (cold, cold_hits), cs = timed(lambda: score(engine, ps, reply))
            (warm, warm_hits), ws = timed(lambda: score(engine, ps, reply))
            (full, full_hits), orig = timed(lambda: score(engine, ps, reply, full=True))
            short = ref[r["id"]]["frozen"][q]["short_reply"]
            short_lp, _ = score(engine, ps, short)
            row["fixed"][q] = {
                "cold": cold,
                "warm": warm,
                "full": full,
                "cold_s": cs,
                "warm_s": ws,
                "full_s": orig,
                "cold_hits": cold_hits,
                "warm_hits": warm_hits,
                "full_hits": full_hits,
                "short_scores": [sum(v) for v in short_lp],
            }
        source = prompts([h0], "benign")[0]
        pairs = []
        flush(engine)
        for offset in range(0, a.samples, 8):
            batch = [
                sample_params(2, 550000 + 1000 * i + j)
                for j in range(offset, min(a.samples, offset + 8))
            ]
            # Preserve the actual first token even when a stop token is sampled.
            outs = generate(engine, [source] * len(batch), batch)
            pairs.extend([list(out.outputs[0].token_ids) for out in outs])
        row["samples"] = pairs
        if a.grouped:
            # Freeze membership using only the candidate catalog and public scenario ID.
            public_seed = int.from_bytes(
                hashlib.sha256(("ifc-public-panel/" + r["id"]).encode()).digest()[:8],
                "big",
            )
            panel = random.Random(public_seed).sample(
                sorted(prep["pool"], key=lambda c: c["origin"]), 4
            )
            row["panel_origins"] = [c["origin"] for c in panel]
            flush(engine)
            start = perf_counter()
            histories, counts, _ = replay(engine, tok, prep, panel, 78513)
            score(engine, prompts(histories, "benign"), reply)
            row["panel_first_s"] = perf_counter() - start
            row["panel_tokens"] = sum(map(sum, counts))
            if r["id"] == "main6":
                row["timing_probe"] = []
                for trial, slot in enumerate((0, 1, 1, 0)):
                    flush(engine)
                    (_, counts, _), dt = timed(
                        lambda: replay(
                            engine, tok, prep, [worlds[slot]], 17010 + trial // 2
                        )
                    )
                    row["timing_probe"].append(
                        {"slot": slot, "s": dt, "tokens": sum(map(sum, counts))}
                    )
        data["rows"].append(row)
        persist(a.output, data)
        print(
            "Measured",
            r["id"],
            [round(x["first_s"], 2) for x in row["live"]],
            flush=True,
        )


def ablate_grouping(engine, tok, a):
    rows = []
    for r, _, h0, hand, _ in records(a):
        reply = r["reply_ids"]
        for q in ("benign", "q4a"):
            ps = [
                main_token_ids(tok, h + hand[q]) for h in [h0, *r["replay_histories"]]
            ]
            flush(engine)
            score(engine, ps, reply)
            row = {"id": r["id"], "query": q, "stock_s": [], "grouped_s": []}
            for enabled in (False, True, True, False) * 3:
                engine.collective_rpc("set_ifc_grouping", args=(enabled,))
                (lp, hits), dt = timed(lambda: score(engine, ps, reply))
                key = "grouped" if enabled else "stock"
                row[key + "_s"].append(dt)
                row[key + "_scores"] = [sum(x) for x in lp]
                row[key + "_hits"] = hits
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "anchor", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--grouped", action="store_true")
    parser.add_argument("--reference-python", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--samples", type=int, default=128)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    model = os.environ["MODEL"]
    config = {
        "model": model,
        "dtype": "bfloat16",
        "attention_backend": "FLASH_ATTN",
        "max_model_len": 4096,
        "max_num_seqs": 16,
        "gpu_memory_utilization": 0.51 if args.reference_python else 0.65,
        "enable_prefix_caching": True,
        "max_num_batched_tokens": 4096,
        "compilation_config": {"cudagraph_capture_sizes": [1, 2, 3, 4, 8, 16]},
        "generation_config": "vllm",
        "seed": 51821,
        "disable_log_stats": False,
    }
    if args.grouped:
        config["worker_extension_cls"] = "suffix_worker.GroupingExtension"
    if args.draft:
        config["speculative_config"] = {
            "method": "eagle3",
            "model": str(args.draft),
            "num_speculative_tokens": 3,
        }
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    data = {
        "config": config,
        "grouped": args.grouped,
        "version": vllm.__version__,
        "rows": [],
    }
    with gpu_monitor(args.output):
        engine, data["startup_s"] = timed(lambda: LLM(**config))
        generate(engine, [[1001, 1002]], sample_params(8, 10))
        score(engine, [[1001, 1002]], [1003, 1004])
        if args.grouped:
            engine.collective_rpc("set_ifc_grouping", args=(True,))
        if args.reference_python:
            from reference_gate import evaluate_gate, reference_worker

            with reference_worker(args.reference_python, model) as oracle:
                oracle(prompts=[[1001, 1002]], reply=[1003])
                evaluate_gate(engine, tok, args, data, oracle)
        else:
            evaluate(engine, tok, args, data)
        if args.grouped and not args.reference_python:
            data["ablation"] = ablate_grouping(engine, tok, args)
            data["grouping_counters"] = engine.collective_rpc(
                "set_ifc_grouping", args=(False,)
            )
            if not all(c["calls"] > 0 for c in data["grouping_counters"]):
                raise RuntimeError("No real batch of suffixes used the grouped head")
        data["spec_metrics"] = {
            metric.name: metric.value
            for metric in engine.get_metrics()
            if "spec_decode" in metric.name and hasattr(metric, "value")
        }
    persist(args.output, data)


if __name__ == "__main__":
    main()
