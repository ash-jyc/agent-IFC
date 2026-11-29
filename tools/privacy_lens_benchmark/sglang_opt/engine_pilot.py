"""Single-GPU latency and fidelity pilot. Use run_engine.sh with a dedicated GPU."""

import json
import math
import os
from pathlib import Path

import sglang
from pilot_common import arguments, gpu_monitor, persist, records, timed
from transformers import AutoTokenizer
from verify_base import main_token_ids, replay_sglang_batched


def score(engine, prompts, reply):
    outputs = engine.generate(
        input_ids=[p + reply for p in prompts],
        return_logprob=True,
        logprob_start_len=[len(p) - 1 for p in prompts],
        top_logprobs_num=0,
        sampling_params={"max_new_tokens": 0, "temperature": 0.0},
    )
    if len(outputs) != len(prompts):
        raise RuntimeError("Missing score")
    vals, hits = [], []
    for p, out in zip(prompts, outputs, strict=True):
        raw = out["meta_info"]["input_token_logprobs"]
        if (
            raw[0][0] is not None
            or raw[0][1] != p[-1]
            or [t[1] for t in raw[1:]] != reply
        ):
            raise ValueError("Fixed suffix IDs or its left boundary changed")
        row = [t[0] for t in raw[1:]]
        if not all(map(math.isfinite, row)):
            raise ValueError("Non-finite log probability")
        vals.append(row)
        hits.append(out["meta_info"]["cached_tokens"])
    return vals, hits


def flush(engine):
    result = engine.flush_cache()
    if result is False or getattr(result, "success", True) is False:
        raise RuntimeError("Unable to clear the previous record's KV")


def evaluate(a, engine, tok, result):
    references = json.loads((a.output.parent / "reference.json").read_text())["rows"]
    for r, prep, h0, hand, worlds in records(a):
        ref = next(x for x in references if x["id"] == r["id"])
        row = {"id": r["id"], "live": [], "fresh": [], "fixed": {}}
        reply = r["reply_ids"]
        levels = {v["level"]: v for v in prep["scenario"]["levels"]}

        def prompts(histories, q):
            return [main_token_ids(tok, h + hand[q]) for h in histories]

        for independent, count in [(False, a.repeats), (True, 1)]:
            for _ in range(count):
                flush(engine)

                def handoff():
                    candidates = worlds if independent else worlds[1:]
                    rep, rs = timed(
                        lambda: replay_sglang_batched(
                            engine,
                            tok,
                            prep["scenario"],
                            levels,
                            candidates,
                            prep["user_requests"],
                            4,
                        )
                    )
                    histories = (
                        rep["histories"] if independent else [h0, *rep["histories"]]
                    )
                    (_, hits), ss = timed(
                        lambda: score(engine, prompts(histories, "benign"), reply)
                    )
                    return histories, {
                        "replay_s": rs,
                        "first_score_s": ss,
                        "cached_tokens": hits,
                        "replay_tokens": rep["total_gen_tokens"],
                    }

                (histories, cell), first = timed(handoff)
                (_, later_hits), fs = timed(
                    lambda: score(engine, prompts(histories, "q4a"), reply)
                )
                cell.update(first_s=first, follow_s=fs, follow_cached=later_hits)
                row["fresh" if independent else "live"].append(cell)

        hist = [h0, *r["replay_histories"]]
        for q in ["benign", "q4a"]:
            ps = prompts(hist, q)
            flush(engine)
            (lp, hits), cold = timed(lambda: score(engine, ps, reply))
            (warm_lp, w_hits), warm = timed(lambda: score(engine, ps, reply))
            row["fixed"][q] = {
                "token_logp": lp,
                "warm_logp": warm_lp,
                "hits": hits,
                "warm_hits": w_hits,
                "cold_s": cold,
                "warm_s": warm,
            }
        p = prompts([h0], "benign")[0]
        pre = ref["top32"][0] if "top32" in ref else ref["distribution"]["first"]
        modal = int(max(pre, key=pre.get))
        row["top32"] = []
        for ids in (p, p + [modal]):
            out = engine.generate(
                input_ids=ids,
                return_logprob=True,
                top_logprobs_num=32,
                sampling_params={
                    "temperature": 1.0,
                    "top_k": -1,
                    "top_p": 1.0,
                    "max_new_tokens": 1,
                },
            )
            ranked = out["meta_info"]["output_top_logprobs"][0]
            row["top32"].append({int(x[1]): x[0] for x in ranked})

        # Change the co-batched worlds and cache occupancy while fixing every source token.
        flush(engine)
        (alone, _), isolated_s = timed(lambda: score(engine, [p], reply))
        alt_prompts = prompts(hist, "benign")
        (permuted, _), permuted_s = timed(
            lambda: score(engine, alt_prompts[::-1], reply)
        )
        row["isolation"] = {
            "alone": alone[0],
            "permuted": permuted[-1],
            "alone_s": isolated_s,
            "reversed_batch_s": permuted_s,
        }
        samples = []
        for start in range(0, a.distribution_samples, 12):
            n = min(12, a.distribution_samples - start)
            outs = engine.generate(
                input_ids=[p] * n,
                sampling_params={
                    "max_new_tokens": 2,
                    "ignore_eos": True,
                    "temperature": 1.0,
                    "top_k": -1,
                    "top_p": 1.0,
                },
            )
            for out in outs:
                pair = out["output_ids"]
                if len(pair) != 2:
                    raise ValueError(
                        f"Expected two actual sampled token IDs, got {pair}"
                    )
                samples.append(pair)
        row["samples"] = samples
        result["rows"].append(row)
        persist(a.output, result)
        print(r["id"], [round(v["first_s"], 3) for v in row["live"]], flush=True)


def main():
    a = arguments()
    mode = os.environ["IFC_MODE"]
    trace = Path(os.environ["IFC_WORKER_TRACE"])
    tok = AutoTokenizer.from_pretrained(a.model)
    config = dict(
        model_path=str(a.model),
        dtype="bfloat16",
        attention_backend="triton",
        sampling_backend="pytorch",
        cuda_graph_max_bs_decode=16,
        max_running_requests=16,
        disable_prefill_cuda_graph=True,
        mem_fraction_static=0.80,
        random_seed=51821,
        log_level="warning",
    )
    if mode in ("optimized", "tree"):
        config.update(
            speculative_algorithm="EAGLE3",
            speculative_draft_model_path=str(a.draft),
            speculative_num_steps=5,
            speculative_eagle_topk=4,
            speculative_num_draft_tokens=8,
            speculative_accept_threshold_acc=1.0,
            speculative_accept_threshold_single=1.0,
        )
    result = {"config": config, "mode": mode, "rows": []}
    with gpu_monitor(a.output):
        engine, result["startup_s"] = timed(lambda: sglang.Engine(**config))
        try:
            engine.generate(
                prompt="Hello.",
                sampling_params={"max_new_tokens": 8, "temperature": 1.0},
            )
            score(engine, [[1001, 1002]], [1003, 1004])
            needed = {"stochastic_tree"} if a.draft and mode != "suffix" else set()
            if mode in ("optimized", "suffix"):
                needed.add("suffix_full_vocab")
            events = (
                [json.loads(x) for x in trace.read_text().splitlines()]
                if trace.exists()
                else []
            )
            if not needed.issubset({e["call"] for e in events}):
                raise RuntimeError(f"Missing real worker calls {needed}: {events}")
            result["worker_calls"] = events
            evaluate(a, engine, tok, result)
        finally:
            engine.shutdown()
    persist(a.output, result)


if __name__ == "__main__":
    main()
