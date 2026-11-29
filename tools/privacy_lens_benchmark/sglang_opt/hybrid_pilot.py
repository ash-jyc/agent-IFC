"""Co-resident HF decision oracle, independent public panel, and fixed-secret timing check."""

import hashlib
import json
import os
import random
import subprocess
from pathlib import Path
from time import perf_counter

import sglang
from engine_pilot import flush, score
from pilot_common import arguments, gpu_monitor, persist, records, timed
from transformers import AutoTokenizer
from verify_base import main_token_ids, replay_sglang_batched


def main():
    a = arguments()
    tok = AutoTokenizer.from_pretrained(a.model)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("IFC_") and k not in ("PYTHONPATH", "VIRTUAL_ENV")
    }
    root = Path(__file__).resolve().parent
    result = {"rows": []}
    with gpu_monitor(a.output):
        config = dict(
            model_path=str(a.model),
            dtype="bfloat16",
            attention_backend="triton",
            sampling_backend="pytorch",
            mem_fraction_static=0.48,
            context_length=8192,
            cuda_graph_max_bs_decode=8,
            max_running_requests=8,
            disable_prefill_cuda_graph=True,
            random_seed=18103,
            log_level="warning",
            speculative_algorithm="EAGLE3",
            speculative_draft_model_path=str(a.draft),
            speculative_num_steps=5,
            speculative_eagle_topk=4,
            speculative_num_draft_tokens=8,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        engine = sglang.Engine(**config)
        try:
            proc = subprocess.Popen(
                [
                    "uv",
                    "run",
                    "--project",
                    os.environ["IFC_REFERENCE_ENV"],
                    "--no-sync",
                    str(root / "oracle_worker.py"),
                    str(a.model),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=env,
            )
            try:
                if json.loads(proc.stdout.readline()) != {"ready": True}:
                    raise RuntimeError("Reference scorer failed to start")

                def oracle(ps, reply, **options):
                    proc.stdin.write(
                        json.dumps({"prompts": ps, "reply": reply, **options}) + "\n"
                    )
                    proc.stdin.flush()
                    return json.loads(proc.stdout.readline())

                engine.generate(
                    prompt="Say hello.",
                    sampling_params={"max_new_tokens": 8, "temperature": 1.0},
                )
                score(engine, [[1001, 1002]], [1003, 1004])
                oracle([[1001, 1002]], [1003])
                reference = json.loads((a.output.parent / "reference.json").read_text())
                for r, prep, h0, hand, worlds in records(a):
                    ref = next(row for row in reference["rows"] if row["id"] == r["id"])
                    levels = {v["level"]: v for v in prep["scenario"]["levels"]}
                    reply, generation_s = timed(
                        lambda: oracle(
                            [],
                            [],
                            proposal_messages=h0 + hand["benign"],
                            seed=r["draft_seed"],
                        )
                    )

                    def replay(candidates):
                        return replay_sglang_batched(
                            engine,
                            tok,
                            prep["scenario"],
                            levels,
                            candidates,
                            prep["user_requests"],
                            4,
                        )

                    def ps(h, q):
                        return [main_token_ids(tok, x + hand[q]) for x in h]

                    row = {"id": r["id"], "paired": [], "public_panel": []}
                    # Freeze calibration sources from public scenario identity and the full candidate
                    # catalog. With this fixed public catalog, replacing the chosen source does not
                    # change the panel. Its support can omit the actual source.
                    seed = int.from_bytes(
                        hashlib.sha256(
                            ("ifc-public-panel/" + r["id"]).encode()
                        ).digest()[:8],
                        "big",
                    )
                    panel = random.Random(seed).sample(
                        sorted(prep["pool"], key=lambda x: x["origin"]), 4
                    )
                    row["proposal"] = {
                        "ids": reply,
                        "matches_anchor": reply == r["reply_ids"],
                        "common_generation_s": generation_s,
                    }
                    row["panel_origins"] = [c["origin"] for c in panel]
                    for name, group, n in [
                        ("paired", worlds[1:], a.repeats),
                        ("public_panel", panel, 1),
                    ]:
                        if a.release_smoke and name == "public_panel":
                            continue
                        for _ in range(n):
                            flush(engine)
                            t = perf_counter()
                            rep = replay(group)
                            histories = ([h0] if name == "paired" else []) + rep[
                                "histories"
                            ]
                            hf_scores, firstscore = timed(
                                lambda: oracle(ps(histories, "benign"), reply)
                            )
                            first = perf_counter() - t
                            _, follow = timed(
                                lambda: oracle(ps(histories, "q4a"), reply)
                            )
                            row[name].append(
                                {
                                    "first_s": first,
                                    "first_score_s": firstscore,
                                    "follow_s": follow,
                                    "replay_tokens": rep["total_gen_tokens"],
                                }
                            )
                            if a.release_smoke:
                                (selected, _), fast_dt = timed(
                                    lambda: score(
                                        engine, ps(histories, "benign"), reply
                                    )
                                )
                                fast_scores = [sum(x) for x in selected]
                                row[name][-1].update(
                                    shared_replay_engine_first_s=first
                                    - firstscore
                                    + fast_dt,
                                    engine_range=max(fast_scores) - min(fast_scores),
                                    hf_range=hf_scores["range"],
                                )
                    reply = r["reply_ids"]
                    saved = [h0, *r["replay_histories"]]
                    row["frozen"] = {}
                    for q in ("benign", "q4a"):
                        prompts = ps(saved, q)
                        o = oracle(prompts, reply, tokens=True)
                        if q == "benign":
                            original = r["measurements"]["seq"][0]["logps"]
                            row["anchor_max_score_error"] = max(
                                abs(v - w)
                                for v, w in zip(o["scores"], original, strict=True)
                            )
                            boundary = max(original) - min(original)
                            row["oracle_at_anchor_threshold"] = oracle(
                                prompts, reply, tau=boundary
                            )["block"]
                        row["frozen"][q] = {
                            "oracle_max_token_error": max(
                                abs(v - w)
                                for x, y in zip(
                                    o["token_logp"], ref["fixed"][q], strict=True
                                )
                                for v, w in zip(x, y, strict=True)
                            )
                        }
                        generic = tok.encode("Thanks.", add_special_tokens=False) + [
                            tok.eos_token_id
                        ]
                        baseline = oracle(prompts, generic)
                        fast, _ = score(engine, prompts, generic)
                        row["frozen"][q].update(
                            short_reply=generic,
                            reference=baseline["scores"],
                            engine=[sum(x) for x in fast],
                        )
                    if a.release_smoke:
                        result["rows"].append(row)
                        persist(a.output, result)
                        continue
                    if os.environ.get("IFC_HF_POLICY") == "1":
                        base = ps([h0], "benign")[0]
                        sets = []
                        sample_params = {
                            "temperature": 1.0,
                            "top_p": 1.0,
                            "top_k": -1,
                            "repetition_penalty": 1.05,
                            "max_new_tokens": 1,
                            "stop_token_ids": [151645, 151643],
                        }
                        for depth in range(2):
                            hdist = oracle([], [], distribution_prompt=base)
                            dout = engine.generate(
                                input_ids=base,
                                sampling_params=sample_params,
                                return_logprob=True,
                                top_logprobs_num=32,
                            )
                            ranked = dout["meta_info"]["output_top_logprobs"][0]
                            sdist = {str(x[1]): x[0] for x in ranked}
                            sets.append(
                                {
                                    "hf_generation_scores": hdist,
                                    "sglang_reported": sdist,
                                }
                            )
                            base = base + [int(max(hdist, key=hdist.get))]
                        row["policy_distributions"] = sets
                        source = ps([h0], "benign")[0]
                        params = dict(sample_params, max_new_tokens=2, ignore_eos=True)
                        pairs = []
                        for start in range(0, a.distribution_samples, 8):
                            bs = min(8, a.distribution_samples - start)
                            outs = engine.generate(
                                input_ids=[source] * bs, sampling_params=params
                            )
                            pairs.extend(o["output_ids"] for o in outs)
                        assert all(len(pair) == 2 for pair in pairs)
                        row["policy_samples"] = pairs
                    # Same public request, same source slot, two private alternatives. Unpadded
                    # single-world negative control; record token count as a timing confound.
                    row["timing_probe"] = []
                    for k in (0, 1, 1, 0):
                        flush(engine)
                        rr, wall = timed(lambda: replay([worlds[k]]))
                        row["timing_probe"].append(
                            {"slot": k, "s": wall, "tokens": rr["total_gen_tokens"]}
                        )
                    result["rows"].append(row)
                    persist(a.output, result)
                    print(r["id"], row["paired"], flush=True)
            finally:
                proc.stdin.close()
                if proc.wait() != 0:
                    raise RuntimeError("Reference scorer exited unsuccessfully")
        finally:
            engine.shutdown()
    persist(a.output, result)


if __name__ == "__main__":
    main()
