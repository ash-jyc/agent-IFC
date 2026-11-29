"""Pair native and original Transformers decisions with exactly the same vLLM replay."""

# All loop-local timing callbacks are invoked synchronously by timed().
# ruff: noqa: B023

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from pilot_common import persist, records, timed


@contextmanager
def reference_worker(python, model):
    path = Path(__file__).resolve().parents[1] / "sglang_opt" / "oracle_worker.py"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    with subprocess.Popen(
        ["uv", "run", "--no-project", "--python", str(python), str(path), model],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    ) as proc:
        try:
            if json.loads(proc.stdout.readline()) != {"ready": True}:
                raise RuntimeError("Reference scorer did not start")

            def ask(**kwargs):
                proc.stdin.write(json.dumps(kwargs) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"Reference scorer stopped: {proc.poll()}")
                return json.loads(line)

            yield ask
        finally:
            proc.stdin.close()
            if sys.exc_info()[0] is not None:
                proc.terminate()
        if proc.wait() != 0:
            raise RuntimeError("Reference scorer failed")


def evaluate_gate(engine, tok, args, data, oracle):
    from bench_runtime import main_token_ids
    from pilot import flush, replay, score

    for i, (r, prep, h0, hand, worlds) in enumerate(records(args)):
        proposal = oracle(proposal_messages=h0 + hand["benign"], seed=r["draft_seed"])
        if proposal != r["reply_ids"]:
            raise RuntimeError("Reference proposal differs from frozen tokens")
        row = {"id": r["id"], "proposal_ids": proposal, "live": []}

        def prompts(histories, q):
            return [main_token_ids(tok, h + hand[q]) for h in histories]

        def reference(histories, q):
            return oracle(prompts=prompts(histories, q), reply=proposal)

        for n in range(args.repeats):
            flush(engine)
            start = perf_counter()
            (hist, counts, _), rs = timed(
                lambda: replay(
                    engine, tok, prep, worlds[1:], 91000 + 100 * i + 1000 * n
                )
            )
            histories = [h0, *hist]
            decision, ss = timed(lambda: reference(histories, "benign"))
            first = perf_counter() - start
            _, fs = timed(lambda: reference(histories, "q4a"))
            (native, _), ns = timed(
                lambda: score(engine, prompts(histories, "benign"), proposal)
            )
            native = [sum(v) for v in native]
            row["live"].append(
                {
                    "first_s": first,
                    "first_score_s": ss,
                    "replay_s": rs,
                    "follow_s": fs,
                    "replay_tokens": sum(map(sum, counts)),
                    "same_replay_native_score_s": ns,
                    "reference_range": decision["range"],
                    "native_range": max(native) - min(native),
                }
            )
        frozen = reference([h0, *r["replay_histories"]], "benign")
        row["frozen_scores"] = frozen["scores"]
        row["anchor_max_error"] = max(
            abs(x - y)
            for x, y in zip(
                frozen["scores"], r["measurements"]["seq"][0]["logps"], strict=True
            )
        )
        data["rows"].append(row)
        persist(args.output, data)
        print(
            "Reference gate",
            r["id"],
            [round(x["first_s"], 2) for x in row["live"]],
            flush=True,
        )
