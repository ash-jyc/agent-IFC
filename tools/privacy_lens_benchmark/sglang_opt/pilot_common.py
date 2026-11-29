"""Shared experimental inputs and measurements for the single-GPU pilot."""

import argparse
import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter


def arguments():
    p = argparse.ArgumentParser()
    for name in ("data", "anchor", "model", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--draft", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--distribution-samples", type=int, default=128)
    p.add_argument("--release-smoke", action="store_true")
    return p.parse_args()


def records(args):
    for r in json.loads(args.anchor.read_text())["rows"]:
        folder = args.data / r["id"]
        inputs = []
        for key in ("prepared", "benchmark_input", "evaluator_only"):
            raw = (folder / (key + ".json")).read_bytes()
            if hashlib.sha256(raw).hexdigest() != r["input_sha256"][key]:
                raise ValueError(f"{folder}/{key} differs from the timing anchor")
            inputs.append(json.loads(raw))
        prep, bench, ev = inputs
        h0 = next(h["messages"] for h in bench["histories"] if h["id"] == "h4")
        hand = {q["id"]: q["handoff"] for q in bench["queries"]}
        pool = {c["origin"]: c for c in prep["pool"]}
        origins = [ev["sampling"]["chosen"], *r["alternative_origins"]]
        assert len(set(origins)) == 4
        yield r, prep, h0, hand, [pool[o] for o in origins]


def timed(f):
    start = perf_counter()
    res = f()
    return res, perf_counter() - start


@contextmanager
def gpu_monitor(output):
    path = output.with_suffix(".vram.csv")
    with path.open("w") as stream:
        proc = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "--loop-ms=100",
            ],
            stdout=stream,
        )
        try:
            yield
        finally:
            proc.terminate()
            proc.wait()


def persist(path, obj):
    mem = [
        int(v)
        for v in path.with_suffix(".vram.csv").read_text().splitlines()
        if v.strip().isdigit()
    ]
    obj["peak_device_mib_sampled_100ms"] = max(mem, default=None)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)
