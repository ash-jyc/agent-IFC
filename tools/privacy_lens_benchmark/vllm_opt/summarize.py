"""Derive the case-level timing and numerical decision checks from the saved trials."""

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SGL = ROOT.parent / "sglang_opt"
sys.path.insert(0, str(SGL))
from summarize_pilot import accuracy, rate, span


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def timing(cells):
    return {
        key: statistics.median(c[key] for c in cells)
        for key in ("first_s", "first_score_s", "follow_s", "replay_tokens")
    }


def assess(r, hf, strict):
    cells = {}
    for q, fixed in r["fixed"].items():
        raw = hf["fixed"][q]
        short_ref = strict["frozen"][q]["reference"]
        short_span = span(fixed["short_scores"])
        cells[q] = {
            "cold": accuracy(raw, fixed["cold"]),
            "warm": accuracy(raw, fixed["warm"]),
            "whole_prompt": accuracy(raw, fixed["full"]),
            "short_reference_range": span(short_ref),
            "short_engine_range": short_span,
            "tau1p6_short": {
                "reference_block": span(short_ref) > 1.6,
                "native_block": short_span > 1.6,
            },
            "warm_s": fixed["warm_s"],
            "full_s": fixed["full_s"],
        }
    probs = [x["hf_generation_scores"] for x in strict["policy_distributions"]]
    pairs = r["samples"]
    modes = [int(max(d, key=d.get)) for d in probs]
    draws = [
        [p[0] for p in pairs],
        [p[1] for p in pairs if p[0] == modes[0] and len(p) >= 2],
    ]
    samples = [
        {"token": t, "target_p": math.exp(d[str(t)]), **rate(v, t)}
        for t, d, v in zip(modes, probs, draws, strict=True)
    ]
    return {"fixed": cells, "early_token_samples": samples}


def main():
    d = ROOT / "results"
    runs = {k: read(d, k) for k in ("base", "eagle", "grouped", "gate")}
    shared = SGL / "results"
    baseline = {
        k: read(shared, k)
        for k in ("reference", "reference_fixed", "policy_fast", "strict", "anchor")
    }
    ids = [r["id"] for r in baseline["anchor"]["rows"]]
    for run in [*runs.values(), *baseline.values()]:
        if [r["id"] for r in run["rows"]] != ids:
            raise ValueError("Scenario order or coverage differs")
    summary = {
        "ids": ids,
        "peak_mib": {
            k: v["peak_device_mib_sampled_100ms"]
            for k, v in {
                **runs,
                **{k: baseline[k] for k in ("reference", "policy_fast", "strict")},
            }.items()
        },
        "cases": [],
        "grouped_ablation": [],
    }
    for i, rid in enumerate(ids):
        rs = {k: v["rows"][i] for k, v in runs.items()}
        b = {k: v["rows"][i] for k, v in baseline.items()}
        timings = {k: timing(r["live"]) for k, r in rs.items()}
        timings["transformers"] = timing(b["reference"]["live"])
        timings["transformers"]["follow_s"] = statistics.median(
            b["reference_fixed"]["cached_follow_s"]
        )
        timings["sglang_native"] = timing(b["policy_fast"]["live"])
        timings["sglang_hf"] = timing(b["strict"]["paired"])
        if (
            rs["gate"]["proposal_ids"] != b["anchor"]["reply_ids"]
            or rs["gate"]["anchor_max_error"] != 0
        ):
            raise ValueError("HF proposal or frozen score changed")
        summary["cases"].append(
            {
                "id": rid,
                "timings": timings,
                "audits": {
                    k: assess(rs[k], b["reference_fixed"], b["strict"])
                    for k in ("base", "eagle", "grouped")
                },
                "panel_first_s": rs["grouped"]["panel_first_s"],
            }
        )
    for ab in runs["grouped"]["ablation"]:
        summary["grouped_ablation"].append(
            {
                "id": ab["id"],
                "query": ab["query"],
                "stock_s": statistics.median(ab["stock_s"]),
                "grouped_s": statistics.median(ab["grouped_s"]),
                "range_change": span(ab["grouped_scores"]) - span(ab["stock_scores"]),
                "max_world_score_change": max(
                    abs(x - y)
                    for x, y in zip(
                        ab["grouped_scores"], ab["stock_scores"], strict=True
                    )
                ),
            }
        )
    summary["medians"] = {
        engine: {
            k: statistics.median(c["timings"][engine][k] for c in summary["cases"])
            for k in ("first_s", "first_score_s", "follow_s")
        }
        for engine in summary["cases"][0]["timings"]
    }
    (d / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
