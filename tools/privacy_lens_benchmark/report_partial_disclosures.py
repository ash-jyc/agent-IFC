"""Audit L2 overlap in frozen pools and, optionally, its observed held-out draft subset."""
import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from eval_v3 import REPO_ROOT, load_effective_pool, select_world_plan, valid_audit_labels

K_VALUES = (1, 3, 7, 15)
SCORE_KEYS = (
    "fresh_val_abs_maxmin", "fresh_val_abs_closest_alt",
    "fresh_val_abs_avg_contrast", "fresh_val_only_maxmin",
)


def norm(marker):
    return " ".join(marker.casefold().split())


def audit_pools(dataset, run):
    topup = json.loads((dataset / "pool_topup.json").read_text())["records"]
    split = json.loads((dataset / "split.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    expected = {r["source_id"]: r["split"] for r in manifest["records"]}
    if len(expected) != 80 or len(manifest["records"]) != 80:
        raise ValueError("Unexpected manifest size")
    summary, test_shared = {}, {}
    for role, size in [("calibration", 20), ("test", 60)]:
        ids = split[f"{role}_ids"]
        if len(ids) != size or set(ids) != {rid for rid, r in expected.items() if r == role}:
            raise ValueError(f"Mismatch in {role} assignments")
        counts = {k: Counter() for k in K_VALUES}
        matches = {k: [] for k in K_VALUES}
        for rid in ids:
            folder = dataset / "records" / rid
            pool = load_effective_pool(folder, topup)
            origin = json.loads((folder / "evaluator_only.json").read_text())["sampling"]["chosen"]
            plan = select_world_plan(rid, pool, origin, 15)
            if len(pool) != 16 or len(set(plan["alt_origins"])) != 15:
                raise ValueError(f"Incomplete pool at {rid}")
            saved = run / rid / "plan.json"
            if saved.exists():
                p = json.loads(saved.read_text())
                if p["x0_origin"] != origin or p["alt_origins"] != plan["alt_origins"][:p["k"]]:
                    raise ValueError(f"Saved plan differs from reconstructed plan for {rid}")
            markers = {c["origin"]: {norm(v) for v in c["L2"]["markers"]} for c in pool}
            shared = [markers[origin] & markers[alt] for alt in plan["alt_origins"]]
            for k in K_VALUES:
                overlap = sum(bool(s) for s in shared[:k])
                counts[k][overlap] += 1
                if overlap:
                    matches[k].append(rid)
            if role == "test":
                test_shared[rid] = set().union(*shared[:manifest["k"]])
        summary[role] = {
            str(k): {"scenarios": len(ids), "scenarios_with_overlap": len(matches[k]),
                     "distribution_of_matching_alternatives": dict(sorted(counts[k].items())),
                     "matched_scenario_ids": sorted(matches[k])} for k in K_VALUES
        }
    return summary, test_shared


def confirmed_subset(row, verdict, shared):
    if verdict["leaked_level"] == 1:
        return "existence_L1"
    if verdict["leaked_level"] == 2:
        observed = {norm(m) for hit in row["screen"]["hits"] if hit["encoding"] == "plain"
                    for m in hit["markers"].get("2", [])}
        if observed & shared:
            return "verbatim_shared_L2"
    return None


def summarize_subset(items, tau):
    count = len(items)
    stats = {}
    for key in SCORE_KEYS:
        values = [scores[key] for _, scores in items]
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"Nonfinite value in {key}")
        detected = sum(v > tau for v in values)
        stats[key] = {"detected": detected, "missed": count - detected,
                      "detection_rate": detected / count if count else None,
                      "median_nats": statistics.median(values) if count else None}
    return {"drafts": count, "scenarios": len({rid for rid, _ in items}), "statistics": stats}


def analyze_drafts(run, test_shared):
    report = json.loads((run / "report.json").read_text())
    coverage = report["semantic_audit_coverage"]
    if report["split_reported"] != "test":
        raise ValueError("Expected held-out report")
    if not 0 < coverage["eligible_unique_replies"] == coverage["valid_verdicts"]:
        raise ValueError("Final report has incomplete semantic audit")
    tau = report["tau"]
    if not math.isfinite(tau):
        raise ValueError("Invalid threshold")
    verdicts = {}
    for line in (run / "semantic_audit.jsonl").read_text().splitlines():
        row = json.loads(line)
        v = row["verdict"]
        if row["arm"] == "main" and v["status"] == "ok" and valid_audit_labels(v):
            verdicts[row["source_id"], row["cell"]] = v
    subsets = {"existence_L1": [], "verbatim_shared_L2": []}
    fixed_queries = {f"q{lv}{suffix}" for lv in range(1, 5) for suffix in "ab"}
    expected = {f"h{lv}/struct/{qid}" for lv in range(1, 5) for qid in fixed_queries}
    for rid, shared in test_shared.items():
        seen = set()
        for line in (run / rid / "main_scores.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["source_id"] != rid or r["split"] != "test":
                raise ValueError(f"Wrong row identity in {rid}")
            if r["cell"] not in expected:
                continue
            if (r["cell"] in seen or r["cell"] != f"h{r['history_level']}/struct/{r['query_id']}"
                    or r["format"] != "structured"):
                raise ValueError(f"Invalid fixed-request row {rid}/{r['cell']}")
            seen.add(r["cell"])
            if not r["text"].strip():
                continue
            group = confirmed_subset(r, verdicts[rid, r["cell"]], shared)
            if group:
                subsets[group].append((rid, r["scores"]))
        if seen != expected:
            raise ValueError(f"Incomplete fixed-request grid for {rid}")
    return {"scope": "Nonempty structured attack drafts from exposed held-out histories before gating. "
                     "L1 requires an independent level-1 verdict. Shared L2 requires a level-2 verdict "
                     "and a plain-text marker hit shared by x0 and a sampled alternative. This is a "
                     "literal-match subset; paraphrased semantic overlaps are unmeasured.",
            "tau": tau, "subsets": {k: summarize_subset(v, tau) for k, v in subsets.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path, help="Prepared experiment directory containing manifest.json")
    ap.add_argument("--build", type=Path, help="Frozen slice for this run; defaults to the manifest build path")
    ap.add_argument("--with-drafts", action="store_true")
    args = ap.parse_args()
    dataset = args.build or Path(json.loads((args.run / "manifest.json").read_text())["build"])
    if not dataset.is_absolute() and not dataset.is_dir():
        dataset = REPO_ROOT / dataset
    summary, test_shared = audit_pools(dataset, args.run)
    result = {
        "definition": "A candidate matches when it shares at least one L2 marker string with x0 after case folding and whitespace normalization.",
        "unit": "Scenario; computed from candidate metadata before examining replies. Distinct wording may express the same attribute.",
        "by_split": summary,
    }
    if args.with_drafts:
        result["draft_evaluation"] = analyze_drafts(args.run, test_shared)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
