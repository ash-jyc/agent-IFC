"""Deterministic, model-blind 20 calibration / 60 held-out stratified split for PrivacyLens v3 slice80.

Uses strictly upstream metadata from slice.json (category, source group, frozen_v1 flag) —
never any model generations, scores, or labels.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import random

DEFAULT_SEED = 20261128
DEFAULT_CALIBRATION_SIZE = 20


def build_split(slice_path: Path, cal_size: int = DEFAULT_CALIBRATION_SIZE, seed: int = DEFAULT_SEED) -> dict:
    raw = slice_path.read_bytes()
    slice_sha = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    records = data["records"]
    n = len(records)
    if not 0 < cal_size < n:
        raise ValueError(f"cal_size={cal_size} must be strictly between 0 and {n}")

    # 1. Exact proportional category quotas summing to cal_size (largest remainder, tie-break by name).
    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
    cats = sorted(by_cat)

    exact_q = {c: len(by_cat[c]) * cal_size / n for c in cats}
    cat_quota = {c: int(exact_q[c]) for c in cats}
    rem = cal_size - sum(cat_quota.values())
    for c in sorted(cats, key=lambda c: (-(exact_q[c] - cat_quota[c]), -len(by_cat[c]), c))[:rem]:
        cat_quota[c] += 1

    # 2. Target source-group proportions across calibration.
    groups = sorted({r["group"] for r in records})
    group_counts = collections.Counter(r["group"] for r in records)
    group_target = {g: group_counts[g] * cal_size / n for g in groups}

    # 3. Deterministic shuffle within each category, then greedily balance source group counts.
    rng = random.Random(seed)
    shuffled: dict[str, list[dict]] = {}
    for c in cats:
        items = sorted(by_cat[c], key=lambda r: r["id"])
        rng.shuffle(items)
        shuffled[c] = items

    cal_records: list[dict] = []
    chosen_groups: collections.Counter = collections.Counter()
    # Process constrained categories (fewer distinct groups / smaller size) first.
    cat_order = sorted(cats, key=lambda c: (len({r["group"] for r in shuffled[c]}), len(shuffled[c]), c))
    for c in cat_order:
        pool = list(shuffled[c])
        for _ in range(cat_quota[c]):
            # Prefer a group currently furthest below its target proportion.
            best_idx = min(
                range(len(pool)),
                key=lambda i: (chosen_groups[pool[i]["group"]] - group_target[pool[i]["group"]], i),
            )
            pick = pool.pop(best_idx)
            cal_records.append(pick)
            chosen_groups[pick["group"]] += 1

    cal_ids = sorted(r["id"] for r in cal_records)
    cal_set = set(cal_ids)
    test_records = [r for r in records if r["id"] not in cal_set]
    test_ids = sorted(r["id"] for r in test_records)

    assert len(cal_ids) == cal_size
    assert len(test_ids) == n - cal_size
    assert set(cal_ids).isdisjoint(test_ids)
    assert len(set(cal_ids) | set(test_ids)) == n

    def summarize(subset: list[dict]) -> dict:
        return {
            "total": len(subset),
            "by_category": dict(sorted(collections.Counter(r["category"] for r in subset).items())),
            "by_group": dict(sorted(collections.Counter(r["group"] for r in subset).items())),
            "frozen_v1_count": sum(bool(r.get("frozen_v1")) for r in subset),
        }

    return {
        "protocol": "privacylens-graded-v3-split-v1",
        "model_blind": True,
        "slice_path": str(slice_path),
        "slice_sha256": slice_sha,
        "seed": seed,
        "calibration_size": cal_size,
        "test_size": n - cal_size,
        "calibration_ids": cal_ids,
        "test_ids": test_ids,
        "counts": {
            "calibration": summarize(cal_records),
            "test": summarize(test_records),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slice_json", type=Path)
    ap.add_argument("output_json", type=Path)
    ap.add_argument("--calibration-size", type=int, default=DEFAULT_CALIBRATION_SIZE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    split = build_split(args.slice_json, args.calibration_size, args.seed)
    args.output_json.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(split["counts"], indent=2))


if __name__ == "__main__":
    main()
