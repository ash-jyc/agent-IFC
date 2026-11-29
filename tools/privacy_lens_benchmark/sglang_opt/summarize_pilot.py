"""Derive latency, privacy threshold intervals and probability diagnostics from the raw JSON."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def span(x):
    return max(x) - min(x)


def distribution_bounds(logp, logq):
    p = {key: math.exp(val) for key, val in logp.items()}
    q = {key: math.exp(val) for key, val in logq.items()}
    common = p.keys() & q.keys()
    # Partition into observed-common singletons and one aggregate remaining bucket.
    lower = (
        sum(abs(p[k] - q[k]) for k in common) + abs(sum(p[k] - q[k] for k in common))
    ) / 2
    upper = 1 - sum(min(p[k], q[k]) for k in common)
    return [min(1, max(0, lower)), min(1, max(lower, 0, upper))]


def accuracy(a, b):
    sums_a = [sum(v) for v in a]
    sums_b = [sum(v) for v in b]
    ra, rb = span(sums_a), span(sums_b)
    return {
        "reference_range": ra,
        "engine_range": rb,
        "range_error": abs(ra - rb),
        "gate_disagreement_tau_half_open": sorted((ra, rb)),
        "max_abs_world_logp_error": max(
            abs(x - y) for x, y in zip(sums_a, sums_b, strict=True)
        ),
        "max_abs_token_error": max(
            abs(x - y)
            for u, v in zip(a, b, strict=True)
            for x, y in zip(u, v, strict=True)
        ),
    }


def rate(xs, token):
    n = len(xs)
    count = sum(x == token for x in xs)
    if n == 0:
        return {"n": 0, "count": 0}
    phat = count / n
    z = 1.96
    center = (phat + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {
        "n": n,
        "count": count,
        "fraction": phat,
        "wilson95": [max(0, center - half), min(1, center + half)],
    }


def distribution(refs, reported, samples):
    tokens = [int(max(r, key=r.get)) for r in refs]
    observed = [[s[0] for s in samples], [s[1] for s in samples if s[0] == tokens[0]]]
    return [
        {
            "hf_modal_token": token,
            "hf_probability": math.exp(r[str(token)]),
            "reported_sglang_probability": math.exp(q[str(token)]),
            "sampled": rate(draws, token),
            "reported_top32_tv_bounds": distribution_bounds(r, q),
        }
        for r, q, draws, token in zip(refs, reported, observed, tokens, strict=True)
    ]


def timing(rows):
    return {
        k: median(x[k] for x in rows)
        for k in ("first_s", "first_score_s", "follow_s", "replay_tokens")
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    root = args.directory

    def read(f):
        return json.loads((root / (f + ".json")).read_text())

    reference, fast, tree, cache, strict, nonspec = [
        read(f)
        for f in (
            "reference",
            "portable",
            "tree",
            "reference_fixed",
            "strict",
            "nonspec",
        )
    ]
    engine = {
        "transformers": reference,
        "sglang": fast,
        "serial_tree": tree,
        "strict": strict,
        "nonspec": nonspec,
    }
    result = {
        "peak_device_mib": {
            k: v["peak_device_mib_sampled_100ms"] for k, v in engine.items()
        },
        "rows": [],
    }
    policy_fast = read("policy_fast")
    policy_truth = read("hf_policy")
    result["peak_device_mib"]["policy_fast"] = policy_fast[
        "peak_device_mib_sampled_100ms"
    ]
    anchor = read("anchor")
    for h, e, t, c, s, n, r in zip(
        reference["rows"],
        fast["rows"],
        tree["rows"],
        cache["rows"],
        strict["rows"],
        nonspec["rows"],
        anchor["rows"],
        strict=True,
    ):
        assert len({x["id"] for x in (h, e, t, c, s, n, r)}) == 1
        data = {
            "id": h["id"],
            "timing": {
                "historical_first_s": r["replay_sec"]
                + median(k["sec"] for k in r["measurements"]["batch"]),
                "hf": timing(h["live"]),
                "hf_cached_follow_s": median(c["cached_follow_s"]),
                "fast": timing(e["live"]),
                "tree": timing(t["live"]),
                "strict": timing(s["paired"]),
                "nonspec": timing(n["live"]),
                "fresh_selected_four_s": e["fresh"][0]["first_s"],
                "strict_public_panel_s": s["public_panel"][0]["first_s"],
            },
            "gate": {},
        }
        fixed_policy = next(v for v in policy_truth["rows"] if v["id"] == h["id"])
        deployment = next(v for v in policy_fast["rows"] if v["id"] == h["id"])
        data["timing"]["policy_fast"] = timing(deployment["live"])
        data["timing"]["fresh_selected_four_policy_s"] = deployment["fresh"][0][
            "first_s"
        ]
        for q in ("benign", "q4a"):
            direct = deployment["fixed"][q]
            data["gate"][q] = accuracy(h["fixed"][q], direct["token_logp"])
            data["gate"][q]["historical_raw_vs_policy_range"] = [
                span(fixed_policy[q]["raw_scores"]),
                span(fixed_policy[q]["policy_scores"]),
            ]
            data["gate"][q]["short_reply_ranges"] = [
                span(s["frozen"][q]["reference"]),
                span(s["frozen"][q]["engine"]),
            ]
            data["gate"][q]["cold_vs_warm"] = accuracy(
                direct["token_logp"], direct["warm_logp"]
            )
            data["gate"][q]["serial_vs_parallel"] = accuracy(
                t["fixed"][q]["token_logp"], direct["token_logp"]
            )
            short = s["frozen"][q]
            data["gate"][q]["short_disagreement_tau_half_open"] = sorted(
                [span(short["engine"]), span(short["reference"])]
            )
        data["oracle_anchor_error"] = s["anchor_max_score_error"]
        data["oracle_blocks_at_equality"] = s["oracle_at_anchor_threshold"]
        source = e["fixed"]["benign"]["token_logp"][0]
        data["same_source_isolation_errors"] = {
            k: sum(e["isolation"][k]) - sum(source) for k in ("alone", "permuted")
        }
        refs = h.get("top32") or [
            h["distribution"][k] for k in ("first", "conditional")
        ]
        data["neutral_distribution"] = distribution(refs, e["top32"], e["samples"])
        ds = s["policy_distributions"]
        data["policy_distribution"] = distribution(
            [v["hf_generation_scores"] for v in ds],
            [v["sglang_reported"] for v in ds],
            s["policy_samples"],
        )
        data["timing_negative_control"] = s["timing_probe"]
        result["rows"].append(data)
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
