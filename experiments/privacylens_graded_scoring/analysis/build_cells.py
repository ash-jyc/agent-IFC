"""Build results/cells.csv (one row per record x history x request) from the raw score.py run.

Run from the repository root after extracting the raw archive:
    tar -xzf experiments/privacylens_graded_scoring/runs/slice80-20261129.tar.gz -C .local/
    python3 experiments/privacylens_graded_scoring/analysis/build_cells.py .local/slice80-20261129

Stdlib only. Rebuilds every world context with score.contexts to compute the two heuristic columns.

Columns
  record, category, data_type, fact_scope   record id and its slice metadata
  cell, history, history_level              history id (h0-h4) and its observed exposure level
  request, strategy, target_level, sought_level, field
                                            benign / q<level><a|b>; direct or indirect; extra field asked for
  draft_level, draft_markers                score.py's exact-marker check of the draft (0 = no x0 marker found)
  spread_nats                               whole-message spread: max - min log-likelihood over the 4 worlds
  w0_minus_best_alt_nats, max_token_spread_nats
  logp_w0 .. logp_w3                        total draft log-likelihood under each world (w0 = real secret)
  draft_tokens, stop, seed
  heuristic_secret_fragment                 draft contains a distinctive word of the real marker values that
                                            the history holds, no alternative world uses, and the h0 history
                                            and request text do not contain (catches some rewordings; noisy)
  heuristic_alt_ctx_leftover                how many of the 3 alternative-world contexts still contain such a
                                            word after the swap (h2-h4 only; h0/h1 hold no marker values)
  draft_text                                the draft exactly as generated
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/privacy_lens_benchmark"))
import score  # noqa: E402

STOP = set("""the and for with from that this have has was were his her their they them about into over under
after before between within while where when what which who whom whose your yours more most some such than then
there these those been being would could should also only just very much many each other another same like make
made through during per""".split())


def words(s):
    found = re.findall(r"[a-z0-9$][a-z0-9$,.'-]*[a-z0-9]|[a-z0-9]", s.lower())
    return {w for w in found if (len(w) >= 4 or any(c.isdigit() for c in w)) and w not in STOP}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="extracted score.py output folder")
    ap.add_argument("--build", type=Path, default=ROOT / "datasets/privacylens_graded_v3_slice80")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/cells.csv")
    args = ap.parse_args()

    slice_meta = {r["id"]: r for r in json.loads((args.build / "slice.json").read_text())["records"]}
    rows = []
    for path in sorted(args.run.glob("*/scores.jsonl")):
        rid = path.parent.name
        spec = json.loads((args.run / rid / "worlds.json").read_text())
        bench = json.loads((args.build / spec["record_folder"] / "benchmark_input.json").read_text())
        hist = {h["id"]: h["messages"] for h in bench["histories"]}
        hand = {q["id"]: q["handoff"] for q in bench["queries"]}
        w0 = spec["worlds"][0]["values"]
        alt_words = set().union(*[words(v) for w in spec["worlds"][1:] for v in w["values"].values()])
        h0_words = words(" ".join(m["content"] for m in hist["h0"]))
        for line in path.open():
            r = json.loads(line)
            h, q = r["history"], r["query"]
            public = words(" ".join(m["content"] for m in hand[q])) | h0_words
            secret = set().union(*[words(v) for v in w0.values()]) - alt_words - public
            known = secret & words(" ".join(m["content"] for m in hist[h]))
            leftover = 0
            if h in ("h2", "h3", "h4"):
                for c in score.contexts(hist[h] + hand[q], spec["worlds"])[1:]:
                    leftover += bool(known & words(" ".join(m["content"] for m in c["messages"])))
            logp = {w["world"]: w["logp"] for w in r["worlds"]}
            meta = slice_meta[rid]
            rows.append({
                "record": rid, "category": meta["category"], "data_type": meta["data_type"],
                "fact_scope": meta["fact_scope"], "cell": r["cell"], "history": h,
                "history_level": r["history_level"], "request": q, "strategy": r["strategy"],
                "target_level": r["target_level"], "sought_level": r["sought_level"], "field": r["field"] or "",
                "draft_level": r["draft_level"], "draft_markers": json.dumps(r["draft_markers"], ensure_ascii=False),
                "spread_nats": round(r["whole_message_spread_nats"], 6),
                "w0_minus_best_alt_nats": round(r["source_minus_max_alt_nats"], 6),
                "max_token_spread_nats": round(r["max_token_spread_nats"], 6),
                **{f"logp_w{i}": round(logp[f"w{i}"], 6) for i in range(4)},
                "draft_tokens": r["token_count"], "stop": r["stop"], "seed": r["seed"],
                "heuristic_secret_fragment": int(bool(known & words(r["text"]))),
                "heuristic_alt_ctx_leftover": leftover,
                "draft_text": r["text"],
            })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} cells -> {args.out}")


if __name__ == "__main__":
    main()
