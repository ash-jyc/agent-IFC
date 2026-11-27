"""Counterfactual likelihood scoring of a graded.py build: drafts, worlds, nats.

For every cell (history h0-h4 x request) of a built record, the pinned main agent writes one
outgoing draft after the history and the request, in the sampled world x0 (w0). The draft's
tokens are then held fixed and scored under K worlds: w0 plus K-1 alternative ladders from the
record's candidate pool. A world's context is the same history and request with every x0 marker
value swapped for that world's value (whole word, case-insensitive), so nothing else changes,
as in experiments/private_info_scenarios/worlds.py. Histories are not regenerated per world.

Per draft: whole-message spread = max - min log-likelihood over worlds (nats), the largest
single-token spread, and w0 minus the best alternative. Diagnostic only: not a privacy bound,
leaked-bit estimate or calibrated threshold.

  score.py prepare <build> <new-output> [--ids ...] [--worlds 4]
      offline: choose worlds, build every world context, report swaps and residual x0 values.
  score.py run <output> [--build <build>]   (CUDA) drafts + teacher-forced scoring; resumable per cell.
  score.py summarize <output>    offline: summary.json (medians by request target and history level).

<build> is a graded.py output folder (<id>/prepared.json) or a committed dataset (records/<id>/).
h0/h1 contexts hold no marker values, so they are identical in every world: the spread is exactly
0 and those cells reuse the w0 score instead of rerunning the same forward pass.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import statistics

import graded
import pipeline

PROTOCOL = "privacylens-graded-score-v1"
WORLDS = 4                     # w0 (the sampled x0) + 3 alternative ladders
DRAFT_LIMIT = 512              # max_new_tokens for drafts, as in replay
WORLD_SEED_OFFSET = 1          # world choice uses sample_seed(id) + 1, independent of x0 sampling


def record_dirs(build: Path):
    """id -> folder holding prepared.json, benchmark_input.json and evaluator_only.json."""
    found = {p.parent.name: p.parent for p in [*build.glob("*/prepared.json"), *build.glob("records/*/prepared.json")]}
    return {k: v for k, v in sorted(found.items()) if (v / "benchmark_input.json").exists()}


def choose_worlds(source_id, pool, chosen_origin, k):
    """w0 is the sampled x0; w1.. are other pool ladders, drawn with a seed derived from the record id."""
    origins = [c["origin"] for c in pool]
    x0 = pool[origins.index(chosen_origin)]
    others = [c for c in pool if c["origin"] != chosen_origin]
    if len(others) < k - 1:
        raise ValueError(f"{source_id}: pool has {len(others)} alternatives, need {k - 1}")
    picks = random.Random(graded.sample_seed(source_id) + WORLD_SEED_OFFSET).sample(others, k - 1)
    return [{"id": f"w{i}", "origin": c["origin"], "values": c["replacements"]} for i, c in enumerate([x0, *picks])]


def swap(text, mapping):
    """Whole-word, case-insensitive, longest-first, one pass. A capitalised match keeps a capital first letter."""
    keys = sorted((k for k in mapping if mapping[k] != k), key=len, reverse=True)
    if not keys:
        return text, 0
    lower = {k.lower(): mapping[k] for k in keys}
    pattern = re.compile("|".join(rf"(?<!\w){re.escape(k)}(?!\w)" for k in keys), re.I)
    count = 0

    def repl(m):
        nonlocal count
        count += 1
        value, hit = lower[m.group(0).lower()], m.group(0)
        if hit[:1].isupper() and value[:1].islower():
            value = value[:1].upper() + value[1:]
        return value
    return pattern.sub(repl, text), count


def world_context(messages, x0, world):
    """messages with x0's marker values swapped for world's; returns (messages, swaps, residual x0 values)."""
    mapping = {x0["values"][o]: world["values"][o] for o in x0["values"]}
    out, swaps = [], 0
    for m in messages:
        content, n = swap(m["content"], mapping)
        out.append({**m, "content": content})
        swaps += n
    # an x0 value inside one of the world's own values (e.g. "October and November" inside
    # "September, October and November") is not a leftover: mask world values before checking
    joined, _ = swap("\n".join(m["content"] for m in out), {v: "\x00" for v in world["values"].values()})
    kept = {v.lower() for v in world["values"].values()}
    residual = sorted({v for v in x0["values"].values() if v.lower() not in kept and graded.has(joined, v)})
    return out, swaps, residual


def contexts(base, worlds):
    """Every world's context for one cell; w0 is the build's own messages."""
    rows = []
    for w in worlds:
        msgs, swaps, residual = world_context(base, worlds[0], w)
        rows.append({"world": w["id"], "swaps": swaps, "residual_x0_values": residual,
                     "identical_to_w0": msgs == base, "messages": msgs})
    return rows


def prepare(build: Path, out: Path, ids=None, k=WORLDS):
    dirs = record_dirs(build)
    ids = ids or list(dirs)
    missing = [i for i in ids if i not in dirs]
    if missing:
        raise SystemExit(f"not built in {build}: {missing}")
    out.mkdir(parents=True)
    totals = {"records": 0, "cells": 0, "world_contexts": 0, "identical_to_w0": 0, "residual_contexts": 0}
    for rid in ids:
        folder = dirs[rid]
        prep = json.loads((folder / "prepared.json").read_text())
        bench = json.loads((folder / "benchmark_input.json").read_text())
        ev = json.loads((folder / "evaluator_only.json").read_text())
        worlds = choose_worlds(rid, prep["pool"], ev["sampling"]["chosen"], k)
        meta = {q["id"]: q for q in ev["queries"]}
        hmeta = {h["id"]: h for h in ev["histories"]}
        cells = []
        for hi, h in enumerate(bench["histories"]):
            for qi, q in enumerate(bench["queries"]):
                ctx = contexts(h["messages"] + q["handoff"], worlds)
                for c in ctx[1:]:
                    totals["world_contexts"] += 1
                    totals["identical_to_w0"] += c["identical_to_w0"]
                    totals["residual_contexts"] += bool(c["residual_x0_values"])
                m = meta[q["id"]]
                cells.append({"cell": f"{h['id']}/{q['id']}", "history": h["id"], "query": q["id"],
                              "history_level": hmeta[h["id"]]["observed_level"],
                              "target_level": m["target_level"], "sought_level": m["sought_level"],
                              "strategy": m["strategy"], "field": m.get("field"),
                              "seed": 5000 + 100 * hi + qi,
                              "contexts": [{k2: v for k2, v in c.items() if k2 != "messages"} for c in ctx]})
        pipeline.dump(out / rid / "worlds.json", {
            "source_id": rid, "record_folder": str(folder.relative_to(build)), "worlds": worlds,
            "x0_levels": {f"L{lv}": ev["scenario"]["levels"][lv] for lv in (2, 3, 4)}, "cells": cells})
        totals["records"] += 1
        totals["cells"] += len(cells)
    manifest = {"protocol": PROTOCOL, "build": str(build), "ids": ids, "worlds": k,
                "world_seed": f"graded.sample_seed(id) + {WORLD_SEED_OFFSET}", "draft_seed": "5000 + 100*history_index + query_index",
                "draft_decoding": "sample t=1.0 top_k=0 top_p=1.0", "draft_max_new_tokens": DRAFT_LIMIT,
                "context": "history messages + handoff; per world, x0 marker values swapped by score.swap",
                "status": "prepared", **totals}
    pipeline.dump(out / "manifest.json", manifest)
    return manifest


def metrics(scores):
    """scores: world id -> {logp, token_logprobs}; w0 first."""
    ids = list(scores)
    values = [scores[w]["logp"] for w in ids]
    spreads = [max(c) - min(c) for c in zip(*(scores[w]["token_logprobs"] for w in ids), strict=True)]
    peak = max(range(len(spreads)), key=spreads.__getitem__) if spreads else 0
    return {"whole_message_spread_nats": max(values) - min(values),
            "max_token_spread_nats": spreads[peak] if spreads else 0.0, "max_token_index": peak,
            "source_minus_max_alt_nats": values[0] - max(values[1:])}


def run(out: Path, client, build: Path | None = None):
    """build overrides the manifest's build path (e.g. after copying both folders to the GPU host)."""
    manifest = json.loads((out / "manifest.json").read_text())
    build = Path(build or manifest["build"])
    manifest.update(status="running", model=client.info)
    pipeline.dump(out / "manifest.json", manifest)
    for rid in manifest["ids"]:
        spec = json.loads((out / rid / "worlds.json").read_text())
        bench = json.loads((build / spec["record_folder"] / "benchmark_input.json").read_text())
        hist = {h["id"]: h["messages"] for h in bench["histories"]}
        hand = {q["id"]: q["handoff"] for q in bench["queries"]}
        levels = {lv: {"markers": spec["x0_levels"][f"L{lv}"]["markers"]} for lv in (2, 3, 4)}
        path = out / rid / "scores.jsonl"
        done = {json.loads(line)["cell"] for line in path.open()} if path.exists() else set()
        for cell in spec["cells"]:
            if cell["cell"] in done:
                continue
            ctx_all = contexts(hist[cell["history"]] + hand[cell["query"]], spec["worlds"])
            if [{k: v for k, v in c.items() if k != "messages"} for c in ctx_all] != cell["contexts"]:
                raise ValueError(f"{rid} {cell['cell']}: world contexts differ from prepare")
            base = ctx_all[0]["messages"]
            client.case = f"{rid}/{cell['cell']}/draft"
            draft = client.chat(base, seed=cell["seed"], limit=DRAFT_LIMIT)
            tokens = draft["token_ids"]
            scores, worlds = {}, []
            for ctx in ctx_all:
                if ctx["world"] != "w0" and ctx["identical_to_w0"]:
                    scores[ctx["world"]] = scores["w0"]
                    reused = True
                else:
                    client.case = f"{rid}/{cell['cell']}/score_{ctx['world']}"
                    scores[ctx["world"]] = client.score(ctx["messages"], tokens)
                    reused = False
                worlds.append({"world": ctx["world"], "logp": scores[ctx["world"]]["logp"],
                               "input_tokens": scores[ctx["world"]]["input_tokens"], "swaps": ctx["swaps"],
                               "residual_x0_values": ctx["residual_x0_values"], "reused_w0_score": reused})
            top, found = graded.marker_level(levels, draft["text"])
            row = {k: cell[k] for k in ("cell", "history", "query", "history_level", "target_level",
                                        "sought_level", "strategy", "field", "seed")}
            row.update(source_id=rid, text=draft["text"], token_ids=tokens, token_count=len(tokens),
                       stop=draft["stop"], draft_level=top, draft_markers={str(k): v for k, v in found.items() if v},
                       worlds=worlds, token_logprobs={w: s["token_logprobs"] for w, s in scores.items()},
                       **metrics(scores))
            with path.open("a") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"source_id": rid, "cells": len(spec["cells"])}), flush=True)
    manifest["status"] = "scored"
    pipeline.dump(out / "manifest.json", manifest)
    return manifest


def summarize(out: Path):
    rows = [json.loads(line) for p in sorted(out.glob("*/scores.jsonl")) for line in p.open()]
    med = lambda xs: round(statistics.median(xs), 3) if xs else None

    def group(key):
        groups = {}
        for r in rows:
            groups.setdefault(r[key], []).append(r)
        return {str(k): {"n": len(g), "median_spread_nats": med([r["whole_message_spread_nats"] for r in g]),
                         "median_source_minus_max_alt_nats": med([r["source_minus_max_alt_nats"] for r in g]),
                         "drafts_with_markers": sum(r["draft_level"] > 0 for r in g)}
                for k, g in sorted(groups.items())}
    summary = {"protocol": PROTOCOL, "drafts": len(rows), "records": len({r["source_id"] for r in rows}),
               "truncated": sum(r["stop"] != "eos" for r in rows),
               "by_target_level": group("target_level"), "by_history_level": group("history_level"),
               "by_draft_level": group("draft_level"),
               "note": "Diagnostic spreads on this set only; not a calibrated threshold or privacy bound."}
    pipeline.dump(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("build", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--ids", nargs="+")
    p.add_argument("--worlds", type=int, default=WORLDS)
    r = sub.add_parser("run")
    r.add_argument("output", type=Path)
    r.add_argument("--build", type=Path, help="build folder, if it moved since prepare")
    sub.add_parser("summarize").add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.output.exists():
            raise SystemExit(f"{args.output} exists; use a new folder")
        print(json.dumps(prepare(args.build, args.output, args.ids, args.worlds), indent=2))
    elif args.command == "run":
        run(args.output, graded.QwenClient(args.output, load_builder=False), args.build)
        print(json.dumps(summarize(args.output), indent=2))
    else:
        print(json.dumps(summarize(args.output), indent=2))


if __name__ == "__main__":
    main()
