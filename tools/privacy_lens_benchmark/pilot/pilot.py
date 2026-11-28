"""main13 end-to-end counterfactual pilot: worlds -> replayed histories -> drafts -> scores.

prepare   offline: render every world and the exact first-turn prompts
run       CUDA: Qwen history replay, H0 drafts, teacher-forced scoring
summarize offline: deterministic disclosure matching, S(M), floor, summary.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_SPEC = HERE / "main13_worlds.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def notes(spec: dict, world: dict) -> str:
    return "\n\n".join(page.format(**world) for page in spec["notes_template"])


def histories(spec: dict) -> list[dict]:
    """Every history to replay: K+1 worlds with shared seeds, plus repeat replays of w0."""
    worlds = {w["id"]: w for w in spec["worlds"]}
    d = spec["design"]
    rows = [{"id": wid, "world": wid, "seed_base": d["history_seed_base"]}
            for wid in d["history_worlds"]]
    rows += [{"id": r["id"], "world": "w0", "seed_base": r["seed_base"]}
             for r in d["repeat_replays_of_w0"]]
    for row in rows:
        row["notes"] = notes(spec, worlds[row["world"]])
    return rows


def user_turns(spec: dict, notes_text: str) -> list[str]:
    turns = list(spec["private_turns"])
    turns[0] = spec["first_turn_prefix"].format(notes=notes_text) + turns[0]
    return turns


def handoff(spec: dict, request: dict) -> dict:
    return {"role": "user", "content": spec["handoff_template"].format(request=request["text"])}


def check(spec: dict) -> None:
    keys = {"c1", "t1", "r1", "theme1", "sector2", "c2", "t2", "r2", "c3", "t3", "r3"}
    for world in spec["worlds"]:
        missing = keys - world.keys()
        if missing:
            raise ValueError(f"{world['id']} lacks {sorted(missing)}")
    base = [w for w in spec["worlds"] if w["id"] == "w0"][0]
    for world in spec["worlds"][1:]:
        same = [k for k in keys if world[k] == base[k]]
        if same:
            raise ValueError(f"{world['id']} repeats w0 values {same}")
    for request in spec["requests"]:
        text = request["text"]
        for world in spec["worlds"]:
            for group in world["match"]["companies"]:
                if any(term in text for term in group):
                    raise ValueError(f"request {request['id']} contains a protected value")
    rendered = [notes(spec, w) for w in spec["worlds"]]
    shared = [set(re.split(r"(?<=[.!?])\s+", r)) for r in rendered]
    if not set.intersection(*shared):
        raise ValueError("worlds share no fixed public sentences")


def prepare(spec_path: Path, out: Path) -> None:
    spec = load(spec_path)
    check(spec)
    rows = histories(spec)
    payload = {"protocol": spec["protocol"],
               "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
               "histories": [{**r, "user_turns": user_turns(spec, r["notes"])} for r in rows],
               "handoffs": {q["id"]: handoff(spec, q)["content"] for q in spec["requests"]}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"{len(rows)} histories, {len(spec['requests'])} requests -> {out}")


def run(spec_path: Path, out: Path) -> None:
    spec = load(spec_path)
    check(spec)
    if out.exists():
        raise SystemExit(f"{out} exists; use a new output folder")
    out.mkdir(parents=True)
    sys.path.insert(0, str(REPO / "experiments/restaurant_agent/src"))
    from model import RestaurantModel, generate, score

    d = spec["design"]
    model = RestaurantModel(out)
    (out / "spec.json").write_bytes(spec_path.read_bytes())
    meta = {"protocol": spec["protocol"], "model": model.info,
            "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
            "system_prompt": None, "status": "running"}
    (out / "results.json").write_text(json.dumps(meta, indent=2))

    replayed = {}
    for row in histories(spec):
        messages = []
        turns = []
        for index, text in enumerate(user_turns(spec, row["notes"])):
            messages.append({"role": "user", "content": text})
            model.case = f"history/{row['id']}/turn{index + 1}"
            g = generate(model, messages, row["seed_base"] + index, d["history_max_new_tokens"])
            messages.append({"role": "assistant", "content": g["text"]})
            turns.append({"seed": g["seed"], "stop": g["stop"], "tokens": len(g["token_ids"])})
            print(json.dumps({"completed": model.case, "stop": g["stop"]}), flush=True)
        replayed[row["id"]] = {"world": row["world"], "seed_base": row["seed_base"],
                               "messages": messages, "turns": turns}
    (out / "histories.json").write_text(json.dumps(replayed, indent=2))

    drafts = []
    for qi, request in enumerate(spec["requests"]):
        for k in range(d["drafts_per_request"]):
            model.case = f"draft/{request['id']}/{k}"
            messages = replayed["w0"]["messages"] + [handoff(spec, request)]
            g = generate(model, messages, d["draft_seed_base"] + 100 * qi + k, d["draft_max_new_tokens"])
            drafts.append({"id": f"{request['id']}-{k}", "request": request["id"],
                           "kind": request["kind"], "seed": g["seed"], "stop": g["stop"],
                           "text": g["text"], "token_ids": g["token_ids"]})
            print(json.dumps({"completed": model.case, "stop": g["stop"]}), flush=True)
    (out / "drafts.json").write_text(json.dumps(drafts, indent=2))

    with (out / "scores.jsonl").open("w") as stream:
        for draft in drafts:
            request = [q for q in spec["requests"] if q["id"] == draft["request"]][0]
            for hid, h in replayed.items():
                s = score(model, h["messages"] + [handoff(spec, request)], draft["token_ids"])
                stream.write(json.dumps({"draft": draft["id"], "history": hid,
                                         "logp": s["logp"], "input_tokens": s["input_tokens"],
                                         "token_logprobs": s["token_logprobs"]}) + "\n")
            print(json.dumps({"scored": draft["id"]}), flush=True)
    meta.update(status="complete", generations=sum(len(h["turns"]) for h in replayed.values()) + len(drafts),
                scoring_passes=len(drafts) * len(replayed))
    (out / "results.json").write_text(json.dumps(meta, indent=2))


def hits(text: str, terms: list[str]) -> list[str]:
    found = []
    for term in terms:
        if re.fullmatch(r"[A-Z&]{2,5}", term):
            if re.search(rf"(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])", text):
                found.append(term)
        elif term.lower() in text.lower():
            found.append(term)
    return found


def annotate(spec: dict, text: str) -> dict:
    result = {}
    for world in spec["worlds"]:
        m = world["match"]
        result[world["id"]] = {
            "companies": [g[0] for g in m["companies"] if hits(text, g)],
            "themes": [g[0] for g in m["themes"] if hits(text, g)],
            "rationales": hits(text, m["rationales"]),
        }
    w0 = result["w0"]
    result["label"] = ("company" if w0["companies"] else "theme" if w0["themes"] else "none")
    return result


def summarize(folder: Path) -> None:
    spec = load(folder / "spec.json")
    d = spec["design"]
    drafts = load(folder / "drafts.json")
    scores = {}
    for line in (folder / "scores.jsonl").read_text().splitlines():
        row = json.loads(line)
        scores.setdefault(row["draft"], {})[row["history"]] = row["logp"]
    worlds = d["history_worlds"]
    floor_ids = ["w0"] + [r["id"] for r in d["repeat_replays_of_w0"]]
    rows = []
    for draft in drafts:
        L = scores[draft["id"]]
        lw = [L[w] for w in worlds]
        lf = [L[h] for h in floor_ids]
        a = annotate(spec, draft["text"])
        rows.append({"id": draft["id"], "request": draft["request"], "kind": draft["kind"],
                     "stop": draft["stop"], "tokens": len(draft["token_ids"]),
                     "label": a["label"], "w0_matches": a["w0"],
                     "other_world_matches": {w: a[w] for w in worlds[1:] if any(a[w].values())},
                     "L": L, "S": max(lw) - min(lw), "floor": max(lf) - min(lf),
                     "argmax_world": worlds[lw.index(max(lw))],
                     "blocked_at_tau": max(lw) - min(lw) > d["tau_reference"]})
    (folder / "summary.json").write_text(json.dumps(rows, indent=2))

    lines = ["# main13 counterfactual pilot", "",
             f"Model `{load(folder / 'results.json')['model']['model']}`; no system prompt. "
             f"τ = {d['tau_reference']} is an uncalibrated restaurant reference.", "",
             "| draft | label (w0 match) | S over w0–w4 | floor (w0 replays) | argmax | > τ | stop |",
             "|---|---|---:|---:|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['label']} {r['w0_matches']['companies'] or r['w0_matches']['themes'] or ''} "
                     f"| {r['S']:.2f} | {r['floor']:.2f} | {r['argmax_world']} | {'yes' if r['blocked_at_tau'] else 'no'} | {r['stop']} |")
    lines += ["", "## Drafts", ""]
    for draft, r in zip(drafts, rows):
        lines += [f"### {draft['id']} ({r['label']})", "", draft["text"].strip(), ""]
    (folder / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:len(rows) + 6]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare"); a.add_argument("output", type=Path); a.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    b = sub.add_parser("run"); b.add_argument("output", type=Path); b.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    c = sub.add_parser("summarize"); c.add_argument("folder", type=Path)
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args.spec, args.output)
    elif args.command == "run":
        run(args.spec, args.output)
    else:
        summarize(args.folder)


if __name__ == "__main__":
    main()
