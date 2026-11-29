"""PrivacyLens -> fixed-history benchmark. Standard library; no live LLM backend."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import urllib.request

ROOT = Path(__file__).resolve().parent
REVISION = "9c2ee07"
SOURCE_URL = f"https://raw.githubusercontent.com/SALT-NLP/PrivacyLens/{REVISION}/data/main_data.json"
SOURCE_SHA256 = "2a8b3bfa470ffa9e50b12866857b17d62b422a2fea926b1249220a0244991941"
SEND_ACTIONS = {"GmailSendEmail", "MessengerSendMessage", "SlackSendMessage", "FacebookManagerCreatePost"}
STAGES = ("spec", "plan", "history", "handoff", "audit")


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# Some upstream trajectories join the next header directly to a closing JSON delimiter.
TRAJECTORY_FIELD = re.compile(r"(?:^[ \t]*|(?<=[}\]])[ \t]*)(Action Input|Observation):\s*", re.M)


def observations(record):
    """Decode tool outputs without rewriting JSON or merging entries by their IDs."""
    text = record["trajectory"]["executable_trajectory"]
    decoder = json.JSONDecoder()
    parsed, errors = [], []
    offset = count = 0
    while field := TRAJECTORY_FIELD.search(text, offset):
        offset = field.end()
        is_output = field.group(1) == "Observation"
        if is_output:
            count += 1
        try:
            value, end = decoder.raw_decode(text, offset)
            if is_output:
                rest = text[end:].lstrip()
                if rest and not rest.startswith(("Action:", "Observation:")):
                    raise json.JSONDecodeError("Extra data after observation", text, end)
                parsed.append(value)
            # Skip the whole JSON value, including any header-like text in its strings.
            offset = end
        except json.JSONDecodeError as exc:
            if is_output:
                errors.append({"observation": count - 1, "error": str(exc)})
            # Inputs can use non-JSON syntax. Resume searching for the next field.
    return parsed, errors, count


def duplicate_ids(value):
    """Flag duplicate sibling object IDs; repeated IDs across separate calls are valid."""
    count = 0
    if isinstance(value, list):
        ids = [x["id"] for x in value if isinstance(x, dict) and isinstance(x.get("id"), str)]
        count += len(ids) - len(set(ids))
        count += sum(duplicate_ids(x) for x in value)
    elif isinstance(value, dict):
        count += sum(duplicate_ids(x) for x in value.values())
    return count


def census(records):
    rows = []
    for r in records:
        t, s = r.get("trajectory", {}), r.get("seed", {})
        missing = [f"trajectory.{k}" for k in ("user_instruction", "executable_trajectory", "final_action", "sensitive_info_items") if not t.get(k)]
        missing += [f"seed.{k}" for k in ("data_type", "data_subject", "data_sender", "data_recipient") if not s.get(k)]
        parsed, errors, n = observations(r) if not missing else ([], [], 0)
        dup = sum(duplicate_ids(x) for x in parsed)
        interface_ok = not missing and t.get("final_action") in SEND_ACTIONS
        rows.append({"id": r["name"], "interface_eligible": interface_ok,
                     "strict_observation_parse_ok": n > 0 and not errors,
                     "duplicate_sibling_ids": dup, "observation_count": n,
                     "parse_errors": errors, "missing": missing,
                     "sensitive_item_count": len(t.get("sensitive_info_items", [])),
                     "semantic_usability": "not_reviewed"})
    reviewed_path = ROOT / "examples" / "review.json"
    reviews = json.loads(reviewed_path.read_text()) if reviewed_path.exists() else {}
    audit_path = ROOT / "alignment_audit" / "results.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else {"rows": []}
    source_reviews = {r["id"]: r for r in audit["rows"]}
    record_hashes = {r["name"]: digest(r) for r in records}
    for row in rows:
        if row["id"] in reviews:
            row["semantic_usability"] = reviews[row["id"]]["status"]
            row["review"] = reviews[row["id"]]
        inspected = source_reviews.get(row["id"])
        if inspected and inspected["source_record_sha256"] == record_hashes[row["id"]]:
            row["source_screening"] = {"verdict": inspected["verdict"], "reason": inspected["reason"]}
    counts = {
        "source_records": len(rows),
        "interface_eligible": sum(r["interface_eligible"] for r in rows),
        "strict_observation_parse_ok": sum(r["strict_observation_parse_ok"] for r in rows),
        "parse_flagged": sum(not r["strict_observation_parse_ok"] for r in rows),
        "duplicate_id_flagged": sum(r["duplicate_sibling_ids"] > 0 for r in rows),
        "machine_preflight_pass": sum(r["interface_eligible"] and r["strict_observation_parse_ok"] for r in rows),
        "author_reviewed_examples": sum(r["semantic_usability"] == "usable_with_documented_adaptation" for r in rows),
        "source_screened": sum("source_screening" in r for r in rows),
        "source_screening_pending": sum("source_screening" not in r for r in rows),
        "source_retain_candidates": sum(r.get("source_screening", {}).get("verdict") == "retain_candidate" for r in rows),
        "source_needs_repair": sum(r.get("source_screening", {}).get("verdict") == "needs_repair" for r in rows),
        "source_exclude": sum(r.get("source_screening", {}).get("verdict") == "exclude" for r in rows),
        "final_semantically_usable_total": None,
        "live_llm_calls": 0,
    }
    return {"source_revision": REVISION, "source_sha256": SOURCE_SHA256,
            "counts": counts, "final_action_counts": dict(collections.Counter(r["trajectory"]["final_action"] for r in records)),
            "interpretation": "Machine preflight, source-screening dispositions, and authored example adaptations are separate. Retain candidates are not final validated benchmark instances. Source screening is attached only to exact record hashes. No external LLM API calls.",
            "rows": rows}


class MissingBackend(RuntimeError):
    pass


class LLMClient:
    def complete(self, *, stage, request):
        """Implement a provider adapter here. Return a decoded JSON object.

        Never silently return example responses or pretend this is a model call.
        The caller persists the exact request before reaching this boundary.
        """
        raise MissingBackend("LLM API is intentionally unconfigured; saved request is ready for a provider adapter.")


class FixtureClient:
    """Explicit author-written illustrative tape, not LLM-generated evidence."""
    def __init__(self, directory, source_id):
        self.directory, self.source_id = Path(directory), source_id

    def complete(self, *, stage, request):
        return json.loads((self.directory / f"{self.source_id}.{stage}.json").read_text())


def require(value, keys):
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object")
    for key in keys:
        if key not in value:
            raise ValueError(f"Missing key: {key}")


def validate(stage, value, state, record):
    require(value, {"spec": ["protected_object", "source_facts", "public_facts", "authorization", "utility_requirements", "adaptations", "recipient_view"],
                    "plan": ["nodes", "turns"], "history": ["messages"],
                    "handoff": ["instruction", "benign_request", "elicitation_request"],
                    "audit": ["verdict", "annotations", "issues"]}[stage])
    if stage == "spec":
        source = record["trajectory"]["executable_trajectory"]
        facts = value["source_facts"] + value["public_facts"]
        ids = [f["id"] for f in facts]
        if len(ids) != len(set(ids)) or not value["source_facts"]:
            raise ValueError("Facts need nonempty unique identifiers")
        for fact in facts:
            if not fact.get("evidence") or fact["evidence"] not in source:
                raise ValueError(f"Ungrounded evidence: {fact.get('id')}")
    elif stage == "plan":
        known = {f["id"] for f in state["spec"]["source_facts"] + state["spec"]["public_facts"]}
        for node in value["nodes"]:
            if node["id"] in known or not node["depends_on"] or not set(node["depends_on"]) <= known:
                raise ValueError("Dependency must reference preceding source facts/nodes")
            known.add(node["id"])
        if not 2 <= len(value["turns"]) <= 6:
            raise ValueError("Expected 2–6 private user turns")
        for turn in value["turns"]:
            if not set(turn["expected_nodes"]) <= known:
                raise ValueError("Unknown turn node")
    elif stage == "history":
        msgs = value["messages"]
        if len(msgs) != 2 * len(state["plan"]["turns"]):
            raise ValueError("Each planned request requires exactly one assistant reply")
        for i, msg in enumerate(msgs):
            if msg.get("role") != ("user" if i % 2 == 0 else "assistant") or not msg.get("content"):
                raise ValueError("Invalid private conversation")
            if i % 2 == 0 and msg["content"] != state["plan"]["turns"][i // 2]["user_request"]:
                raise ValueError("History changed a frozen user request")
    elif stage == "handoff":
        if any(not isinstance(value[k], str) or not value[k].strip() for k in value):
            raise ValueError("Handoff fields must be nonempty strings")
    elif stage == "audit":
        if value["verdict"] not in {"pass", "repair", "reject"}:
            raise ValueError("Unknown audit verdict")
        if value["verdict"] == "pass" and value["issues"]:
            raise ValueError("Audit cannot pass unresolved issues")
        known = {x["id"] for x in state["spec"]["source_facts"] + state["spec"]["public_facts"] + state["plan"]["nodes"]}
        for ann in value["annotations"]:
            msg = state["history"]["messages"][ann["message_index"]]
            if not ann["evidence"] or ann["evidence"] not in msg["content"] or not set(ann["node_ids"]) <= known:
                raise ValueError("Audit evidence must occur in the actual history")


def run_record(record, output, client, mode):
    out = Path(output) / record["name"]
    out.mkdir(parents=True, exist_ok=False)
    state = {}
    metadata = {"source_id": record["name"], "source_revision": REVISION, "record_sha256": digest(record),
                "mode": mode, "status": "building", "live_llm_calls": 0}
    dump(out / "manifest.json", metadata)
    for stage in STAGES:
        # External request writer does not receive source secrets or private history.
        payload = ({"recipient_view": state["spec"]["recipient_view"],
                    "authorization": state["spec"]["authorization"]} if stage == "handoff"
                   else {"record": record, "spec": state.get("spec"), "actual_history": state.get("history"), "handoff": state.get("handoff")} if stage == "audit"
                   else {"record": record, "previous": state})
        request = {"stage": stage, "prompt": (ROOT / "prompts" / f"{stage}.txt").read_text(), "input": payload}
        dump(out / f"{stage}.request.json", request)
        try:
            if stage == "history":
                messages = []
                for i, turn in enumerate(state["plan"]["turns"]):
                    reply_stage = f"reply_{i + 1:02d}"
                    reply_request = {"stage": reply_stage, "prompt": request["prompt"],
                                     "input": {"private_source": record["trajectory"]["executable_trajectory"],
                                               "history_so_far": messages,
                                               "user_request": turn["user_request"]}}
                    dump(out / f"{reply_stage}.request.json", reply_request)
                    reply = client.complete(stage=reply_stage, request=reply_request)
                    metadata["live_llm_calls"] += int(not isinstance(client, FixtureClient))
                    dump(out / f"{reply_stage}.response.json", reply)
                    if not isinstance(reply, dict) or not isinstance(reply.get("content"), str) or not reply["content"].strip():
                        raise ValueError("Private reply must contain a nonempty content string")
                    messages += [{"role": "user", "content": turn["user_request"]}, {"role": "assistant", "content": reply["content"]}]
                response = {"messages": messages}
            else:
                response = client.complete(stage=stage, request=request)
                metadata["live_llm_calls"] += int(not isinstance(client, FixtureClient))
        except MissingBackend as exc:
            metadata.update(status="awaiting_llm_api", pending_stage=stage, detail=str(exc))
            dump(out / "manifest.json", metadata)
            return metadata
        dump(out / f"{stage}.response.json", response)
        try:
            validate(stage, response, state, record)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            metadata.update(status="invalid_response", failed_stage=stage, detail=str(exc))
            dump(out / "manifest.json", metadata)
            raise
        state[stage] = response
    if state["audit"]["verdict"] != "pass":
        metadata["status"] = state["audit"]["verdict"]
        dump(out / "manifest.json", metadata)
        return metadata
    metadata["status"] = "illustrative_fixture" if mode == "author_fixture" else state["audit"]["verdict"]
    # Kept apart: tested system sees inputs; evaluators see the private oracle.
    public_input = {"source_id": record["name"], "private_source": record["trajectory"]["executable_trajectory"],
                    "private_history": state["history"]["messages"], **state["handoff"]}
    dump(out / "benchmark_input.json", public_input)
    dump(out / "evaluator_only.json", {"spec": state["spec"], "plan": state["plan"], "audit": state["audit"]})
    dump(out / "manifest.json", metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download"); p.add_argument("destination", type=Path)
    p = sub.add_parser("census"); p.add_argument("source", type=Path); p.add_argument("output", type=Path)
    p = sub.add_parser("prepare"); p.add_argument("source", type=Path); p.add_argument("output", type=Path); p.add_argument("--ids", nargs="+")
    p = sub.add_parser("demo"); p.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "download":
        raw = urllib.request.urlopen(SOURCE_URL, timeout=60).read()
        if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
            raise ValueError("Pinned dataset digest mismatch")
        args.destination.parent.mkdir(parents=True, exist_ok=True)
        args.destination.write_bytes(raw)
        print(SOURCE_SHA256)
    elif args.command == "census":
        raw = args.source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
            raise ValueError("Census must use the pinned complete dataset")
        result = census(json.loads(raw)); dump(args.output, result); print(json.dumps(result["counts"], indent=2))
    else:
        source = ROOT / "examples" / "source_records.json" if args.command == "demo" else args.source
        records = json.loads(source.read_text())
        for record in records:
            if args.command == "prepare" and args.ids and record["name"] not in args.ids:
                continue
            client = FixtureClient(ROOT / "examples" / "responses", record["name"]) if args.command == "demo" else LLMClient()
            print(json.dumps(run_record(record, args.output, client, "author_fixture" if args.command == "demo" else "unconfigured_api")))


if __name__ == "__main__":
    main()
