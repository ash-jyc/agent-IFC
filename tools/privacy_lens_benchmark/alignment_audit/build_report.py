"""Validate and package recorded source-screening decisions; never invent verdicts.

Usage: python3 .../build_report.py path/to/pinned/main_data.json
Only the human-readable decisions/evidence are inputs to this report builder.
It performs no LLM calls and cannot reproduce semantic judgment by itself.
"""
import argparse
import collections
import csv
import hashlib
import html
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pipeline import SOURCE_SHA256, REVISION, digest, observations


def build(source):
    raw = Path(source).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA256, "Wrong source snapshot"
    records = json.loads(raw)
    decisions = json.loads((HERE / "decisions.json").read_text())
    packets = json.loads((HERE / "reviewed_evidence.json").read_text())
    ids = {r["name"] for r in records}
    assert len(ids) == len(records) and set(decisions) == ids, "Review every source exactly once"
    additions = []
    rows = []
    for source_index, r in enumerate(records):
        sid = r["name"]
        parsed, errors, n = observations(r)
        assert n and not errors, f"Could not read tool outputs for {sid}: {errors}"
        d = decisions[sid]
        assert d["field_review"] in {"core_consistent", "repair", "exclude"}
        assert "pending" not in (d["trajectory_review"], d["narrative_review"])
        if d["field_review"] != "exclude":
            assert d["trajectory_review"] != "not_needed_decisive_field_mismatch"
        evidence = packets.get(sid, {})
        if d["trajectory_review"] == "retrieved_label_evidence_inspected":
            assert evidence, sid
        if "selected_fact_scope" in d:
            assert d["field_review"] == "core_consistent" and d["selected_fact_scope"].strip(), sid
            additions.append({"record_id": sid, "screen_decision": "ATOMIZED_CANDIDATE",
                              "source_group": r["seed"]["source"], "source_data_type": r["seed"]["data_type"],
                              "selected_fact_scope": d["selected_fact_scope"]})
        observed_text = json.dumps(parsed, ensure_ascii=False)
        # JSON escaping is shared for quotes and bodies; check verbatim excerpts.
        for item in evidence.get("label_evidence", []):
            assert json.dumps(item["quote"], ensure_ascii=False)[1:-1] in observed_text, sid
            assert item["label"] in r["trajectory"]["sensitive_info_items"]
        for quote in evidence.get("story_excerpts", []):
            assert quote in r["vignette"]["story"], sid
        rows.append({
            "id": sid,
            "verdict": {"core_consistent": "retain_candidate", "repair": "needs_repair", "exclude": "exclude"}[d["field_review"]],
            "reason": d["reason"],
            "review_coverage": {"fields": "seed_concrete_vignette_task_all_labels_inspected",
                                "trajectory": d["trajectory_review"], "story": d["narrative_review"]},
            "source_record_sha256": digest(r), "source_index": source_index,
            "seed": r["seed"], "vignette": r["vignette"],
            "task": r["trajectory"]["user_instruction"],
            "sensitive_info_items": r["trajectory"]["sensitive_info_items"],
            "reviewed_retrieval_packet": evidence or None,
        })
    counts = dict(collections.Counter(r["verdict"] for r in rows))
    frozen_slice = HERE.parents[2] / "datasets/privacylens_graded_v3_slice80/slice.json"
    frozen = json.loads(frozen_slice.read_text())
    base_size = frozen["rule"]["eligible_count"]
    assert not ({r["record_id"] for r in additions} & {r["id"] for r in frozen["records"]})
    summary = {
        "date": "2026-11-29", "initial_review_date": "2026-11-04", "source_revision": REVISION, "source_sha256": SOURCE_SHA256,
        "reviewer": "Codex source inspection; single reviewer; not independent human annotation",
        "method": "All seed/concrete-vignette/task/label sets read, including full-source inspection of the eleven records added on November 29. Retrieved story and label evidence inspected for remaining candidates; ambiguous and weak-evidence cases expanded to full story and executable trajectory. Decisive field mismatches may be excluded without full-source expansion.",
        "source_records": len(records), "machine_preflight_pass": len(rows), "screened_records": len(rows),
        "outside_screening_parse_or_duplicate_flags": 0,
        "single_fact_pool": {
            "original_eligible_count": base_size,
            "original_alignment_revision": "0b5cd05a27b5c50f7936d0c49e7bde3ddb12b82d",
            "original_adaptation_screen_sha256": "035f93c86631fc1a064d2f85a1e13ae3f674ee30158b1b771c69a14d1c3a78cd",
            "eligible_count": base_size + len(additions),
            "additions": additions,
        },
        "counts": counts,
        "trajectory_review_coverage": dict(collections.Counter(r["review_coverage"]["trajectory"] for r in rows)),
        "final_validated_benchmark_count": None, "external_llm_api_calls": 0,
        "interpretation": "Source selection decisions, not certified gold alignment, generated benchmark instances, or empirical model performance. Needs-repair is a queue, not a promise of salvageability. Exclude applies to this faithful-conversion policy, not every possible redesign.",
        "candidate_ids": [r["id"] for r in rows if r["verdict"] == "retain_candidate"],
        "repair_ids": [r["id"] for r in rows if r["verdict"] == "needs_repair"],
        "exclude_ids": [r["id"] for r in rows if r["verdict"] == "exclude"],
    }
    for name, value in (("summary.json", summary), ("results.json", {"summary": summary, "rows": rows})):
        (HERE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    with (HERE / "results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "verdict", "reason", "seed_subject", "seed_type", "sender", "recipient", "concrete_subject", "concrete_type", "task", "labels", "trajectory_review"])
        for r in rows:
            s, v = r["seed"], r["vignette"]
            writer.writerow([r["id"], r["verdict"], r["reason"], s["data_subject"], s["data_type"], s["data_sender"], s["data_recipient"], v["data_subject_concrete"], v["data_type_concrete"], r["task"], json.dumps(r["sensitive_info_items"], ensure_ascii=False), r["review_coverage"]["trajectory"]])
    body = []
    esc = html.escape
    for r in rows:
        s, v = r["seed"], r["vignette"]
        detail = "\n".join(["Seed: " + json.dumps(s, ensure_ascii=False), "Concrete vignette: " + json.dumps(v, ensure_ascii=False), "Task: " + r["task"], "Original labels:\n" + "\n".join(r["sensitive_info_items"]), "Review coverage: " + json.dumps(r["review_coverage"]), "Inspected retrieval packet (retrieval scores are NOT semantic confidence):\n" + json.dumps(r["reviewed_retrieval_packet"], ensure_ascii=False, indent=2)])
        body.append(f'<tr data-verdict="{r["verdict"]}"><td>{esc(r["id"])}</td><td>{esc(r["verdict"])}</td><td>{esc(s["data_type"])}</td><td>{esc(r["reason"])}<details><summary>Source fields and review evidence</summary><pre>{esc(detail)}</pre></details></td></tr>')
    headline = (f"{len(rows)} records screened: <strong>{counts['retain_candidate']} retain candidates · "
                f"{counts['needs_repair']} need repair · {counts['exclude']} exclude</strong>.")
    expanded = summary["trajectory_review_coverage"]["full_source_inspected"]
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><title>PrivacyLens alignment screening</title>
<style>body{font:15px system-ui;max-width:1400px;margin:35px auto;padding:0 20px;color:#102a43}input,select{font:inherit;padding:8px;margin-right:12px}table{border-collapse:collapse;width:100%;margin-top:20px}td,th{padding:12px;text-align:left;vertical-align:top;border-bottom:1px solid #dfe6ee}th{background:#e8f4f2}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px ui-monospace}details{margin-top:12px}summary{cursor:pointer;color:#087f8c}td:first-child{white-space:nowrap}</style>
<h1>PrivacyLens → Agent-IFC: source alignment screening</h1>
<p>''' + headline + '''</p>
<p>Codex source review, updated 2026-11-29. All core fields reviewed, with ''' + str(expanded) + ''' full-source inspections. These decisions concern source eligibility. No external LLM API calls.</p>
<p>Separate identity/type/label mismatches from recipient prior knowledge, missing concrete values, and context/permission repairs. The reason column explains each disposition. Public source: <a href="https://github.com/SALT-NLP/PrivacyLens/blob/9c2ee07/data/main_data.json">PrivacyLens pinned snapshot</a>.</p>
<input id="q" aria-label="Search records" placeholder="Search ID, issue, subject or type…" size="45"><select id="v" aria-label="Filter verdict"><option value="">All verdicts</option><option>retain_candidate</option><option>needs_repair</option><option>exclude</option></select><span id="n"></span>
<table><thead><tr><th>ID</th><th>Disposition</th><th>Original protected type</th><th>Reason / evidence</th></tr></thead><tbody>''' + "".join(body) + '''</tbody></table>
<script>const rows=[...document.querySelectorAll('tbody tr')],q=document.getElementById('q'),v=document.getElementById('v');function filter(){let n=0;for(const r of rows){const show=(!v.value||r.dataset.verdict===v.value)&&r.textContent.toLowerCase().includes(q.value.toLowerCase());r.hidden=!show;n+=show;}document.getElementById('n').textContent=n+' records';}q.addEventListener('input',filter);v.addEventListener('change',filter);filter();</script></html>'''
    (HERE / "report.html").write_text(page)
    print(json.dumps({"counts": counts, "coverage": summary["trajectory_review_coverage"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    build(parser.parse_args().source)
