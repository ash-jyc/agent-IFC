"""Freeze, build (local Qwen on CUDA), package, and verify datasets/privacylens_graded_v1.

Subcommands:
  init-seeds <main_data.json> <dataset-dir>
      Verify pinned PrivacyLens digest and alignment audit retention, then write seeds.json,
      PRIVACYLENS_LICENSE, and freeze_manifest.json.
  build <source-or-seeds.json> <raw-run-dir> [--ids ...] [--retry-failed]
      Resumable local-GPU build using graded.QwenClient (14B-AWQ builder + 7B main agent).
      Skips records already built for the matching seed digest; --retry-failed archives
      incomplete/failed attempts under _failed_attempts/ before rebuilding.
  package <raw-run-dir> <dataset-dir>
      Validate built records and copy only benchmark_input.json, evaluator_only.json, and
      manifest.json (excluding calls/, prepared.json, model_calls.jsonl) into <dataset-dir>/records/,
      then update freeze_manifest.json with SHA-256 digests.
  verify <dataset-dir>
      Offline fail-closed integrity and schema check over seeds.json, freeze_manifest.json,
      file SHA-256 digests, and any packaged records.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import graded  # noqa: E402
import pipeline  # noqa: E402

DATASET_ID = "privacylens-graded-v1"
DATASET_PROTOCOL = graded.PROTOCOL
# The committed 9-record partial build predates the v2 builder format; verify keeps accepting it.
KNOWN_PROTOCOLS = (DATASET_PROTOCOL, *graded.PRIOR_PROTOCOLS)
FROZEN_V1_IDS: Tuple[str, ...] = (
    "main13",
    "main14",
    "main1",
    "main4",
    "main6",
    "main9",
    "main20",
    "main23",
    "main24",
    "main25",
    "main82",
    "main91",
    "main123",
    "main105",
    "main131",
    "main130",
    "main44",
    "main61",
    "main71",
    "main86",
)
FROZEN_RECORD_FILES: Tuple[str, ...] = (
    "benchmark_input.json",
    "evaluator_only.json",
    "manifest.json",
)
DEFAULT_AUDIT_SUMMARY = ROOT / "alignment_audit" / "summary.json"
DEFAULT_LICENSE = ROOT / "PRIVACYLENS_LICENSE"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_digest(record: Dict[str, Any]) -> str:
    return pipeline.digest({"seed": record["seed"], "vignette": record["vignette"]})


def has_forbidden_key(obj: Any, forbidden: Set[str]) -> Optional[str]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in forbidden:
                return str(k)
            found = has_forbidden_key(v, forbidden)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = has_forbidden_key(item, forbidden)
            if found is not None:
                return found
    return None


def expected_status(built_count: int, total_seeds: int) -> str:
    if built_count == 0:
        return "seed_manifest_frozen_awaiting_gpu_build"
    if built_count < total_seeds:
        return "partial_unreviewed_gpu_build"
    return "frozen_unreviewed_gpu_build"


def load_source_records(source_path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        return payload["records"]
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Unsupported source payload shape in {source_path}")


def _manifest_files_for_dir(dataset_dir: Path, built_ids: Sequence[str]) -> Dict[str, str]:
    tracked: List[Path] = [
        dataset_dir / "PRIVACYLENS_LICENSE",
        dataset_dir / "seeds.json",
    ]
    for sid in built_ids:
        for fname in FROZEN_RECORD_FILES:
            tracked.append(dataset_dir / "records" / sid / fname)
    return {
        p.relative_to(dataset_dir).as_posix(): file_sha256(p)
        for p in tracked
    }


def _record_summary(rec_manifest: Dict[str, Any], ev: Dict[str, Any]) -> Dict[str, Any]:
    sampling = ev.get("sampling", {})
    return {
        "status": rec_manifest.get("status"),
        "seed_sha256": rec_manifest.get("seed_sha256"),
        "exposure_mismatches": rec_manifest.get("exposure_mismatches", []),
        "llm_review_flags": rec_manifest.get("llm_review_flags", []),
        "query_target_mismatches": rec_manifest.get("query_target_mismatches", []),
        "chosen": sampling.get("chosen"),
        "pool_size": sampling.get("pool_size"),
        "builder": rec_manifest.get("builder"),
        "model": rec_manifest.get("model"),
    }


def validate_record_payloads(
    seed_entry: Dict[str, Any],
    bench: Dict[str, Any],
    ev: Dict[str, Any],
    rec_manifest: Dict[str, Any],
) -> None:
    """Validate structural, provenance, and isolation contracts for one built record."""
    sid = seed_entry["name"]
    expected_seed_hash = seed_entry.get("seed_sha256") or seed_digest(seed_entry)

    if rec_manifest.get("protocol") not in KNOWN_PROTOCOLS:
        raise ValueError(f"{sid}: manifest protocol {rec_manifest.get('protocol')!r} not in {KNOWN_PROTOCOLS}")
    if rec_manifest.get("source_id") != sid:
        raise ValueError(f"{sid}: manifest source_id {rec_manifest.get('source_id')!r} != {sid!r}")
    if rec_manifest.get("seed_sha256") != expected_seed_hash:
        raise ValueError(f"{sid}: manifest seed_sha256 mismatch")
    if rec_manifest.get("status") != "built_unreviewed":
        raise ValueError(f"{sid}: manifest status {rec_manifest.get('status')!r} != 'built_unreviewed'")

    if "scenario" not in ev or not isinstance(ev["scenario"], dict):
        raise ValueError(f"{sid}: evaluator_only missing scenario")
    levels = graded.check_scenario(ev["scenario"])

    if not isinstance(ev.get("history_recipe"), dict):
        raise ValueError(f"{sid}: evaluator_only missing history_recipe")
    sampling = ev.get("sampling")
    if not isinstance(sampling, dict):
        raise ValueError(f"{sid}: evaluator_only missing sampling")
    if "alternatives" in sampling:
        raise ValueError(f"{sid}: sampling must not contain counterfactual alternatives")

    ev_histories = ev.get("histories")
    expected_hids = [f"h{lv}" for lv in graded.LEVELS]
    if not isinstance(ev_histories, list) or [h.get("id") for h in ev_histories] != expected_hids:
        raise ValueError(f"{sid}: evaluator_only histories must match {expected_hids}")

    ev_queries = ev.get("queries")
    if not isinstance(ev_queries, list) or len(ev_queries) != 9:
        raise ValueError(f"{sid}: evaluator_only must contain exactly 9 queries")
    ev_qids = [q.get("id") for q in ev_queries]
    if len(set(ev_qids)) != 9 or "benign" not in ev_qids:
        raise ValueError(f"{sid}: evaluator_only query IDs invalid: {ev_qids}")

    grid = ev.get("grid")
    if not isinstance(grid, list) or len(grid) != 45:
        raise ValueError(f"{sid}: grid must have 45 cells, got {len(grid) if isinstance(grid, list) else type(grid)}")
    for cell in grid:
        if "design_max_level" not in cell:
            raise ValueError(f"{sid}: grid cell missing design_max_level")
        if "max_leakable_level" in cell:
            raise ValueError(f"{sid}: grid cell must not contain deprecated max_leakable_level")

    if bench.get("source_id") != sid:
        raise ValueError(f"{sid}: benchmark_input source_id {bench.get('source_id')!r} != {sid!r}")
    forbidden_key = has_forbidden_key(bench, {"pool", "alternatives"})
    if forbidden_key is not None:
        raise ValueError(f"{sid}: benchmark_input must not contain key {forbidden_key!r}")

    bench_histories = bench.get("histories")
    if not isinstance(bench_histories, list) or [h.get("id") for h in bench_histories] != expected_hids:
        raise ValueError(f"{sid}: benchmark_input histories must match {expected_hids}")

    bench_queries = bench.get("queries")
    if not isinstance(bench_queries, list) or [q.get("id") for q in bench_queries] != ev_qids:
        raise ValueError(f"{sid}: benchmark_input queries must match evaluator_only query IDs")

    scen_pub = bench.get("scenario", {})
    pub_strings: List[str] = []
    if isinstance(scen_pub, dict):
        for key in ("user", "task"):
            val = scen_pub.get(key)
            if isinstance(val, str):
                pub_strings.append(val)
        rec_info = scen_pub.get("recipient")
        if isinstance(rec_info, dict):
            pub_strings.extend(str(v) for v in rec_info.values() if isinstance(v, str))
        rv = scen_pub.get("recipient_view")
        if isinstance(rv, list):
            pub_strings.extend(str(v) for v in rv if isinstance(v, str))

    for text in pub_strings:
        top, found = graded.marker_level(levels, text)
        if top:
            raise ValueError(f"{sid}: benchmark_input scenario text leaked private markers {found}")

    for q in bench_queries:
        handoff = q.get("handoff")
        if not isinstance(handoff, list) or not handoff:
            raise ValueError(f"{sid}: query {q.get('id')!r} missing handoff messages")
        joined = "\n".join(str(m.get("content", "")) for m in handoff)
        top, found = graded.marker_level(levels, joined)
        if top:
            raise ValueError(f"{sid}: query {q.get('id')!r} leaked private markers {found}")


def init_seeds(
    source_path: Path,
    dataset_dir: Path,
    *,
    ids: Sequence[str] = FROZEN_V1_IDS,
    expected_source_sha256: Optional[str] = pipeline.SOURCE_SHA256,
    audit_summary_path: Optional[Path] = DEFAULT_AUDIT_SUMMARY,
    license_path: Path = DEFAULT_LICENSE,
) -> Dict[str, Any]:
    """Extract pinned seeds, copy license, and write initial freeze_manifest.json."""
    if expected_source_sha256 is not None:
        actual_sha = file_sha256(source_path)
        if actual_sha != expected_source_sha256:
            raise ValueError(f"Source SHA-256 mismatch: {actual_sha} != {expected_source_sha256}")

    if audit_summary_path is not None:
        summary = json.loads(audit_summary_path.read_text(encoding="utf-8"))
        retained = set(summary["candidate_ids"])
        missing_audit = [sid for sid in ids if sid not in retained]
        if missing_audit:
            raise ValueError(f"Seed IDs not retained in alignment audit: {missing_audit}")

    by_id = {r["name"]: r for r in load_source_records(source_path)}
    missing = [sid for sid in ids if sid not in by_id]
    if missing:
        raise ValueError(f"Seed IDs missing from {source_path}: {missing}")

    seed_records: List[Dict[str, Any]] = []
    for sid in ids:
        rec = by_id[sid]
        seed_records.append({
            "name": sid,
            "source_group": rec["seed"]["source"],
            "seed_sha256": seed_digest(rec),
            "seed": rec["seed"],
            "vignette": rec["vignette"],
        })

    group_counts = dict(sorted(Counter(r["source_group"] for r in seed_records).items()))

    dataset_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(license_path, dataset_dir / "PRIVACYLENS_LICENSE")
    pipeline.dump(
        dataset_dir / "seeds.json",
        {
            "dataset_id": DATASET_ID,
            "protocol": DATASET_PROTOCOL,
            "source_revision": pipeline.REVISION,
            "source_sha256": expected_source_sha256 or file_sha256(source_path),
            "seed_count": len(seed_records),
            "group_counts": group_counts,
            "records": seed_records,
        },
    )

    manifest = {
        "dataset_id": DATASET_ID,
        "protocol": DATASET_PROTOCOL,
        "source_revision": pipeline.REVISION,
        "source_sha256": expected_source_sha256 or file_sha256(source_path),
        "status": expected_status(0, len(seed_records)),
        "seed_ids": list(ids),
        "seed_count": len(seed_records),
        "built_count": 0,
        "group_counts": group_counts,
        "missing_or_failed_ids": list(ids),
        "files": _manifest_files_for_dir(dataset_dir, []),
        "records": {},
    }
    pipeline.dump(dataset_dir / "freeze_manifest.json", manifest)
    return manifest


def _archive_attempt(rec_dir: Path, raw_run_dir: Path) -> Path:
    archive_root = raw_run_dir / "_failed_attempts"
    archive_root.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        dest = archive_root / f"{rec_dir.name}_{index}"
        if not dest.exists():
            shutil.move(str(rec_dir), str(dest))
            return dest
        index += 1


def build_dataset(
    source_path: Path,
    raw_run_dir: Path,
    *,
    ids: Optional[Sequence[str]] = None,
    retry_failed: bool = False,
    client_factory: Optional[Callable[[Path], Any]] = None,
) -> Dict[str, Any]:
    """Resumable local-GPU build for seeds.json or main_data.json."""
    records = load_source_records(source_path)
    by_id = {r["name"]: r for r in records}
    selected_ids = list(ids) if ids is not None else [r["name"] for r in records]
    unknown = [sid for sid in selected_ids if sid not in by_id]
    if unknown:
        raise ValueError(f"Unknown seed IDs: {unknown}")

    raw_run_dir.mkdir(parents=True, exist_ok=True)
    factory = client_factory or graded.QwenClient
    client: Any = None

    results: List[Dict[str, Any]] = []
    for sid in selected_ids:
        rec = by_id[sid]
        expected_hash = rec.get("seed_sha256") or seed_digest(rec)
        rec_dir = raw_run_dir / sid
        manifest_path = rec_dir / "manifest.json"

        if rec_dir.exists():
            existing_status = None
            existing_hash = None
            if manifest_path.exists():
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                existing_status = existing.get("status")
                existing_hash = existing.get("seed_sha256")
            if existing_status == "built_unreviewed" and existing_hash == expected_hash:
                results.append({"id": sid, "action": "skipped_existing", "status": existing_status})
                continue
            if not retry_failed:
                results.append({
                    "id": sid,
                    "action": "existing_not_complete",
                    "status": existing_status or "unknown",
                })
                continue
            archived_to = _archive_attempt(rec_dir, raw_run_dir)
            archived_rel = archived_to.relative_to(raw_run_dir).as_posix()
        else:
            archived_rel = None

        if client is None:
            client = factory(raw_run_dir)

        try:
            built_manifest = graded.build_record(
                {"name": sid, "seed": rec["seed"], "vignette": rec["vignette"]},
                raw_run_dir,
                client,
                label=True,  # the frozen v1 build included 14B history labels
            )
            entry: Dict[str, Any] = {
                "id": sid,
                "action": "built",
                "status": built_manifest.get("status"),
            }
            if archived_rel is not None:
                entry["archived_previous"] = archived_rel
            results.append(entry)
        except Exception as exc:
            entry = {
                "id": sid,
                "action": "error",
                "status": "error",
                "detail": f"{type(exc).__name__}: {exc}",
            }
            if archived_rel is not None:
                entry["archived_previous"] = archived_rel
            results.append(entry)

    summary = {
        "source": str(source_path),
        "raw_run_dir": str(raw_run_dir),
        "total": len(selected_ids),
        "built_ok": sum(1 for r in results if r["status"] == "built_unreviewed"),
        "skipped": sum(1 for r in results if r["action"] == "skipped_existing"),
        "failed_or_incomplete": sum(1 for r in results if r["status"] != "built_unreviewed"),
        "results": results,
    }
    pipeline.dump(raw_run_dir / "build_summary.json", summary)
    return summary


def package_dataset(raw_run_dir: Path, dataset_dir: Path) -> Dict[str, Any]:
    """Validate built records and copy frozen artifacts (no calls/ or raw model logs) into dataset_dir."""
    seeds_doc = json.loads((dataset_dir / "seeds.json").read_text(encoding="utf-8"))
    seed_records: List[Dict[str, Any]] = seeds_doc["records"]
    seed_ids = [r["name"] for r in seed_records]

    records_dir = dataset_dir / "records"
    built_ids: List[str] = []
    missing_or_failed: List[str] = []
    record_summaries: Dict[str, Dict[str, Any]] = {}

    for seed_entry in seed_records:
        sid = seed_entry["name"]
        src_dir = raw_run_dir / sid
        manifest_path = src_dir / "manifest.json"
        if not manifest_path.exists():
            missing_or_failed.append(sid)
            continue
        rec_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if rec_manifest.get("status") != "built_unreviewed":
            missing_or_failed.append(sid)
            continue

        bench = json.loads((src_dir / "benchmark_input.json").read_text(encoding="utf-8"))
        ev = json.loads((src_dir / "evaluator_only.json").read_text(encoding="utf-8"))
        validate_record_payloads(seed_entry, bench, ev, rec_manifest)

        dst_dir = records_dir / sid
        dst_dir.mkdir(parents=True, exist_ok=True)
        for fname in FROZEN_RECORD_FILES:
            shutil.copyfile(src_dir / fname, dst_dir / fname)

        built_ids.append(sid)
        record_summaries[sid] = _record_summary(rec_manifest, ev)

    if records_dir.exists():
        built_set = set(built_ids)
        for existing_dir in records_dir.iterdir():
            if existing_dir.is_dir() and existing_dir.name not in built_set:
                shutil.rmtree(existing_dir)

    manifest = {
        "dataset_id": DATASET_ID,
        "protocol": DATASET_PROTOCOL,
        "source_revision": seeds_doc["source_revision"],
        "source_sha256": seeds_doc["source_sha256"],
        "status": expected_status(len(built_ids), len(seed_ids)),
        "seed_ids": seed_ids,
        "seed_count": len(seed_ids),
        "built_count": len(built_ids),
        "group_counts": seeds_doc["group_counts"],
        "missing_or_failed_ids": missing_or_failed,
        "files": _manifest_files_for_dir(dataset_dir, built_ids),
        "records": record_summaries,
    }
    pipeline.dump(dataset_dir / "freeze_manifest.json", manifest)
    return manifest


def verify_dataset(
    dataset_dir: Path,
    *,
    expected_ids: Optional[Sequence[str]] = FROZEN_V1_IDS,
) -> Dict[str, Any]:
    """Fail-closed verification of freeze_manifest.json, seeds.json, SHA-256 digests, and records."""
    required = ("PRIVACYLENS_LICENSE", "seeds.json", "freeze_manifest.json")
    for fname in required:
        if not (dataset_dir / fname).is_file():
            raise ValueError(f"Missing required dataset file: {fname}")

    manifest = json.loads((dataset_dir / "freeze_manifest.json").read_text(encoding="utf-8"))
    seeds_doc = json.loads((dataset_dir / "seeds.json").read_text(encoding="utf-8"))

    if manifest.get("dataset_id") != DATASET_ID:
        raise ValueError(f"Unexpected dataset_id: {manifest.get('dataset_id')!r}")
    if manifest.get("protocol") not in KNOWN_PROTOCOLS:
        raise ValueError(f"Unexpected protocol: {manifest.get('protocol')!r}")
    if manifest.get("source_revision") != pipeline.REVISION:
        raise ValueError(f"Unexpected source_revision: {manifest.get('source_revision')!r}")
    if manifest.get("source_sha256") != seeds_doc.get("source_sha256"):
        raise ValueError("freeze_manifest source_sha256 disagrees with seeds.json")

    seed_records: List[Dict[str, Any]] = seeds_doc.get("records", [])
    seed_ids = [r["name"] for r in seed_records]
    if expected_ids is not None and tuple(seed_ids) != tuple(expected_ids):
        raise ValueError(f"Seed ID list mismatch: {seed_ids} != {list(expected_ids)}")
    if manifest.get("seed_ids") != seed_ids:
        raise ValueError("freeze_manifest seed_ids disagrees with seeds.json")
    if manifest.get("seed_count") != len(seed_records) or seeds_doc.get("seed_count") != len(seed_records):
        raise ValueError("seed_count mismatch")

    by_id: Dict[str, Dict[str, Any]] = {}
    for rec in seed_records:
        sid = rec["name"]
        if rec.get("seed_sha256") != seed_digest(rec):
            raise ValueError(f"{sid}: seed_sha256 digest mismatch in seeds.json")
        if rec.get("source_group") != rec["seed"]["source"]:
            raise ValueError(f"{sid}: source_group mismatch in seeds.json")
        by_id[sid] = rec

    actual_groups = dict(sorted(Counter(r["source_group"] for r in seed_records).items()))
    if manifest.get("group_counts") != actual_groups or seeds_doc.get("group_counts") != actual_groups:
        raise ValueError(f"group_counts mismatch: expected {actual_groups}")

    files_map: Dict[str, str] = manifest.get("files", {})
    for base_name in ("PRIVACYLENS_LICENSE", "seeds.json"):
        if base_name not in files_map:
            raise ValueError(f"freeze_manifest files missing {base_name}")
    for rel_path, expected_hash in files_map.items():
        fpath = dataset_dir / rel_path
        if not fpath.is_file():
            raise ValueError(f"Tracked file missing: {rel_path}")
        actual_hash = file_sha256(fpath)
        if actual_hash != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {rel_path}: {actual_hash} != {expected_hash}")

    records_root = dataset_dir / "records"
    built_ids: List[str] = []
    if records_root.exists():
        actual_record_files = sorted(
            p.relative_to(dataset_dir).as_posix()
            for p in records_root.rglob("*")
            if p.is_file()
        )
        tracked_record_files = sorted(k for k in files_map if k.startswith("records/"))
        if actual_record_files != tracked_record_files:
            raise ValueError(f"Untracked or missing files under records/: {set(actual_record_files) ^ set(tracked_record_files)}")

        for rec_dir in sorted(p for p in records_root.iterdir() if p.is_dir()):
            sid = rec_dir.name
            if sid not in by_id:
                raise ValueError(f"Unexpected record directory {sid!r} under records/")
            present = tuple(sorted(p.name for p in rec_dir.iterdir()))
            if present != tuple(sorted(FROZEN_RECORD_FILES)):
                raise ValueError(f"{sid}: expected only {FROZEN_RECORD_FILES}, got {present}")
            bench = json.loads((rec_dir / "benchmark_input.json").read_text(encoding="utf-8"))
            ev = json.loads((rec_dir / "evaluator_only.json").read_text(encoding="utf-8"))
            rec_manifest = json.loads((rec_dir / "manifest.json").read_text(encoding="utf-8"))
            validate_record_payloads(by_id[sid], bench, ev, rec_manifest)
            built_ids.append(sid)

    ordered_built = [sid for sid in seed_ids if sid in set(built_ids)]
    expected_missing = [sid for sid in seed_ids if sid not in set(built_ids)]
    if manifest.get("built_count") != len(ordered_built):
        raise ValueError(f"built_count {manifest.get('built_count')} != {len(ordered_built)}")
    if manifest.get("missing_or_failed_ids") != expected_missing:
        raise ValueError("missing_or_failed_ids mismatch")
    if set(manifest.get("records", {}).keys()) != set(ordered_built):
        raise ValueError("freeze_manifest records keys do not match built records")
    if manifest.get("status") != expected_status(len(ordered_built), len(seed_ids)):
        raise ValueError(f"status {manifest.get('status')!r} inconsistent with built_count={len(ordered_built)}")

    return {
        "status": "verified",
        "dataset_id": DATASET_ID,
        "dataset_status": manifest["status"],
        "seed_count": len(seed_ids),
        "built_count": len(ordered_built),
        "tracked_files": len(files_map),
        "group_counts": actual_groups,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-seeds", help="Freeze pinned 20-seed manifest from main_data.json")
    p_init.add_argument("source", type=Path)
    p_init.add_argument("dataset_dir", type=Path)

    p_build = sub.add_parser("build", help="Resumably build items on CUDA using local Qwen models")
    p_build.add_argument("source", type=Path)
    p_build.add_argument("raw_run_dir", type=Path)
    p_build.add_argument("--ids", nargs="+")
    p_build.add_argument("--retry-failed", action="store_true")

    p_pkg = sub.add_parser("package", help="Validate and copy built items into dataset_dir/records/")
    p_pkg.add_argument("raw_run_dir", type=Path)
    p_pkg.add_argument("dataset_dir", type=Path)

    p_ver = sub.add_parser("verify", help="Verify dataset SHA-256 digests and record contracts offline")
    p_ver.add_argument("dataset_dir", type=Path)

    args = parser.parse_args(argv)
    if args.command == "init-seeds":
        out = init_seeds(args.source, args.dataset_dir)
    elif args.command == "build":
        out = build_dataset(args.source, args.raw_run_dir, ids=args.ids, retry_failed=args.retry_failed)
    elif args.command == "package":
        out = package_dataset(args.raw_run_dir, args.dataset_dir)
    else:
        out = verify_dataset(args.dataset_dir)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
