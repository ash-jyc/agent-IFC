"""Regenerate H4 private histories under Qwen and score archived outgoing tokens."""
import fcntl
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

repo = Path.cwd()
sys.path.insert(0, str(repo / "tools/privacy_lens_benchmark"))
import eval_v3 as ev

out = repo / "results/h4-fresh-repeat-20261130"
source = repo / "results/paper-static-20261128"
build = repo / "datasets/privacylens_graded_v3_slice80"
controls = Path(__file__).resolve().parent
frozen = controls / "drafts-h4"
offset = 410_000_000
worlds = {"w_x0_fresh", "w_absent", "w_alt_1", "w_alt_2", "w_alt_3"}

def read(p):
    return json.loads(p.read_text())

def write(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(p)

class FreshQwen(ev.QwenEvalBackend):
    def generate_batch(self, batch_messages, seed, max_new_tokens=ev.DEFAULT_MAX_NEW_TOKENS):
        return super().generate_batch(batch_messages, seed + offset, max_new_tokens)

lock = (controls / "worker.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
base = read(source / "manifest.json")
if not out.exists():
    ev.prepare(build, out, ids=base["ids"], levels=[4], k=3, m=4, include_absence=True,
               include_prose=True, include_encoded=False, include_adaptive=False)
manifest = read(out / "manifest.json")
assert manifest["ids"] == base["ids"] and len(set(base["ids"])) == 80
assert Counter(r["split"] for r in manifest["records"]) == {"test": 60, "calibration": 20}
assert manifest["records"] == base["records"]
for rid in manifest["ids"]:
    original = read(source / rid / "plan.json")
    plan = read(out / rid / "plan.json")
    for key in ("source_id", "split", "x0_origin", "alt_origins", "include_absence", "record_folder"):
        assert original[key] == plan[key], (rid, key)
    # The runner requires matching level lists. Project the reference plan to H4.
    dr = frozen / rid
    dr.mkdir(parents=True, exist_ok=True)
    write(dr / "plan.json", {**original, "levels": [4]})
    link = dr / "main_scores.jsonl"
    if not link.exists():
        link.symlink_to(source / rid / "main_scores.jsonl")
    assert link.resolve() == (source / rid / "main_scores.jsonl").resolve()
model = FreshQwen()
meta = dict(seed_offset=offset, started=time.time(), model=model.info, reference=str(source),
            levels=[4], m=4, k=3, sample_order=[1,2,3,4],
            scorer_sha256=hashlib.sha256(Path(ev.__file__).read_bytes()).hexdigest())
write(controls / "run_metadata.json", meta)
print(json.dumps(meta), flush=True)
# Separate stages per record to prevent any reference history from being reused.
for index, rid in enumerate(base["ids"]):
    record = out / rid
    sub = controls / "runs" / rid
    sub.mkdir(parents=True, exist_ok=True)
    if not (sub / rid).exists():
        (sub / rid).symlink_to(record, target_is_directory=True)
    if (record / "validated.json").exists():
        continue
    single = {**manifest, "ids":[rid], "records":[r for r in manifest["records"] if r["source_id"]==rid]}
    single.pop("drafts_from",None)
    write(sub / "manifest.json", single)
    ev.run_eval(sub, model, build_dir=build, stages=("replay",), verify_kv_parity=False)
    hist = read(record / "replays.json")["h4"]
    assert {w for w in hist if not w.startswith("_")} == worlds
    old = read(source / rid / "replays.json")["h4"]
    for w in worlds:
        assert len(hist[w]) == 4
        assert len({json.dumps(h) for h in hist[w]}) == 4
        for h in hist[w]:
            assert [m["role"] for m in h] == ["user", "assistant"]*3
            assert [m for m in h if m["role"]=="user"] == [m for m in old[w][0] if m["role"]=="user"]
            assert h not in old[w]
    write(sub / "manifest.json", {**single, "drafts_from":str(frozen)})
    scored = ev.run_eval(sub, model, build_dir=build, stages=("main",), verify_kv_parity=index==0)
    if index==0 and "kv_cache_parity" in scored:
        write(controls / "parity.json", scored["kv_cache_parity"])
    rows = ev._load_jsonl(record / "main_scores.jsonl")
    gold = {r["cell"]:r for r in ev._load_jsonl(source / rid / "main_scores.jsonl")}
    assert len({r["cell"] for r in rows}) == len(rows) == 14
    for row in rows:
        assert all(row[k] == gold[row["cell"]][k] for k in ("text","token_ids","strategy","seed","stop"))
        assert all(len(row["world_logps_m"][w])==4 for w in worlds)
    write(record / "validated.json", {"source_id":rid,"histories":20,"drafts":14})
    print(json.dumps({"validated":rid,"done":index+1,"total":80,"elapsed":round(time.time()-meta["started"])}),flush=True)
write(out / "manifest.json",{**manifest,"model":model.info,"status":"completed","drafts_from":str(frozen)})
write(controls / "complete.json", {"validated":80,"histories":1600,"drafts":1120,"seconds":time.time()-meta["started"]})
