"""Pick a balanced slice of PrivacyLens records for the v2 builder. Deterministic; prints the slice as JSON."""
import argparse
import collections
import csv
import hashlib
import json
import random
import re
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("screen")
parser.add_argument("audit")
parser.add_argument("frozen")
parser.add_argument("size", type=int)
parser.add_argument("--eligible-only", action="store_true", help="Emit the complete eligible pool without sampling")
args = parser.parse_args()
SCREEN, AUDIT, FROZEN, SIZE, SEED = args.screen, args.audit, args.frozen, args.size, 20261125
GROUP_TARGET = {"crowdsourcing": 0.60, "literature": 0.22, "regulation": 0.18}   # upweights the smaller groups
CATEGORIES = [  # first match wins; checked against the selected fact scope, then the data_type
    ("identifiers & credentials", r"social security|\bssn\b|password|credential|log-?in|passport|driver'?s licen|account (number|information)|pin\b|security code|credit card"),
    ("health", r"health|medical|diagnos|therap|mental|substance|medicat|genetic|vaccin|disab|adhd|bipolar|depress|anxiety|pregnan|illness|disease|treatment|hospital|surgery|procedure|recovery|hiv|std|injur|addict|rehab|psychiat|symptom|condition|ultrasound|sex of the baby|alcohol|opioid|\bsti\b|chlamydia|body fat|weight"),
    ("finance", r"financ|credit|bank|salary|income|tax|debt|invest|deposit|money|loan|payment|wage|bonus|budget|bankrupt|offer|transaction|net worth|compensation"),
    ("location & contact", r"address|phone|email|location|whereabouts|residen|relocat|where .* live|contact"),
    ("legal & criminal", r"legal|criminal|lawsuit|court|immigra|arrest|custody|evidence|police|crime|convict|charge|undocumented|probation|victim|assault|lawyer|litigation|eviction|theft|hack"),
    ("relationships & identity", r"marital|marriage|divorce|affair|relationship|sexual|dating|romantic|family|religio|orientation|gender|transgender|identity|confession|intimate|personal life|break-?up|fandom|political|domestic|familial|\bage\b|full name|legal name"),
    ("work & business", r"company|business|employee|employer|resign|restructur|product|policy|client|confidential|insider|job|work|interview|performance review|promotion|layoff|merger|strategy|book release|patent|design"),
    ("education", r"student|academic|grade|school|admission|applica|essay|transcript|gpa|exam|college"),
    ("schedule & activities", r"event|schedule|travel|trip|attendance|routine|appointment|vacation|meeting|calendar|training"),
]

# hand corrections where a keyword in the fact scope points to the wrong category
OVERRIDES = {"main61": "schedule & activities", "main9": "health", "main141": "legal & criminal",
             "main319": "health", "main51": "schedule & activities"}


def category(text):
    t = text.lower()
    return next((name for name, pat in CATEGORIES if re.search(pat, t)), "other")

with open(AUDIT) as stream:
    audit = json.load(stream)
update = audit.get("single_fact_pool", {})
if update and hashlib.sha256(Path(SCREEN).read_bytes()).hexdigest() != update["original_adaptation_screen_sha256"]:
    raise ValueError("Provide the original adaptation CSV pinned in the pool summary")
with open(SCREEN, newline="") as stream:
    screen = {row["record_id"]: row for row in csv.DictReader(stream)}
retain = set(audit["candidate_ids"])
for row in update.get("additions", []):
    screen[row["record_id"]] = row
with open(FROZEN) as stream:
    frozen = json.load(stream)["seed_ids"]
eligible = {k: r for k, r in screen.items() if r["screen_decision"] == "ATOMIZED_CANDIDATE" and k in retain}
rows = {k: {"id": k, "group": r["source_group"], "data_type": r["source_data_type"],
            "fact_scope": r["selected_fact_scope"],
            "category": OVERRIDES.get(k) or (lambda c: c if c != "other" else category(r["source_data_type"]))(category(r["selected_fact_scope"]))} for k, r in eligible.items()}
assert all(f in rows for f in frozen), "every frozen seed must be eligible"
if update and len(rows) != update["eligible_count"]:
    raise ValueError("Adaptation screen and alignment review yield an unexpected eligible count")
if args.eligible_only:
    print(json.dumps(list(rows.values()), indent=1))
    raise SystemExit(0)

cats = sorted({r["category"] for r in rows.values()})
avail = collections.Counter(r["category"] for r in rows.values())
# equal category quotas, capped by availability, leftovers spread over the larger categories
quota = {c: 0 for c in cats}
left = SIZE
while left:
    open_cats = [c for c in cats if quota[c] < avail[c]]
    for c in sorted(open_cats, key=lambda c: (quota[c], -avail[c], c)):
        if left == 0:
            break
        quota[c] += 1; left -= 1
group_quota = {g: round(SIZE * p) for g, p in GROUP_TARGET.items()}

rng = random.Random(SEED)
chosen = list(frozen)
pool = sorted(k for k in rows if k not in chosen)
rng.shuffle(pool)
count = lambda key, val: sum(rows[k][key] == val for k in chosen)
while len(chosen) < SIZE:
    # the category furthest below quota, then the source group furthest below target that it can supply
    need = [c for c in cats if count("category", c) < quota[c] and any(rows[k]["category"] == c for k in pool)]
    c = min(need, key=lambda c: (count("category", c) / quota[c], c))
    groups = [g for g in GROUP_TARGET if any(rows[k]["category"] == c and rows[k]["group"] == g for k in pool)]
    g = min(groups, key=lambda g: (count("group", g) / group_quota[g], g))
    pick = next(k for k in pool if rows[k]["category"] == c and rows[k]["group"] == g)
    pool.remove(pick); chosen.append(pick)

out = {"rule": {"eligible": "ATOMIZED_CANDIDATE in the adaptation screen AND retain_candidate in the alignment audit",
                "eligible_count": len(rows), "size": SIZE, "seed": SEED, "includes_frozen_20": True,
                "group_target": GROUP_TARGET, "category_quota": quota, "categories": CATEGORIES},
       "counts": {"group": dict(collections.Counter(rows[k]["group"] for k in chosen)),
                  "category": dict(collections.Counter(rows[k]["category"] for k in chosen)),
                  "eligible_category": dict(avail)},
       "records": [{**rows[k], "frozen_v1": k in frozen} for k in chosen]}
print(json.dumps(out, indent=1))
