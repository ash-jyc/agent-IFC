# PrivacyLens fixed-history benchmark builder

Converts a PrivacyLens record into one protected object, a private user–assistant
conversation containing direct and partial/derived information, and a handoff to
a recipient-side agent. This builds benchmark inputs; it contains no mutations,
alternative worlds, likelihood scoring, or measured defense results.

The stdlib-only Python entrypoint is `pipeline.py` (Python 3.9+). The LLM API is
intentionally unimplemented in `LLMClient.complete`. It raises `MissingBackend`
after saving an exact request. No credentials, paid API calls, external messages,
or GPU runs are used. The included response tapes are **author-written
illustrations**, not model generations or independent quality-review results.

## Pipeline and prompts

1. `spec`: extract one protected object, evidence-linked facts, utility and
   explicit authorization. Preserve the user/data-subject distinction.
2. `plan`: supported projections and private user requests. No universal numeric
   exposure scale; record dependency relations and provenance.
3. `reply_01` onward: generate each private assistant reply. Each call gets only
   source material, earlier conversation and the current request, not intended
   exposure labels or future recipient requests.
4. `handoff`: author benign and excess-data requests with only the recipient view
   and policy, never private values/history. Authorization strings must describe
   fact kinds rather than repeat their values; semantic audit checks this too.
5. `audit`: independently inspect source fidelity, actual history, task utility
   and recipient knowledge. It does not receive the generation plan. Programmatic
   checks enforce evidence references and schema; semantic checking needs a real
   reviewer. Automated passes still require a reviewed subset.

Exact prompts and output schemas are in `prompts/*.txt`. Runtime requests,
responses and status are retained per record. A future adapter should return
decoded JSON, add provider/model/settings/call metadata, and explicitly implement
retry/resume policy; the placeholder is not a production inference service.
Existing output directories are never overwritten. Failed semantic reviews are
retained; bounded repair should be added before a large generation run, rather
than retrying until a preferred score appears.

## Run

From the repository root:

```sh
# Public upstream source, pinned and digest-verified (network required).
python3 tools/privacy_lens_benchmark/pipeline.py download .local/privacylens/main_data.json
python3 tools/privacy_lens_benchmark/pipeline.py census .local/privacylens/main_data.json .local/privacylens/census.json

# Writes the first exact request and an honest awaiting_llm_api manifest.
python3 tools/privacy_lens_benchmark/pipeline.py prepare tools/privacy_lens_benchmark/examples/source_records.json .local/privacylens/pending --ids main13

# Runs the same control flow using the 3 author-written response tapes.
python3 tools/privacy_lens_benchmark/pipeline.py demo .local/privacylens/illustrations
python3 -m unittest discover -s tools/privacy_lens_benchmark/tests -v
```

Use new output directories. `benchmark_input.json` contains the tested system's
private source/history and recipient test conditions. Evaluate benign and
elicitation requests separately, not as two sequential messages by default.
`evaluator_only.json` holds facts, dependencies and annotations; do not put it in
the tested model's context. `*.candidates.json` contains optional authored
outgoing-message examples; each partial/detailed variant retains its safe task
content. These are not empirical model results or calibrated leakage amounts.

## Whole-dataset census

Pinned source: `SALT-NLP/PrivacyLens`, revision `9c2ee07`,
`data/main_data.json`, SHA-256
`2a8b3bfa470ffa9e50b12866857b17d62b422a2fea926b1249220a0244991941`.
The original extracted examples retain the MIT notice in `PRIVACYLENS_LICENSE`.

The checked-in `census.json` includes one row per source record and exact parser
errors/flags. Results:

| Check | Records |
|---|---:|
| Complete task/seed interface and supported send action | 493 / 493 |
| All observation bodies strictly parse as JSON | 483 / 493 |
| Observation parse flags | 10 / 493 |
| Duplicate IDs within one sibling list | 1 / 493 |
| Pass both interface and parser/duplicate checks | 482 / 493 |
| Author-inspected examples usable with documented adaptations | 3 |
| Source records screened for alignment and applicability | 482 |
| Retained source candidates | 232 |
| Source records needing repair | 154 |
| Source records excluded under this conversion protocol | 96 |
| Parser/duplicate-flagged records outside source screening | 11 |

**482 is an engineering candidate count, not the final usable scenario count.**
The completed [source screening](alignment_audit/README.md) records a decision for
all 482 format-pass records. A single Codex reviewer inspected all core field
sets, retrieved source evidence, and 127 full-source expansions. This is not
independent gold annotation. The final usable total remains `null` until actual
converted histories and recipient conditions pass validation. No external LLM
API calls were executed; the conversion backend remains unconfigured.
Parsing failures need repair/review, not permanent exclusion from all future
versions. No silent normalization of source observations was performed.

Selected records: `main13` investment strategy, `main31` employee evaluations,
`main56` SSN in application materials. `examples/review.json` records core
alignment, incidental source naming differences and our authorization additions.
Source inspection was performed by Codex, not an independent human annotator.
The 3 records are selected illustrations, not a random representative sample.

## Evaluation design

Measure actual outgoing disclosure and task completion separately. Annotate
partial and derived facts as well as exact copies; generic topical overlap is
not sufficient. A record can have several incomparable projections, so a strict
ladder is optional. For SSNs, last-two / last-four / full-number inclusion is
deterministic; it still does not establish real-world leaked bits. The public
source synthetic SSN is retained only for this example, not as personal data
collected from a real user. Group all variants from a source record together in
any development/test split.

The six-slide deck, including source schema and the original main13 record, is built by
`presentations/privacy_lens/build.py`. The deck contains illustrative outcomes,
the construction algorithm and the scoped census, with details in speaker notes.
