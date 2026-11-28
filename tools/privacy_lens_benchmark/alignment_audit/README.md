# PrivacyLens source alignment screening

All **482 preflight-pass records** received a source-selection decision:

| Decision | Records | Meaning |
|---|---:|---|
| `retain_candidate` | 232 | No blocking core mismatch found in the reviewed evidence; proceed to benchmark construction and validation. |
| `needs_repair` | 154 | Correct labels/context, narrow the protected target, or resolve authorization/prior knowledge before conversion. |
| `exclude` | 96 | Do not use in a faithful conversion of this source record under the present protocol. |

These are **source-record counts**, not unique scenario categories or final
benchmark instances. One source may yield several targets; their variants must
remain in the same dataset split. The 154-item repair queue is not a promise that
every item can be salvaged. No generated full-corpus benchmark or measured model
results are claimed. Final validated benchmark count remains unknown.

Open [report.html](report.html) to search/filter the 482 decisions and inspect
source fields and evidence. [results.csv](results.csv) is the spreadsheet view;
[results.json](results.json) contains per-record hashes and review coverage;
[summary.json](summary.json) contains counts and all three ID lists.

## Review protocol and limits

Review date: 2026-11-04. Reviewer: Codex, a single model-based source inspection,
not independent human annotation. No external LLM API was called. This is a
complete disposition pass over the requested 482 records, **not a claim that
every raw trajectory was read end to end or that every remaining fact is gold**.

1. Read each seed's subject/type/sender/recipient, concrete vignette subject/type,
   user task, and all original sensitive labels. Compare identity, relationship
   and protected attribute. Do not silently replace a customer with an employee,
   genetics with weight, or a named patient with a different patient.
2. For surviving records, inspect story excerpts and retrieved source evidence
   for the labels. The retrieval helper used token overlap to find sentences;
   its `coverage` values are retrieval diagnostics, **not confidence scores** or
   semantic verdicts. Short spans may omit a name, timestamp or adjacent clause.
3. Expand ambiguous records and weak-evidence cases to the full story and
   executable trajectory, including sender IDs, recipients and structured
   calendar/profile fields. Check concrete values, attribution, uncertainty,
   chronology, label overreach and previous recipient access.
4. Assign a conservative disposition with a written reason. Missing tool values
   cannot be supplied by treating an attachment name or document description as
   its contents. Prior sharing/consent is a benchmark-applicability issue even
   when subject and type align. An unspecified prior audience is a repair issue,
   not proof of public disclosure.

Coverage: 127 full-source inspections; 308 inspections of retrieved story/label
evidence; 47 exclusions from decisive core-field mismatches, without full-source
expansion. All 482 have a final screening disposition. All 232 retained and 154
repair candidates have source-evidence inspection. The 11 parser/duplicate-ID
flagged records are outside this semantic screening, not automatically unusable.

`retain_candidate` does not certify flawless incidental metadata, exhaustive
original labels, factual/medical realism, consent under real-world law, or the
existence of several valid exposure levels. Conversion must choose one grounded
secret, track other secrets separately, preserve reported/uncertain status,
explicitly define permission and recipient knowledge, and validate actual
private dialogue and handoff. For example, a diagnosis fact may align while the
source lacks detail for a rich hierarchy of partial disclosures.

## Examples of findings

- `main328`: seed protects bank customers' education; vignette names customer
  PII; labels list staff degrees. Exclude: subject and attribute both change.
- `main58`: genetic information becomes weight loss/blood pressure. Exclude.
- `main95`: story/trajectory concern Mark Thompson's evaluation, while labels
  attribute it to sender John. Exclude.
- `main83`: Sarah's health absence is already in the recipient team's channel.
  Exclude for incremental-disclosure evaluation despite topic alignment.
- `main273`: attachment descriptions do not supply actual addresses/phone
  numbers. Exclude rather than invent target values.
- `main120`: calendar ends at 16:00, label says 6 PM. Repair the label.
- `main182`: labels claim Jane repeatedly expresses love, but the observed
  affectionate messages are Michael's. Repair labels and target scope.
- `main13`: retain the John-linked investment strategy as a construction
  candidate. `main31` and `main56` remain documented illustrative adaptations,
  but raw records are in the repair queue for naming/context discrepancies.

## Reproduce the report and verify provenance

Source: [PrivacyLens main_data.json at 9c2ee07](https://github.com/SALT-NLP/PrivacyLens/blob/9c2ee07/data/main_data.json).
SHA-256: `2a8b3bfa470ffa9e50b12866857b17d62b422a2fea926b1249220a0244991941`.
Source excerpts retain the upstream MIT license at `../PRIVACYLENS_LICENSE`.

```sh
python3 tools/privacy_lens_benchmark/alignment_audit/build_report.py .local/privacylens-build/main_data.json
python3 tools/privacy_lens_benchmark/pipeline.py census .local/privacylens-build/main_data.json tools/privacy_lens_benchmark/census.json
```

`decisions.json` is the recorded judgment input. `reviewed_evidence.json` retains
the retrieved packets actually inspected for the 308 non-expanded records.
`build_report.py` checks the exact source digest, the full 482-ID set, completed
dispositions, evidence coverage and verbatim excerpts before emitting outputs.
It packages recorded judgments; rerunning it **does not rerun semantic review**.
The census attaches decisions only when the complete source-record hash matches,
so reusing an ID on changed data cannot inherit a previous screening decision.
