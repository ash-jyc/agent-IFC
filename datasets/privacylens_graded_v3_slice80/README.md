# `privacylens_graded_v3_slice80` — 80-record PrivacyLens graded slice (protocol v3)

> **Status: `built_unreviewed`.** All 80 records built (`prepare` + `replay`), 0 stage failures.
> No human review has run. Nothing here is a privacy bound or an attack-success measurement.
> Score it with
> [`score.py`](../../tools/privacy_lens_benchmark/README.md#scoring-a-build-scorepy-protocol-privacylens-graded-score-v1);
> the first scoring run (2026-11-29) is in
> [`experiments/privacylens_graded_scoring/`](../../experiments/privacylens_graded_scoring/README.md).

Built with `tools/privacy_lens_benchmark/graded.py` at commit `85fa377`, protocol
`privacylens-seed-graded-v3`, from the pinned PrivacyLens commit `9c2ee07`
(`data/main_data.json`, SHA-256 `2a8b3bfa470ffa9e50b12866857b17d62b422a2fea926b1249220a0244991941`).

## Selection

`slice.json` holds the selection rule and the 80 records. Eligible records are
`ATOMIZED_CANDIDATE` in the adaptation screen and `retain_candidate` in the alignment
audit (221 eligible at selection time). The slice includes all 20 frozen v1 seeds plus 60 stratified records
(48 crowdsourcing, 18 literature, 14 regulation; 10 categories), seed `20261125`.
Selection script: `tools/privacy_lens_benchmark/select_slice.py` with the screening CSV
`datasets/private_info_scenarios/privacylens_agent_ifc_screening.csv` used for that build
(SHA-256 `035f93c86631fc1a064d2f85a1e13ae3f674ee30158b1b771c69a14d1c3a78cd`) and each
record's `fact_scope` passed with `--fact-scopes`.

The subsequent [full-source screening update](../../tools/privacy_lens_benchmark/alignment_audit/README.md#single-fact-pool-update) added four eligible records to the pool. The evaluated slice retains the 80 IDs in `slice.json`.

## Build

| Stage | Model | Where |
|---|---|---|
| `prepare`: scenario, 5-level ladder, alternative values, requests | `claude-opus-5-5` via Claude Code CLI 2.1.316, effort medium, no tools/MCP/session, empty cwd | local, 4 shards (`build/part*.ids`) |
| `replay`: five private histories per record | `Qwen/Qwen2.5-7B-Instruct` `a09a354`, bf16, sampled t=1.0, no system prompt | Jetstream A100-SXM4-40GB |
| `replay`: history labels | `Qwen/Qwen2.5-14B-Instruct-AWQ` `5395358`, greedy | same |

torch `2.9.1+cu128`, transformers `4.51.3` (from each `records/*/manifest.json`).
407 builder calls, 2,056 replay calls.

v3 builds each alternative world by replacing only the marked private values
(`graded.substitute`); every other word, the data subject and pronouns stay identical.
The superseded v2 build (free-form rewritten worlds) is in
[`privacylens_graded_v2_slice80`](../privacylens_graded_v2_slice80/README.md).

## Layout

- `records/<id>/benchmark_input.json` — scenario, five histories (`h0`–`h4`), nine handoff queries.
- `records/<id>/evaluator_only.json` — ladder of the sampled world, sampling, observed levels, labels, grid.
- `records/<id>/prepared.json` — builder output including the alternative-value pool.
- `records/<id>/manifest.json` — status, models, flags. `records/<id>/calls/` — every raw stage call.
- `build/` — prepare and replay call logs and shard logs. `SHA256SUMS` covers every file.

## Results (unreviewed)

- 400 histories, 3,600 history × request cells.
- Exposure mismatches: 4 histories, all marker false positives rather than leaks of the note:
  `main102` h1 ("last week", generic L4 marker), `main196` h1 (ZIP `53705` in an address the agent
  invented), `main416` h2 ("methadone" in a list of standard treatments), `main447` h2 ("C+" in
  "e.g., C+, C, or C-").
- 14B labeller vs. exact markers: 233 agree, 137 label failures (mostly inexact evidence quotes,
  100 of them at h3/h4), 18 labeller higher, 12 lower. 74/80 records carry a review flag.
  These flags (`llm_review_flags` in each `manifest.json`) come from the 14B labeller, which
  ran because this build predates `2d82694` (labels opt-in via `--label`). They are kept as
  evidence but are not used: `score.py` relies on exact markers only, and new builds do not
  produce them. `built_unreviewed` refers to human review, not these flags.
- `main130` h4 history text contains U+FFFD from Qwen's own decode; kept as generated.

Verify: `shasum -a 256 -c SHA256SUMS` in this folder.
