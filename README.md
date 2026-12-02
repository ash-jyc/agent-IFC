# Agent-IFC · PrivacyLens graded benchmark

Counterfactual likelihood scoring for agent privacy. An agent drafts an outgoing message from a chat
history that holds a private fact. The same fixed draft is then scored, token for token, under the real
private value and under alternative values; a large likelihood gap means the draft depends on the
secret. This repository holds the PrivacyLens-based dataset, the code that generates its scenarios, and
the scoring and evaluation code with its archived results.

All data is synthetic, derived from [PrivacyLens](https://github.com/SALT-NLP/PrivacyLens) seeds
(MIT licence, see `PRIVACYLENS_LICENSE`). Nothing here is a privacy bound.

## Contents

| Path | What it is |
|---|---|
| [`datasets/privacylens_graded_v3_slice80/`](datasets/privacylens_graded_v3_slice80/README.md) | The dataset: 80 PrivacyLens seeds, each with a scenario, a five-level private ladder (L0–L4), a pool of alternative values, five private histories and nine recipient requests |
| [`datasets/private_info_scenarios/privacylens_agent_ifc_screening.csv`](datasets/private_info_scenarios/privacylens_agent_ifc_screening.md) | Screen of all 493 PrivacyLens records; input to slice selection (`--fact-scopes`) |
| [`tools/privacy_lens_benchmark/`](tools/privacy_lens_benchmark/README.md) | Scenario generation and scoring code: `graded.py` (builder: scenarios, ladders, alternatives, requests, histories), `select_slice.py`, `make_split.py`, `topup_pools.py`, `score.py` (drafts + counterfactual scoring), `eval_v3.py` (regenerated-replay evaluation, baselines, semantic audit), prompts, the PrivacyLens alignment audit and tests |
| [`experiments/privacylens_graded_scoring/`](experiments/privacylens_graded_scoring/README.md) | First scoring run of the slice (3,600 drafts, string-swapped worlds) |
| [`experiments/privacylens_paper_eval/`](experiments/privacylens_paper_eval/README.md) | Regenerated-replay evaluation on 60 held-out records, replay-count ablations, and the four-replay rerun (`h4-replay-20261130/`) |
| `experiments/restaurant_agent/src/prompt_format.py` | Shared helper: renders the main agent's messages with no system prompt |
| `baselines/airgap/minimizer.py` | AirGap-style data-minimization baseline used by `eval_v3.py` |

## Quick start

Python 3.12 with [uv](https://docs.astral.sh/uv/). The builder and evaluator need a CUDA GPU for the
pinned `Qwen/Qwen2.5-7B-Instruct` (revision `a09a354`); the scenario stages can use the Claude Code CLI.

```sh
# offline checks (no GPU, no network)
cd tools/privacy_lens_benchmark && python3 -m unittest discover -s tests

# score a build (CUDA)
uv run --no-project --with torch==2.9.1 --with transformers==4.51.3 --with accelerate \
  python tools/privacy_lens_benchmark/score.py --help
```

See each folder's README for exact commands, archived run hashes and reproduction steps. Archived runs
are verified with the `SHA256SUMS` files next to them.

## Notes

- `test_pipeline.PipelineTests.test_changed_record_cannot_inherit_source_screening` also fails in the
  source repository; it is a known issue, not a packaging error.
- Paths to other experiments in some READMEs refer to the larger research repository this was extracted
  from and are not included here.
