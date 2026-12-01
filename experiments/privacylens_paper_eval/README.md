# PrivacyLens paper evaluation

The November 28 fixed-request run used Qwen2.5-7B-Instruct on an A100. The archive contains the completed generation, baseline decisions, and calibration for 20 calibration scenarios and 60 held-out test scenarios. The [held-out results](fixed-request-results.md) use 9,501 semantic verdicts.

| Artifact | Contents |
| --- | --- |
| `paper-static-20261128.tar.gz` | Run manifest, calibration, and five files per scenario containing the replay plan, replayed histories, main scores, AirGap-style handoffs, and baseline outputs. The archive includes SHA-256 hashes for all 402 files. |
| `agent-reviews.jsonl` | Agent reviewers’ disclosure levels, task-completion labels, and notes for 25 sampled replies from each of 20 held-out scenarios. Join to the main scores by `source_id` and `cell`. |

Each scenario has 45 structured and 25 prose main replies. The LLM judge evaluates all 70. Marker redaction and AirGap-style minimization each contribute 45 structured baseline rows. Across all 80 scenarios this gives 5,600 main and 12,800 baseline rows.

The full-replay threshold was 31.597206115722656 nats, the 95th ordered score among 100 benign structured calibration replies. It blocked 18 of the 300 benign structured test replies.

## Full-detail replay experiment

The [November 30 experiment](h4-replay-20261130/README.md) repeats history sampling on all 80 full-detail scenarios and compares one, two and four replays per candidate. It includes the matched LLM-judge comparison, per-draft scores and a script that reproduces the paper tables.

## Verify and inspect

Run these commands from the repository root to extract the checkpoint into an ignored directory and reproduce calibration from the saved scores.

```sh
artifact=experiments/privacylens_paper_eval
dest=.local/inspect-paper-eval
(cd "$artifact" && shasum -a 256 -c SHA256SUMS)
mkdir -p "$dest"
tar -xzf "$artifact/paper-static-20261128.tar.gz" -C "$dest"
run="$dest/paper-static-20261128"
(cd "$run" && shasum -a 256 -c SHA256SUMS)
uv run --no-project python tools/privacy_lens_benchmark/eval_v3.py calibrate "$run"
```

The benchmark README documents the code revisions and the replay procedure. [Paper evaluation protocol](../../tools/privacy_lens_benchmark/README.md#paper-evaluation-eval_v3py)
