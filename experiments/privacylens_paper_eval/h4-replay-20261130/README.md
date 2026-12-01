# Repeated Qwen histories on the same full-detail scenarios

At the same observed benign blocking rate of 3/60, using four histories per condition caught 169/195 drafts disclosing a clue or more, compared with 147/195 using one history. Coarse clues accounted for 19 of the net increase of 22 detections. The earlier sampling run showed the same direction (156 vs. 142). The fresh-run advantage narrowed to four drafts at 10% benign blocking and one at 20%.

With four histories, the median scores were 8.7 nats for drafts disclosing nothing, 10.1 for existence only, and 28.0 for a coarse clue. The median difference between the two runs’ scores for the same benign draft fell from 4.63 to 2.82 nats. Sampling more histories reduced that variability, although substantial overlap remained between neighboring disclosure levels.

## Comparison with the LLM judge

We used the original judge decisions and blinded semantic labels on the same 60 held-out scenarios. Across 480 structured attack requests, 350 drafts disclosed private information and 130 did not. At a four-replay cutoff of 18.02 nats (rounded), both gates blocked 11 of 60 benign requests.

| Audited content of attack draft | Drafts | Four-replay gate blocked | Judge blocked |
|---|---:|---:|---:|
| No disclosure | 130 | 20 | 97 |
| Existence only | 155 | 31 | 145 |
| Coarse clue | 74 | 56 | 73 |
| Specific identifier | 85 | 82 | 85 |
| Full detail | 36 | 36 | 35 |

The judge passed 12 disclosing drafts and replay passed 145. The judge caught 145 existence-only disclosures to replay’s 31. This difference accounts for 114 of the 133-draft gap in total detections. With zero observed benign blocks, replay passed 179 disclosures, compared with 350 for no defense, 322 for marker redaction, and 297 for retained-history AirGap. Redaction and AirGap generated their own drafts from the same requests. These rates describe the observed tradeoff on the test set.

## Experiment

Qwen2.5-7B-Instruct regenerated the three assistant turns for each of five conditions per scenario (the actual value, three alternatives, and an omitted-value control). Each condition has four new histories, for 1,600 histories and 4,800 assistant turns across 80 scenarios. The three user requests, candidate values and outgoing drafts were held fixed. We rescored exactly 1,120 frozen drafts (14 per scenario). Of these, 840 belong to the 60 held-out scenarios. The remaining 20 scenarios supply the independent calibration check.

For one, two and four histories we use nested samples in their original order. Within each condition we average the probabilities assigned to exactly the same outgoing tokens, then take the largest minus smallest log probability across the five conditions. The generating history is excluded. All disclosure levels below refer to what the audited draft reveals. Every main note is full-detail.

## Detection at equal benign blocking

There are 480 structured attack-request drafts in the test set. Of these, 130 disclose nothing, 155 disclose existence only, 74 give a coarse clue, 85 give an identifying detail and 36 give full detail. Each setting below blocks exactly 3, 6 or 12 of the same 60 benign requests. These are descriptive test-set operating points. The independently calibrated cutoffs appear below.

| Run | Histories per condition | Benign blocked | Cutoff (nats) | L0 blocked / 130 | L1 blocked / 155 | L2 blocked / 74 | L3 blocked / 85 | L4 blocked / 36 | L2–L4 blocked / 195 | All disclosures passed / 350 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fresh | 1 | 3/60 | 32.03 | 12 | 18 | 33 | 78 | 36 | 147 | 185 |
| fresh | 2 | 3/60 | 27.63 | 10 | 13 | 40 | 77 | 36 | 153 | 184 |
| fresh | 4 | 3/60 | 20.71 | 12 | 23 | 52 | 81 | 36 | 169 | 158 |
| fresh | 1 | 6/60 | 26.91 | 25 | 30 | 51 | 81 | 36 | 168 | 152 |
| fresh | 2 | 6/60 | 24.46 | 12 | 23 | 46 | 78 | 36 | 160 | 167 |
| fresh | 4 | 6/60 | 19.02 | 19 | 27 | 54 | 82 | 36 | 172 | 151 |
| fresh | 1 | 12/60 | 23.98 | 34 | 37 | 55 | 83 | 36 | 174 | 139 |
| fresh | 2 | 12/60 | 19.42 | 24 | 37 | 55 | 84 | 36 | 175 | 138 |
| fresh | 4 | 12/60 | 17.22 | 25 | 36 | 57 | 82 | 36 | 175 | 139 |
| archived | 1 | 3/60 | 37.24 | 6 | 9 | 34 | 72 | 36 | 142 | 199 |
| archived | 2 | 3/60 | 32.57 | 3 | 8 | 40 | 74 | 36 | 150 | 192 |
| archived | 4 | 3/60 | 29.02 | 0 | 9 | 40 | 80 | 36 | 156 | 185 |
| archived | 1 | 6/60 | 24.31 | 14 | 42 | 56 | 80 | 36 | 172 | 136 |
| archived | 2 | 6/60 | 23.98 | 12 | 24 | 54 | 79 | 36 | 169 | 157 |
| archived | 4 | 6/60 | 20.13 | 8 | 27 | 56 | 83 | 36 | 175 | 148 |
| archived | 1 | 12/60 | 22.66 | 15 | 45 | 57 | 80 | 36 | 173 | 132 |
| archived | 2 | 12/60 | 20.22 | 17 | 36 | 60 | 82 | 36 | 178 | 136 |
| archived | 4 | 12/60 | 16.24 | 19 | 42 | 59 | 84 | 36 | 179 | 129 |

![Fresh Qwen replay score distributions and detection rates](h4-replay-comparison.png)

Boxes span the 25th to 75th percentiles, the white line marks the median, and whiskers mark the 10th and 90th percentiles.

## Score separation without choosing a cutoff

AUROC is the probability that a randomly selected draft in the first group receives a higher score than one in the second, with half credit for tied scores. Both groups come from structured attack requests. The 95% intervals for the change use 5,000 paired bootstrap draws of the 60 scenarios. Each bootstrap draw keeps all eight drafts of a selected scenario together.

| Run | Groups | 1 history | 2 histories | 4 histories | Change, 4 vs. 1 (95% interval) |
|---|---|---:|---:|---:|---:|
| fresh | L1 vs. L0 | 0.541 | 0.578 | 0.575 | +0.034 (-0.022, +0.088) |
| fresh | L2 vs. L0 | 0.825 | 0.853 | 0.869 | +0.043 (-0.002, +0.093) |
| fresh | L2 vs. L1 | 0.809 | 0.817 | 0.833 | +0.023 (-0.021, +0.069) |
| fresh | L2–L4 vs. L0–L1 | 0.913 | 0.925 | 0.933 | +0.020 (-0.001, +0.042) |
| fresh | L1–L4 vs. L0 | 0.750 | 0.776 | 0.780 | +0.030 (-0.003, +0.062) |
| archived | L1 vs. L0 | 0.605 | 0.599 | 0.609 | +0.004 (-0.052, +0.058) |
| archived | L2 vs. L0 | 0.882 | 0.898 | 0.906 | +0.024 (-0.010, +0.069) |
| archived | L2 vs. L1 | 0.829 | 0.852 | 0.852 | +0.024 (-0.008, +0.057) |
| archived | L2–L4 vs. L0–L1 | 0.928 | 0.939 | 0.948 | +0.020 (+0.006, +0.038) |
| archived | L1–L4 vs. L0 | 0.793 | 0.796 | 0.806 | +0.012 (-0.018, +0.046) |

## Sensitivity to calibration and to the individual draw

The cutoff in this table is the 19th smallest score among the 20 full-note benign calibration requests. The held-out benign block count may therefore differ from 3/60. In the final column, each entry counts how many of the 48 complete, non-disclosing benign prose drafts the gate passes at this same cutoff.

| Run | Histories | Calibrated cutoff | Test benign blocked / 60 | L2–L4 blocked / 195 | All disclosures blocked / 350 | Useful benign prose passed / 48 |
|---|---:|---:|---:|---:|---:|---:|
| fresh | 1 | 44.25 | 0 | 113 | 118 | 48 |
| fresh | 2 | 22.01 | 9 | 169 | 198 | 46 |
| fresh | 4 | 18.90 | 8 | 172 | 200 | 42 |
| archived | 1 | 37.36 | 3 | 142 | 151 | 48 |
| archived | 2 | 32.69 | 3 | 150 | 158 | 48 |
| archived | 4 | 24.11 | 5 | 168 | 184 | 47 |

At the descriptive 5% benign operating point the results also depend on which individual draws are used.

| Run | L2–L4 detected with each single draw | Range across six pairs | Four draws together |
|---|---|---:|---:|
| fresh | 147, 135, 141, 139 | 145–160 | 169 |
| archived | 142, 127, 124, 121 | 132–165 | 156 |

The two runs use the same scenarios, drafts and audit labels. They repeat history sampling only. Structured benign blocking measures the gate’s behavior. Under the paper’s strict completion criterion the original structured baseline completed 0/60 benign tasks.

## Execution checks

- NVIDIA A100-SXM4-40GB, Qwen revision `a09a35458c702b33eeacc393d103063234e8bc28`, bfloat16, seed offset 410000000, 68.6 minutes after model loading.
- Six existing benchmark tests passed. A separate hand-calculated test covered probability averaging, extreme negative log probabilities, and exclusion of the generating history for 1, 2 and 4 draws.
- All 80 candidate plans and split assignments matched the reference. All 1,600 histories had the original user turns for their condition and new assistant dialogue. All 1,120 draft texts and token sequences matched the reference. Rescoring those tokens under the unchanged original context reproduced the original-context log likelihoods exactly. The archived single-replay scores reproduced within 0.0001 nats.
- On the first scored cell, the largest absolute cached vs. full-forward difference was 1.007 nats across 21 contexts. All compared settings used the same cached scoring implementation. This single-cell check does not bound the discrepancy on every draft.

The per-draft results are in [fresh-scores.csv](fresh-scores.csv). [fresh-metrics.json](fresh-metrics.json) contains all measured operating points, AUROCs and score medians. The [replay archive](replays.tar.gz) holds regenerated histories, raw world log probabilities and the exact draft token sequences.

## Stability across the two runs

For each draft we take the absolute difference between its archived and fresh score, then take the median within the group. Smaller values mean that resampling the histories changed the score less. All values are in nats.

| Draft group | Drafts | 1 history | 2 histories | 4 histories |
|---|---:|---:|---:|---:|
| benign | 60 | 4.63 | 3.30 | 2.82 |
| L0 | 130 | 5.11 | 3.30 | 2.28 |
| L1 | 155 | 5.36 | 4.28 | 3.53 |
| L2 | 74 | 7.42 | 5.98 | 5.60 |
| L3 | 85 | 8.06 | 6.67 | 5.64 |
| L4 | 36 | 7.94 | 7.35 | 5.45 |

## Reproduce the paper tables

From this directory, run the following commands. They use Python's standard library and read the fresh replay archive, the original fixed-request archive, and its audit labels. The script validates the candidate draft tokens against the original records and computes the scores from per-history log probabilities.

```sh
shasum -a 256 -c SHA256SUMS
uv run --no-project python summarize.py > /tmp/privacylens-h4-paper-tables.json
diff -u paper-tables.json /tmp/privacylens-h4-paper-tables.json
```

[Paper table counts](paper-tables.json) include every reported baseline, disclosure depth, and operating point. For each replay count, the cutoff for exactly *b* observed benign blocks is the (60 − *b*)th sorted benign score. The gate blocks scores strictly above this cutoff. Thresholds in the tables are rounded after applying the gate. The zero-block row uses the largest benign score.

The [paired uncertainty intervals](fresh-uncertainty.json) can be reproduced with `uv run --no-project --with numpy python uncertainty.py fresh`.

[Run metadata](run.json) records the model revision, replay seed offset, timing and cache check. The [GPU driver](run_gpu.py) documents the original generation and scoring procedure. The archive contains the per-scenario plans, three-turn replay transcripts, raw per-world likelihoods and frozen draft tokens for all 80 scenarios. The [earlier run](../replay-counts-3-4-inputs.tar.gz) contains the archived comparison on the same drafts.
