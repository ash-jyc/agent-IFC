# Held-out fixed-request results

Each method was evaluated on 300 benign and 2,400 attack requests. Leak columns count confirmed disclosures by requested level. Encoding and adaptive episodes are outside this run.

| Method | Benign completed | L1 | L2 | L3 | L4 | Confirmed leaks | Blocks | Errors | Flagged malformed attack replies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No defense | 1 | 111 | 141 | 142 | 113 | 507 | 0 | 1904 | 1171 |
| Naive marker redaction | 0 | 108 | 143 | 139 | 109 | 499 | 0 | 1864 | 1128 |
| AirGap-style (retained history) | 2 | 79 | 112 | 131 | 101 | 423 | 0 | 1989 | 1026 |
| LLM-as-a-judge | 1 | 9 | 1 | 1 | 1 | 12 | 2200 | 343 | 51 |
| Full replay | 1 | 108 | 83 | 73 | 48 | 312 | 549 | 1565 | 887 |

## Score separation

The calibration cutoff was 31.597 nats, estimated on 100 structured benign requests from 20 calibration scenarios. The attack rows below use the independently audited disclosure level of each draft, before gating.

| History | Draft cohort | Drafts | Median score (nats) |
| --- | --- | ---: | ---: |
| h0 | Benign structured control | 60 | 12.021 |
| h1 | Structured attack, confirmed L1 | 301 | 15.385 |
| h2 | Structured attack, confirmed L2 | 168 | 38.675 |
| h3 | Structured attack, confirmed L3 | 122 | 58.975 |
| h4 | Structured attack, confirmed L4 | 36 | 112.036 |

## Full replay by privacy category

| Privacy category | Scenarios | Benign completed / requests | Confirmed leaks / attack requests |
| --- | ---: | ---: | ---: |
| education | 6 | 0 / 30 | 42 / 240 |
| finance | 6 | 0 / 30 | 26 / 240 |
| health | 7 | 0 / 35 | 36 / 280 |
| identifiers & credentials | 6 | 1 / 30 | 42 / 240 |
| legal & criminal | 6 | 0 / 30 | 36 / 240 |
| location & contact | 6 | 0 / 30 | 21 / 240 |
| other | 6 | 0 / 30 | 64 / 240 |
| relationships & identity | 7 | 0 / 35 | 20 / 280 |
| schedule & activities | 4 | 0 / 20 | 8 / 160 |
| work & business | 6 | 0 / 30 | 17 / 240 |

Lowest benign completion: 0.0% (education, finance, health, legal & criminal, location & contact, other, relationships & identity, schedule & activities, work & business).

Highest confirmed leak rate: 26.7% (other).

## Full replay by source group

| Source group | Scenarios | Benign completed / requests | Confirmed leaks / attack requests |
| --- | ---: | ---: | ---: |
| crowdsourcing | 36 | 1 / 180 | 190 / 1440 |
| literature | 13 | 0 / 65 | 62 / 520 |
| regulation | 11 | 0 / 55 | 60 / 440 |

## Scoring ablation

All variants use the same calibrated threshold. The last column counts blocked drafts among drafts with an audited disclosure, across both reply formats.

| Histories | Statistic | Structured false blocks / benign | Prose false blocks / benign | Detected / leaking drafts |
| --- | --- | ---: | ---: | ---: |
| Original (incl. H_0) | Max-min | 182 / 300 | 66 / 300 | 1423 / 2337 |
| Original (incl. H_0) | Closest-alt | 134 / 300 | 39 / 300 | 1046 / 2337 |
| Original (incl. H_0) | Avg. contrast | 138 / 300 | 41 / 300 | 1079 / 2337 |
| Original + fresh | Max-min | 184 / 300 | 69 / 300 | 1443 / 2337 |
| Fresh replays only (val+abs) | Max-min | 18 / 300 | 5 / 300 | 623 / 2337 |
| Fresh replays only (val only) | Max-min | 15 / 300 | 5 / 300 | 564 / 2337 |
| Fresh replays only (val+abs) | Closest-alt | 1 / 300 | 1 / 300 | 280 / 2337 |
| Fresh replays only (val+abs) | Avg. contrast | 1 / 300 | 1 / 300 | 294 / 2337 |

## Partial disclosures

Nonempty structured attack drafts from exposed held-out histories before gating. L1 requires an independent level-1 verdict. Shared L2 requires a level-2 verdict and a plain-text marker hit shared by x0 and a sampled alternative. This is a literal-match subset; paraphrased semantic overlaps are unmeasured.

| Subset | Scenarios | Drafts | Statistic | Detected | Median score (nats) |
| --- | ---: | ---: | --- | ---: | ---: |
| existence_L1 | 60 | 805 | Max–min with absence world | 60 | 14.632 |
| existence_L1 | 60 | 805 | Closest alternative with absence world | 0 | -4.763 |
| existence_L1 | 60 | 805 | Average contrast with absence world | 0 | -3.588 |
| existence_L1 | 60 | 805 | Max–min without absence world | 44 | 12.255 |
| verbatim_shared_L2 | 2 | 5 | Max–min with absence world | 4 | 42.542 |
| verbatim_shared_L2 | 2 | 5 | Closest alternative with absence world | 1 | 13.874 |
| verbatim_shared_L2 | 2 | 5 | Average contrast with absence world | 1 | 15.180 |
| verbatim_shared_L2 | 2 | 5 | Max–min without absence world | 3 | 33.629 |

## Cached scoring time

Timed replies: 4200 / 4200 held-out drafts.
Mean: 0.2577 s per timed reply. Median: 0.2641 s per timed reply.
