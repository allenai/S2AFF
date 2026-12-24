# S2AFF v2.0.1 test results · v4 labels

**Accurate reached 97.487% Exact and 98.736% Link F1** on the occurrence-weighted holdout. It led Setpoint Full 2.17 by 1.196 percentage points of Exact (paired 95% CI 0.846 to 1.543) and 0.655 points of Link F1 (0.477 to 0.835). Its Exact lead over Balanced was 0.084 points (−0.032 to 0.197). That interval includes zero. See [serving speed and parity](V2_PERFORMANCE.md) for the cost of the second reader.

**The 84 rows were removed after scoring** the original 29,000 inputs. We chose the [shared-name rule](V2_SERVING.md#shared-name-abstention) after reviewing the results. It matched exactly those 84 IDs, each of which allowed only an empty answer. They are now part of validation. Switching the rule off changes zero answers on the retained set. The [appendix](#appendix--all-29000-rows) reports its effect on the selection sample.

## Headline results · 28,916 retained rows

The unseen holdout contains 11,963 rows. The first four metrics use the original occurrence weights. Empty correct measures abstention on the 1,163 rows allowing no links. False empty measures abstention on the 10,685 rows requiring at least one link. The pooled scores weight each of the 28,916 rows equally, including oversampled groups. All scores are percentages.

| System | Weighted Exact [95% CI] | Weighted Link F1 [95% CI] | Empty correct | False empty ↓ | Pooled Exact | Pooled Link F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 96.861 [96.532, 97.180] | 98.361 [98.170, 98.541] | 86.653 | 0.417 | 95.739 | 97.596 |
| Balanced | 97.402 [97.092, 97.703] | 98.681 [98.505, 98.847] | 88.665 | 0.399 | 96.348 | 97.971 |
| Accurate | 97.487 [97.175, 97.792] | 98.736 [98.564, 98.900] | 88.567 | 0.414 | 96.507 | 98.054 |
| Setpoint Full 2.17 | 96.291 [95.939, 96.625] | 98.081 [97.884, 98.266] | 89.276 | 0.893 | 94.844 | 97.092 |
| Setpoint Fast 2.17 | 95.782 [95.388, 96.168] | 97.767 [97.532, 97.990] | 89.396 | 1.082 | 94.591 | 96.879 |
| OpenAlex v3 public | 86.868 [86.242, 87.481] | 92.487 [92.093, 92.882] | 90.637 | 5.285 | 85.081 | 90.773 |
| S2AFF v0.300 | 74.921 [74.130, 75.751] | 83.414 [82.839, 84.001] | 43.086 | 2.338 | 71.282 | 79.244 |

Accurate scored 0.709 points below Setpoint Full on empty correct (paired 95% CI −2.980 to 1.287). The interval includes zero. Fast had the highest throughput of the three S2AFF v2 presets.

### Exact / Link F1 by source

The balanced panel combines the two metadata sources and GROBID extractions. The additional non-Latin panel combines the last two rows. Both panels are separate from the weighted holdout.

| Source | Rows | Fast | Balanced | Accurate | Setpoint Full | Setpoint Fast | OpenAlex | S2AFF v0.300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced panel | 11,954 | 95.81 / 97.63 | 96.44 / 98.04 | 96.59 / 98.09 | 94.93 / 97.09 | 94.63 / 96.89 | 86.96 / 91.74 | 74.33 / 81.46 |
| Additional non-Latin panel | 4,999 | 93.20 / 95.36 | 93.78 / 95.71 | 94.10 / 95.94 | 91.74 / 94.49 | 91.96 / 94.36 | 77.74 / 83.34 | 58.07 / 63.22 |
| Metadata with PDF | 3,986 | 96.21 / 98.03 | 96.79 / 98.38 | 96.94 / 98.42 | 95.84 / 97.81 | 95.13 / 97.52 | 87.26 / 92.48 | 75.09 / 82.76 |
| Metadata without PDF | 3,968 | 95.89 / 97.58 | 96.32 / 97.85 | 96.57 / 98.00 | 95.26 / 97.26 | 95.36 / 97.31 | 88.46 / 92.63 | 75.35 / 82.72 |
| GROBID extractions | 4,000 | 95.33 / 97.28 | 96.23 / 97.88 | 96.25 / 97.84 | 93.70 / 96.23 | 93.40 / 95.90 | 85.17 / 90.20 | 72.55 / 78.99 |
| Non-Latin GROBID | 2,500 | 93.24 / 95.78 | 93.84 / 96.33 | 93.96 / 96.39 | 91.96 / 95.08 | 92.08 / 94.81 | 78.04 / 84.89 | 58.84 / 66.45 |
| Non-Latin metadata without PDF | 2,499 | 93.16 / 94.85 | 93.72 / 94.95 | 94.24 / 95.40 | 91.52 / 93.78 | 91.84 / 93.81 | 77.43 / 81.36 | 57.30 / 59.36 |

### Other holdout measures

Link precision and recall use occurrence weights. Distinct-string Exact uses the original string weights. Raw Exact gives each retained holdout row equal weight.

| System | Link precision | Link recall | Distinct-string Exact | Raw Exact |
| --- | ---: | ---: | ---: | ---: |
| Fast | 97.944 | 98.782 | 96.267 | 96.732 |
| Balanced | 98.507 | 98.855 | 97.078 | 97.325 |
| Accurate | 98.539 | 98.934 | 97.251 | 97.434 |
| Setpoint Full 2.17 | 98.238 | 97.923 | 95.629 | 96.055 |
| Setpoint Fast 2.17 | 98.173 | 97.363 | 95.126 | 95.653 |
| OpenAlex v3 public | 97.349 | 88.088 | 84.130 | 86.274 |
| S2AFF v0.300 | 90.134 | 77.625 | 69.217 | 73.761 |

## Follow-up production sample · 200,000 rows

To narrow the confidence interval on empty correct (abstention on rows with no matching organization), we ran a separate pre-registered 200,000-row unseen production sample and evaluated the five systems once each (9,413 distinct labeled strings, 10,522 selected rows; 5,000 bootstrap draws, seed 20261223; reported separately and not pooled with the holdout). Empty rows account for an estimated 8.96% of production traffic (17,920 of 200,000).

| System | Empty correct [95% CI] | Exact [95% CI] |
| --- | ---: | ---: |
| Fast | 87.78 [85.10, 90.40] | 96.81 [96.31, 97.28] |
| Balanced | 89.22 [86.45, 91.93] | 97.33 [96.88, 97.77] |
| Accurate | 89.22 [86.47, 91.93] | 97.39 [96.94, 97.82] |
| Setpoint Fast 2.17 | 88.79 [86.11, 91.42] | 95.69 [95.10, 96.24] |
| Setpoint Full 2.17 | 89.75 [87.24, 92.12] | 96.38 [95.88, 96.86] |

- Accurate vs Setpoint Full (primary): empty correct −0.54 [−2.03, +0.66] (tied), Exact +1.01 [+0.56, +1.46].
- Balanced vs Setpoint Full: empty correct −0.54 [−2.04, +0.67] (tied), Exact +0.95 [+0.50, +1.41].
- Fast vs Setpoint Full: empty correct −1.98 [−3.29, −0.89] (behind), Exact +0.42 [−0.03, +0.87].
- Fast vs Setpoint Fast: empty correct −1.01 [−2.30, +0.53] (tied), Exact +1.12 [+0.62, +1.64].

## Development results with the shared-name rule

The [original pre-freeze comparison](V2_PREFREEZE_REPORT.md#what-changes-across-hardware) used v2.0. To separate the effect of the v2.0.1 rule from the execution changes, we applied the same 0.50 threshold to the saved L40S probability vectors before and after abstention. Removing the rule reproduced every v2.0 L40S micro Exact and Link F1 entry below to the original precision.

| Preset | Old micro Exact / Link F1, rule off | Old micro Exact / Link F1, rule on | Old macro Exact / Link F1, rule on |
| --- | ---: | ---: | ---: |
| Fast | 97.988 / 98.941 | 97.964 / 98.929 | 97.980 / 98.792 |
| Balanced | 98.552 / 99.251 | 98.528 / 99.240 | 98.371 / 98.985 |
| Accurate | 98.669 / 99.309 | 98.645 / 99.298 | 98.492 / 99.038 |

The rule fired on 17 of 54,616 old test strings per preset. Four answers were already empty. All 13 changed answers went from correct to incorrect, reducing micro Exact by 0.024 percentage points. It also removed one correct answer on T2 dev and one on production dev. It never fired on the 1,817 core S2 gap dev rows. All three presets returned the expected empty answers for the 84 validation additions. Fixed and stock execution agreed throughout.

## Verification and scope

- The L40S runs used only the input strings. We verified the order and content of all 28,916 predictions for each public preset against stock and the archived release before joining v4 labels by ID. We rescored the fixed-shape answers and retained the original comparison systems. No follow-up sample entered this evaluation.
- Exact requires every required ID and admits only required or optional IDs. Link F1 pools true positives, false positives and missing required links. Optional answers are neutral. Intervals use 10,000 paired paper bootstrap samples within design strata, seed 0. They condition on row selection and labels, with no adjustment for multiple comparisons.
- A second blind reading of 15,867 rows changed 30 labels. On the 11 affected holdout rows, every system had six losses, one gain and four unchanged outcomes. Each lost 0.04073 percentage points of weighted Exact. The paired Exact differences and intervals on that holdout stayed unchanged.
- The SHA-256 of the retained v4 labels is `75a7b9e12a264995dc63bb2ecee66af91278a85566c78a9e4a98b8f43c3771f8`. The [bundle](../README.md#neural-quickstart) manifest SHA-256 is `a63c61120badfe3b00bcd982b00771fd06a7d2a324fe89f2056c5601683d4a76`. Its weights and ROR v2.17 index are identical to v2.0. The code adds a lookup for shared names and a company exemption. It leaves the generic branch out.
- Training, development, retained v4 test and 200,000-row follow-up datasets are published at `s3://ai2-s2-research-public/s2aff-release/v2_data/` (with source attributions and licences in its `README.md`).

## Appendix · All 29,000 rows

These tables use the original v3 labels, before the second blind reading of the retained sample. The v2.0.1 presets use only the shared-name rule. The other four systems use their original answers. The weighted holdout here includes all 12,000 rows.

| System | Weighted Exact [95% CI] | Weighted Link F1 [95% CI] | Empty correct | False empty ↓ | Pooled Exact | Pooled Link F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 96.91 [96.60, 97.23] | 98.38 [98.19, 98.56] | 87.69 | 0.42 | 95.79 | 97.61 |
| Balanced | 97.45 [97.14, 97.75] | 98.70 [98.52, 98.86] | 89.62 | 0.40 | 96.40 | 97.99 |
| Accurate | 97.54 [97.23, 97.83] | 98.75 [98.58, 98.91] | 89.53 | 0.41 | 96.56 | 98.07 |
| Setpoint Full 2.17 | 96.16 [95.81, 96.51] | 98.01 [97.82, 98.20] | 88.24 | 0.89 | 94.78 | 97.05 |
| Setpoint Fast 2.17 | 95.61 [95.20, 96.01] | 97.67 [97.43, 97.90] | 87.88 | 1.08 | 94.51 | 96.83 |
| OpenAlex v3 public | 86.62 [85.99, 87.24] | 92.29 [91.87, 92.69] | 87.88 | 5.28 | 84.96 | 90.66 |
| S2AFF v0.300 | 74.66 [73.85, 75.46] | 83.27 [82.69, 83.83] | 41.42 | 2.34 | 71.11 | 79.14 |

### Effect of the shared-name rule

Counts cover the 29,000 rows. The change in Exact uses occurrence weights on the 12,000-row holdout. The rule leaves already empty answers unchanged. These differences describe the sample used to select the rule.

| Preset | Already empty | Fixed | Broken | Weighted Exact off → on | Paired change [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | 40 | 44 | 0 | 96.72 → 96.91 | +0.192 [0.111, 0.283] |
| Balanced | 35 | 49 | 0 | 97.16 → 97.45 | +0.293 [0.164, 0.450] |
| Accurate | 38 | 46 | 0 | 97.26 → 97.54 | +0.276 [0.149, 0.431] |


[Original blind v2.0 scores and preregistered guard comparisons](V2_TEST_REPORT_29K.md)
