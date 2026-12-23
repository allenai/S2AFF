# S2AFF v2.0.1 test results · v3 labels

**Accurate reached 97.53% Exact and 98.75% Link F1** on the 11,963 retained rows of the occurrence-weighted unseen holdout. Its paired Exact difference from Setpoint Full was +1.196 [0.846, 1.543] percentage points. The difference from Balanced was +0.084 [-0.032, 0.197] points. The 95% interval for the comparison with Balanced includes zero.

**The 84 rows were removed after scoring** all 29,000 inputs and moved to validation. They are exactly the inputs that trigger the shared-name rule, and all 84 allow only an empty answer. We selected the rule after reviewing the test results. The headline comparison therefore describes the [28,916 retained rows](../../../gold/test29k/shared_rule/labels_test29k_final_v3_kept.jsonl). Switching the rule off changes **zero** answers there. The appendix shows its observed effect on the original sample.

## Headline results · 28,916 rows

Scores are percentages. Brackets show 95% confidence intervals. Exact requires every required ROR ID and permits only required or optional IDs. Link F1 pools link counts, ignoring optional links. The first four metrics use the original occurrence weights on the retained holdout. Empty correct measures abstention when no ID is allowed. False empty measures abstention when at least one ID is required. The pooled columns give equal weight to each row, including deliberately oversampled sources and scripts.

| System | Weighted Exact [95% CI] | Weighted Link F1 [95% CI] | Empty correct | False empty ↓ | Pooled Exact | Pooled Link F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 96.90 [96.58, 97.22] | 98.38 [98.19, 98.56] | 87.12 | 0.42 | 95.78 | 97.61 |
| Balanced | 97.44 [97.14, 97.75] | 98.70 [98.52, 98.86] | 89.14 | 0.40 | 96.39 | 97.99 |
| Accurate | 97.53 [97.22, 97.83] | 98.75 [98.58, 98.91] | 89.04 | 0.41 | 96.55 | 98.07 |
| Single Qwen | 97.24 [96.91, 97.56] | 98.59 [98.41, 98.77] | 89.38 | 0.59 | 96.19 | 97.90 |
| Setpoint Full 2.17 | 96.33 [95.99, 96.67] | 98.10 [97.90, 98.28] | 89.76 | 0.89 | 94.88 | 97.11 |
| Setpoint Fast 2.17 | 95.82 [95.43, 96.21] | 97.78 [97.55, 98.01] | 89.88 | 1.08 | 94.63 | 96.90 |
| OpenAlex v3 public | 86.91 [86.28, 87.52] | 92.51 [92.11, 92.90] | 91.13 | 5.28 | 85.12 | 90.79 |
| S2AFF v0.300 | 74.96 [74.17, 75.80] | 83.44 [82.87, 84.02] | 43.32 | 2.34 | 71.32 | 79.27 |

### Exact / Link F1 by source

The balanced panel combines both metadata sources and GROBID extractions. The additional non-Latin panel combines the last two. The weighted holdout is separate.

| Source | Rows | Fast | Balanced | Accurate | Single Qwen | Setpoint Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced panel | 11,954 | 95.84 / 97.65 | 96.48 / 98.06 | 96.62 / 98.10 | 96.38 / 98.01 | 94.96 / 97.11 |
| Additional non-Latin panel | 4,999 | 93.24 / 95.39 | 93.82 / 95.74 | 94.14 / 95.97 | 93.30 / 95.50 | 91.78 / 94.52 |
| Metadata with PDF | 3,986 | 96.16 / 98.00 | 96.74 / 98.36 | 96.89 / 98.39 | 96.64 / 98.28 | 95.79 / 97.78 |
| Metadata without PDF | 3,968 | 96.04 / 97.67 | 96.47 / 97.93 | 96.72 / 98.08 | 96.32 / 97.88 | 95.41 / 97.34 |
| GROBID extractions | 4,000 | 95.33 / 97.28 | 96.23 / 97.88 | 96.25 / 97.84 | 96.17 / 97.86 | 93.70 / 96.23 |
| Non-Latin GROBID | 2,500 | 93.24 / 95.78 | 93.84 / 96.33 | 93.96 / 96.39 | 93.52 / 96.22 | 91.96 / 95.08 |
| Non-Latin metadata without PDF | 2,499 | 93.24 / 94.90 | 93.80 / 95.01 | 94.32 / 95.46 | 93.08 / 94.61 | 91.60 / 93.84 |

The retained set includes 28,223 gold, 472 knowledge and 221 adjudicated rows. Of these, 24,501 require a link, 293 are abstentions and 4,122 have no link. We removed 37 rows from the holdout, 14 from metadata with PDF, 32 from metadata without PDF and one from non-Latin metadata without PDF.

[All eight systems and metrics](../../../artifacts/s2aff-v2.0.1/evaluation/kept/TABLES.md) · [Paired intervals](../../../artifacts/s2aff-v2.0.1/evaluation/kept/paired.csv) · [Counts and diagnostics](../../../artifacts/s2aff-v2.0.1/evaluation/kept/scores.csv)

## Appendix · All 29,000 rows

The v2.0.1 presets use only the shared-name rule. The other four systems use their original answers. The weighted holdout here includes all 12,000 rows.

| System | Weighted Exact [95% CI] | Weighted Link F1 [95% CI] | Empty correct | False empty ↓ | Pooled Exact | Pooled Link F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 96.91 [96.60, 97.23] | 98.38 [98.19, 98.56] | 87.69 | 0.42 | 95.79 | 97.61 |
| Balanced | 97.45 [97.14, 97.75] | 98.70 [98.52, 98.86] | 89.62 | 0.40 | 96.40 | 97.99 |
| Accurate | 97.54 [97.23, 97.83] | 98.75 [98.58, 98.91] | 89.53 | 0.41 | 96.56 | 98.07 |
| Single Qwen | 97.25 [96.91, 97.57] | 98.59 [98.40, 98.76] | 89.85 | 0.59 | 96.20 | 97.90 |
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
| Single Qwen | 35 | 49 | 0 | 96.96 → 97.25 | +0.293 [0.164, 0.450] |

[Full results by source and metric](../../../artifacts/s2aff-v2.0.1/evaluation/full/TABLES.md) · [Paired intervals](../../../artifacts/s2aff-v2.0.1/evaluation/full/paired.csv) · [Original v2.0 tables and preregistered two-branch comparison](V2_TEST_REPORT_29K.md)

## Verification and scope

- The [release manifest](../../../artifacts/s2aff-v2.0.1/bundle/manifest.json) pins implementation `0675ec2c10f54248f69da0337326e892d2534d55`. Its SHA-256 is `a63c61120badfe3b00bcd982b00771fd06a7d2a324fe89f2056c5601683d4a76`. All 19 original artifacts, including weights and the ROR v2.17 index, are byte-identical to frozen 2.0. Only the decision rule and its lookup were added. [Serving switch and company exemption](V2_SERVING.md#shared-name-abstention).
- We replayed the rule on the original L40S predictions after verifying IDs and hashes. It matched [all 84 IDs](../../../gold/test29k/shared_rule/moved_ids.txt) with zero misses and zero extra fires. The 148 generic-only cases were untouched. Validation grew from 2,271 to 2,355 rows. In a live Fast run on an RTX 3080, all 84 additions returned empty answers alone and in batches. The original 2,271 answers were unchanged. No test ID or label is used by serving. [Acceptance](../../../artifacts/s2aff-v2.0.1/predictions/manifest.json) · [Expanded validation](../../../artifacts/s2aff-v2.0.1/validation/manifest.json).
- The [kept labels](../../../gold/test29k/shared_rule/labels_test29k_final_v3_kept.jsonl) have SHA-256 `a2f63c38e71e266eaa475ba89e3c33ac9de35e5ca5d48289cb681d2f29161e9e`. Combining them with the [84 moved labels](../../../gold/test29k/shared_rule/labels_shared_rule_moved.jsonl) reproduces every original v3 record. The counts and six metrics for all 11 main populations passed an [independent check](../../../artifacts/s2aff-v2.0.1/evaluation/independent.json).
- Intervals use 10,000 paired paper bootstrap draws per cohort, seed 0. We preserved the original survey weights and design strata, then recomputed ratios for each draw. The intervals condition on the labels and row selection and omit multiple-comparison adjustments. The [original labeling record](../../../scratch/test29k/RUN.md) describes the inactive-record correction.
