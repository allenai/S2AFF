# S2AFF v2.0 on the blind S2 test set · v3 labels

**Accurate leads the eight frozen systems at 97.26% Exact and 98.62% Link F1** on the 12,000-row occurrence-weighted unseen holdout. Its Exact lead over Setpoint Full is 1.10 points (0.73 to 1.47). Fast leads Setpoint Full by 0.56 points (0.22 to 0.91). Accurate leads Balanced by 0.10 points (-0.02 to 0.22), with the paired 95% interval spanning zero.

The [blind correction](../../../scratch/test29k/RUN.md) restored 573 inactive ROR cards to the judge packets for 541 rows. It changed 448 required sets and 29 optional sets. On identical predictions, Accurate rose from 95.76% to 97.26% Exact. Setpoint Full rose from 94.68% to 96.16%. [All label effects](../scratch/astra_44/results_v3/label_impact.csv).

## Weighted unseen holdout

All scores are percentages. Exact requires every required ID and allows optional IDs. Link F1 pools weighted link counts and ignores optional links. Empty correct is conditional on no allowed IDs. False empty is conditional on at least one required link.

| System | Exact | Link F1 | Empty correct | False empty ↓ |
| --- | ---: | ---: | ---: | ---: |
| Fast | 96.72 | 98.29 | 85.63 | 0.42 |
| Balanced | 97.16 | 98.56 | 86.48 | 0.40 |
| Accurate | 97.26 | 98.62 | 86.56 | 0.41 |
| Single Qwen | 96.96 | 98.45 | 86.71 | 0.59 |
| Setpoint Full 2.17 | 96.16 | 98.01 | 88.24 | 0.89 |
| Setpoint Fast 2.17 | 95.61 | 97.67 | 87.88 | 1.08 |
| OpenAlex v3 public | 86.62 | 92.29 | 87.88 | 5.28 |
| S2AFF v0.300 | 74.66 | 83.27 | 41.42 | 2.34 |

## Exact by source

| Source | Rows | Fast | Balanced | Accurate | Setpoint Full |
| --- | ---: | ---: | ---: | ---: | ---: |
| Metadata with PDF | 4,000 | 95.950 | 96.550 | 96.675 | 95.600 |
| Metadata without PDF | 4,000 | 95.725 | 96.125 | 96.425 | 95.225 |
| GROBID extractions | 4,000 | 95.325 | 96.225 | 96.250 | 93.700 |
| Non-Latin GROBID | 2,500 | 93.240 | 93.840 | 93.960 | 91.960 |
| Non-Latin metadata without PDF | 2,500 | 93.200 | 93.760 | 94.280 | 91.600 |

Accurate reached 96.45% on the balanced panel and 94.12% on the additional non-Latin panel. Pooling all 29,000 rows gives 96.40% Exact and 97.99% Link F1. The deliberate source and script balance limits how well pooled scores represent traffic.

## Preregistered guard v3

The guard fired on 232 inputs. Scores and paired changes use the weighted holdout. Fixes and breaks count actual changes in Exact across all 29,000 rows.

| Preset | Frozen → guarded Exact | Change in points [95% CI] | Guarded F1 | Generic fixes / breaks | Shared fixes / breaks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | 96.72 → 97.03 | +0.307 [0.190, 0.435] | 98.43 | 31 / 8 | 44 / 0 |
| Balanced | 97.16 → 97.58 | +0.414 [0.258, 0.591] | 98.75 | 36 / 7 | 49 / 0 |
| Accurate | 97.26 → 97.67 | +0.406 [0.251, 0.583] | 98.81 | 37 / 7 | 46 / 0 |

Accurate fixed **83** and broke **7**. Empty correct rose from 86.56% to 91.28%. False empty rose from 0.41% to 0.45%. Strings seen at least 1,000 times accounted for 83% of the net gain. With distinct-string weights the change was −0.003 points (−0.040 to 0.037).

All eight distinct regressions came from the generic rule. Two inactive organizations explain the additional breaks shared across presets. A third affected Fast alone. The shared rule retained 46 fixes and zero observed breaks on Accurate. The [guard review](../scratch/astra_44/results_v3/GUARD_REVIEW.md) explains why this result depends on traffic mix.

## Verification and limits

All 29,000 [v3 labels](../../../gold/test29k/labels_test29k_final_v3.jsonl) matched the original IDs and strings. We verified 319,000 saved answers. Paired intervals use 10,000 paper bootstrap draws with fixed weights and diagnostic strata. They omit judge uncertainty and multiple-comparison adjustments. The separate workload replay retained 12,000 occurrences including 2,350 repeats. It measures input characteristics.

[Tables and methods](../scratch/astra_44/results_v3/TABLES.md) · [Paired intervals](../scratch/astra_44/results_v3/paired.csv) · [Guard effects](../scratch/astra_44/results_v3/guard_effects.csv) · [Workload](../scratch/astra_44/results_v3/workload.csv) · [Verification](../scratch/astra_44/results_v3/manifest.json)
