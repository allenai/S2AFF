# S2AFF v2.1.0 test results

**Accurate reached 97.822% weighted Exact and 98.879% weighted Link F1** on the unseen Semantic Scholar holdout. Balanced reached 97.590% weighted Exact at 457.9 affiliations/s. Fast processed 960.4 affiliations/s. See [latency, memory and parity](V2_PERFORMANCE.md) and [preset selection](../README.md#choosing-a-preset).

## Blind evaluation

All quality scores are percentages. The default engine uses native FP8 for Qwen on L40S. The last two rows show the same readers in forced FP16. Fast has no Qwen stage.

| System | Weighted Exact | Weighted Link F1 | Empty correct | Pooled Exact | GROBID Exact | Non-Latin Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S2AFF v2.1.0 Fast | 97.113 | 98.510 | 89.053 | 96.244 | 95.775 | 94.299 |
| S2AFF v2.1.0 Balanced | 97.590 | 98.755 | 89.552 | 96.905 | 96.575 | 95.399 |
| S2AFF v2.1.0 Accurate | 97.822 | 98.879 | 89.818 | 97.126 | 96.800 | 95.819 |
| Setpoint Fast 2.17 | 95.782 | 97.767 | 89.396 | 94.591 | 93.400 | 91.958 |
| Setpoint Full 2.17 | 96.291 | 98.081 | 89.276 | 94.844 | 93.700 | 91.738 |
| OpenAlex v3 | 86.868 | 92.487 | 90.637 | 85.081 | 85.175 | 77.736 |
| S2AFF v0.300 | 74.921 | 83.414 | 43.086 | 71.282 | 72.550 | 58.072 |
| Balanced (FP16) | 97.562 | 98.741 | 89.460 | 96.912 | — | 95.499 |
| Accurate (FP16) | 97.865 | 98.899 | 90.135 | 97.137 | — | 95.839 |

### What the metrics cover

Every system scored all 29,000 inputs. After the original scoring, 84 cases used to choose the [shared-name rule](V2_SERVING.md#shared-name-abstention) moved to validation. The retained v4 evaluation covers **28,916 rows**. Pooled Exact gives every retained row equal weight, so sources and scripts sampled more heavily contribute more to this metric than they do in production.

| Panel | Original | Retained | Sampling and weighting |
| --- | ---: | ---: | --- |
| Unseen holdout | 12,000 | 11,963 | Occurrence weights for the headline metrics |
| Balanced field and source panel | 12,000 | 11,954 | 3,986 metadata rows with PDF, 3,968 without PDF and 4,000 GROBID extractions |
| Additional non-Latin panel | 5,000 | 4,999 | 2,500 GROBID spans and 2,499 metadata rows without PDF, covering 18 writing-system groups |

The unseen holdout came from a 0.5% hash sample of the October 21, 2026 Semantic Scholar snapshot. The design mixed 90% occurrence mass and 10% uniform sampling over distinct keys, with floors for small fields and source/PDF combinations. Prior benchmark, training and development strings were excluded. The field and source panel sampled 19 fields plus unclassified papers. GROBID Exact uses the 4,000 extractions in that panel. Non-Latin Exact uses the separate 4,999-row panel. Overlap checks used normalized string keys, paper IDs and PDF hashes.

### Labels and scoring

Judges saw shuffled candidate cards without system names, source IDs or scores. The pool combined system predictions and registry searches for all-empty cases. Independent readings and adjudication resolved disagreements. A second blind reading of 15,867 previously single-read rows changed 30 labels, including 11 on the holdout.

- **Exact** requires all required ROR IDs and permits only required or optional IDs. Inactive records remain distinct targets when named. Unnamed successors and parents receive no credit. An organization named only within another organization's name can be optional.
- **Link F1** pools weighted link counts as `2 TP / (2 TP + FP + FN)`. Optional links are neutral.
- **Empty correct** measures weighted abstention on the 1,163 holdout rows with neither required nor optional IDs. The holdout also includes 10,685 rows with at least one required link.

Holdout uncertainty estimates use 10,000 paired bootstrap draws of papers within sampling strata, seed 0. They condition on the selected rows and labels, without adjustment for multiple comparisons. The retained v4 label SHA-256 is `75a7b9e12a264995dc63bb2ecee66af91278a85566c78a9e4a98b8f43c3771f8`.

## Follow-up on 200,000 production rows

The pre-registered follow-up sampled **200,000 rows representing 174,735 distinct strings**. It estimates production accuracy separately from the retained evaluation. The sampling frame retained 25,746 occurrences whose strings also appeared in the original 29,000 inputs. For 605 distinct strings the study reused the existing labels.

The original five systems defined three strata by whether they returned an empty answer. Labeling covered all 6,522 disagreements, a sample of 1,000 unanimous empty rows and 3,000 unanimous nonempty rows. This yielded **10,522 labeled rows covering 9,413 distinct strings**. Inverse sampling probabilities account for those different selection rates. The estimated empty share was 8.96% (17,920 of 200,000).

The paper-disjoint analysis excluded 337 rows using a list of 294 training paper IDs. That left **199,663 rows, 174,442 distinct strings and 10,504 labeled rows**. Both analyses use the same estimator. Intervals use 5,000 bootstrap draws grouped by distinct string, seed 20261223.

| System | Overall Exact [95% CI] | Empty correct | Paper-disjoint Exact | Paper-disjoint empty correct |
| --- | ---: | ---: | ---: | ---: |
| Setpoint Fast 2.17 | 95.686 [95.107, 96.235] | 88.789 | 95.737 | 88.772 |
| Setpoint Full 2.17 | 96.384 [95.872, 96.856] | 89.754 | 96.435 | 89.739 |
| v2.1.0 Fast | 97.082 [96.588, 97.545] | 89.818 | 97.075 | 89.802 |
| v2.1.0 Balanced | 97.495 [97.028, 97.933] | 90.450 | 97.489 | 90.435 |
| v2.1.0 Accurate | 97.649 [97.200, 98.088] | 90.763 | 97.644 | 90.748 |

## L40S Pareto plots

[![Throughput against four quality metrics for S2AFF v2.1.0 and Setpoint 2.17](assets/pareto_v210_zoom_2x2.png)](assets/pareto_v210_zoom_2x2.svg)

The full-size plots compare all three S2AFF v2.1.0 presets with the public baselines on [weighted Exact](assets/pareto_v210_weighted_exact.svg), [weighted Link F1](assets/pareto_v210_weighted_link_f1.svg), [pooled Exact](assets/pareto_v210_pooled_exact.svg), [empty correct](assets/pareto_v210_empty_correct.svg), [GROBID Exact](assets/pareto_v210_grobid_exact.svg) and [non-Latin Exact](assets/pareto_v210_nonlatin_exact.svg).

The [pinned serving release](../README.md#neural-quickstart) uses ROR v2.17-2026-12-14. Training, development and evaluation datasets are published separately at `s3://ai2-s2-research-public/s2aff-release/v2_data/` with source attributions and licenses.
