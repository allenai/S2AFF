# Fixed-shape inference · S2AFF v2.0.1

Against stock CUDA graphs on one L40S, throughput rose by **68.1% for Fast**, **43.8% for Balanced** and **33.8% for Accurate**. All three presets preserved development rankings, scores, routing and ordered answers. They also preserved every answer on 28,916 retained test inputs. [Quality and paired intervals](V2_TEST_REPORT.md) · [Serving guide](V2_SERVING.md)

For callers moving from the [previous Python defaults](#previous-and-current-python-defaults), throughput more than doubled for every preset. The graph-to-graph comparison below isolates the serving changes for deployments that already used CUDA graphs.

## L40S throughput and latency

Each entry is the median over three warm passes, with the minimum and maximum in parentheses. Balanced and Accurate routed 368 of 4,096 affiliations (8.98%). The distribution of ambiguous strings affects both throughput and tail latency.

| Preset | Stock lists/s (range) | Fixed lists/s (range) | Change | Routed / 4,096 |
| --- | ---: | ---: | ---: | ---: |
| Fast | 333.1 (322.5–336.2) | 560.0 (508.3–562.7) | +68.1% | 0 |
| Balanced | 221.8 (217.4–225.0) | 318.9 (302.9–323.5) | +43.8% | 368 |
| Accurate | 169.2 (164.9–169.7) | 226.4 (219.0–226.8) | +33.8% | 368 |

Median single-request latency fell from 39–40 ms to about 28 ms for all three presets. The fixed graphs and private retriever weights increased peak allocation by 0.81–0.82 GiB. For Balanced, p95 fell from 74.60 to 50.76 ms.

| Preset | p50 ms | p95 ms | p99 ms | Resident GiB | Peak GiB | Reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast · stock | 38.64 | 67.96 | 94.82 | 3.56 | 4.47 | 5.74 |
| Fast · fixed | 27.57 | 43.65 | 58.85 | 4.38 | 5.28 | 7.26 |
| Balanced · stock | 39.77 | 74.60 | 114.02 | 6.83 | 7.74 | 9.67 |
| Balanced · fixed | 28.15 | 50.76 | 76.82 | 7.66 | 8.56 | 11.58 |
| Accurate · stock | 39.09 | 89.84 | 131.04 | 10.11 | 11.01 | 13.66 |
| Accurate · fixed | 27.90 | 72.03 | 93.55 | 10.93 | 11.83 | 15.90 |

### Effect of tokenizer parallelism

The primary comparison enables tokenizer parallelism on both sides to isolate the serving changes. The frozen inference configuration disabled it. This separate control uses the same L40S, inputs, graph setting and checkpoints. All three configurations produced the same complete output digest on the timing sample. Values are affiliations per second.

| Preset | Frozen tokenizer setting | Stock, parallel | Fixed, parallel | Change vs frozen |
| --- | ---: | ---: | ---: | ---: |
| Fast | 301.6 | 333.1 | 560.0 | +85.7% |
| Balanced | 210.8 | 221.8 | 318.9 | +51.3% |
| Accurate | 162.3 | 169.2 | 226.4 | +39.5% |

### Previous and current Python defaults

The previous Python factory used eager execution unless callers enabled CUDA graphs. We ran both versions without passing `cuda_graphs` on a second L40S, keeping tokenizer parallelism enabled. Compare the two columns within this run. Each version matched the earlier L40S outputs on all 65,194 development rows and 3,022 extra retrieval checks per preset.

| Preset | Old eager lists/s (range) | New fixed lists/s (range) | Change | Routed / 4,096 |
| --- | ---: | ---: | ---: | ---: |
| Fast | 213.7 (211.2–216.6) | 558.8 (511.2–567.8) | +161.5% | 0 |
| Balanced | 134.8 (134.3–137.1) | 322.0 (304.9–323.5) | +138.9% | 368 |
| Accurate | 110.3 (107.0–111.2) | 227.3 (220.4–228.9) | +106.1% | 368 |

| Preset | p50 ms | p95 ms | p99 ms | Resident GiB | Peak GiB | Reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast · old eager | 65.37 | 109.69 | 144.43 | 3.42 | 4.33 | 4.47 |
| Fast · new fixed | 27.75 | 44.27 | 59.66 | 4.38 | 5.28 | 7.26 |
| Balanced · old eager | 69.13 | 116.03 | 197.12 | 6.62 | 7.54 | 7.61 |
| Balanced · new fixed | 27.63 | 49.73 | 76.02 | 7.66 | 8.56 | 11.58 |
| Accurate · old eager | 64.07 | 141.18 | 216.44 | 9.83 | 10.74 | 10.81 |
| Accurate · new fixed | 27.68 | 72.04 | 94.31 | 10.93 | 11.83 | 15.90 |

## Qwen reader timings

The reader-only measurement reuses the routed text and twelve candidates for each row. It includes input preparation and reader scoring. Each row below times one reader separately. Accurate runs both, so adding their throughputs would overstate its speed.

| GPU · preset · reader | Stock lists/s | Fixed lists/s | Change |
| --- | ---: | ---: | ---: |
| L40S · Balanced · 1 | 63.3 | 70.4 | +11.2% |
| L40S · Accurate · 1 | 62.4 | 69.4 | +11.3% |
| L40S · Accurate · 2 | 62.5 | 69.3 | +11.0% |

For the second L40S run, the same reader comparison uses the previous eager default as its baseline.

| GPU · preset · reader | Old eager lists/s | New fixed lists/s | Change |
| --- | ---: | ---: | ---: |
| L40S · Balanced · 1 | 35.3 | 70.0 | +98.5% |
| L40S · Accurate · 1 | 39.3 | 70.5 | +79.5% |
| L40S · Accurate · 2 | 39.3 | 70.5 | +79.6% |

## Exact parity

The table summarizes the L40S runs across all three presets. Each difference counts affected rows. We compared the complete ordered K8 or K12 retrieval list, all eight mmBERT probabilities, each invoked Qwen reader’s twelve probabilities, the final vector, routing, public scores and ordered IDs. We compared the values directly, with no tolerance. We also verified SHA-256 digests of whole-query and segment embeddings as well as the full comparison records. The routed count is shared by Balanced and Accurate. Fast never routes.

| Development suite | Rows | Routed per cascade | Rank Δ | Score Δ | Route Δ | Answer Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `old_test` | 54,616 | 3,846 | 0 | 0 | 0 | 0 |
| `t2_dev` | 3,278 | 230 | 0 | 0 | 0 | 0 |
| `prod_dev` | 3,000 | 243 | 0 | 0 | 0 | 0 |
| `s2_gap_dev` | 1,817 | 220 | 0 | 0 | 0 | 0 |
| `validation` | 2,271 | 227 | 0 | 0 | 0 | 0 |
| `validation_moved` | 84 | 60 | 0 | 0 | 0 | 0 |
| `knowledge` | 106 | 50 | 0 | 0 | 0 | 0 |
| `context_empty` | 22 | 16 | 0 | 0 | 0 | 0 |
| **Total** | **65,194** | **4,892** | 0 | 0 | 0 | 0 |

Across the three parity runs, L40S used 114 optimized graphs, 0 reference graphs and 0 eager fallbacks. These counts refer to separate encoder and shape combinations in each process. Inputs outside the supported shapes bypass the graph cache.

On L40S we also scored both Qwen readers on **all 65,194 twelve-candidate lists**, including the rows the cascade normally skips. Each seed matched stock on 782,328 probabilities. The paired means and thresholded answers matched as well. The independently run cascades agreed with those forced scores on every routed row. The last two slices extend the 1,817 core S2 development rows to 1,945. The 84 moved rows count only toward validation.

We separately checked 3,022 whole and split retrieval rankings per preset on L40S. There were zero differences. For each preset, we compared 200 single requests and a permutation of all 4,096 timing inputs against batched execution, including probabilities. Both checks passed.

Test inference was input-only on L40S. All 86,748 ordered answer lists matched stock and the frozen v2.0.1 predictions before we joined the v4 labels. We did not collect test scores, routes or rankings. The [v4 rescore](V2_TEST_REPORT.md) uses those verified answers. The original 84 rows were removed after scoring.

## Local RTX 3080

The shared graph pool matters most on GPUs with little memory. We compared the parent commit `cb4caef` with this change on one 10 GB RTX 3080 under WSL2. Both used the same v2.0.1 bundle, Torch 2.10.0+cu128, Triton 3.6.0 and a fresh process with empty Inductor and Triton caches. Throughput is the median of three warm passes over the 4,096 distinct timing strings. The duplicate batch has 4,096 strings with 842 distinct values, arranged as papers with 2 to 15 authors and 1 to 4 affiliations each. Accurate needs about 11 GB for two Qwen readers, so "Accurate path" wraps the Balanced Qwen reader in two scorers. It exercises the shared Accurate inputs but averages two identical seeds.

| Preset · mode | Strings/s before | Strings/s after | Duplicate batch before | Duplicate batch after | Peak reserved GiB before | Peak reserved GiB after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast · graphs | 205.3 | 216.0 | 219.2 | 974.7 | 7.71 | 5.84 |
| Fast · eager | 135.3 | 142.2 | 144.7 | 653.4 | 4.40 | 4.40 |
| Balanced · graphs | 19.4 | 111.6 | 31.0 | 554.4 | 11.72 | 9.04 |
| Balanced · eager | 83.2 | 85.0 | 88.1 | 437.4 | 7.61 | 7.61 |
| Accurate path · graphs, first 512 strings | 5.6 | 82.4 | – | – | 11.73 | 8.41 |
| Accurate path · graphs | – | 68.7 | – | – | – | 9.30 |
| Accurate path · eager | 59.6 | 61.2 | – | – | 7.61 | 7.61 |

The old Accurate path did not finish four passes over 4,096 strings in 30 minutes, so its row uses the first 512 timing strings for both commits. Before the change, Balanced graphs reserved more than the card holds and ran at a quarter of eager speed. With one pool they run 31% faster than eager. Device memory still reaches about 10 GB, so leave headroom on smaller cards.

Every comparison matched exactly, with no tolerance. Fast covered all 64,982 development rows and 73,174 public results, including 19 shared-name abstentions and the duplicate batch. Balanced and the Accurate path covered the 2,271 validation rows, 226 of them routed, plus the timing and duplicate public results. A separate Balanced check of 536 public results included all 19 abstentions. Three of them route, and they kept `routed` without running Qwen. We compared candidate order, every probability, routing and answers between the two commits and between eager and graph execution in each commit.

ModernBERT compiles its MLP with `torch.compile`. Reusing an Inductor cache written by an earlier process changed mmBERT probabilities in the last digits on our machine, with or without this change. Use empty or identical compile caches when comparing digests across processes.

### Two-stream Accurate seeds

Accurate now scores its two Qwen seeds concurrently on two CUDA streams, each with its own graph pool. On the 3080, two of three fresh graph processes and one eager process reproduced the `cb4caef` validation digest exactly, as did two sequential control processes. The third graph process changed mmBERT probabilities by at most 0.0004 in 2,045 of 2,271 rows. One of them crossed the 0.98 routing bound, so that row also reran with 12 candidates. Every answer stayed the same. mmBERT finishes before the two streams start, and in-process comparisons of concurrent and sequential scoring found no difference, so we attribute this to ModernBERT's per-process compilation.

The three graph processes ran at 61.2, 70.0 and 76.0 strings/s with two streams. The two sequential processes ran at 67.8 and 74.0, within the same process-to-process spread. In eager mode, two processes ran at 50.5 and 60.8 strings/s with two streams and one ran at 61.5 sequentially. Peak reserved memory rose from 9.30 to 9.37 GiB with graphs and from 7.61 to 7.85 GiB in eager mode. This path runs one reader twice on a card that is already full, so it does not predict the effect for real Accurate on a larger GPU. L40S measurements are pending.

## Packed alternative

These separate L40S experiments replace retrieval and mmBERT with variable-length packed computation. The second variant also reuses the shared causal instruction, reduces the token budgets and overlaps CPU and GPU work. Both retain the fixed-shape Qwen readers. Neither variant ships in the package.

Speed changes use the fixed-shape preset as the denominator. Counts compare against stock, which matched fixed. Development covers 65,194 rows. The retained test covers 28,916 rows. Sets count changes to the returned IDs. Ordered counts also include reordering alone. These are disagreements, with no implication about which answer is correct.

| L40S preset | Lists/s | Extra vs fixed | Dev ranks | Dev routes | Dev sets | Dev ordered | Kept sets | Kept ordered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast · packed | 765.2 | +36.7% | 8174 | 0 | 35 | 70 | 14 | 26 |
| Fast · packed + prefix | 965.7 | +72.5% | 8174 | 0 | 35 | 70 | 14 | 26 |
| Balanced · packed | 379.5 | +19.0% | 17796 | 71 | 21 | 57 | 10 | 22 |
| Balanced · packed + prefix | 433.0 | +35.8% | 17796 | 71 | 21 | 57 | 10 | 22 |
| Accurate · packed | 257.1 | +13.6% | 17796 | 71 | 16 | 52 | 12 | 24 |
| Accurate · packed + prefix | 276.6 | +22.2% | 17796 | 71 | 16 | 52 | 12 | 24 |

The two packed variants produced the same ordered answers on this sample.

## Measurement method

- We loaded the same [v2.0.1 manifest](../README.md#neural-quickstart) for each run. Its SHA-256 is `a63c61120badfe3b00bcd982b00771fd06a7d2a324fe89f2056c5601683d4a76`. The stock code was `0675ec2` with CUDA graphs enabled except in the direct comparison of Python defaults. The new default was `b89106e`. Both used the shared-name rule, round-robin retrieval, 64-token cards, a 0.50 threshold and unchanged fp32/bf16 retrieval and fp16 reader weights.

- We used Torch 2.10.0+cu128, Transformers 4.57.6 and Triton 3.6.0. Each timing run stayed on one GPU with the same 16 CPU cores. We used `RAYON_NUM_THREADS=16`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1` and `TOKENIZERS_PARALLELISM=true` except for the frozen tokenizer control. Every configuration loaded in a fresh process. We timed batches after model loading, graph capture and warm-up with the same inputs. The 200 single requests followed the batch timings. Requests with previously unseen shapes can incur capture costs.

- The same 4,096 strings included 1,603 from T2 dev, 1,491 from production dev and 1,002 from S2 gap dev. Each pass used eight batches of 512. We divided the total count by the sum of synchronized end-to-end durations. Timings include tokenization, retrieval, all reader calls, routing and response construction. Single-request percentiles use the same 200 shuffled examples, seed 20261223.

- Resident memory is live PyTorch allocation after warm-up. Peak is the maximum allocated during batch and single requests. Reserved is the allocator high-water mark. These exclude the CUDA driver and other processes. Ranges show the variation over three passes on the same worker.

- The retriever uses private bf16 projections where their output is identical. The Qwen readers keep separate fp16 projections to preserve the original reduction order. Each optimized CUDA shape must match the reference hidden states before capture. On a mismatch it uses the ordinary graph. CPU uses eager execution.
