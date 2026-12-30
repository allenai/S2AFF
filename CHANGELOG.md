# Changelog

## Unreleased

### Model bundle 2.1.0

- Released Option C (v32, 2×4B) with `mm-v210`, bidirectional `v32-bi-4b` and causal `w25-ca4b`. Two adapters share one Qwen3-4B-Base checkpoint. The bundle uses `qcards-v2.1@96`, preset-specific routing and a second-reader uncertainty gate.
- Added eager PackedQwen with variable-length FlashAttention-2, native SM89+ Triton FP8 and a pure FP16 fallback. The v2.0.1 Qwen3-1.7B readers retain FusedQwen and CUDA graphs. [Serving guide](docs/V2_SERVING.md)
- Published the [11.91 GiB bundle](README.md#neural-quickstart) at `s3://ai2-s2-research-public/s2aff-release/v2.1.0/` with manifest SHA-256 `9d092d33f0315e9aeeaf52ce05f11866f2d968ee96d07aac5b253acd65041f21`. Python and Rust package versions remain `0.302`.
- Accurate reached 97.822% weighted Exact at 281.5 affiliations/s on L40S. [Benchmarks and follow-up estimates](docs/V2_TEST_REPORT.md)

### Neural affiliation matching (v2.0.1)

- Added `S2AFFV2.from_pretrained` and the optional `v2` installation extra. The public presets are Fast, Balanced (default) and Accurate. The neural API keeps multiple ROR IDs, aligned probabilities, the ROR release and the routing decision. See the [quickstart](README.md#neural-quickstart).
- Added a [separate TIMO predictor](docs/V2_SERVING.md#opt-in-timo-adapter) for the multi-organization schema. The existing `S2AFF` and single-organization TIMO interfaces remain available. Consumers of the research preview should select one of the three public presets.
- Added [registry refresh, retrieval, reader training and evaluation](docs/V2_PIPELINE.md), including checks for overlapping evaluation records. The [exporter](docs/V2_SERVING.md#local-bundle) verifies merged reader answers and pins a complete SHA-256 inventory.
- Added exact fixed-shape CUDA execution, the fallback when packed and fused inference (below) is unavailable. On this path the retriever, mmBERT and both Qwen readers verify each optimized shape against the original encoder, and unsupported shapes fall back to ordinary execution. On either path, `cuda_graphs=False` selects eager inference. See [timings and parity checks](docs/V2_PERFORMANCE.md).
- Reduced neural serving work without changing any output. CUDA graphs of all stages share one memory pool, stream and lock per device. Each request scores a repeated string once. Shared-name abstentions skip Qwen, and in Fast every model. Both Accurate seeds share one packed upload and run concurrently on two CUDA streams, each with its own graph pool. Readers cache card bodies and their tokens. Retrieval ranks only the first K + 2 candidates unless a tie or NaN requires the original depth-50 ranking. See [local memory and parity checks](docs/V2_PERFORMANCE.md#local-rtx-3080).
- Enabled [packed and fused CUDA inference](docs/V2_SERVING.md#packed-and-fused-cuda-inference) by default in the neural Python and TIMO APIs. On supported CUDA stacks (SM 8.0+, Transformers 4.57.6, Triton and FlashAttention), retrieval and mmBERT run packed, prefix-cached fixed-shape encoders without `torch.compile`, retrieval scans a bf16 index with exact fp32 top-64 rescoring, Qwen fuses its Q/K/V and gate/up projections without extra memory, and Accurate scores both Qwen seeds concurrently on two CUDA streams. On one L40S, throughput reached 1,045.3 (Fast), 459.0 (Balanced) and 306.1 (Accurate) affiliations/s with 0 batch-invariance or graph-vs-eager differences and statistically indistinguishable v4 test scores (12–16 flips across 28,916 rows, all McNemar *p* ≥ 0.125). Unsupported CUDA stacks fall back automatically to the exact fixed-shape path, and CPU runs eagerly. See [measurements](docs/V2_PERFORMANCE.md).

### Model bundle 2.0.1

- The separate model release uses ROR v2.17-2026-12-14, the original v2.0 checkpoints and a [shared-name abstention rule](docs/V2_SERVING.md#shared-name-abstention). Pass `shared_name_guard=False` to disable it. The serving optimizations leave the bundle and its manifest unchanged.
- Updated [test results](docs/V2_TEST_REPORT.md) to the 28,916 retained v4 labels. The 84 rows used to evaluate the shared-name rule moved to validation after scoring. The appendix retains the original v3 results for all 29,000 rows.
- Included [model and registry attribution](NOTICE) with the wheel and release materials. The model bundle version is independent of the Python package version.
