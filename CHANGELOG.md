# Changelog

## Unreleased

### Neural affiliation matching

- Added `S2AFFV2.from_pretrained` and the optional `v2` installation extra. The public presets are Fast, Balanced (default) and Accurate. The neural API keeps multiple ROR IDs, aligned probabilities, the ROR release and the routing decision. See the [quickstart](README.md#neural-quickstart).
- Added a [separate TIMO predictor](docs/V2_SERVING.md#opt-in-timo-adapter) for the multi-organization schema. The existing `S2AFF` and single-organization TIMO interfaces remain available. Consumers of the research preview should select one of the three public presets.
- Added [registry refresh, retrieval, reader training and evaluation](docs/V2_PIPELINE.md), including checks for overlapping evaluation records. The [exporter](docs/V2_SERVING.md#local-bundle) verifies merged reader answers and pins a complete SHA-256 inventory.
- Enabled fixed-shape CUDA execution by default in the neural Python and TIMO APIs. The retriever, mmBERT and both Qwen readers verify each optimized shape against the original encoder. Unsupported shapes fall back to ordinary execution. Use `cuda_graphs=False` for eager inference. See [timings and parity checks](docs/V2_PERFORMANCE.md).
- Reduced neural serving work without changing any output. CUDA graphs of all stages share one memory pool, stream and lock per device. Each request scores a repeated string once. Shared-name abstentions skip Qwen, and in Fast every model. Both Accurate seeds share one packed upload and run concurrently on two CUDA streams, each with its own graph pool. Readers cache card bodies and their tokens. Retrieval ranks only the first K + 2 candidates unless a tie or NaN requires the original depth-50 ranking. See [local memory and parity checks](docs/V2_PERFORMANCE.md#local-rtx-3080).
- Added [fast mode](docs/V2_SERVING.md#fast-mode), on by default in the neural Python and TIMO APIs (`fast_mode=True`, `S2AFF_V2_FAST_MODE`). On supported CUDA stacks, retrieval and mmBERT run packed, prefix-cached encoders, retrieval scans a bf16 index with exact fp32 rescoring, and Qwen fuses its projections without extra memory. Answers stay independent of batching but are not bit-identical to v2.0.1. CPU and unsupported stacks fall back to the exact path. Pass `fast_mode=False` for v2.0.1 output. See [local measurements](docs/V2_PERFORMANCE.md#fast-mode-on-an-rtx-3080).

### Model bundle 2.0.1

- The separate model release uses ROR v2.17-2026-12-14, the original v2.0 checkpoints and a [shared-name abstention rule](docs/V2_SERVING.md#shared-name-abstention). Pass `shared_name_guard=False` to disable it. The serving optimizations leave the bundle and its manifest unchanged.
- Updated [test results](docs/V2_TEST_REPORT.md) to the 28,916 retained v4 labels. The 84 rows used to evaluate the shared-name rule moved to validation after scoring. The appendix retains the original v3 results for all 29,000 rows.
- Included [model and registry attribution](NOTICE) with the wheel and release materials. The model bundle version is independent of the Python package version.
