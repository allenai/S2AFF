# Changelog

## Unreleased

### Model bundle 2.1.0

- Released Option C (v32, 2×4B) with `mm-v210`, bidirectional `v32-bi-4b` and causal `w25-ca4b`. Two adapters share one Qwen3-4B-Base checkpoint. The bundle uses `qcards-v2.1@96`, preset-specific routing and a second-reader uncertainty gate.
- Added eager PackedQwen with variable-length FlashAttention-2, native SM89+ Triton FP8 and a pure FP16 fallback. Accurate selects one precision for both readers before releasing shared weights. [Serving guide](docs/V2_SERVING.md)
- Published the [11.91 GiB bundle](README.md#neural-quickstart) at `s3://ai2-s2-research-public/s2aff-release/v2.1.0/` with manifest SHA-256 `9d092d33f0315e9aeeaf52ce05f11866f2d968ee96d07aac5b253acd65041f21`. Python and Rust package versions remain `0.302`.
- Accurate reached 97.822% weighted Exact at 281.5 affiliations/s on L40S. [Benchmarks and follow-up estimates](docs/V2_TEST_REPORT.md)

### Serving and maintenance

- The neural loader and [exporter](docs/V2_SERVING.md#local-bundle) now require the complete 2.1.0 shared-base format, including the shared-name guard and preset-specific routing metadata. Archived bundles require their original code.
- [Registry refresh](docs/V2_PIPELINE.md#registry-refresh) builds the shared-amp lookup automatically. The exporter checks both adapters and their mean on 200 development examples.
- CUDA graphs cover packed retrieval and mmBERT. Unpacked stages use eager Transformers. See [performance and parity](docs/V2_PERFORMANCE.md).
- Removed historical research, training and evaluation commands. The [neural API and TIMO adapter](docs/V2_SERVING.md) remain separate from the classic single-organization interfaces.
