# Changelog

## Unreleased

### Neural affiliation linking (S2AFF v2.1.0)

- Added `S2AFFV2.from_pretrained`, the `v2` optional dependency extra, the v2 TIMO adapter (`s2aff/timo/interface_v2.py`), local ROR refresh (`update_ror.py v2`), and model attribution (`NOTICE`). The classic single-organization pipeline and TIMO adapter remain unchanged.
- Fast supports a 4.04 GiB download with the original manifest pin. The installed `python -m s2aff.v2.refresh` command can rebuild the registry from a serving bundle and a new dump.
- Standalone ROR and GRID identifiers resolve directly. Blank and oversized rows abstain. Added reader bounds, autocast isolation, nonfinite score checks and verification of the merged Balanced reader and gated Accurate decisions.
- Export rejects incomplete Qwen backbones, out-of-range tokenizer IDs and unrecognized checkpoint payloads. Registry refresh warns about missing or changed alias and company inputs.
- Published the [11.91 GiB v2.1.0 model bundle](README.md#neural-quickstart) at `s3://ai2-s2-research-public/s2aff-release/v2.1.0/` with manifest SHA-256 `9d092d33f0315e9aeeaf52ce05f11866f2d968ee96d07aac5b253acd65041f21`: SPECTER3 retriever, `mm-v210` fast reader, and two Qwen3-4B LoRA adapters (bidirectional `v32-bi-4b` and causal `w25-ca4b`) sharing one base checkpoint, with `qcards-v2.1@96`, preset-specific routing, a gated second reader, and the `guard-v3/shared-amp` shared-name abstention guard.
- Added packed CUDA serving with CUDA-graphed prefix-cached SPECTER3 retrieval and mmBERT scoring plus eager `PackedQwen` (variable-length FlashAttention-2 with data-parallel SM89+ Triton FP8 and a pure FP16 fallback, plus eager Transformers on unsupported CUDA/CPU). [Serving guide](docs/V2_SERVING.md) · [Performance and parity](docs/V2_PERFORMANCE.md)
- Verified on 1× NVIDIA L40S: Fast `960.4/s` (`97.11%` weighted Exact), Balanced `457.9/s` (`97.59%`), and Accurate `281.5/s` (`97.82%`, `98.88%` weighted Link F1), with zero repeat, singleton, shuffle, or graph-vs-eager differences within each mode. [Evaluation report](docs/V2_TEST_REPORT.md)
