# S2AFF v2.1.0 registry and bundle preparation

For local inference, start with the [published bundle](../README.md#neural-quickstart). The following steps are for maintainers who have the source snapshots, checkpoints and development inputs. The Python package ships inference, registry refresh and export code. Weights and data are distributed separately.

## Environment and verification

Use Python 3.11 or later. From the repository root, create a local environment and run the tests with miniature model fixtures.

```bash
uv venv --python 3.11
uv sync --locked --extra v2
source .venv/bin/activate
uv pip check
python -m pytest -q tests/test_v2_*.py
```

The fixtures exercise all three presets, verify the bundle inventory, refresh ROR and export a shared base. CUDA tests require a supported GPU and the [packed inference stack](V2_SERVING.md#packed-cuda-inference). Set `S2AFF_V2_BUNDLE` to the local `bundle/` directory to run the full-size edge-case tests. The [legacy suite](../README.md#full-test-suite) also uses local v1 models and the optional Rust extension.

## Registry refresh

Use a new output directory for each ROR release. Set `DUMP` to a versioned ROR v2 JSON dump named `<ror_version>-ror-data.json`, `M` to the snapshot directory and `RETR` to the certified fp32 retriever checkpoint. Set `WIKI` to the Wikidata alias JSONL with `ror_id` and `names`. Supply the matching company overrides from the benchmark root `B`. Both supplements are optional for a standalone rebuild. Use the pinned versions to reproduce a release.

```bash
python update_ror.py v2 --dump "$DUMP" --wikidata "$WIKI" \
  --company-main "$B/analysis/convention/company_main.tsv" \
  --base "$M/specter3-base" --checkpoint "$RETR" --out "$RELEASE" --device cuda
```

**Keep the `v2` subcommand.** It builds a local release atomically. Running `update_ror.py` with no arguments invokes the legacy S3 publishing workflow.

The release contains rich reader records, passages, the ROR relationship graph, successor and GRID maps, the shared-name index, a dense search matrix and a checksum manifest. SPECTER3 limits retrieval to 512 query tokens and 256 passage tokens. Its master weights remain fp32 with bf16 autocast on supported CUDA devices. Withdrawn entries are excluded. Explicit IDs can resolve through unambiguous successors. For multi-organization input, retrieval keeps the first four whole-query hits and interleaves two rounds of segment hits.

## Rebuilding the serving bundle

Put `Qwen3-4B-Base`, `mmBERT-base` and `specter3-base` under `M`. Use the original `mm-v210` reader and the bidirectional `v32-bi-4b` and causal `w25-ca4b` adapters in that order. The [export command](V2_SERVING.md#local-bundle) rebuilds the shared-name guard, checks the retriever pin and tests 200 development examples before publishing to a new local directory.

Pin the new root manifest digest and ROR version together. Recheck [serving parity](V2_PERFORMANCE.md) on the deployment hardware. The published [evaluation](V2_TEST_REPORT.md) covers ROR `v2.17-2026-12-14`. A new registry can change candidates, shared-name collisions and final answers.
