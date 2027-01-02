# S2AFF v2.1.0 registry and bundle preparation

Start with the [published bundle](../README.md#neural-quickstart). The installed package can update its registry offline. Only a new model export requires training checkpoints and development data.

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

Set `DUMP` to the path of an unpacked ROR v2 JSON file named `v2.<minor>-YYYY-MM-DD-ror-data.json`. Keep the original filename because it supplies the version. The published bundle already contains a prepared registry. You only need the following files to rebuild it with the same supplemental data.

### Release supplements

S2AFF v2.1.0 used [Wikidata aliases](https://ai2-s2-research-public.s3.us-west-2.amazonaws.com/s2aff-release/v2_data/registry/v2.17-2026-12-14/wikidata_names.jsonl) and [company mappings](https://ai2-s2-research-public.s3.us-west-2.amazonaws.com/s2aff-release/v2_data/registry/v2.17-2026-12-14/company_main.tsv) for ROR `v2.17-2026-12-14`. Download both files (34.6 MB total) outside the bundle and verify their SHA-256 hashes. No AWS credentials are required.

```bash
aws s3 cp --region us-west-2 --no-sign-request --recursive \
  s3://ai2-s2-research-public/s2aff-release/v2_data/registry/v2.17-2026-12-14/ ./registry-inputs/
sha256sum -c - <<'EOF'
91d4041d6e04ccd717e9974425535315d6baee8fa059572bce1bf522bdcd0c97  registry-inputs/wikidata_names.jsonl
2c8f872ae20663ee8f48b52ecc4b14315661c416245ea95fe78b6dd25d59b803  registry-inputs/company_main.tsv
EOF
```

### Build the updated bundle

After both checks print `OK`, run the refresh from the same directory. The alias JSONL supplies `ror_id` and `names`. The first two columns of the TSV map a normalized company family to its main ROR ID.

```bash
python -m s2aff.v2.refresh --bundle ./v2.1.0/bundle \
  --manifest-sha256 9d092d33f0315e9aeeaf52ce05f11866f2d968ee96d07aac5b253acd65041f21 \
  --wikidata ./registry-inputs/wikidata_names.jsonl \
  --company-main ./registry-inputs/company_main.tsv \
  --dump "$DUMP" --out ./updated/bundle
```

The command verifies the input, re-embeds the registry, rebuilds the shared-name list and prints the new manifest SHA-256 and ROR version. Load `./updated/bundle` with both values. Use an unused destination outside the source directory. A Fast-only source produces a Fast-only copy. The command does not upload anything or reuse the previous development sample as evidence for the new registry.

- Add `--device cuda` to build the index on a GPU. The CPU default uses FP32. Supported CUDA devices use BF16 autocast with FP32 weights. The manifest's `fp32+bf16` identifies this runtime policy. It does not certify the device that built the index.
- By default the new directory owns independent copies of the weights. On one filesystem, `--link-weights` shares the immutable checkpoint files using hard links. An in-place edit would affect both copies.
- Keep the attribution files alongside the new bundle. Recheck predictions before deploying it. The [published evaluation](V2_TEST_REPORT.md) covers ROR `v2.17-2026-12-14`.

For a ROR-only refresh, omit `--wikidata` and `--company-main`. The command warns if a supplement recorded in the source manifest is missing or has a different hash.

On the original ROR v2.17 dump, omitting the aliases changes 76,629 of 152,391 reader records and 76,605 retrieval passages. Omitting company mappings adds four shared-name abstentions, including `Janssen Pharmaceutica`. These counts describe changes to the registry. The effect on prediction accuracy has not been measured.

## Standalone registry for a model export

After refreshing a bundle, maintainers can pass its `bundle/registry` directory to the exporter as `--release`. The original v2.1.0 bundle predates registry-level tokenizer and shared-name checksums and needs a refresh first.

To build just the registry, set `M` to the model directory and `RETR` to the certified fp32 retriever checkpoint. Supply the same optional supplements at this step.

```bash
python -m s2aff.v2.refresh --dump "$DUMP" \
  --wikidata ./registry-inputs/wikidata_names.jsonl \
  --company-main ./registry-inputs/company_main.tsv \
  --base "$M/specter3-base" --checkpoint "$RETR" --out "$RELEASE" --device cuda
```

In a source checkout, `python update_ror.py v2` accepts the same arguments. Running `update_ror.py` without arguments invokes the legacy S3 publishing workflow.

The release contains rich reader records, passages, the ROR relationship graph, successor and GRID maps, the shared-name index, a dense search matrix and a checksum manifest. SPECTER3 limits retrieval to 512 query tokens and 256 passage tokens. Its master weights remain fp32 with bf16 autocast on supported CUDA devices. Withdrawn entries are excluded. Explicit IDs can resolve through unambiguous successors. For multi-organization input, retrieval keeps the first four whole-query hits and interleaves two rounds of segment hits.

## Rebuilding the serving bundle

Put `Qwen3-4B-Base`, `mmBERT-base` and `specter3-base` under `M`. Use the original `mm-v210` reader and the bidirectional `v32-bi-4b` and causal `w25-ca4b` adapters in that order. The [export command](V2_SERVING.md#local-bundle) uses the shared-name list from the registry build, checks the pinned retriever and its tokenizer and configuration, and tests 200 development examples before publishing locally.

Pin the new root manifest digest and ROR version together. Recheck [serving parity](V2_PERFORMANCE.md) on the deployment hardware.
