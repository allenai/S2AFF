# Serving the v2 pipeline

## Python API

Install the `v2` extra **from this checkout** on Python 3.11 using the [offline setup](V2_PIPELINE.md#environment-and-verification). The existing 0.302 wheel on PyPI predates the neural code. The example assumes you are in the `v2.1.0` directory from the [quickstart](../README.md#neural-quickstart), with `bundle/` as a child. Open one model for the lifetime of the service. Both `from s2aff import S2AFFV2` and `from s2aff.v2 import S2AFFV2` work.

```python
from s2aff import S2AFFV2

with S2AFFV2.from_pretrained(
    "./bundle",
    preset="balanced",
    ror_version="v2.17-2026-12-14",
    manifest_sha256="9d092d33f0315e9aeeaf52ce05f11866f2d968ee96d07aac5b253acd65041f21",
) as model:
    affiliation = "University of Washington, Seattle, WA"
    one = model.predict(affiliation)
    batch = model.predict([affiliation, "University of Michigan; Michigan State University"])
    assert batch[0] == one
    for result in batch:
        for ror_id, probability in zip(result.ror_ids, result.probabilities, strict=True):
            print(ror_id, probability, result.preset, result.ror_version, result.routed)
```

A string returns an `AffiliationResult`. A list returns one result per input in the original order, including repeated strings. Each distinct string in a call runs once, and repeated strings receive independent copies of its result. An empty list returns `[]`. Each match retains its position in the final retrieval order. Abstention returns two empty lists and the same metadata as a match. `routed` records the mmBERT routing decision, even when the shared-name rule skips Qwen.

The default device is CUDA when available and CPU otherwise. Specify `device="cpu"` or an indexed device such as `"cuda:0"` to override it. CUDA processes blocks of up to 512 inputs. CPU runs each affiliation independently to prevent neighboring inputs from changing floating-point results. Use the same models, device and software stack when comparing single and batched results. CUDA graph replay is on by default for supported shapes. Pass `cuda_graphs=False` to force eager execution. CPU always uses eager execution. One model can be shared between threads. Its `predict` calls run one at a time, so a cold CUDA graph capture never overlaps another request. `close()` waits for the running call, and later calls raise an error. Drain requests before calling `close()` or leaving the context.

### Input handling

- A single known ROR URL, nine-character ROR code or GRID ID resolves directly, following an unambiguous withdrawn successor. The result has probability `1.0` and `routed=False`. This is an identifier lookup. Unknown or ambiguous IDs abstain. Within an affiliation, complete known identifiers get priority in retrieval and the usual readers decide which links to keep. GRID prefixes never substitute for an unknown code.
- Empty strings, whitespace and rows longer than 16,384 characters abstain before tokenization. Other rows in the batch are unaffected. Retrieval uses up to 512 tokens including its instructions. Each reader keeps the first 2,048 query tokens in its own tokenizer, followed by the candidate cards and answer slots.
- Loading and prediction isolate model arithmetic from caller autocast. A nonfinite retrieval vector or reader logit raises `FloatingPointError` before a result is returned.

### Shared-name abstention

All three presets abstain by default when a bare name or acronym matches unrelated active ROR records. The rule uses the whole input, including the nine-token limit and the reference handling of “The”, punctuation and long numbers. A parent, child or related connection counts only through other matching records. When the matching companies resolve to one main record, as with “Delphi Automotive”, normal inference stands. Generic descriptions alone never trigger this rule. The v2.1.0 index also checks name variants with ampersands and plus signs normalized to “and”.

The API checks the rule before scoring. A match returns two empty output arrays and preserves `routed`. Fast never routes, so its matches skip all models. Balanced and Accurate still run retrieval and mmBERT to report `routed`, but skip Qwen for matches. To disable abstention, pass `shared_name_guard=False` or set `S2AFF_V2_SHARED_NAME_GUARD=false` in TIMO. Index and manifest checks run even with the rule disabled.

### Packed CUDA inference

The accelerated path requires one NVIDIA GPU (SM80+), PyTorch with FlashAttention, Transformers 4.57.6 and Triton. SPECTER3 reuses the instruction prefix in a 2,048-token pack. Retrieval scans a bf16 index and rescores the top 64 cards in fp32. This search is approximate. Closely scored cards can fall outside the shortlist after bf16 rounding, changing the final links. mmBERT uses a 4,096-token pack and runs lists longer than 1,024 tokens alone. Each of these two encoders captures one CUDA graph.

**S2AFF v2.1.0** loads one Qwen3-4B base for the bidirectional and causal adapters. Balanced merges its single adapter on load. Accurate keeps separate adapters on the shared base until it chooses the serving precision. PackedQwen runs eagerly with variable-length FlashAttention-2, even when CUDA graphs are enabled.

- **Native Triton FP8** is certified on L40S (SM89). On compatible SM89+ stacks, a local numerical probe checks accuracy and bitwise invariance to row position and matrix height before enabling FP8. Each reader gets its own merged, per-channel E4M3 projections. Activations use per-row scales and packs of up to 4,096 tokens without filler. BF16 residuals and an fp32 classification head remain.
- **Pure FP16** is the default for Ampere and the fallback when FP8 is unavailable. Set `S2AFF_QWEN_FP8=0` before loading to force it. Short lists share a static `M=2048` shape to keep reductions invariant. Longer lists run alone after the query limit is applied. On L40S the Balanced / Accurate singleton p99 was 117 / 225 ms in FP16 versus 47 / 66 ms in FP8. See [all measurements](V2_PERFORMANCE.md).

Both Accurate readers must pass validation and warm-up together before either can release the shared weights. A failed FP8 warm-up retries both in FP16. If either reader cannot run in packed FP16, both use eager Transformers. Packed retrieval and mmBERT can remain active. Disabling CUDA graphs affects replay only.

The quickstart locks PyTorch 2.10.0+cu126. The L40S benchmarks used 2.10.0+cu128. Check that the installed PyTorch build supports your GPU. When packed inference is unavailable, Transformers runs eagerly with fixed padded CUDA batches and mmBERT compilation disabled. On devices without native bf16, including T4, retrieval stays in fp32. CPU inference always runs eagerly.

Keep weights immutable while serving. Loading an encoder state dict retires packed retriever copies or the FP16 Qwen caches. Once FP8 warm-up succeeds and the replaced FP16 storage is released, the reader rejects state-dict reloads. Close the model and reopen the bundle to change weights.

## Local bundle

Use the [pinned v2.1.0 download](../README.md#neural-quickstart) for inference. Keep the attribution files alongside `bundle/`. The following commands are for maintainers building a new release.

Build the registry with the [offline release workflow](V2_PIPELINE.md). Use the SHA-256 from retriever certification as an independent pin. The exporter checks both the checkpoint and the registry against it. Export to a new directory on the same machine as the three original model snapshots.

```bash
python -m s2aff.v2.export --models "$M" --bench "$B" \
  --retriever "$RETR" --retriever-sha256 "$CERTIFIED_SHA256" --release "$RELEASE" \
  --mm "$MM" --qwen "$Q1" --qwen "$Q2" --temperatures "$TEMPERATURES" \
  --device cuda --out "$BUNDLE"
```

Use `mm-v210` for `MM`, `v32-bi-4b` for `Q1` and `w25-ca4b` for `Q2`. Order matters because only the first reader serves Balanced. `TEMPERATURES` points to a JSON object with positive fitted values for all three stages (`mmbert`, `qwen` and `qwen_pair`). See [probability calibration](#probability-calibration).

Use the original fp32 adapters for a model export. The compact serving adapters are sufficient for [registry refresh](V2_PIPELINE.md#registry-refresh). The exporter checks the registry’s captured SPECTER3 configuration and tokenizer against the supplied snapshot. It copies the exact shared-name list built at refresh time.

Set `B` to the public `v2_data` directory containing `dev/t2_dev.jsonl`, or a benchmark checkout with `v2/data/t2_dev.jsonl`. Export draws 200 of the 3,278 development rows with seed 0. It retrieves twelve candidates once per row and scores the first eight with mmBERT. It checks finite weights and compares the exported FP16 readers against original adapters merged in FP32 and then cast to FP16.

The checks cover Balanced’s merged single adapter, Accurate’s two adapters on a shared base, their probability mean, and the final answers after routing and blending. A changed answer at the 0.50 threshold or a changed second-reader decision blocks publication. Use the target GPU for release checks. `--device cpu` exercises the FP16 merge checks locally. Packed FP8 and hardware-specific parity require [separate checks](V2_PERFORMANCE.md#release-verification).

The CLI prints the manifest SHA-256, ROR version, sample digest, device, adapter hashes, flip counts and maximum probability changes. Standard error also reports Balanced’s merged FP16 deltas and the counts of rows routed to each reader. These counts describe the parity sample before shared-name abstention.

Export rejects incomplete Qwen backbones, out-of-range token IDs and unrecognized training payloads in the copied checkpoints. It checks configuration and tokenizer digests when the checkpoint supplies them. It verifies the staged inventory before renaming the directory. The bundle contains tokenizer and configuration files, with all serving weights in the top-level checkpoints. Keep the published directory immutable.

```text
bundle/
  manifest.json
  shared_names.json
  registry/
    manifest.json
    index.pt
    ror_rich.jsonl
  models/
    specter3-base/
    mmBERT-base/
    Qwen3-4B-Base/
  retriever.pt
  mmbert.pt
  qwen_base.pt
  qwen.pt
  qwen2.pt
```

All presets use the fp32 SPECTER3 retriever with bf16 CUDA autocast where supported and `+rr` search. Balanced and Accurate require the full verified bundle. Fast also accepts the [smaller download](../README.md#neural-quickstart) with all Qwen weights omitted. Only the following readers and temperature keys are used for each preset.

| Preset | Reader files | Final scores | Temperature keys used |
| --- | --- | --- | --- |
| `fast` | `mmbert.pt` | mmBERT on 8 candidates | `mmbert` |
| `balanced` (default) | `mmbert.pt`, `qwen_base.pt`, `qwen.pt` | mmBERT or blended Qwen scores on 12 candidates | `mmbert`, `qwen` |
| `accurate` | `mmbert.pt`, `qwen_base.pt`, `qwen.pt`, `qwen2.pt` | mmBERT, first Qwen or the two-reader mean | `mmbert`, `qwen_pair` |

The root manifest binds `ror_version`, `tau=0.50`, `cards=qcards-v2.1@96`, `retriever_precision=fp32+bf16` and a SHA-256 for every other file, including the nested registry manifest. The release binds the same retriever, index, rich table, version and record count. The loader rejects unlisted files, missing required files, symbolic links, incompatible metadata and checksum failures before serving. Only readers used by the preset are loaded.

Keep the printed manifest digest outside the bundle and pass it as `manifest_sha256=` to pin the trusted root. Optionally pass `ror_version=` to require a specific release. Without an external pin, local checks establish internal consistency only. Models are loaded locally with remote code disabled.

### Probability calibration

v2.1.0 uses 0.7589 for mmBERT, 0.5243 for routed Balanced and 0.5166 for routed Accurate, including rows that skip the second reader. These probabilities are model estimates. Calibration against a new population has not been established.

For new releases, supply positive finite temperatures fitted separately for the final readers and the accurate pair on an approved calibration split. The loader requires explicit values. A temperature of `1.0` passes through the original probability and provides no evidence of calibration quality. The serving API does no fitting. Fit and validate the temperatures for the selected checkpoints before describing deployed scores as calibrated.

For routing and blending, the implementation clips probabilities to `[0.00001, 0.99999]` before converting them back to logits. For routing only, v2.1.0 multiplies mmBERT logits by 1.5 for Balanced or 1.1 for Accurate. A resulting probability strictly between 0.02 and 0.98 triggers Qwen on twelve candidates. Balanced combines 75% of the first Qwen logit with 25% of the original mmBERT logit on the first eight candidates. The other four use Qwen alone. Accurate calls the causal reader only if any bidirectional score falls strictly between 0.10 and 0.90, then averages the two probability vectors. Otherwise it uses the first reader alone.

Before shared-name abstention, the API retains every final probability `p >= 0.50` and reports `sigmoid(logit(p) / T)` for that stage, preserving 0.50 and 1 exactly. Positive temperature scaling preserves the decision boundary. It cannot change the returned IDs or routing.

## Opt-in TIMO adapter

The existing `s2aff_lightgbm` variant continues to use `s2aff.timo.interface`. Configure a separate v2 variant with the `v2` extra and the four class paths below. Extract the bundle directly into `artifacts_dir` so its root manifest is available at startup.

```yaml
instance: s2aff.timo.interface_v2.Instance
prediction: s2aff.timo.interface_v2.Prediction
predictor: s2aff.timo.interface_v2.Predictor
predictor_config: s2aff.timo.interface_v2.PredictorConfig
```

`Predictor(config, artifacts_dir)` loads one model. `predict_batch(instances)` returns one `Prediction` per instance. Set `S2AFF_V2_PRESET`, `S2AFF_V2_DEVICE`, `S2AFF_V2_CUDA_GRAPHS`, `S2AFF_V2_ROR_VERSION`, `S2AFF_V2_MANIFEST_SHA256` and `S2AFF_V2_SHARED_NAME_GUARD` at startup as needed. Defaults match the Python API. Call `close()` when the predictor shuts down.

| Meaning | v0.300 | v2 |
| --- | --- | --- |
| Request | `raw_affiliation` string | Same string field |
| Linked organizations | One `ror_id` and `display_name` | `ror_ids` array containing zero or more IDs. Resolve names against the returned ROR version. |
| Confidence | One LightGBM `score` | `probabilities` array aligned one-to-one with `ror_ids` |
| Abstention | Empty ID and name, score 0 | `ror_ids: []` and `probabilities: []` |
| Provenance | Optional `ror_version` | Required `ror_version`, `preset` and `routed`, including abstentions |
| Parsed components | `main`, `child` and `address` | Omitted |

Consumers should iterate over the ID and probability pairs. The first ID is the first retained retrieval candidate and can have a lower probability than a later ID.
