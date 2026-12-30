# Serving the v2 pipeline

## Python API

Install the `v2` extra on Python 3.11 using the [offline setup](V2_PIPELINE.md#environment-and-verification). The example assumes you are in the `v2.1.0` directory from the [quickstart](../README.md#neural-quickstart), with `bundle/` as a child. Open one model for the lifetime of the service. Both `from s2aff import S2AFFV2` and `from s2aff.v2 import S2AFFV2` work.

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

A string returns an `AffiliationResult`. A list returns one result per input in the original order, including repeated strings. Each distinct string in a call runs once, and repeated strings receive independent copies of its result. An empty list returns `[]`. Each match retains its position in the final retrieval order. Abstention returns two empty lists and the same metadata as a match. `routed` is true only when mmBERT deferred the row to Qwen.

The default device is CUDA when available and CPU otherwise. Specify `device="cpu"` or an indexed device such as `"cuda:0"` to override it. CUDA processes blocks of up to 512 inputs. CPU runs each affiliation independently to prevent neighboring inputs from changing floating-point results. Use the same models, device and software stack when comparing single and batched results. CUDA graph replay is on by default for supported shapes. Pass `cuda_graphs=False` to force eager execution. CPU always uses eager execution. One model can be shared between threads: its `predict` calls run one at a time, so a cold CUDA graph capture never overlaps another request. `close()` waits for the running call, and later calls raise an error. Drain requests before calling `close()` or leaving the context.

### Shared-name abstention

Starting with bundle 2.0.1, all three presets abstain by default when a bare name or acronym matches unrelated active ROR records. The rule uses the whole input, including the nine-token limit and the reference handling of “The”, punctuation and long numbers. A parent, child or related connection counts only through other matching records. When the matching companies resolve to one main record, as with “Delphi Automotive”, normal inference stands. Generic descriptions alone never trigger this rule. The v2.1.0 index also checks name variants with ampersands and plus signs normalized to “and”.

The API checks the rule before scoring. A match returns two empty output arrays and preserves `routed`. Fast never routes, so its matches skip all models. Balanced and Accurate still run retrieval and mmBERT to report `routed`, but skip Qwen for matches. The underlying candidate lists, probabilities and routing decisions stay available to raw reader and cascade benchmarks. To recover the original answers, use `S2AFFV2.from_pretrained("./bundle", shared_name_guard=False)` or set `S2AFF_V2_SHARED_NAME_GUARD=false` in TIMO. Explicit `True` requires the index. Omitting the setting honors the bundle default, so archived 2.0 bundles without an index retain their original behavior. Index and manifest checks run even with the rule disabled.

### Packed and fused CUDA inference

The accelerated path requires one NVIDIA GPU (SM80+), PyTorch with FlashAttention, Transformers 4.57.6 and Triton. SPECTER3 reuses the instruction prefix in a 2,048-token pack. Retrieval scans a bf16 index and rescores the top 64 cards in fp32. mmBERT uses a 4,096-token pack and runs lists longer than 1,024 tokens alone. Each of these two encoders captures one CUDA graph.

**v2.1.0 (Option C)** loads one Qwen3-4B base for the bidirectional and causal adapters. Balanced merges its single adapter on load. Accurate keeps separate adapters on the shared base until it chooses the serving precision. PackedQwen runs eagerly with variable-length FlashAttention-2, even when CUDA graphs are enabled.

- **Native Triton FP8** is certified on L40S (SM89). On SM89 and newer, including Hopper and Blackwell, a local numerical probe checks accuracy and bitwise invariance to row position and matrix height before enabling FP8. Each reader gets its own merged, per-channel E4M3 projections. Activations use per-row scales and packs of up to 4,096 tokens without filler. BF16 residuals and an fp32 classification head remain.
- **Pure FP16** is the default for Ampere and the fallback when FP8 is unavailable. Set `S2AFF_QWEN_FP8=0` before loading to force it. Short lists share a static `M=2048` shape to keep reductions invariant. Longer lists run alone without truncation. On L40S the Balanced / Accurate singleton p99 was 117 / 225 ms in FP16 versus 47 / 66 ms in FP8. See [all measurements](V2_PERFORMANCE.md).
- **Disable PackedQwen** with `S2AFF_PACKED_QWEN=0` to use fused padded projections where supported. `cuda_graphs=False` disables replay independently. The v2.0.1 1.7B readers always retain the FusedQwen path and its padded graph buckets on supported stacks.

If FP8 compilation, memory allocation or finite-logit validation fails, all packed Qwen readers retry together in FP16 before the pipeline falls back to the reference path. Unsupported stacks use reference execution. CUDA devices without native bf16, including T4, keep the retriever in fp32 for eager execution and capture. CPU execution is eager.

Keep weights immutable while serving. Loading an encoder state dict retires packed retriever copies or the FP16 Qwen caches. Once FP8 warm-up succeeds and the replaced FP16 storage is released, the reader rejects state-dict reloads. Close the model and reopen the bundle to change weights.

## Local bundle

Use the [pinned v2.1.0 download](../README.md#neural-quickstart) for inference. Keep the attribution files alongside `bundle/`. For the historical 1.7B release, sync `s3://ai2-s2-research-public/s2aff-release/v2.0.1/` into a separate directory and pin `a63c61120badfe3b00bcd982b00771fd06a7d2a324fe89f2056c5601683d4a76`. The following commands are for maintainers building a new release.

Build the registry with the [offline release workflow](V2_PIPELINE.md). Use the SHA-256 from retriever certification as an independent pin. The exporter checks both the checkpoint and the registry against it. Export to a new directory on the same machine as the three original model snapshots.

```bash
python -m s2aff.v2.export --models "$M" --bench "$B" \
  --retriever "$RETR" --retriever-sha256 "$CERTIFIED_SHA256" --release "$RELEASE" \
  --mm "$MM" --qwen "$Q1" --qwen "$Q2" --temperatures "$TEMPERATURES" \
  --version 2.1.0 --amp --cards qcards-v2.1@96 --qwen-base Qwen3-4B-Base --shared-qwen-base \
  --routing-sharpen-balanced 1.5 --routing-sharpen-accurate 1.1 \
  --routed-blend-weight-balanced 0.25 --routed-blend-weight-accurate 0 \
  --second-reader-band 0.1 0.9 --device cuda --out "$BUNDLE"
```

Use `mm-v210` for `MM`, `v32-bi-4b` for `Q1` and `w25-ca4b` for `Q2`. Order matters because only the first reader serves Balanced. `TEMPERATURES` points to a JSON object with positive fitted values for `mmbert` and `qwen`, plus `qwen_pair` for two adapters. See [probability calibration](#probability-calibration).

Export also requires `$B/sources/ror/<ror_version>-ror-data.json` and `$B/analysis/convention/company_main.tsv`. The source dump must match the registry manifest. The exporter builds a sorted index from native names and records the rule version, default, key count and both input hashes. Regenerate it with each registry change. Inference needs only the bundle.

The exporter draws 200 rows from `$B/v2/data/t2_dev.jsonl` with seed 0. It retrieves 12 candidates per row with `+rr` once and reuses those lists throughout. The shared export stores one fp16 backbone, compact fp16 adapters and fp32 heads. The check compares the unmerged fp16 reader with the reloaded bundle reader, including the mean of the two readers when supplied. **Any changed answer at 0.50 blocks publication.** CUDA is the default. An explicit `--device cpu` runs fp16 on CPU for local fixtures and records that device. Use the target GPU for release verification.

The CLI prints the manifest SHA-256, ROR version, sample digest, device, adapter hashes, flip counts and maximum probability changes. It verifies the staged inventory before renaming the directory. The bundle contains tokenizer and configuration files, with all serving weights in the top-level checkpoints. It excludes training state and sampled data. Keep the published directory immutable.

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

All presets use the fp32 SPECTER3 retriever with bf16 CUDA autocast where supported and `+rr` search. Include the following reader files and corresponding snapshots for the desired presets. The complete release can serve all three presets.

| Preset | Reader files | Final scores | Required temperature keys |
| --- | --- | --- | --- |
| `fast` | `mmbert.pt` | mmBERT on 8 candidates | `mmbert` |
| `balanced` (default) | `mmbert.pt`, `qwen_base.pt`, `qwen.pt` | mmBERT or blended Qwen scores on 12 candidates | `mmbert`, `qwen` |
| `accurate` | `mmbert.pt`, `qwen_base.pt`, `qwen.pt`, `qwen2.pt` | mmBERT, first Qwen or the two-reader mean | `mmbert`, `qwen_pair` |

The root manifest binds `ror_version`, `tau=0.50`, `cards=qcards-v2.1@96`, `retriever_precision=fp32+bf16` and a SHA-256 for every other file, including the nested registry manifest. The release binds the same retriever, index, rich table, version and record count. The loader rejects unlisted files, missing files, links, incompatible metadata and checksum failures before serving. Only readers used by the preset are loaded.

Keep the printed manifest digest outside the bundle and pass it as `manifest_sha256=` to pin the trusted root. Optionally pass `ror_version=` to require a specific release. Without an external pin, local checks establish internal consistency only. Models are loaded locally with remote code disabled.

### Probability calibration

v2.1.0 uses 0.7589 for mmBERT, 0.5243 for routed Balanced and 0.5166 for routed Accurate, including rows that skip the second reader. Historical v2.0.1 uses 1.0 for each stage. Its probabilities are model estimates. Calibration against a new population has not been established.

For new releases, supply positive finite temperatures fitted separately for the final readers and the accurate pair on an approved calibration split. The loader requires explicit values. A temperature of `1.0` passes through the original probability and provides no evidence of calibration quality. The serving API does no fitting. Fit and validate the temperatures for the selected checkpoints before describing deployed scores as calibrated.

For routing only, v2.1.0 multiplies mmBERT logits by 1.5 for Balanced or 1.1 for Accurate. A resulting probability strictly between 0.02 and 0.98 triggers Qwen on twelve candidates. Balanced combines 75% of the first Qwen logit with 25% of the original mmBERT logit on the first eight candidates. The other four use Qwen alone. Accurate calls the causal reader only if any bidirectional score falls strictly between 0.10 and 0.90, then averages the two probability vectors. Otherwise it uses the first reader alone.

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

## Low-level serving context

This example targets the historical v2.0.1 merged checkpoints. Use `from_pretrained` above for the v2.1.0 shared base.

Load the local release and verified reader checkpoints from the [offline pipeline](V2_PIPELINE.md). The following example uses the balanced preset. The same context accepts an index and any number of scorers, including both Qwen seeds for the accurate preset.

```python
from s2aff.v2.cascade import Cascade
from s2aff.v2.predict import load_scorer
from s2aff.v2.qcards import Table
from s2aff.v2.reader import MMBERT, QWEN
from s2aff.v2.retriever import Index
from s2aff.v2.serving import cuda_graphs


def serve(requests, models, release, retriever, mm_checkpoint, qwen_checkpoint):
    """Yield predictions for batches of affiliation strings using local Path arguments."""
    index = Index.load(models / "specter3-base", retriever, release, "cuda")
    table = Table(release / "ror_rich.jsonl")
    mm = load_scorer(MMBERT, models / "mmBERT-base", table, mm_checkpoint, "cuda", live=True)
    qw = load_scorer(QWEN, models / "Qwen3-1.7B-Base", table, qwen_checkpoint, "cuda", live=True)
    pipeline = Cascade(index, mm, [qw], preset="balanced", rr=True)
    with cuda_graphs(index, mm, qw):
        for texts in requests:
            yield pipeline.predict(texts)
```

## Retrieval

On CUDA, `+rr` encodes strings and their segments together. The normal K8 and K12 path batches up to 512 queries and scores groups of 32. Each list keeps the first K + 2 entries of the depth-50 ranking. Any exact tie or NaN among them reranks that group of 32 at depth 50, so ties keep the original order. Round-robin choices separated by at most 0.00025 revert to the original per-query reductions. This bound covers roundoff in the fp32 dot products of 1,024-dimensional unit vectors. It does not change a decision threshold. Other depths or precision settings keep the original reductions. Dynamic batches encode segments separately.

## CUDA graphs

The Python and TIMO entry points manage the graph context automatically. With the low-level API, enter it once per model and drain outstanding requests before exiting. Keep models in evaluation mode on one device with immutable weights. Exit and reopen the context when replacing a model. Loading a state dict retires that encoder's cached graphs. Exiting releases the graph buffers after pending copies finish.

PackedQwen runs eagerly. The padded Qwen graph details and two-stream measurements below apply to the historical v2.0.1 FusedQwen readers. The rest of this section describes the exact fixed-shape path, which serves CUDA stacks without packed and fused support. Each encoder captures on first use of a supported padded shape. On supported NVIDIA devices with Triton, the loader checks every new shape against the original encoder. A hidden-state difference selects the original graph for that shape. Missing Triton leaves ordinary graph replay available. The retriever, mmBERT and the first Qwen reader of one context share a graph memory pool, a replay stream and a lock on each device. Each further Qwen reader gets its own pool, stream and lock. The stream serializes copies, replay and output cloning, so neither a later request nor another stage's graph can overwrite a returned result. Warm representative requests before measuring latency. Allow for extra GPU memory per captured shape.

- Graphs use the Transformers 4.57.6 SDPA mask contract and are verified bit-identical to eager execution across PyTorch 2.6 through 2.10 (with or without Triton, matching eager execution in the same environment; published benchmark numbers use PyTorch 2.10). The retriever retains fp32 weights and disables the bf16 autocast cache during warm-up and capture. Only its large fixed buckets combine Q/K/V and gate/up projections using private bf16 copies. Readers use fp16 encoders and the existing fp32 head. On the exact path, both Qwen seeds keep separate projections to preserve the original rounding on small batches. Accurate scores both seeds from one upload on two CUDA streams, then averages them in the original order. On CPU, or when the readers sit on different devices or need different inputs, the seeds run one after the other. Merge Qwen adapters before serving.
- On the exact path, each encoder has at most 16 shapes; fused Qwen readers use the same 16 reader shapes. Query widths advance by 32 through 512 tokens. Reader widths advance by 64 through 1,024. Each width has one batch height from the existing token and batch limits.
- Graphs that share a memory pool add little beyond the largest captured shape. On a 10 GB RTX 3080, peak reserved memory fell from 11.7 to 9.0 GiB for `balanced` and from 7.7 to 5.8 GiB for `fast` ([local table](V2_PERFORMANCE.md#local-rtx-3080)). Balanced graphs then ran 31% faster than eager instead of four times slower. Accurate needs about 11 GB for its weights alone. If a GPU still spills into host memory, pass `cuda_graphs=False`.
- CPU, dynamic batches, unsupported configurations, unpadded causal inputs and longer sequences use eager inference. No extra truncation is applied. A failed capture logs a warning and uses eager inference for that shape for the rest of the context.

## Measuring CUDA graphs

For v2.1.0 and historical v2.0.1 comparisons, see [measured throughput, singleton latency, memory and parity](V2_PERFORMANCE.md). The primary measurements used `TOKENIZERS_PARALLELISM=true` and `RAYON_NUM_THREADS=16`. A separate stock run used the frozen `false` setting.

For each preset, run the [live benchmark](V2_PIPELINE.md#evaluation-and-live-parity) with `--cuda-graphs` and a fresh `--out` directory. The benchmark computes an eager reference using the same live stages on each suite, warms the graph shapes across that suite, then times repeated batches and single calls. Preparation of the reference and initial capture are outside the timed region. The reported resident memory includes the warmed graph buffers.

`benchmark.json` records `captured_shapes` per encoder, `warmup_vs_eager` and `graph_vs_eager`. Each parity block counts matching answer sets, candidate order, routing and probability vectors. Any disagreement with eager, between timed repetitions or between singleton and batched graph predictions fails the graph check. At least one successful capture per suite is required. Inspect per-stage counts for partial fallback. Use a separate run without the flag for timed eager throughput. The saved offline prediction comparison retains its existing 99.95% answer criterion.
