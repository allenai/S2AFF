# S2AFF v2 offline pipeline

The research pipeline lives under `s2aff.v2`. See [Serving v2](V2_SERVING.md) for the verified local bundle, Python API and opt-in multi-organization TIMO adapter. The v0.300 entry point and TIMO interface retain their existing behavior. Model artifacts ship separately from the Python wheel. Keep runs and data outside the package, for example under `scratch/`.

## v2.1.0 release inputs

Option C uses `mm-v210`, bidirectional `v32-bi-4b` and causal `w25-ca4b`, in that order. Place `Qwen3-4B-Base` alongside `mmBERT-base` and `specter3-base`. Use the [shared-base export command](V2_SERVING.md#local-bundle) for `qcards-v2.1@96`, the shared-name index, routing settings and the two adapter files. Pin the resulting manifest independently. Recheck held-out overlap and [serving parity](V2_PERFORMANCE.md) for a new export.

The 1.7B training, prediction and ensemble examples below document the v2.0.1 workflow. For current inference, use the [v2.1.0 quickstart](../README.md#neural-quickstart).

## Environment and verification

Use Python 3.11 and local model snapshots. Rust is optional for v2 inference. The commands below build the matching native extension to test the legacy pipeline as well. Run the following from the repository root in Bash with the virtual environment activated. `B` is the benchmark root. `M` contains the local `Qwen3-1.7B-Base`, `mmBERT-base` and `specter3-base` snapshot directories.

```bash
uv venv --python 3.11
uv pip install -e s2aff_rust -e '.[v2]'
source .venv/bin/activate
uv pip check
uv lock --check
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export S2AFF_ROR_VERSION=v2.15-2026-10-20
export S2AFF_BENCH="$B" S2AFF_SNAPSHOTS="$M"
python -m pytest -q tests/test_v2_*.py
S2AFF_PIPELINE=rust python -m pytest --run-requires-models -q
```

With the benchmark configured, the provenance test includes the automated hash-only overlap audit. The integration tests use the pinned benchmark, pre-downloaded tokenizers and archived predictions. Without `S2AFF_BENCH`, CI runs the portable fixtures. The full legacy suite also needs the legacy model files. The reference-card test compares SHA-256 digests of ordered UTF-8 cards, token sequences and readout positions on a seed-0 sample of 100 `t2_dev` rows for each reader.

## Registry refresh

A release contains rich reader records, dense passages, the ROR ancestor graph, successor and GRID maps, an exact-search matrix and a checksum manifest. Supply the pinned Wikidata supplement to reproduce the benchmark. The optional supplement must contain `ror_id` and `names`. Use a fresh directory per retriever and release.

```bash
python update_ror.py v2 --dump "$DUMP" --wikidata "$WIKI" \
  --base "$M/specter3-base" --checkpoint "$RETR" --out "$RELEASE" --device cuda
```

Always include the `v2` subcommand for local work. Running `update_ror.py` with no arguments invokes the legacy S3 publishing workflow. To prepare metadata before any retriever is trained, call `s2aff.v2.ror_rich.build_release(dump, directory, wikidata)` with `Path` arguments. Set `R` to that directory or an existing release.

The retriever encodes up to 512 query and 256 passage tokens. Its master weights stay in fp32 with bf16 CUDA autocast. Withdrawn records are excluded from retrieval and hard negatives. Written identifiers are resolved through unambiguous successors. Segment retrieval starts with the top four whole-query results and interleaves two rounds from the segments.

## Validation after scoring

For 2.0.1, `s2aff.v2.eval.inputs(bench, "validation")` joins the 2,271 original rows with 84 rows from `gold/test29k/shared_rule/labels_shared_rule_moved.jsonl`. The loader verifies the supplement’s SHA-256, unique IDs and empty allowed sets. Use `lists eval` to regenerate candidate lists for all 2,355 rows. The original validation file and training exclusions remain frozen. The 84 rows were selected after test scoring and now exercise the [shared-name rule](V2_SERVING.md#shared-name-abstention). Exclude them from the headline test set.

## Data and training

During training, only the automated overlap guard processes the sealed holdout. It immediately hashes text views and paper IDs and reports aggregates. No scores, labels, row identifiers or per-row hashes for that holdout are written. For production strings the guard checks **every occurrence by string ID**, including alternate spellings. It also removes collisions under the retriever's v2 fold key. The raw production reader decodes the leading ID and affiliation string only.

```bash
python -m s2aff.v2.prepare --bench "$B" --out "$CLEAN"
G="$CLEAN/v2_clean_gold.jsonl"
U="$CLEAN/v2_unlabeled_prod.jsonl"
python -m s2aff.v2.lists bootstrap --gold "$G" --unlabeled "$U" \
  --xfit4 "$XFIT4" --gap-lists "$GAP4" --unlabeled-lists "$RAW4" --out "$BOOT"
```

`XFIT4` contains the six gold and ROR ranking files. `GAP4` and `RAW4` are round-4 candidate-only JSONL files for the S2 gold rows and unlabeled pool. Each line must contain only `id` and `candidates`. Bootstrap synthetic former examples retain their curated rankings. Use the `manifest.json` counts and SHA-256 digests to verify every transfer. Both trainers recheck audit status and file hashes. Pseudo-labels must also match the audited production ID and text.

Use `--smoke 200` in a fresh output directory before each new training job type. The examples below show the respective full-run arguments. Run them only within the approved compute budget. Each output directory must be new. Training records the command, configuration, seed, losses, row counts and a SHA-256 sidecar for the final weights. No optimizer state is published.

```bash
python -m s2aff.v2.train_reader --clean-provenance --model qwen3-1.7b \
  --arm teacher --seed 20261216 --bce-norm "$NORM" --base "$M/Qwen3-1.7B-Base" \
  --gold "$G" --rich "$R/ror_rich.jsonl" --lists "$BOOT/gold.jsonl" --out "$T1"
python -m s2aff.v2.pseudo --base "$M/Qwen3-1.7B-Base" --gold "$G" --unlabeled "$U" \
  --lists "$BOOT/unlabeled.jsonl" --rich "$R/ror_rich.jsonl" --meta "$R/ror_meta.jsonl" \
  --teachers "$T1/reader.adapter.pt" "$T2/reader.adapter.pt" --out "$PSEUDO"
P="$PSEUDO/pseudo_clean_30k.jsonl"
python -m s2aff.v2.train_retriever --clean-provenance --fold-key v2 \
  --base "$M/specter3-base" --gold "$G" --pseudo "$P" --gap-lists "$BOOT/s2gap_train.jsonl" \
  --passages "$R/passages.jsonl" --out "$FULL"
```

Compare `candidates` and `lists` once on the first teacher seed. Reuse the selected run and apply its normalization to seed 20261217. The two teachers must agree on the answer at K=24. Every probability from each teacher must be strictly below 0.02 or above 0.98. Ancestors of accepted positives become optional. The pipeline never consults discarded silver labels.

For cross-fitting, run the same retriever command with `--holdout 0/2` and `--holdout 1/2`. Build one index per checkpoint using the refresh command. The fold checkpoint at position i must have held out fold i. The full checkpoint supplies both evaluation variants.

```bash
python -m s2aff.v2.lists crossfit --gold "$G" --unlabeled "$U" --pseudo "$P" \
  --base "$M/specter3-base" --weights "$F0" "$F1" --releases "$R0" "$R1" --out "$XFIT5"
python -m s2aff.v2.lists eval --bench "$B" --base "$M/specter3-base" \
  --weights "$RETR" --release "$RELEASE" --out "$EVAL5"
python -m s2aff.v2.eval --bench "$B" --retrieval --successors "$RELEASE/successors.json" \
  --system r4="$EVAL4/plain" --system r4rr="$EVAL4/rr" \
  --system r5="$EVAL5/plain" --system r5rr="$EVAL5/rr" \
  --pair r5 r4 --pair r5rr r4rr --gate-b r5rr r4 --out "$GATE_REPORT"
```

The Gate B command exits unsuccessfully on a regression exceeding 0.05 points on `old_test` K=8 or no improvement on PDF K=8. It compares unrounded paired counts. Completeness at 8, 12 and 24 includes empty gold sets. First and deepest MRR at 24 use only nonempty gold. Results include the comparable `+rr` baseline separately.

### Balanced S2 readers

The H2 ablation selected Arm 2 for both Qwen and mmBERT. To reproduce it after Gate B, train each backbone on the rebuilt Arm 2 inputs with seeds 20261216 and 20261217. Run a 200-row GPU smoke first for each backbone by adding `--smoke 200` to its first seed and using a separate output directory. The earlier `clean_no_s2` and `clean_h1_s2` options are for historical reproduction.

Build the balanced arms with the ablation data builder, the corrected hard pseudo-labels, certified cross-fit rankings and audited gold patches. Rank the additional S2 inputs with the full certified retriever and `+rr` before filtering the knowledge examples. Recheck all holdouts including the extended S2 development set and the blind hash guard. The arm file, `guard.json` and `provenance.json` go under `$H2/data`. Put the ID-only top-24 lists in matching row order under `$H2/xfit5_wdx`. The guard binds the arm, input gold, teacher output, ranking file and provenance to their SHA-256 digests.

```bash
ARM=arm2_h2_abstain_know
python -m s2aff.v2.train_reader --clean-provenance --model base --base "$M/mmBERT-base" \
  --arm "$ARM" --h2 "$H2/data/$ARM.jsonl" --bce-norm lists --seed 20261216 \
  --gold "$G" --pseudo "$P" --lists "$H2/xfit5_wdx/$ARM.jsonl" \
  --rich "$R/ror_rich.jsonl" --out "$MM16"
python -m s2aff.v2.train_reader --clean-provenance --model qwen3-1.7b --base "$M/Qwen3-1.7B-Base" \
  --arm "$ARM" --h2 "$H2/data/$ARM.jsonl" --bce-norm candidates --seed 20261216 \
  --gold "$G" --pseudo "$P" --lists "$H2/xfit5_wdx/$ARM.jsonl" \
  --rich "$R/ror_rich.jsonl" --out "$QW16"
```

Repeat with seed 20261217 and fresh output directories. The balanced row weight scales the per-list mean for mmBERT and the candidate weights for Qwen. Optional links carry zero loss and former links have weight two. Training restores missing required targets before shuffling. Evaluation uses the retrieved lists as supplied.

## Evaluation and live parity

`predict` generates one directory per reader and retrieval variant. Run the Qwen example with `--verify-merge` and a separate output directory to check 200 seed-0 `t2_dev` answers before using the merged reader. The merge is computed in fp32. CUDA serving uses an fp16 backbone and an fp32 head.

CUDA inference groups requests by padded length, number of readouts and whether the attention mask contains padding. This keeps the GPU reduction shapes stable when the same string appears alone or in a batch. Queries use 32-token buckets with up to 2,048 tokens per group. Readers use 64-token buckets. Qwen groups have up to 8 lists and 1,024 tokens, mmBERT groups up to 16 lists and 4,096 tokens. A longer list runs alone. Partial groups repeat their last row internally and discard the extra outputs. Padding costs extra computation for small requests. The optimizer and passage index builder keep their original batching.

Use the same software revision and GPU type for the saved and live paths when checking numerical agreement. Independently regenerate the evaluation rankings on each target GPU before saving its offline reference. Keep the original Gate B rankings for model comparisons and report their differences from live rankings separately.

The H2 commands below reproduce the [approved checkpoint selection](V2_PREFREEZE_REPORT.md). Set `MM` to `model.weights.pt` from seed 20261216. Set `Q1` and `Q2` to the two `reader.adapter.pt` files in seed order. Generate predictions for both Qwen seeds and both mmBERT seeds. Use the first mmBERT seed for routing and keep the second as a control.

```bash
python -m s2aff.v2.predict --bench "$B" --model qwen3-1.7b --base "$M/Qwen3-1.7B-Base" \
  --checkpoint "$Q1" --rich "$RELEASE/ror_rich.jsonl" --lists "$EVAL5/rr" --out "$Q1_OUT"
python -m s2aff.v2.eval --bench "$B" --system mm="$MM_OUT" --system mm2="$MM2_OUT" \
  --system q1="$Q1_OUT" --system q2="$Q2_OUT" --ensemble qpair=q1,q2 --ensemble mpair=mm,mm2 \
  --pareto mm q1 q2 --pair accurate balanced --pair balanced fast --out "$SCORES"
python -m s2aff.v2.bench --bench "$B" --preset balanced --retriever-base "$M/specter3-base" \
  --retriever "$RETR" --release "$RELEASE" --mm-base "$M/mmBERT-base" --mm "$MM" "$MM_OUT" \
  --qwen-base "$M/Qwen3-1.7B-Base" --qwen "$Q1" "$Q1_OUT" --out "$LIVE"
```

For `fast` omit Qwen. For `accurate` add the second `--qwen` checkpoint and output pair. Use `--plain` with plain offline predictions. The full benchmark times three batched passes and one single-row pass over each suite, then checks at least 99.95% live/offline agreement and 100% batch-size agreement. `--smoke` checks 200 rows per suite and cannot certify full coverage.

The public API enables fixed-shape replay by default. The low-level benchmark defaults to eager mode for comparison. For [CUDA graph measurements](V2_SERVING.md#measuring-cuda-graphs), add `--cuda-graphs` to the same `bench` command and use a fresh output directory. The flag compares live eager and graph outputs for every measured row and records successful captures per encoder. The eager reference and graph warm-up run outside the timed passes. A difference in any ranked list, answer, route or probability fails graph parity.

All decisions use a fixed probability threshold of 0.50. Both cascades route rows when any fast-reader probability lies in the open interval (0.02, 0.98). The accurate preset averages aligned probabilities before thresholding.

### Gate 1 slice report

Supply a directory per system with `old_test.jsonl`, `t2_dev.jsonl`, `prod_dev.jsonl` and `s2_gap_dev.jsonl`. For a baseline, each row can contain just `id` and `ror_ids`. Reader combinations need the ordered candidates and probabilities. Every prediction file must match the suite's unique IDs exactly. Compare systems with repeated `--pair LEFT RIGHT` arguments.

```bash
python -m s2aff.v2.eval --bench "$B" --successors "$B/inputs/ror_maps.json" \
  --system candidate="$CANDIDATE" --system baseline="$BASELINE" \
  --pair candidate baseline --s2-gap-full "$S2_FULL_GOLD" --out "$REPORT"
```

The optional `--s2-gap-full` takes a development JSONL file with `_slice` on each row and requires `s2_gap_full.jsonl` in each system directory. Its `gold` rows must match the 1,817 adjudicated IDs, strings and required and optional sets. Omit the argument to score only the four standard suites. The optional `--successors` accepts the benchmark's `successor` field or a flat resolved map and applies it to both gold and predictions. The report includes SHA-256 hashes for supplied files.

| Suite | Reported slices in addition to `all` |
| --- | --- |
| `old_test` | `micro` (alias of `all`), `macro`, one `src:<name>` for each of the 11 sources, `setpoint_nl` and `former` |
| `t2_dev` and `prod_dev` | `kept` after adjudication |
| `s2_gap_dev` | `pdf` (1,066), `metadata` (751), `non_latin` (616), `pdf_non_latin` (304), `long_pdf` (>200 characters, 62) and `multiline_pdf` (189) |
| `s2_gap_full` | `gold` (1,817), `knowledge` (106) and `context_empty` (22) |

Each reader slice reports `exact` and `link_f1` in percent. Exact Match requires every required ID and allows optional IDs. Link F1 pools distinct row–ROR links before computing `2TP / (2TP + FP + FN)`. Optional-only matches contribute no counts. A slice with no required or erroneous links scores 100. The `old_test` macro averages the 11 source scores equally for both metrics.

Each pair reports left minus right in percentage points with a paired 95% percentile interval (2,000 draws, seed 0). Link F1 resamples the same whole rows for both systems and recomputes the ratio in every draw. Macro draws preserve each source's size. Three-seed summaries average the individual scores and report sample SD. An ensemble averages aligned probabilities before thresholding.

After checkpoint selection, use the [bundle exporter](V2_SERVING.md#local-bundle) to check fp16 merge parity and create the local serving directory.
