# S2AFF v2 offline pipeline

The research pipeline lives under `s2aff.v2`. The v0.300 entry point and TIMO interface retain their existing behavior. This branch does not publish models. Keep runs and data outside the package, for example under `scratch/`.

## Environment and verification

Use Python 3.11, a Rust toolchain and local model snapshots. The v2 extra uses the same Torch and Transformers installation as v0.300. Run the following from the repository root in Bash with the virtual environment activated. `B` is the benchmark root. `M` contains the local `Qwen3-1.7B-Base`, `mmBERT-base` and `specter3-base` snapshot directories.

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

The integration tests use the pinned benchmark, pre-downloaded tokenizers and archived predictions. Without `S2AFF_BENCH`, CI runs the portable fixtures. The full legacy suite also needs the v0.300 model files. The reference-card test compares SHA-256 digests of ordered UTF-8 cards, token sequences and readout positions on a seed-0 sample of 100 `t2_dev` rows for each reader.

## Registry refresh

A release contains rich reader records, dense passages, the ROR ancestor graph, successor and GRID maps, an exact-search matrix and a checksum manifest. Supply the pinned Wikidata supplement to reproduce the benchmark. The optional supplement must contain `ror_id` and `names`. Use a fresh directory per retriever and release.

```bash
python update_ror.py v2 --dump "$DUMP" --wikidata "$WIKI" \
  --base "$M/specter3-base" --checkpoint "$RETR" --out "$RELEASE" --device cuda
```

Always include the `v2` subcommand for local work. Running `update_ror.py` with no arguments invokes the legacy S3 publishing workflow. To prepare metadata before any retriever is trained, call `s2aff.v2.ror_rich.build_release(dump, directory, wikidata)` with `Path` arguments. Set `R` to that directory or an existing release.

The retriever encodes up to 512 query and 256 passage tokens. Its master weights stay in fp32 with bf16 CUDA autocast. Withdrawn records are excluded from retrieval and hard negatives. Written identifiers are resolved through unambiguous successors. Segment retrieval starts with the top four whole-query results and interleaves two rounds from the segments.

## Data and training

Only the automated overlap guard processes the sealed holdout. It immediately hashes text views and paper IDs and reports aggregates. No scores, labels, row identifiers or per-row hashes for that holdout are written. For production strings the guard checks **every occurrence by string ID**, including alternate spellings. It also removes collisions under the retriever's v2 fold key. The raw production reader decodes the leading ID and affiliation string only.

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

After Gate B, use the winning Qwen recipe from the final ablation and Arm 2 for mmBERT. The earlier `clean_no_s2` and `clean_h1_s2` commands remain available for reproducing the initial study. The amended training run uses seeds 20261216 and 20261217 and the original audited teacher pair.

Build the balanced arms with the ablation data builder, the corrected hard pseudo-labels, certified cross-fit rankings and audited gold patches. Rank the additional S2 inputs with the full certified retriever and `+rr` before filtering the knowledge examples. Recheck all holdouts including the extended S2 development set and the blind hash guard. The arm file, `guard.json` and `provenance.json` go under `$H2/data`. Put the ID-only top-24 lists in matching row order under `$H2/xfit5_wdx`. The guard binds the arm, input gold, teacher output, ranking file and provenance to their SHA-256 digests.

```bash
ARM=arm2_h2_abstain_know
python -m s2aff.v2.train_reader --clean-provenance --model base --base "$M/mmBERT-base" \
  --arm "$ARM" --h2 "$H2/data/$ARM.jsonl" --bce-norm lists --seed 20261216 \
  --gold "$G" --pseudo "$P" --lists "$H2/xfit5_wdx/$ARM.jsonl" \
  --rich "$R/ror_rich.jsonl" --out "$MM16"
```

For Qwen use `--model qwen3-1.7b`, the Qwen snapshot and `--bce-norm candidates`. The balanced row weight scales the per-list mean for mmBERT and the candidate weights for Qwen. Optional links carry zero loss and former links have weight two. Training restores missing required targets before shuffling. Evaluation uses the retrieved lists as supplied.

## Evaluation and live parity

`predict` generates one directory per reader and retrieval variant. Run the Qwen example with `--verify-merge` and a separate output directory to check 200 seed-0 `t2_dev` answers before using the merged reader. The merge is computed in fp32. CUDA serving uses an fp16 backbone and an fp32 head.

CUDA inference groups requests by padded length, number of readouts and whether the attention mask contains padding. This keeps the GPU reduction shapes stable when the same string appears alone or in a batch. Queries use 32-token buckets with up to 2,048 tokens per group. Readers use 64-token buckets. Qwen groups have up to 8 lists and 1,024 tokens, mmBERT groups up to 16 lists and 4,096 tokens. A longer list runs alone. Partial groups repeat their last row internally and discard the extra outputs. Padding costs extra computation for small requests. The optimizer and passage index builder keep their original batching.

Use the same software revision and GPU type for the saved and live paths when checking numerical agreement. Record any comparison to older rankings separately, since a different kernel or GPU can change scores near a decision threshold. Keep the original rankings with their training run.

```bash
python -m s2aff.v2.predict --bench "$B" --model qwen3-1.7b --base "$M/Qwen3-1.7B-Base" \
  --checkpoint "$Q1" --rich "$RELEASE/ror_rich.jsonl" --lists "$EVAL5/rr" --out "$Q1_OUT"
python -m s2aff.v2.eval --bench "$B" --system mm="$MM_OUT" --system q1="$Q1_OUT" \
  --system q2="$Q2_OUT" --system q3="$Q3_OUT" --ensemble pair=q1,q2 \
  --seeds mean=q1,q2,q3 --pareto mm q1 q2 --pair accurate balanced --out "$SCORES"
python -m s2aff.v2.bench --bench "$B" --preset balanced --retriever-base "$M/specter3-base" \
  --retriever "$RETR" --release "$RELEASE" --mm-base "$M/mmBERT-base" --mm "$MM" "$MM_OUT" \
  --qwen-base "$M/Qwen3-1.7B-Base" --qwen "$Q1" "$Q1_OUT" --out "$LIVE"
```

For `fast` omit Qwen. For `accurate` add the second `--qwen` checkpoint and output pair. For `single_qwen` omit mmBERT. Use `--plain` with plain offline predictions. The full benchmark times three batched passes and one single-row pass over each suite, then checks at least 99.95% live/offline agreement and 100% batch-size agreement. `--smoke` checks 200 rows per suite and cannot certify full coverage.

All decisions use a fixed probability threshold of 0.50. Both cascades route rows when any fast-reader probability lies in the open interval (0.02, 0.98). The accurate preset averages aligned probabilities before thresholding. Exact answers include every required record and no records outside the required and optional sets. Paired intervals use 2,000 bootstrap draws with seed 0. The `old_test` macro weights its 11 sources equally and resamples within each source. Three-seed summaries include sample SD and can be paired by name. Baseline JSONL files can supply `id` and `ror_ids` instead of candidate probabilities.
