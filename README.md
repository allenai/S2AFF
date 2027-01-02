# S2AFF · Semantic Scholar Affiliations Linker

S2AFF turns a free-text affiliation into [Research Organization Registry](https://ror.org/) IDs. The neural API returns all matching organizations, including an empty list when it abstains. The [legacy API](#getting-started) remains available for applications that expect one best match.

## Neural quickstart

Install the `v2` extra from this checkout. The [0.302 wheel on PyPI](https://pypi.org/project/s2aff/0.302/) contains only the classic pipeline. Download the v2.1.0 release with the AWS CLI. Allow 11.91 GiB for all three presets or 4.04 GiB for Fast alone. Rust is optional.

```bash
uv venv --python 3.11
uv sync --locked --extra v2
source .venv/bin/activate
AWS_REGION=us-west-2 aws s3 sync --no-sign-request \
  s3://ai2-s2-research-public/s2aff-release/v2.1.0/ ./v2.1.0/
```

For **Fast only**, add `--exclude 'bundle/qwen*.pt' --exclude 'bundle/models/Qwen3-4B-Base/*'` to the sync command above and use `preset="fast"` below. Both downloads use the same manifest pin. Load once per service. Inference runs locally after the loader checks the inventory, digests and model settings.

```python
from s2aff import S2AFFV2

with S2AFFV2.from_pretrained(
    "./v2.1.0/bundle",
    preset="balanced",
    ror_version="v2.17-2026-12-14",
    manifest_sha256="9d092d33f0315e9aeeaf52ce05f11866f2d968ee96d07aac5b253acd65041f21",
) as model:
    text = "University of Washington, Seattle, WA"
    result = model.predict(text)
    batch = model.predict([text, "University of Michigan; Michigan State University"])
    assert result == batch[0]
    for item in batch:
        print(item.ror_ids, item.probabilities, item.routed)
```

### Choosing a preset

Start with **Balanced** for 457.9 affiliations/s and 97.590% weighted Exact on the S2 holdout. Choose **Fast** for throughput or **Accurate** for the highest measured Exact. All three retrieve with SPECTER3 and score eight candidates with mmBERT. Fast stops there. On uncertain rows, Balanced scores twelve candidates with a bidirectional Qwen3-4B reader and blends mmBERT logits for the first eight. Accurate uses a causal second reader when the first remains uncertain. Both readers share one 4B base in the bundle. See [routing and calibration](docs/V2_SERVING.md#probability-calibration).

| System | L40S lists/s | Weighted Exact | Weighted Link F1 | Pooled Exact | GROBID Exact | Non-Latin Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S2AFF v2.1.0 Fast | 960.4 | 97.113 | 98.510 | 96.244 | 95.775 | 94.299 |
| S2AFF v2.1.0 Balanced | 457.9 | 97.590 | 98.755 | 96.905 | 96.575 | 95.399 |
| S2AFF v2.1.0 Accurate | 281.5 | 97.822 | 98.879 | 97.126 | 96.800 | 95.819 |
| Setpoint Fast 2.17 | 937.0 | 95.782 | 97.767 | 94.591 | 93.400 | 91.958 |
| Setpoint Full 2.17 | 213.4 | 96.291 | 98.081 | 94.844 | 93.700 | 91.738 |
| OpenAlex v3 | 67.1 | 86.868 | 92.487 | 85.081 | 85.175 | 77.736 |
| S2AFF v0.300 | 128.4 | 74.921 | 83.414 | 71.282 | 72.550 | 58.072 |

These measurements cover the original v2.1.0 release, before the standalone-ID and input-limit fixes. Quality scores are percentages. Exact requires a complete allowed set of ROR IDs. The weighted columns cover the 11,963-row unseen holdout. Pooled Exact covers 28,916 retained v4 rows after moving 84 shared-name cases to validation. Throughput includes tokenization through postprocessing. Timings use eight warm batches of 512 on an L40S. Qwen uses native FP8. The v0.300 baseline uses optimized Rust and GPU inference. See [test results and Pareto plots](docs/V2_TEST_REPORT.md) and [latency, memory and parity](docs/V2_PERFORMANCE.md).

The 200,000-row follow-up estimates 97.649% Exact for Accurate from 10,522 labeled rows. Excluding 337 rows for paper disjointness gives 97.644%. Training and evaluation data are under `s3://ai2-s2-research-public/s2aff-release/v2_data/`.

### Migrating from v0.300

Keep using `S2AFF` and the original TIMO predictor for the legacy contract. To migrate, pass a string or list of strings to `S2AFFV2.predict`. Store the returned `ror_version` alongside the IDs. Iterate over aligned `ror_ids` and `probabilities` to preserve multiple affiliations. Both arrays are empty on abstention. The first ID reflects retrieval order and can have a lower probability than a later match. The [v2 TIMO adapter and schema guide](docs/V2_SERVING.md#opt-in-timo-adapter) show the field changes.

A standalone ROR URL, ROR code or GRID ID resolves directly when the registry supplies one target. IDs embedded in text still participate in scoring. Bare names shared by unrelated organizations can abstain. For example, `MIT` abstains in the published registry and `MIT, Cambridge, MA` supplies location context. See [input handling](docs/V2_SERVING.md#input-handling).

### Updating ROR for v2

Use [`python -m s2aff.v2.refresh --bundle`](docs/V2_PIPELINE.md#registry-refresh) with the downloaded bundle and a versioned ROR dump. [Download the Wikidata aliases and company mappings](docs/V2_PIPELINE.md#release-supplements) to reuse the v2.1.0 inputs. Omitting them changes candidate cards and can change abstentions.

The command creates a new directory with the same model weights. Pass the new manifest pin and `ror_version` when loading. The version argument checks the local registry. It never downloads one.

[v2.1.0 Pareto plots](docs/V2_TEST_REPORT.md) · [Model and data attribution](NOTICE) · [Registry refresh and verification](docs/V2_PIPELINE.md) · [Changelog](CHANGELOG.md)

## Legacy pipeline

The legacy model has three stages.

1. Raw affiliation strings are run through a NER transformer that parses them into main institute, child institute, and address components.
2. A retrieval index fetches top 100 candidates. This component has a MRR of about 0.90 on our gold data, with a recall@100 of 0.984.
3. A pairwise, feature-based LightGBM model does reranking of the top 100 candidates. This component has a precision@1 of about 0.97 and a MRR of 0.98.

The model has some heuristic rules for predicting "no ROR found". These are: (1) if the score of the top candidate is below 0.3 and (2) if the difference in the top score and the second top score is less than 0.2. These were found by empirical exploration. See `scripts/analyze_thresholds.ipynb` for more details.

## Installation

The instructions below cover the legacy model. For v2, use the [neural quickstart](#neural-quickstart).

### Install from PyPI

Use Python 3.11 or newer. Starting with 0.302, the default install uses the
Python pipeline and does not require a Rust wheel.

```bash
python -m pip install "s2aff>=0.302"
```

For native acceleration on CPython 3.11, Linux x86-64 (manylinux), install
the matching extension with `python -m pip install "s2aff[rust]>=0.302"`.
On other platforms, use the default install or build the extension from source
as described below. Version 0.301 requires the native wheel even for Python
inference, so an unpinned install on an unsupported platform can select 0.19.

### Install from source (Python-only)
```
git clone https://github.com/allenai/S2AFF.git
cd S2AFF
uv python install 3.11.13
uv venv --python 3.11.13

uv pip install -e .
```
No activation required; commands below use `uv run --python .venv`.

Download the models (expected size ~3.4 GiB):
```
AWS_REGION=us-west-2 aws s3 sync --no-sign-request s3://ai2-s2-research-public/s2aff-release data/ --exclude 'v2.0.1/*' --exclude 'v2.1.0/*' --exclude 'v2_data/*'
```

### Optional: Rust acceleration (faster)
Rust is optional. If installed, it becomes the default pipeline and S2AFF falls back to Python when Rust is unavailable.

**Build requirements**
- Rust toolchain (rustup)
- `maturin` (handled automatically by `uv pip install -e s2aff_rust`)

**macOS/Linux**
```bash
# install rust (if needed)
curl https://sh.rustup.rs -sSf | sh
source $HOME/.cargo/env

# from repo root
uv pip install -e s2aff_rust
```

**Windows (PowerShell)**
```powershell
# install rust (if needed) via rustup-init.exe or winget
# https://rustup.rs

$env:PATH="$env:USERPROFILE\.cargo\bin;$env:PATH"
uv pip install -e s2aff_rust
```

**Notes & troubleshooting**
- PyTorch installs via the CUDA wheel index in `pyproject.toml`, so `uv pip install -e .` will pull GPU wheels when available and fall back to CPU-only wheels otherwise.
- If you need a specific CUDA build, install `torch` explicitly before running the editable install.
- If you see `rustc is not installed or not in PATH`, ensure `<wherever>\.cargo\bin` is on PATH (or open a new shell after installing rustup).
- First Rust run builds a cache under `~/.s2aff/indices/rust/ror_index_<hash>.bin`.
- Use `S2AFF_RUST_LOG=1` for verbose Rust timing logs.
- Runtime toggles:
  - macOS/Linux: `export S2AFF_PIPELINE=python|rust`
  - Windows (PowerShell): `$env:S2AFF_PIPELINE="python|rust"`

## Updating the ROR Database

These instructions apply to the legacy index. Use the [v2 registry workflow](#updating-ror-for-v2) for a neural bundle.

S2AFF can read ROR data from **local files** or from the **public S3 release bucket**. The workflow depends on whether you want a local-only update or to publish a new default version.

### What S2AFF uses by default
- When the legacy model loads `s2aff/consts.py` without an explicit version, the module discovers the latest `*-ror-data.json` in the public S3 bucket.
- If S3 discovery fails, import raises an error instead of using an older version. Set `S2AFF_ROR_VERSION` to run without S3 access.
- `S2AFF_ROR_VERSION` overrides discovery (recommended for local testing and for comparing runs).
- Each prediction includes `ror_version`, the ROR data version it was computed with.

### Local-only update (no S3 publish)
1. Download the latest ROR file:
   - `uv run --python .venv python data/download_latest_ror.py --out-dir data`
2. Point S2AFF at the new file:
   - `S2AFF_ROR_VERSION=<new-version>` (e.g., `v2.1-2026-01-15`)
3. (Optional) Refresh OpenAlex works counts:
   - `uv run --python .venv python scripts/update_openalex_works_counts.py`
   - You do **not** need to do this for every ROR update.

### Publish a new default version to S3 (AI2 workflow)
There are two options; use **one** of them:
1. **CI job (preferred at AI2):**
   - Run http://s2build.inf.ai2/buildConfiguration/SemanticScholar_SparkCluster_Timo_S2aff_RorUpdate
   - This uploads the latest ROR JSON to S3; S2AFF will pick it up automatically.
2. **Manual upload:**
   - `uv run --python .venv python update_ror.py`
   - This pulls the latest ROR ZIP from Zenodo, extracts the JSON, and uploads to S3.

Note: new S2AFF deployments pick up the S3 default automatically, but the Timo s2aff endpoint does not.
To update Timo, publish a new S2AFF release on PyPI that points to the new ROR version, then update
the Timo config at https://github.com/allenai/timo/blob/c31be89c6da008bb81588ac2c31c28fe842e09b1/timo_services/configs/s2aff_v2.py#L13
and redeploy. Timo is effectively in maintenance mode; consider a standalone API if you need a long-lived endpoint.

### OpenAlex works counts (optional)
If you update ROR and want fresh `works_count` values:
1. `uv run --python .venv python scripts/update_openalex_works_counts.py`
2. Upload `openalex_works_counts.csv` to `s3://ai2-s2-research-public/s2aff-release/` (AI2 only)



[If you work at AI2]
If you publish a new ROR version to S3, consider updating OpenAlex counts and uploading the refreshed `openalex_works_counts.csv` to `s3://ai2-s2-research-public/s2aff-release/`.



## Modifying the ROR Database to Reduce Systematic Errors
Sometimes the ROR database has issues that we'd like to patch. For example, the ROR entry of https://ror.org/02b34td92 has the alias `ai` which is very common and ends up being a source of many errors. There is an entry in the `data/ror_edits.jsonl` file that patches this. To add more patches, just add a new line to this file with the following format:

```json
{"ror_id": "https://ror.org/02b34td92", "action": "remove", "key": "aliases", "value": "ai"}
```
The actions can be `remove` or `append`. Key is usually `aliases` or `acronyms`. Make sure to make a commit to update the main repo with your changes.

## Performance on Gold Data

The following benchmarks describe the legacy single-organization pipeline. See [v2 performance](docs/V2_PERFORMANCE.md) for current neural measurements.

Included in this repository in the `data` directory is a dataset of some challenging raw affiliation strings that have been manually assigned
one or more ROR ids, and some of which have no correct RORs at all. Please see `data/gold_affiliations.csv`. The training split of this data has been used to tweak the first stage ROR indexer as well as train the second-stage LightGBM pairwise model.

Data sizes:

| split | n samples |
|:------|:----------|
| train |    1132|
|test  |   644 |
|val   |   588 |

### Latency (GPU, 100 affiliations)
Measured on this machine using:
```
$env:S2AFF_USE_CUDA="1"; $env:S2AFF_PIPELINE="python"; uv run --python .venv python scripts/approximate_runtime_and_memory_usage.py
$env:S2AFF_USE_CUDA="1"; $env:S2AFF_PIPELINE="rust"; uv run --python .venv python scripts/approximate_runtime_and_memory_usage.py
```

**Python pipeline** (Measured Jan 24, 2026):
- NER: **2.061s**
- Stage 1 candidates: **48.745s**
- LightGBM rerank (top 100): **25.492s**
- Total timed stages: **~76.30s**

**Rust pipeline** (Measured Jan 26, 2026; Rust cache hit):
- NER: **1.981s**
- Stage 1 candidates: **2.760s**
- LightGBM rerank (top 100): **7.361s**
- Total timed stages: **~12.10s**

### First-Stage Model Performance
The following values are obtained when combining training, validation and test sets:

- MRR: 0.897
- Recall@25: 0.971
- Recall@100: 0.984 <- reranking at this point
- Recall@250: 0.986
- Recall@500: 0.988
- Recall@1000: 0.990
- Recall@10000: 0.992
- Recall@100000: 0.993

See `scripts/evaluate_first_stage_ranker.py` for methodology.

### Second-Stage Model Performance
When reranking the top 100 candidates from the first stage model, the second stage model achieves the following:

- Train - MAP: 0.946, MRR: 0.958, Prec@1: 0.931
- Validation - MAP: 0.973, MRR: 0.981, Prec@1: 0.966
- Test - MAP: 0.978, MRR: 0.981, Prec@1: 0.965

See `scripts/train_lightgbm_ranker.py` for details. The above values are computed in lines 217 to 219.


## Getting Started

Once you've downloaded all of the model files, you can get up and running as follows:
```python
from s2aff import S2AFF
from s2aff.ror import RORIndex
from s2aff.model import NERPredictor, PairwiseRORLightGBMReranker

# an example affiliation
raw_affiliation = "Department of Horse Racing, University of Washington, Seattle, WA 98115 USA"

# instantiate the ner model and the ror index. loading first time will take ~10-30s
ner_predictor = NERPredictor(use_cuda=False)  # defaults to models in the data directory
ror_index = RORIndex()  # ditto
pairwise_model = PairwiseRORLightGBMReranker(ror_index)

# the easiest way to use this package is with the `S2AFF` class.
s2aff = S2AFF(ner_predictor, ror_index, pairwise_model)
predictions = s2aff.predict([raw_affiliation])  # takes lists of strings
print(predictions)

# alternatively, you can also do it more manually
# first we get some fast-sh first-stage candidatges using the NERModel and RORIndex
candidates, scores = ror_index.get_candidates_from_raw_affiliation(raw_affiliation, ner_predictor)

# print out the top 5 candidates and scores from the first stage
# University of Washington is already first
for i, j in zip(candidates[:5], scores[:5]):
    print(ror_index.ror_dict[i]["name"], j)

# NOTE: ner_predictor should be batched if possible, as that will massively increase retrieval speed
# this is taken care of for you in the S2AFF class

# next, we rerank the top 100 candidates using the pairwise model
reranked_candidates, reranked_scores = pairwise_model.predict(raw_affiliation, candidates[:100], scores[:100])

# print out the top 5 candidates and scores from the second stage
# University of Washington is first with a high certainty
# but so is Seattle University
for i, j in zip(reranked_candidates[:5], reranked_scores[:5]):
    print(ror_index.ror_dict[i]["name"], j)
```

## Testing

The test environment includes the `v2` extra. See [offline validation](docs/V2_PIPELINE.md#environment-and-verification) for the optional native build and model-backed checks.

### Quick Start
To run the fast unit test suite without pulling large artifacts:

```bash
uv run --locked --extra v2 python -m pytest -m "not slow and not requires_models"
```

This runs the fast unit tests that test core functionality without requiring model downloads.

### Full Test Suite
Run the full suite including integration tests (requires downloaded models):

```bash
uv run --locked --extra v2 python -m pytest
```

When the model files are present under `data/`, tests marked `requires_models` run automatically.
To force-run even if models are not detected, use `--run-requires-models` or set `S2AFF_RUN_REQUIRES_MODELS=1`.
To skip them even when models are present, set `S2AFF_SKIP_REQUIRES_MODELS=1`.

### Parity Harness (Requires Models)
Run exact old-vs-new parity checks (stage1, stage2, end2end):

```bash
uv run --python .venv python scripts/run_parity.py --mode all
```

To enable CUDA for NER in parity checks:

```bash
uv run --python .venv python scripts/run_parity.py --mode all --use-cuda
```

### Coverage
Generate a coverage report:

```bash
uv run --locked --extra v2 python -m pytest --cov=s2aff --cov-report=term-missing
```

### Continuous Integration

The [test workflow](.github/workflows/tests.yml) runs portable tests on Ubuntu and Windows. A Python-only job checks coverage without Rust. Full model tests run on pushes to main, on the weekly schedule and on manual dispatch.

## Legacy reranker experiments

In the original validation experiment, the `roberta-large` reranker did not improve on the LightGBM model. The results below concern the legacy ranking setup.
![image](https://user-images.githubusercontent.com/1874668/178345697-6af8311d-416e-4540-8489-6eb2eca4186c.png)


## Language coverage

The legacy model was trained primarily on English affiliations. Validate it on your own language mix. The [v2 evaluation](docs/V2_TEST_REPORT.md#blind-evaluation) reports accuracy separately for 4,999 affiliations across 18 non-Latin writing-system groups.
