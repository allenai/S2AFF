# S2AFF Deployment Guide

Use this workflow for the legacy S2AFF service at Ai2. For the neural bundle and multi-organization TIMO adapter, follow [Serving v2](docs/V2_SERVING.md). Keep the two artifact directories separate.

## Table of Contents
1. [Prerequisites](#prerequisites)
2. [Python packages](#s2-pypi-deployment-workflow)
3. [Production deployment](#s2-production-deployment-workflow)

---

## Prerequisites

### Required Tools
- Python 3.11+
- Docker (for Linux wheel builds)
- AWS CLI (configured with AI2 credentials)
- Access to AI2 internal PyPI repository

### Required Environment Variables

See the [deployment document](https://docs.google.com/document/d/1VoDK3e6PxAEqdvORcXKyeZdS7toiqIVZXbWJYiYdhh8/edit?usp=sharing) for required environment variables (`TWINE_REPOSITORY_URL`, `TWINE_USERNAME`, `TWINE_PASSWORD`, etc.).

Create a `.env` file (see `.env.example`) and source it:
```bash
source .env
```

### Access Requirements
- AI2 network/VPN connection
- Write access to `s3://ai2-timo-registry/`
- Write access to `s3://ai2-s2-research/`
- TeamCity permissions

---

## S2 Pypi Deployment Workflow

### Step 1: Decide on Version Number

For the classic pipeline use an increasing three-digit minor version, e.g. `0.302`.
This keeps pip and older Scholar clients in agreement about release order.
Use the same version for both Python distributions and the registry key.

### Step 2: Prepare Artifacts (if new model artifacts created)

**Only required if you have new model files (ROR data, OpenAlex counts, trained models, etc.)**

```bash
# Download release artifacts
aws s3 sync s3://ai2-s2-research-public/s2aff-release/ ./artifacts/ --exclude 'v2.0.1/*' --exclude 'v2.1.0/*' --exclude 'v2_data/*'

# Create tarball
tar -czf model_artifacts.tar.gz -C artifacts/ .

# Upload to internal S3
aws s3 cp model_artifacts.tar.gz s3://ai2-s2-research/s2aff/model_artifacts.tar.gz
```

**If the S3 path changes**: Update `artifacts_s3_path` in `s2aff/timo/config.yaml`

### Step 3: Update Version Numbers

Update both Python package versions and the matching Rust extra. For example,

1. **pyproject.toml** at the repository root
   ```toml
   [project]
   version = "0.302"
   [project.optional-dependencies]
   rust = ["s2aff_rust==0.302"]
   ```

2. **s2aff_rust/pyproject.toml**
   ```toml
   [project]
   version = "0.302"
   ```

3. **s2aff_rust/Cargo.toml**
   ```toml
   [package]
   version = "0.302.0"  # Cargo requires three components
   ```

4. **Refresh lockfiles** without upgrading unrelated crates.
   ```bash
   uv lock
   (cd s2aff_rust && uv lock && cargo check)
   ```

### Step 4: Build and Publish Packages

Publish `s2aff_rust` **before** `s2aff`. For public PyPI, build both wheels in
a clean checkout. Use CPython 3.11 on Linux x86-64 for the native wheel.

```bash
uv build --wheel
uvx --with ziglang maturin build --manifest-path s2aff_rust/Cargo.toml --locked --release --zig --manylinux 2014 -i python3.11 --out dist
uvx twine check --strict dist/*.whl
```

Verify the default wheel without Rust, then verify `s2aff[rust]` with the
matching wheel, Timo requirements, and model tests before uploading. The
internal-index scripts below are a separate publishing route.

**Reference**: See [this branch](https://github.com/allenai/S2AFF/tree/add-rust-upgrade-version-0.2.1) for example upload scripts.

#### Prepare Virtual Environments

Create new virtual environments in both directories:

```bash
# In s2aff_rust/
cd s2aff_rust
python3.11 -m venv .venv

# In s2aff/ (repository root)
cd ..
python3.11 -m venv .venv
```

#### 4a. Build and Upload s2aff_rust (Linux wheels)

```bash
# Ensure env vars are set (see deployment document)
cd s2aff_rust
./upload-linux.sh
```

**What this does**:
- Uses Docker to cross-compile for Linux x86_64
- Builds manylinux wheels for Python 3.11
- Uploads wheel to AI2 PyPI

#### 4b. Build and Upload s2aff

```bash
# From repository root
./upload.sh
```

**What this does**:
- Cleans previous build artifacts
- Builds Python package
- Uploads to AI2 PyPI

### Step 5: Upload Config to TIMO Registry

Check that the new key is unused and `s2aff_lightgbm` requests the `rust`
extra. Preserve previous registry files for rollback.

```bash
# Upload config YAML to S3 (modify version in path)
aws s3 cp s2aff/timo/config.yaml \
  s3://ai2-timo-registry/model-configs/s2aff/0.302.yaml

# Verify upload
aws s3 ls s3://ai2-timo-registry/model-configs/s2aff/
```

---

## S2 Production Deployment Workflow

### Step 6: Update TIMO Service Config

Check TeamCity's configured branch first. A push to a tracked branch can
deploy directly to production. Prepare the change on a separate branch and
coordinate the deployment with Scholar. The 0.302 image needs the S2AFF
dependency overrides for PyArrow, Torch, tokenizers and setuptools.

Update the [TIMO config](https://github.com/allenai/timo/blob/main/timo_services/configs/s2aff_v2.py) to point to the new S2AFF version.

**For existing endpoint (version bump)**:
- Update version number in `timo_services/configs/s2aff_v2.py`
- Submit PR and merge

**For new endpoint (major version)**:
- Create new config file (e.g., `s2aff_v3.py`)
- Reference: [Example PR #355](https://github.com/allenai/timo/pull/355)

### Step 7: Wait for TIMO CI

The merged TIMO change must pass through TIMO CI. Monitor the build and ensure it succeeds.

See the [deployment document](https://docs.google.com/document/d/1VoDK3e6PxAEqdvORcXKyeZdS7toiqIVZXbWJYiYdhh8/edit?usp=sharing) for CI links.

### Step 8: Configure TeamCity Endpoints (new endpoint only)

**If creating a new endpoint**, set up build and deploy pipelines:

1. **Create Build Endpoint**
   - Copy from existing endpoint (e.g., s2aff_v2 build)
   - Update `config_name` parameter to new endpoint name
   - Use `s2` user for permissions
   - Update VCS branch if needed

2. **Create Deploy Endpoint**
   - Copy from existing endpoint (e.g., s2aff_v2 deploy)
   - Update `config_name` parameter to new endpoint name
   - Update VCS branch if needed

3. **Validate Deployment**
   - Run the TeamCity build and deploy pipelines for your endpoint and verify they pass.

See the [deployment document](https://docs.google.com/document/d/1VoDK3e6PxAEqdvORcXKyeZdS7toiqIVZXbWJYiYdhh8/edit?usp=sharing) for TeamCity pipeline links.

### Step 9: Update Scholar Repository (new endpoint only)

**If you created a new endpoint**, update the scholar repository to point to it:

Update these two config files:
1. [PaperAuthorData/base.conf](https://github.com/allenai/scholar/blob/main/authors/src/main/resources/PaperAuthorData/base.conf#L36)
2. [AltAuthorDisambiguation/base.conf](https://github.com/allenai/scholar/blob/main/authors/src/main/resources/AltAuthorDisambiguation/base.conf#L112)

---

**For detailed deployment document**: See [Google Doc](https://docs.google.com/document/d/1VoDK3e6PxAEqdvORcXKyeZdS7toiqIVZXbWJYiYdhh8/edit?usp=sharing)
