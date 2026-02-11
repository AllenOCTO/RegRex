# enhancer designer

![Tests](badges/tests.svg)  ![Coverage](badges/coverage.svg)

Codebase for designing enhancer sequences and continuously improving models through experimental validation using a lab-in-the-loop approach.

## Installing the environment

> [!NOTE]
> Requires `uv` package manager. Install from [uv documentation](https://docs.astral.sh/uv/).

**Quick install on Unix:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Clone repository:**

```bash
git clone git@github.com:AllenOCTO/enhancer-designer.git
# or with https
# git clone https://github.com/AllenOCTO/enhancer-designer.git
cd enhancer-designer
```

### Install dependencies

**Basic installation (core dependencies only):**

```bash
uv sync
```

**With development tools:**

```bash
uv sync --group dev
```

**With Jupyter notebook support:**

```bash
uv sync --group notebooks
```

**With both dev and notebooks:**

```bash
uv sync --group dev --group notebooks
# Shorthand (installs all groups except flash-attn):
uv sync --all-groups --no-group flash-attn
```

> [!IMPORTANT]
> Only use `--all-groups` with the `-no-group flash-attn` flag at this stage. Simple `--all-groups` will try to build `flash-attn` with build isolation, which will fail. See the flash-attn section below if you need it.

### Optional: Installing flash-attn for Borzoi

If you want to use `borzoi-pytorch` with flash attention support, you'll need to install `flash-attn`. This requires special handling due to build dependencies.

> [!WARNING]
> Flash-attn has complex build requirements and needs PyTorch to be installed first. Follow these steps exactly:

**Step 1:** Install all dependencies except flash-attn:

```bash
uv sync --no-group flash-attn
```

**Step 2:** Install flash-attn without build isolation (so it can find PyTorch):

```bash
uv sync --all-groups --no-build-isolation
```

> [!TIP]
> The `--no-build-isolation` flag allows flash-attn to use the already-installed PyTorch during its build process.

### Verify installation

```bash
# Test basic imports
uv run python -c "import torch; import enhancerdesigner; print('✓ Installation successful')"

# If you installed notebooks group:
uv run ipython --version
```

## Development

### Pre-commit hooks

Pre-commit hooks automatically format code and run checks before commits to keep the codebase clean.

**Setup:**

```bash
uv sync --group dev
uv run pre-commit install
```

> [!NOTE]
> Hooks run automatically on commit and use the ruff configuration from `pyproject.toml`.

**What gets checked:**

- **Ruff** - Code formatting and linting with auto-fix
- **File hygiene** - Trailing whitespace, end-of-file fixers, YAML validation
- **Lock file sync** - Ensures `uv.lock` matches `pyproject.toml`
- **Markdown linting** - Consistent markdown formatting

**Manual commands:**

```bash
# Run on all files
uv run pre-commit run --all-files

# Run on specific files
uv run pre-commit run --files path/to/file.py

# Update hook versions
uv run pre-commit autoupdate
```

> [!TIP]
> Mypy type checking is available but commented out in `.pre-commit-config.yaml` for faster commits during rapid development.

## Preparing the data

Prepare ML-ready zarr datasets from raw genomic data.

**Required inputs:**

- Fasta files (genome sequences)
- BED files (genomic regions of interest)
- BigWig files (signal tracks)

**Instructions:**

- [Single-species datasets](./docs/data_prep/single-species.md)
- [Multi-species datasets](./docs/data_prep/multi-species.md)

## Training a model

Quick test with the toy dataset:

```bash
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    trainer.max_epochs=5 \
    scheduler=linear_warmup_linear_decay \
    name=single-species_fast_test
```

> [!TIP]
> Lightning automatically selects available GPUs. Override with `trainer.devices=N`.

### Training on Beaker

Example Beaker experiment configs are in `beaker/experiments/`. Notes on which beaker image to use or how to special one are in `beaker/image/README.md`.

To run training on Beaker, you’ll need to clone the repository inside the container. A read-only token for the repo is stored as the `ED_GITHUB_TOKEN` secret in the `ai2/EnhancerDesigner` workspace.

Read it using the CLI:

```bash
beaker secret read ED_GITHUB_TOKEN --workspace ai2/EnhancerDesigner
```

Or set it in your experiment YAML:

```yaml
envVars:
  - name: GITHUB_TOKEN
    secret: ED_GITHUB_TOKEN
```

Inside the container, access it via `os.environ` in Python or `$GITHUB_TOKEN` in bash.
For example, to clone the repository:

```bash
git clone "https://${GITHUB_TOKEN}@github.com/AllenOCTO/enhancer-designer.git" /work/enhancer-designer
```

More details on Beaker secrets: [concept/secrets @ Beaker docs](https://beaker-docs.apps.allenai.org/concept/secrets.html)

The code also uses wandb for experiment tracking.
Set the `WANDB_API_KEY` secret in the workspace if you want to log runs.
You can force re-login before training:

```bash
uv run wandb login --relogin ${WANDB_API_KEY}
```

## Generating sequences

Generate synthetic sequences using [ledidi](https://github.com/jmschrei/ledidi):

```bash
uv run python enhancerdesigner/generate.py
```
