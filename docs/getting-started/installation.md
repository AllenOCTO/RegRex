# Installation

!!! tip "TL;DR"
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    git clone https://github.com/AllenOCTO/RegRex.git
    cd RegRex
    uv sync --extra notebooks
    ```

## Prerequisites

- Python 3.12+
- CUDA 12.8+ (for GPU training, recommended)
- [uv](https://docs.astral.sh/uv/) package manager

## Install

### From GitHub into your own project

In an existing uv project, add the latest release from GitHub with notebook support:

```bash
uv add "regrex-bio[notebooks] @ git+https://github.com/AllenOCTO/RegRex.git@main"
uv run regrex-tutorials --output-dir tutorials/notebooks
```

You can either run tutorials in VS Code, or launch them with Jupyter Lab: `uv run jupyter lab tutorials/notebooks`.

For a new analysis project, first run `uv init my-analysis` and `cd my-analysis`.
For reproducible work, replace `main` in the GitHub URL with a release tag or a full commit SHA.

The equivalent pip installation into an activated environment is:

```bash
pip install "regrex-bio[notebooks] @ git+https://github.com/AllenOCTO/RegRex.git@main"
regrex-tutorials --output-dir tutorials/notebooks
jupyter lab tutorials/notebooks
```

### From a source checkout

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install core dependencies
git clone https://github.com/AllenOCTO/RegRex.git
# or, with an SSH key on GitHub: git clone git@github.com:AllenOCTO/RegRex.git
cd RegRex
uv sync
```

For notebooks in a checkout:

```bash
uv sync --extra notebooks
uv run regrex-tutorials --output-dir tutorials/notebooks
```

To launch the notebooks with Jupyter Lab, run:

```bash
uv run jupyter lab tutorials/notebooks
```

### Exporting tutorial notebooks

`regrex-tutorials` converts the tutorial sources bundled with the installed version
into editable `.ipynb` files. It works outside a source checkout and requires no
network access or GPU to export. Installation itself does not create notebooks.

Notebooks are numbered in the order of the [Tutorials](../tutorials/index.md)
navigation, one folder per section:

```console
tutorials/notebooks/
├── 01_start_here/01_api_quick_start.ipynb
├── 02_datasets/01_build_zarr_peak_regression.ipynb
├── 02_datasets/02_supervised_table_export.ipynb
├── 03_dilated_cnn/01_train_dilated_cnn_peak_regression.ipynb
└── ...
```

The default destination is `tutorials/notebooks/`, relative to your current
directory. Set `--output-dir` to any writable directory. Existing tutorial files
are refused before export starts; choose a different directory to keep your edits,
or pass `--overwrite` to explicitly discard them. Unrelated files are never deleted.

Export does **not** execute code, download models or data, start training, or upload
anything. Each tutorial lists its data, GPU and login requirements at the top; the
[tutorial overview](../tutorials/index.md) summarises them. Read them before running.
Generated notebooks are ignored by Git in the RegRex checkout; add `*.ipynb` to
your own project's `.gitignore` if you want the same behavior there.

!!! tip "Prefer a container?"
    A general-purpose GPU Docker image is provided at the project root — see [Docker](../infrastructure/docker.md).

## Experiment tracking with W&B

W&B records training and design runs so you can compare metrics and recover the
configuration behind a result. Set it up before following a tutorial that logs runs.

1. Sign in to [Weights & Biases](https://wandb.ai/) and get your
   [API key](https://wandb.ai/authorize).
2. Add the key to a local `.env` file in the repository root. Replace the placeholder
   below in your local file; `.env` is ignored by Git. Keep the key out of notebooks,
   YAML configs, screenshots, and commits.

    ```dotenv
    WANDB_API_KEY=your-wandb-api-key
    ```

3. Choose a W&B account or team and project that you can write to. For training and
   generation CLI runs, set `logger.entity=your-account-or-team logger.project=your-project` in
   addition to the tutorial's model and data settings. The bundled logger sets no
   entity, so runs go to `WANDB_ENTITY` when it is set in `.env`, otherwise to your
   account's default entity. In Python training tutorials, set the tutorial's
   `wandb_entity` and `wandb_project` variables.

The training and generation CLI entrypoints load `.env` automatically. To make
those variables available to notebooks as well, start Jupyter from the repository
root with:

```bash
uv run --env-file .env --extra notebooks jupyter lab
```

For an already-running notebook, load the local file before starting a run:

```python
from dotenv import load_dotenv

load_dotenv(".env")  # Path relative to the notebook's working directory.
```

W&B uses `WANDB_API_KEY` to authenticate when the run starts. RegRex manages the
run; no separate `wandb.init()` call is needed in the training tutorial.

??? note "Prefer not to use W&B?"
    Set `WANDB_MODE=disabled` in `.env`, or prefix an individual command with
    `WANDB_MODE=disabled`. This disables W&B tracking for that run; RegRex still
    writes its local outputs. No W&B API key is required in disabled mode.

## Configuration discovery

Wheels include the same Hydra YAML configs as the repository's `conf/` tree.
Installed entrypoints discover them through `pkg://regrex.conf`, independently
of the working directory. Source-checkout entrypoints use the checkout's `conf/`
directory, located relative to the package rather than the working directory;
continue authoring source configs there. Editable installs such as `uv sync` use
this same source layout, so edits to `conf/` do not require rebuilding a wheel.

After installation, preview the training configuration without starting a run:

```bash
regrex-train --cfg job
regrex-train --config-name config_finetune --cfg job
```

Omit `--cfg job` to train after supplying the required data/model settings.
In a checkout, use `uv run regrex-train`.
Select groups with overrides such as `data=demo/single_species datamodule=demo/default`.
A `conf/` directory in the working directory is never selected implicitly.

### Extending the presets

Use `--config-dir` to add your configuration directory while keeping the packaged
presets available. Give top-level configs **unique filenames**, such as
`lab_train.yaml`, not `config_train.yaml`: packaged names take precedence on
the extended search path.

For example, `/absolute/path/to/lab_conf/lab_train.yaml` can contain:

```yaml
defaults:
  - config_train
  - _self_

name: lab_run
seed: 42
```

Compose it without starting training:

```bash
regrex-train --config-dir /absolute/path/to/lab_conf --config-name lab_train --cfg job
```

Hydra's `hydra.searchpath` override adds config groups, for example an
`optimizer/lab_adam.yaml` file in your directory:

```bash
regrex-train --cfg job 'hydra.searchpath=[file:///absolute/path/to/lab_conf]' optimizer=lab_adam
```

Custom loading presets in a `datamodule/` group must start with `# @package data`,
like the packaged ones, so Hydra merges them into the `data.*` node. Without the
directive the preset lands under `datamodule.*` and composition fails with an error
that names the missing directive.

Use `--config-path /absolute/path/to/complete_conf` only to **replace** the main
configuration root with a complete configuration tree. It does not keep packaged
defaults available automatically.

## Optional dependencies

Install only what you need. **Extras** are part of the package, so they work with
both pip and uv; **groups** exist only in a source checkout. With pip, name the extra
in the requirement from [From GitHub](#from-github-into-your-own-project), for example
`pip install "regrex-bio[s3] @ git+https://github.com/AllenOCTO/RegRex.git@main"`.

| Extra | Checkout command | What it adds |
|-------|------------------|--------------|
| *(core)* | `uv sync` | PyTorch, Lightning, Hydra, W&B, model packages |
| `notebooks` | `uv sync --extra notebooks` | Jupyter and tutorial downloads |
| `s3` | `uv sync --extra s3` | boto3 + s3fs, for `s3://` checkpoints and Zarr stores |
| `gcs` | `uv sync --extra gcs` | gcsfs, for `gs://` published TFRecords |
| `tf` | `uv sync --extra tf` | TensorFlow, to read published TFRecords |
| `flash-attn` | Two-stage install below | FlashAttention kernels for Borzoi |

| Group (checkout only) | Command | What it adds |
|-----------------------|---------|--------------|
| `dev` | `uv sync --group dev` | pytest, ruff, mypy, pre-commit |
| `docs` | `uv sync --group docs` | MkDocs, mkdocstrings |
| `crested` | `uv sync --group crested` | CREsted + TensorFlow, for porting CREsted models |

Combine groups and extras in one command:

```bash
uv sync --group dev --extra notebooks
```

!!! warning "FlashAttention requires a two-stage install"
    `flash-attn` is compiled against the installed PyTorch version, so install core
    dependencies before selecting its extra:

    ```bash
    uv sync
    uv sync --extra flash-attn
    ```

    With pip, install RegRex first, then the build tools, then repeat the install with
    the extra and `--no-build-isolation` so flash-attn builds against that PyTorch.
    Without isolation, pip builds RegRex with the environment's own `hatchling`, and
    flash-attn compiles in parallel only when `ninja` is already installed:

    ```bash
    pip install "regrex-bio @ git+https://github.com/AllenOCTO/RegRex.git@main"
    pip install hatchling "ninja>=1.11.1"
    pip install --no-build-isolation "regrex-bio[flash-attn] @ git+https://github.com/AllenOCTO/RegRex.git@main"
    ```

    This requires a CUDA development environment with `nvcc`; alternatively, use the
    dedicated [flash-attn Docker image](../infrastructure/docker.md#optional-flash-attn-image).

!!! note "Only needed for S3"
    The `s3` extra is required to load checkpoints from `s3://` URIs (via
    `load_model`) or to read Zarr datasets hosted on S3. Without it, those paths
    raise an error telling you to install the extra. Loading from HuggingFace
    or local files needs no extra.

!!! note "PyTorch CUDA build"
    In a checkout, uv installs PyTorch's CUDA 12.8 build on Linux and Windows. pip
    installs PyPI's default PyTorch build; to choose another CUDA build, install
    PyTorch first from [pytorch.org](https://pytorch.org/get-started/locally/).

!!! note "No need for `crested` group"
    The `crested` group is used for porting CREsted models to RegRex. It requires TensorFlow and is not needed for training or inference with the built-in PyTorch models, so most users can skip it.

You can install all general-purpose groups and extras while excluding the special
framework and source-build ones with:

```bash
uv sync --all-groups --no-group crested --all-extras --no-extra flash-attn --no-extra tf
```

## Verify installation

```bash
uv run python -c "import torch; import regrex; print(f'v{regrex.__version__}, CUDA: {torch.cuda.is_available()}')"
```

## Troubleshooting

**CUDA out of memory:** Reduce batch size (`data.batch_size=2`) or enable gradient checkpointing: `model.use_checkpointing=true` for Enformer and Borzoi,
`model.gradient_checkpointing=true` for `model=alphagenome`.

**Import errors:** Try `uv cache clean && uv sync`.

**Version conflicts:** Delete `.venv/` and run `uv sync` to recreate from scratch.
