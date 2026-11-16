# Installation

#### Choose your own adventure! (quickstart)

1) Local environment install [(details)](#shell-install)

!!! tip "Shell TL;DR"
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    git clone git@github.com:AllenOCTO/RegRex.git
    cd RegRex
    cp dotenv .env # populate with appropriate values
    uv sync
    ```

2) Working inside a docker container [(details)](../infrastructure/docker.md)

!!! tip "Docker TL:DR"
    ```bash
    git clone git@github.com:AllenOCTO/RegRex.git
    cd RegRex/
    cp dotenv .env # populate with appropriate values
    docker build -t regrex:latest .
    docker run --rm -it --gpus all regrex:latest .
    ```

3) Working in jupyter-lab
   install your uv environment for regrex by following either 1 or 2 above
   if working locally 

    !!! tip "Jupyter from local shell"
        ```bash
        git clone git@github.com:AllenOCTO/RegRex.git
        cd RegRex/
        cp dotenv .env # populate with appropriate values
        docker build -t regrex:latest .
        uv run --env-file .env --group notebooks jupyter-lab
        ```

    for docker add the port to expose it when launching the container

    !!! tip "JupyterLab inside a docker container"
        ```bash
        git clone git@github.com:AllenOCTO/RegRex.git
        cd RegRex/
        cp dotenv .env # populate with appropriate values
        docker build -t regrex:latest .
        docker run --rm -p 127.0.0.1:8888:8888 regrex:latest \
            uv run --env-file .env --group notebooks jupyter-lab --ip=0.0.0.0 --port=8888 --no-browser
        ```
        if the machine is remote you will likely have ssh port forward from your machine to the server to connect your browser to the port.  

# Installation in more Depth
## Shell Install
#### Prerequisites

- Python 3.12+
- CUDA 12.8+ (for GPU training, recommended)
- curl
- CC / python build tools
  - linux: apt-get update && apt-get install -y build-essential
  - MacOS: xcode-select --install
- [uv](https://docs.astral.sh/uv/) package manager

#### Basic Install

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install core dependencies
git clone git@github.com:AllenOCTO/RegRex.git
# or: git clone https://github.com/AllenOCTO/RegRex.git
cd RegRex
cp dotenv .env
uv sync
```

!!! tip "if `uv sync` fails with a comment about CC make sure you have your OS equivalent of build-essentials installed above.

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

    ```.env
    WANDB_API_KEY=your-wandb-api-key
    ```

3. Choose a W&B account or team and project that you can write to. For training CLI
   runs, set `logger.entity=your-account-or-team logger.project=your-project` in
   addition to the tutorial's model and data settings. The bundled training logger
   names the `RegRex` team; change it if you do not have access. For generation,
   set `WANDB_ENTITY=your-account-or-team` in `.env` and use `logger.project` to
   choose the project. In Python training tutorials, set the tutorial's
   `wandb_entity` and `wandb_project` variables.

The training and generation CLI entrypoints load `.env` automatically. To make
those variables available to notebooks as well, start Jupyter from the repository
root with:

```bash
uv run --env-file .env --group notebooks jupyter-lab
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

## MISSING BLOCK
- what path are we taking through this?
- what is configuration discovery and why do we need to do this?
- what is Hydra?
- when would we want to extend the presets
- should we include the regrex-train --cfg job outputs with an explanation of what it means / how to interpret and modify it for a simple example?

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
In a checkout, use `uv run regrex-train` or `uv run python regrex/train.py`.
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
seed: 37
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

## Dependency groups

Dependencies are organized into groups so you only install what you need:

| Group | Command | What it adds |
|-------|---------|-------------|
| *(core)* | `uv sync` | PyTorch, Lightning, Hydra, W&B, model packages |
| `dev` | `uv sync --group dev` | pytest, ruff, mypy, pre-commit |
| `notebooks` | `uv sync --group notebooks` | Jupyter, ipykernel, jupytext |
| `docs` | `uv sync --group docs` | MkDocs, mkdocstrings |
| `s3` | `uv sync --group s3` | boto3 + s3fs, for loading checkpoints from `s3://` |
| `crested` | `uv sync --group crested` | CREsted + TensorFlow |
| `flash-attn` | Two-stage install below | FlashAttention kernels for Borzoi |

Install multiple groups at once:

```bash
uv sync --group dev --group notebooks
```

!!! warning "FlashAttention requires a two-stage install"
    `flash-attn` is compiled against the installed PyTorch version, so install core
    dependencies before selecting its group:

    ```bash
    uv sync
    uv sync --group flash-attn
    ```

    This requires a CUDA development environment with `nvcc`; alternatively, use the
    dedicated [flash-attn Docker image](../infrastructure/docker.md#optional-flash-attn-image).

!!! note "Only needed for S3"
    The `s3` group is required to load checkpoints from `s3://` URIs (via
    `load_model`) or to read zarr datasets hosted on S3. Without it, those paths
    raise an error telling you to install the group. Loading from HuggingFace
    or local files needs no extra group.

!!! note "No need for `crested` group"
    The `crested` group is used for porting CREsted models to RegRex. It requires TensorFlow and is not needed for training or inference with the built-in PyTorch models, so most users can skip it.

You can install all general-purpose groups while excluding the special framework and
source-build groups with:

```bash
uv sync --all-groups --no-group crested --no-group flash-attn
```

## Verify installation

```bash
uv run python -c "import torch; import regrex; print(f'v{regrex.__version__}, CUDA: {torch.cuda.is_available()}')"
```

## Troubleshooting

**CUDA out of memory:** Reduce batch size (`data.batch_size=2`) or enable gradient checkpointing (`model.use_checkpointing=true`).

**Import errors:** Try `uv cache clean && uv sync`.

**Version conflicts:** Delete `.venv/` and run `uv sync` to recreate from scratch.
