# Installation

!!! tldr
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    git clone git@github.com:AllenOCTO/enhancer-designer.git
    cd enhancer-designer
    uv sync
    ```

## Prerequisites

- Python 3.12+
- CUDA 11.8+ (for GPU training, recommended)
- [uv](https://docs.astral.sh/uv/) package manager

## Install

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install core dependencies
git clone git@github.com:AllenOCTO/enhancer-designer.git
# or: git clone https://github.com/AllenOCTO/enhancer-designer.git
cd enhancer-designer
uv sync
```

## Dependency groups

Dependencies are organized into groups so you only install what you need:

| Group | Command | What it adds |
|-------|---------|-------------|
| *(core)* | `uv sync` | PyTorch, Lightning, Hydra, W&B, model packages |
| `dev` | `uv sync --group dev` | pytest, ruff, mypy, pre-commit |
| `notebooks` | `uv sync --group notebooks` | Jupyter, ipykernel, jupytext |
| `docs` | `uv sync --group docs` | MkDocs, mkdocstrings |
| `flash-attn` | *(special, see below)* | Flash attention for Borzoi |
| `crested` | `uv sync --group crested` | CREsted + TensorFlow |

Install multiple groups at once:

```bash
uv sync --group dev --group notebooks
```

!!! warning "Do not use `--all-groups` without `--no-group flash-attn`"
    `flash-attn` is missing PyTorch as a build dependency. Installing it with build isolation will fail.

### Flash attention (optional)

Required only if you want flash attention support for Borzoi models:

```bash
# Step 1: install everything except flash-attn
uv sync --no-group flash-attn

# Step 2: install flash-attn without build isolation
uv sync --all-groups --no-build-isolation
```

The `--no-build-isolation` flag lets `flash-attn` find the already-installed PyTorch during its build.

## Verify installation

```bash
uv run python -c "import torch; import enhancerdesigner; print(f'v{enhancerdesigner.__version__}, CUDA: {torch.cuda.is_available()}')"
```

## Troubleshooting

**CUDA out of memory:** Reduce batch size (`data.batch_size=2`) or enable gradient checkpointing (`model.use_checkpointing=true`).

**Import errors:** Try `uv cache clean && uv sync`.

**Version conflicts:** Delete `.venv/` and run `uv sync` to recreate from scratch.
