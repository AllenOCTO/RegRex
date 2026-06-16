# Installation

!!! tip "TL;DR"
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    git clone git@github.com:AllenOCTO/enhancer-designer.git
    cd enhancer-designer
    uv sync
    ```

## Prerequisites

- Python 3.12+
- CUDA 12.8+ (for GPU training, recommended)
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
| `crested` | `uv sync --group crested` | CREsted + TensorFlow |
| `synapse` | `uv sync --group synapse` | synapseclient + h5py for ChromBPNet models |

Install multiple groups at once:

```bash
uv sync --group dev --group notebooks
```

!!! note "No need for `crested` group"
    The `crested` group is used for porting CREsted models to enhancer-designer. It requires TensorFlow and is not needed for training or inference with the built-in PyTorch models, so most users can skip it.

!!! note "Downloading ChromBPNet models from Synapse"
    The `synapse` group adds `synapseclient` and `h5py`, which are required to download pretrained ChromBPNet models from [Synapse (syn59449898)](https://www.synapse.org/Synapse:syn59449898). See the `chrombpnet_pretrained` tutorial for a step-by-step guide.

You can install all but crested with:

```bash
uv sync --all-groups --no-group crested
```

## Verify installation

```bash
uv run python -c "import torch; import enhancerdesigner; print(f'v{enhancerdesigner.__version__}, CUDA: {torch.cuda.is_available()}')"
```

## Troubleshooting

**CUDA out of memory:** Reduce batch size (`data.batch_size=2`) or enable gradient checkpointing (`model.use_checkpointing=true`).

**Import errors:** Try `uv cache clean && uv sync`.

**Version conflicts:** Delete `.venv/` and run `uv sync` to recreate from scratch.
