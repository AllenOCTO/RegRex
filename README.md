# Enhancer Designer

![Tests](badges/tests.svg)  ![Coverage](badges/coverage.svg) [![Pre-commit checks](https://github.com/AllenOCTO/enhancer-designer/actions/workflows/style_and_format_checks.yaml/badge.svg)](https://github.com/AllenOCTO/enhancer-designer/actions/workflows/style_and_format_checks.yaml)

Framework for training sequence-to-function models, running inference, and designing cell-type specific enhancer sequences using deep learning. Built on PyTorch Lightning, Hydra, and W&B.

**[Full documentation](https://AllenOCTO.github.io/enhancer-designer/)**

## Quick start

```bash
# Install uv (if needed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install
git clone git@github.com:AllenOCTO/enhancer-designer.git
cd enhancer-designer
uv sync
```

```bash
# Train a model on the toy dataset
uv run python enhancerdesigner/train.py data=single_species_toy trainer.max_epochs=5 name=test

# Run sequence generation
uv run python enhancerdesigner/generate.py generator=ledidi_example model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson name=example

# Run tests
uv sync --group dev
uv run pytest
```

See the [docs](https://AllenOCTO.github.io/enhancer-designer/) for guides on training, finetuning, inference, generation, and contributing.

## Dependency groups

| Group | Install | Purpose |
|-------|---------|---------|
| *(default)* | `uv sync` | Core dependencies |
| `dev` | `uv sync --group dev` | Testing, linting, pre-commit |
| `notebooks` | `uv sync --group notebooks` | Jupyter support |
| `docs` | `uv sync --group docs` | MkDocs documentation |
| `flash-attn` | See [install guide](https://AllenOCTO.github.io/enhancer-designer/getting-started/installation/) | Flash attention for Borzoi |

> **Note:** Do not use `--all-groups` without `--no-group flash-attn`. See the [installation guide](https://AllenOCTO.github.io/enhancer-designer/getting-started/installation/) for details.

## Project structure

```console
enhancerdesigner/
  models/        # Model architectures (Enformer, DilatedCNN)
  data/          # Data loading, preprocessing, sequence providers
  training/      # Callbacks, schedulers, metrics
  generating/    # Ledidi sequence generation
  losses/        # Loss functions
  utils/         # Logger, sequence encoding, versioning
conf/            # Hydra configs (YAML)
tests/           # Unit tests (mirrors enhancerdesigner/)
tutorials/       # Jupyter notebooks (authored as .py via jupytext)
docs/            # MkDocs documentation
```

## License

MIT. See [LICENSE.md](LICENSE.md).
