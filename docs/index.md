# Enhancer Designer

Framework for training sequence-to-function models and designing cell-type specific enhancer sequences using deep learning.

!!! tldr "What you can do"
    - **Train** Enformer or DilatedCNN models on genomic data
    - **Finetune** pretrained Enformer on custom datasets
    - **Run inference** with trained or pretrained models
    - **Generate** synthetic enhancer sequences with Ledidi optimization

## Quick start

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone git@github.com:AllenOCTO/enhancer-designer.git
cd enhancer-designer && uv sync
```

=== "Train"

    ```bash
    uv run python enhancerdesigner/train.py \
        data=single_species_toy \
        trainer.max_epochs=5 \
        name=my_first_model
    ```

=== "Inference"

    ```python
    from enhancerdesigner.models.enformer import EnformerWrapper

    model = EnformerWrapper.from_pretrained()
    # See the Inference guide for full examples
    ```

=== "Generate"

    ```bash
    uv run python enhancerdesigner/generate.py \
        generator=ledidi_example \
        model=enformer_pretrained \
        loss@generator.ledidi_params.output_loss=poisson \
        name=example_generation
    ```

## Guides

| Guide | Description |
|-------|-------------|
| [Installation](getting-started/installation.md) | Install the package and dependencies |
| [Training](guides/training.md) | Train models from scratch |
| [Finetuning](guides/finetuning.md) | Finetune pretrained Enformer |
| [Inference](guides/inference.md) | Load models and make predictions |
| [Generation](guides/generation.md) | Design sequences with Ledidi |
| [Contributing](contributing/development.md) | Development setup, adding models, running tests |
| [Infrastructure](infrastructure/index.md) | Running on Beaker and CodeOcean |

## Architecture

```console
enhancerdesigner/
├── models/        # Model architectures (Enformer, DilatedCNN)
├── data/          # Data loading, zarr datasets, sequence providers
├── training/      # Callbacks, schedulers, metrics
├── generating/    # Ledidi sequence generation
├── losses/        # Loss functions (Poisson, MSE, etc.)
└── utils/         # Logger, sequence encoding, versioning
```

All experiments are configured via [Hydra](https://hydra.cc/) YAML files in `conf/`, tracked with [W&B](https://wandb.ai/), and trained using [PyTorch Lightning](https://lightning.ai/).

## API Reference

Auto-generated from docstrings:

- [Data](api/data.md) — DataModule, datasets, sequence providers
- [Models](api/models.md) — BaseModel, EnformerWrapper, DilatedCNN, Lightning modules
- [Training](api/training.md) — Callbacks, schedulers, metrics
- [Generating](api/generating.md) — LedidiGenerator, oracle, callbacks
- [Utils](api/utils.md) — Sequence encoding, logging, versioning
