# RegRex

RegRex is a modular framework for training sequence-to-function models and designing cell-type-specific enhancer sequences.

!!! warning "Work in progress (beta)"
    This codebase is actively evolving.
    Expect API and config changes between versions, including breaking changes.
    Prefer pinning to a specific commit or release for reproducible projects.

## Start here

Install once:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone git@github.com:AllenOCTO/RegRex.git
cd RegRex
uv sync
```

Choose your workflow:

=== "Train a model"

    ```bash
    uv run python regrex/train.py \
        data=single_species_toy datamodule=toy \
        trainer.max_epochs=5 \
        name=my_first_train_run
    ```

=== "Run inference"

    ```bash
    uv run python regrex/inference.py \
        model=enformer_pretrained \
        data.file_path=/path/to/sequences.tsv \
        data.sequence_column=sequence \
        method=embeddings \
        name=my_first_inference_run
    ```

=== "Generate sequences"

    ```bash
    uv run python regrex/generate.py \
        generator=ledidi_example \
        model=enformer_pretrained \
        loss@generator.ledidi_params.output_loss=poisson \
        name=my_first_generation_run
    ```

## Core workflows

| Workflow | Entry point | Primary guide |
|---|---|---|
| Train | `regrex/train.py` | [Training](guides/training.md) |
| Inference | `regrex/inference.py` | [Inference](guides/inference.md) |
| Generation | `regrex/generate.py` | [Generation](guides/generation.md) |
| Finetune | `regrex/train.py --config-name config_finetune` | [Finetuning](guides/finetuning.md) |

## If you want to add a model

Use the [Adding a new model guide](contributing/development.md#adding-a-new-model), then wire it into Hydra config in `conf/model/` and add regression tests in `tests/models/`.

For registry-based loading, add a checkpoint descriptor and zoo name under `conf/checkpoint/` so `load_model()` and `list_models()` discover it.

## Documentation map

| Guide | Description |
|---|---|
| [Installation](getting-started/installation.md) | Environment setup and dependency groups |
| [Quick Start](getting-started/quick-start.md) | Hydra basics and first commands |
| [Training](guides/training.md) | Train Enformer, Borzoi, AlphaGenome, or DilatedCNN |
| [Inference](guides/inference.md) | Run embeddings/contributions from tabular sequences |
| [Generation](guides/generation.md) | Sequence design with single-model or multi-model Ledidi |
| [Contributing](contributing/development.md) | Development setup, tests, and model extension workflow |
| [Infrastructure](infrastructure/index.md) | Beaker and CodeOcean execution |

## Architecture

```console
regrex/
├── models/        # Model architectures (Enformer, Borzoi, AlphaGenome, DilatedCNN)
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
- [Models](api/models.md) — BaseModel, EnformerWrapper, BorzoiWrapper, AlphaGenomeWrapper, DilatedCNN, Lightning modules
- [Training](api/training.md) — Callbacks, schedulers, metrics
- [Generating](api/generating.md) — LedidiGenerator, oracle, callbacks
- [Utils](api/utils.md) — Sequence encoding, logging, versioning
