<!-- AUTO-GENERATED FROM AGENTS.md -- do not edit directly -->

# Project context: Enhancer Designer

## What this is

Modular codebase for training, evaluating, and running inference on sequence-to-function models (e.g., predicting regulatory activity from DNA sequence). Supports generative modeling of regulatory sequences (enhancer design) and training new generation models. Designed for experimentation: swap components (encoders, losses, data loaders) without rewriting the pipeline.

Scientific goals include:

* Documenting cis-regulatory elements specific to different cell types and conditions
* Designing synthetic enhancers that have cell type specific activity
* General framework for interpreting s2f models, focusing on sequence features that drive predictions
* Multiple model architectures: CNNs, transformer-based models (Enformer, Borzoi, etc.), and generative models (Ledidi, Diffusion, etc.)

## Key technical goals

* Modularity: components (models, data, training loops, evaluation) are interchangeable.
* Reproducibility: every experiment must be fully reproducible from config.
* Benchmarking: easy comparison of different model architectures and training strategies.

## Stack

* PyTorch + PyTorch Lightning
* Hydra for config management
* W&B for experiment tracking
* pytest for testing
* uv for environment management
* ruff + pylint for linting
* MkDocs for documentation

## Directory structure

```console
enhancerdesigner/
  models/           # Model architectures (Enformer)
  data/             # Data loading, preprocessing, sequence providers
  training/         # Callbacks, schedulers, metrics, batch utilities
  interpretation/   # Feature attribution methods, in silico mutagenesis, etc.
  generating/       # Sequence generation and optimization code (Ledidi, etc.)
  utils/            # Logger, sequence encoding, versioning
conf/               # Experiment configs (YAML, Hydra)
tests/              # Mirrors enhancerdesigner/ structure
scripts/            # Utility scripts (zarr config generation, checkpoint inspection, etc.) to be cleaned up in the future
data/               # Helper target files, enformer target metadata
docs/               # MkDocs documentation site, currently a work in progress
beaker/             # Beaker deployment configs and Docker image, to be moved to a separate repo in the future
tutorials/          # jupyter notebooks showcasing how to use the codebase, they jupyter notebooks are created from
                    # accompanying python scripts to allow for easier tracking of changes and version control.
```

## Conventions specific to this project

* Sequences are usually stored as integer-encoded tensors of shape (batch_size, sequence_length) with dtype torch.int32 or torch.int64. One-hot encoding is applied on the fly. The convention for using the encoding, Ns and padding is defined in `enhancerdesigner.utils.sequence_encoding` and should be followed across the codebase.
* Model-specific input/output shapes (sequence length, bin count, number of tracks) are defined in each model's config and documented in its class docstring. Do not hardcode these values outside of configs.
* All models must implement a common interface defined in `enhancerdesigner.models.base.BaseModel`.
* Configs are the single source of truth for experiment parameters. No magic numbers in code.
* Tutorials are written as percent-formatted python scripts that are converted to Jupyter notebooks. Code changes should be made in python scripts. Jupyter notebooks are for demonstration and should not be edited directly.
* W&B metric keys use double underscores to separate groups: `train__loss`, `eval__corr__{track_name}`.
* Use the project logger (`enhancerdesigner.utils.logger.setup_logger`), never `print`.
* Every function addition or modification must include unit tests and documentation - both docstrings and, if relevant, updates to the docs site.

## Gotchas

* Whenever handling of models in training or finetuning changes, we need to carefully think whether checkpoints are still compatible. We should version checkpoints and include model architecture info in the checkpoint metadata. It is acceptable to make breaking changes, especially when fixing bugs, but we should make a note of it in the release notes and update the checkpoint version accordingly.
* Do not treat tests coverage failure as failures when running partial tests. If you are working on a specific module, run tests for that module only and ignore coverage failures for the rest of the codebase.

## How to run

```bash
uv run pytest                              # run tests, they should pass before pushing any code
uv run python enhancerdesigner/train.py    # run training, defaults to conf/config_train.yaml
uv run python enhancerdesigner/generate.py # run evaluation, defaults to conf/config_generate.yaml
uv run python enhancerdesigner/finetune.py # run fine-tuning, defaults to conf/config_finetune.yaml
uv run python enhancerdesigner/inference.py # run inference tasks (embeddings, contributions, seqlets, genomic_region), defaults to conf/config_inference.yaml
uv run python scripts/interpret_model.py   # run comprehensive interpretation analysis with marginalization, defaults to conf/config_interpret.yaml
# Hydra overrides can be appended to any command above, e.g.:
#   uv run python enhancerdesigner/train.py data=single_species_toy trainer.max_epochs=5
#   uv run python enhancerdesigner/inference.py tasks=[contributions,seqlets] contributions.backend=tangermeme
```

## Documentation policy

* New users should be able to execute code and run inference in minutes.
* Focus on clear, concise explanations. No filler text.
* Do not write summaries in language, focus on visualizations.
* Only create new markdown files if necessary, otherwise add to existing files.
