# Enhancer Designer

![Tests](badges/tests.svg)  ![Coverage](badges/coverage.svg) [![Pre-commit checks](https://github.com/AllenOCTO/enhancer-designer/actions/workflows/style_and_format_checks.yaml/badge.svg)](https://github.com/AllenOCTO/enhancer-designer/actions/workflows/style_and_format_checks.yaml)

Modular framework for training sequence-to-function models (Enformer, Borzoi, DilatedCNN) and designing cell-type-specific enhancer sequences using gradient-based optimization.

> [!WARNING]
> This project is in beta and under active development. Expect potential breaking changes between versions.
> For reproducible work, pin to a specific commit or release.

**[Documentation](https://reimagined-lamp-kznyv6q.pages.github.io/)** · **[Contributing](CONTRIBUTING.md)**

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Install with `curl -LsSf https://astral.sh/uv/install.sh | sh`.

```bash
git clone git@github.com:AllenOCTO/enhancer-designer.git
cd enhancer-designer
uv sync
```

| Workflow | Command |
|---|---|
| Train | `uv run python enhancerdesigner/train.py data=single_species_toy trainer.max_epochs=5 name=quick_train` |
| Fine-tune | `uv run python enhancerdesigner/train.py --config-name config_finetune data=your_data trainer.max_epochs=10 name=finetuned` |
| Inference | `uv run python enhancerdesigner/inference.py model=enformer_pretrained data.file_path=seqs.tsv tasks=[embeddings] name=infer` |
| Generate | `uv run python enhancerdesigner/generate.py generator=ledidi_example model=enformer_pretrained loss@generator.ledidi_params.output_loss=poisson name=gen` |

All commands accept [Hydra overrides](https://hydra.cc/docs/advanced/override_grammar/basic/). Configs live in `conf/`.

## Model zoo

```python
from enhancerdesigner.models import load_model, list_models

list_models()  # see all available models
model = load_model("enformer-pretrained")
```

| Name | Architecture | Description |
|---|---|---|
| `enformer-pretrained` | Enformer | Pretrained from [DeepMind](https://doi.org/10.1038/s41592-021-01252-x), 5313 human + 1643 mouse tracks |
| `borzoi-pretrained` | Borzoi | Pretrained replicate 0 from [Calico](https://doi.org/10.1038/s41588-024-02053-6), 7611 human + 2609 mouse tracks |
| `BG-human-enformer` | Enformer | Retrained on human Basal Ganglia data (🔒 private) |
| `BG-human-dilatedCNN` | DilatedCNN | Trained on human Basal Ganglia data (🔒 private, [paper](https://doi.org/10.64898/2025.12.15.694496)) |
| `BG-macaque-dilatedCNN` | DilatedCNN | Trained on macaque Basal Ganglia data (🔒 private, [paper](https://doi.org/10.64898/2025.12.15.694496)) |

All models are hosted on HuggingFace Hub. Private models require a HuggingFace token with access to the `AllenInstitute` organization.

Basal Ganglia models will be made public as soon as we make the EnhancerDesigner repository public since they rely on `enhancer-designer`'s `load_model` function for authentication and loading.

## Documentation

Full documentation: **[reimagined-lamp-kznyv6q.pages.github.io](https://reimagined-lamp-kznyv6q.pages.github.io/)**

- [Installation](https://reimagined-lamp-kznyv6q.pages.github.io/getting-started/installation/) — detailed setup including flash-attn and optional dependencies
- [Training guide](https://reimagined-lamp-kznyv6q.pages.github.io/guides/training/) — training models from scratch
- [Fine-tuning guide](https://reimagined-lamp-kznyv6q.pages.github.io/guides/finetuning/) — adapting pretrained models
- [Generation guide](https://reimagined-lamp-kznyv6q.pages.github.io/guides/generation/) — designing synthetic enhancers with Ledidi
- [Data preparation](https://reimagined-lamp-kznyv6q.pages.github.io/guides/data-preparation/overview/) — building zarr datasets from genomic data
- [API reference](https://reimagined-lamp-kznyv6q.pages.github.io/api/) — auto-generated from source docstrings
- [Development](https://reimagined-lamp-kznyv6q.pages.github.io/contributing/development/) — setup, testing, code style, adding models

## Development

```bash
uv sync --group dev
uv run pre-commit install
uv run pytest
# there are a large number of tests, to speed up testing with multiple cores:
uv run pytest -n 16 --dist=loadscope
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for commit conventions, PR guidelines, and how to contribute.
