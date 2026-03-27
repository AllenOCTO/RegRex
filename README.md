# RegRex

[![Tests](https://github.com/AllenOCTO/RegRex/actions/workflows/tests.yaml/badge.svg)](https://github.com/AllenOCTO/RegRex/actions/workflows/tests.yaml) [![Coverage](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/kzkedzierska/dd884a31d816f6ae1bf64e411ca2ae7b/raw/coverage.json)](https://github.com/AllenOCTO/RegRex/actions/workflows/tests.yaml) [![Pre-commit checks](https://github.com/AllenOCTO/RegRex/actions/workflows/style_and_format_checks.yaml/badge.svg)](https://github.com/AllenOCTO/RegRex/actions/workflows/style_and_format_checks.yaml)

Decoding the regex of regulatory DNA. A modular framework for regulatory genomics: train and evaluate sequence-to-function models (Enformer, Borzoi, AlphaGenome, DilatedCNN), interpret their predictions (attribution, in silico mutagenesis, motif analysis), design synthetic cell-type-specific enhancers via gradient-based optimization, and predict the effects of non-coding variants.

> [!WARNING]
> This project is in beta and under active development. Expect potential breaking changes between versions.
> For reproducible work, pin to a specific commit or release.

**[Documentation](https://reimagined-lamp-kznyv6q.pages.github.io/)** · **[Contributing](CONTRIBUTING.md)**

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Install with `curl -LsSf https://astral.sh/uv/install.sh | sh`.

```bash
git clone git@github.com:AllenOCTO/RegRex.git
cd RegRex
uv sync
```

| Workflow | Command |
|---|---|
| Train | `uv run python regrex/train.py data=single_species_toy trainer.max_epochs=5 name=quick_train` |
| Fine-tune | `uv run python regrex/train.py --config-name config_finetune data=your_data trainer.max_epochs=10 name=finetuned` |
| MPRA train | `uv run python regrex/mpra_train.py data.csv_path=/path/to/mpra.csv` |
| Inference | `uv run python regrex/inference.py model=enformer_pretrained data.file_path=seqs.tsv task=embeddings name=infer` |
| Generate | `uv run python regrex/generate.py generator=ledidi_example model=enformer_pretrained loss@generator.ledidi_params.output_loss=poisson name=gen` |

All commands accept [Hydra overrides](https://hydra.cc/docs/advanced/override_grammar/basic/). Configs live in `conf/`.

## Model zoo

```python
from regrex.models import load_model, list_models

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

Basal Ganglia models will be made public as soon as we make the RegRex repository public since they rely on `RegRex`'s `load_model` function for authentication and loading.

## MPRA training

Train a sequence-to-activity model on MPRA data using a pretrained convolutional
backbone (Enformer or Borzoi) with a linear prediction head.

Input: a CSV / TSV with a `sequence` column and one or more numeric activity columns.

```bash
# Gosai 2024 dataset (included) — K562, HepG2, SK-N-SH log2 fold-change
uv run python enhancerdesigner/mpra_train.py

# Custom data
uv run python enhancerdesigner/mpra_train.py \
    data.csv_path=/path/to/mpra.csv \
    "data.target_cols=[K562,GM12878]"

# TSV with a pre-defined split column
uv run python enhancerdesigner/mpra_train.py \
    data.csv_path=/path/to/mpra.tsv \
    data.sep="\t" \
    data.split_col=split \
    "data.target_cols=[activity_K562,activity_HepG2]"

# Borzoi backbone instead of Enformer
uv run python enhancerdesigner/mpra_train.py \
    model.feature_extractor_name=borzoi
```

See the [MPRA training guide](https://reimagined-lamp-kznyv6q.pages.github.io/guides/mpra/) for the full config reference.

## Documentation

Full documentation: **[reimagined-lamp-kznyv6q.pages.github.io](https://reimagined-lamp-kznyv6q.pages.github.io/)**

- [Installation](https://reimagined-lamp-kznyv6q.pages.github.io/getting-started/installation/) — detailed setup including flash-attn and optional dependencies
- [Training guide](https://reimagined-lamp-kznyv6q.pages.github.io/guides/training/) — training models from scratch
- [Fine-tuning guide](https://reimagined-lamp-kznyv6q.pages.github.io/guides/finetuning/) — adapting pretrained models
- [MPRA training guide](https://reimagined-lamp-kznyv6q.pages.github.io/guides/mpra/) — training on MPRA activity data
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
