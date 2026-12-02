<p align="center">
  <img src="docs/assets/regrex-logo.png" alt="RegRex logo: a T. rex in a lab coat playing a DNA double helix like a guitar" width="240">
</p>

<h1 align="center">RegRex</h1>

<p align="center"><strong>Decoding the regex of regulatory DNA.</strong></p>

[![Tests](https://github.com/AllenOCTO/RegRex/actions/workflows/tests.yaml/badge.svg)](https://github.com/AllenOCTO/RegRex/actions/workflows/tests.yaml) [![Coverage](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/kzkedzierska/dd884a31d816f6ae1bf64e411ca2ae7b/raw/coverage.json)](https://github.com/AllenOCTO/RegRex/actions/workflows/tests.yaml) [![Pre-commit checks](https://github.com/AllenOCTO/RegRex/actions/workflows/style_and_format_checks.yaml/badge.svg)](https://github.com/AllenOCTO/RegRex/actions/workflows/style_and_format_checks.yaml) [![GPU tests](https://github.com/AllenOCTO/RegRex/actions/workflows/gpu-tests-beaker.yaml/badge.svg)](https://github.com/AllenOCTO/RegRex/actions/workflows/gpu-tests-beaker.yaml)

A modular framework for regulatory genomics: train and evaluate sequence-to-function models (Enformer, Borzoi, AlphaGenome, DilatedCNN and others), interpret their predictions (attribution, in silico mutagenesis, motif analysis), design synthetic cell-type-specific enhancers, and predict the effects of non-coding variants.

**Why RegRex?** Regex is short for *regular expression*, a pattern that matches text. RegRex is the *regulatory regex*, mapping nature's regular expressions: the transcription factor binding motifs written into regulatory DNA. The T. rex is our mascot, here jamming on a DNA guitar.

> [!WARNING]
> This project is in beta and under active development. Expect potential breaking changes between versions.
> For reproducible work, pin to a specific commit or release.

**[Documentation](https://allenocto.github.io/RegRex/)** · **[Contributing](CONTRIBUTING.md)**

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Install with `curl -LsSf https://astral.sh/uv/install.sh | sh`.

```bash
git clone https://github.com/AllenOCTO/RegRex.git
cd RegRex
uv sync
```

To open editable tutorial notebooks:

```bash
uv sync --extra notebooks
uv run regrex-tutorials --output-dir tutorials/notebooks
```

You can then open the exported notebooks in VS Code or launch them with Jupyter Lab:

```bash
uv run jupyter lab tutorials/notebooks
```

Only Python tutorial sources are tracked; notebooks are generated locally without
executing code. For installation directly from GitHub into your own uv project,
see the [installation guide](docs/getting-started/installation.md#from-github-into-your-own-project).

| Workflow | Command |
|---|---|
| Train | `uv run regrex-train data=demo/single_species datamodule=demo/default trainer.max_epochs=5 name=quick_train` |
| Fine-tune | `uv run regrex-train --config-name config_finetune data=your_data trainer.max_epochs=10 name=finetuned` |
| Inference | `uv run regrex-inference model=enformer_pretrained data.file_path=seqs.tsv method=embeddings name=infer` |
| Generate | `uv run regrex-generate generator=ledidi_example model=enformer_pretrained loss@generator.method_params.output_loss=poisson name=gen` |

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
| `borzoi-pretrained` | Borzoi | Pretrained replicate 0 from [Calico](https://doi.org/10.1038/s41588-024-02053-6), 7611 human tracks (no trained mouse head) |
| `alphagenome-pretrained` | AlphaGenome | Pretrained from [Google DeepMind (Avsec et al., 2026)](https://doi.org/10.1038/s41586-025-10014-0), 5930 human + 1128 mouse tracks across 11 modalities; all-folds [weights](https://huggingface.co/gtca/alphagenome_pytorch) converted by the [genomicsxai PyTorch port](https://github.com/genomicsxai/alphagenome-pytorch) |
| `BG-human-enformer` | Enformer | Retrained on human Basal Ganglia data (🔒 private) |
| `BG-human-dilatedCNN` | DilatedCNN | Trained on human Basal Ganglia data ([paper](https://doi.org/10.64898/2025.12.15.694496)) |
| `BG-macaque-dilatedCNN` | DilatedCNN | Trained on macaque Basal Ganglia data ([paper](https://doi.org/10.64898/2025.12.15.694496)) |

All models are hosted on HuggingFace Hub. Private models (🔒) require a HuggingFace token with access to the `AllenInstitute` organization; `list_models()` marks them in their descriptions.

## Documentation

Full documentation: **[allenocto.github.io/RegRex](https://allenocto.github.io/RegRex/)**

- [Installation](https://allenocto.github.io/RegRex/getting-started/installation/) — detailed setup including flash-attn and optional dependencies
- [Training guide](https://allenocto.github.io/RegRex/guides/training/) — training models from scratch
- [Fine-tuning guide](https://allenocto.github.io/RegRex/guides/finetuning/) — adapting pretrained models
- [Generation guide](https://allenocto.github.io/RegRex/guides/generation/) — designing synthetic enhancers with Ledidi
- [Data preparation](https://allenocto.github.io/RegRex/guides/data-preparation/overview/) — building zarr datasets from genomic data
- [API reference](https://allenocto.github.io/RegRex/api/) — auto-generated from source docstrings
- [Development](https://allenocto.github.io/RegRex/contributing/development/) — setup, testing, code style, adding models

## Development

```bash
uv sync --group dev
uv run pre-commit install
uv run pytest
# there are a large number of tests, to speed up testing with multiple cores:
uv run pytest -n 16 --dist=loadscope
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for commit conventions, PR guidelines, and how to contribute.
