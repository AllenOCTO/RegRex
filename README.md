# Enhancer Designer
![Tests](badges/tests.svg)
![Coverage](badges/coverage.svg)


Codebase for the project to design enhancer sequence, and continuously improve modelling with the experimental validation using lab-in-the-loop approach.

## Installing the environment

Make sure you have `uv` installed following the instructions in the [uv documentation](https://docs.astral.sh/uv/).

For example, on a Unix-based system, you can run:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone the project repository:

```bash
git clone git@github.com:AllenOCTO/enhancer-designer.git
# or:
# git clone https://github.com/AllenOCTO/enhancer-designer.git
cd enhancer-designer
```

Then install dependencies:

```bash
uv sync # optionally: --all-groups
```

## Preparing the data

This repository contains the code to prepare the ML ready zarr datasets from raw data files. At high level, to prepare those datasets you need:
- fasta files with genome sequences.
- bed files with genomic regions of interest (e.g., consensus peaks or sliding windows across the full genome).
- bigwig files with signal tracks. 

For instructions on how to generate zarr datasets, please refer to the documentation:
For single-species: ./docs/data_prep/single-species.md
For multi-species: ./docs/data_prep/multi-species.md

## Training a model

### Single GPU

Quick test with tiny dataset with a single GPU and single species:

```bash
uv run python enhancerdesigner/train.py \
    experiment=single_specie \
    experiment.species=Homo_sapiens \
    trainer.max_epochs=3 \
    data.batch_size=8
```

Test multi-species

```bash
uv run python enhancerdesigner/train.py \
    experiment=multi \
    trainer.max_epochs=3 \
    data.batch_size=2
```

### Multi-GPU

To train a model using multiple GPUs, you can use the `torchrun` command. For example, to train the `multi_specie_conservation` experiment on 2 GPUs, run:

```bash
uv run torchrun --nproc_per_node=2 enhancerdesigner/train.py \
    experiment=multi \
    trainer.max_epochs=3 \
    data.batch_size=4
```
