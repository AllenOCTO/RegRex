# Enhancer Designer

Codebase for the project to design enhancer sequence, and continuously improve modelling with the experimental validation using lab-in-the-loop approach.

In this project we will use hydra for configuration to allow for modularity and easy experimentation with different model architectures and hyperparameters. We will also use [`uv`](https://docs.astral.sh/uv/) for environment management and reproducibility.

## Installing the environment

Make sure you have `uv` installed following the instructions in the [uv documentation](https://docs.astral.sh/uv/).

For example, on a Unix-based system, you can run:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone the project repository:

```bash
git clone git@github.com:AllenOCTO/EnhancerDesigner.git
# or:
# git clone https://github.com/AllenOCTO/EnhancerDesigner.git
cd EnhancerDesigner
```

Then install dependencies:

```bash
uv sync # optionally: --all-groups
```

## Training a model

### Single GPU

Quick test with tiny dataset with a single GPU and single specie:

```bash
uv run python enhancerdesigner/train.py \
    experiment=single_specie \
    experiment.species=Homo_sapiens \
    data.zarr_root=/scratch1/basal_ganglia_toy/dataset.zarr \
    data.index_dir=/scratch1/basal_ganglia_toy/index/ \
    train.num_epochs=3 \
    data.batch_size=8
```

Test multi-specie

```bash
uv run python enhancerdesigner/train.py \
    experiment=multi \
    data.zarr_root=/scratch1/basal_ganglia_toy/dataset.zarr \
    data.index_dir=/scratch1/basal_ganglia_toy/index/ \
    train.num_epochs=3 \
    data.batch_size=8
```

Test with conservation

```bash
uv run python enhancerdesigner/train.py \
    experiment=multi_specie_conservation \
    data.zarr_root=/scratch/tiny_dataset.zarr \
    data.index_dir=/scratch/tiny_dataset_index \
    train.num_epochs=3 \
    data.batch_size=16
```

### Multi-GPU

To train a model using multiple GPUs, you can use the `torchrun` command. For example, to train the `multi_specie_conservation` experiment on 2 GPUs, run:

```bash
uv run torchrun --nproc_per_node=2 enhancerdesigner/train.py \
    experiment=multi_specie_conservation \
    data.zarr_root=/scratch/tiny_dataset.zarr \
    data.index_dir=/scratch/tiny_dataset_index \
    train.num_epochs=3 \
    data.batch_size=16
```
