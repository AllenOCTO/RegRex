# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Training a Dilated CNN for peak regression
#
# > **TL;DR:** Load the human M1 Zarr dataset from
# > [dataset-building tutorial](../build_zarr_peak_regression/), bind a
# > `Model("dilated_cnn")`, and compose `Training(task="peak_regression")`.
# > Inspect `training.preview()` and initiate training with `training.run()`.
#
# We will train define and train a dilated CNN model from random weights to
# predict accessibility in each cell type (track). Each sequence has 2114 DNA bases
# and one signal value per track.

# %% [markdown]
# ## Setup
#
# This tutorial reads the Zarr store written by the
# [dataset-building tutorial](../build_zarr_peak_regression/). The setup below downloads
# the prepared archive (about 503 MB), verifies its checksum, and extracts it into
# a local cache for reuse on subsequent runs.

# %%
from pathlib import Path
from pprint import pformat

import pooch

import regrex as rr
import regrex.experiments as rexp
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

cache_dir = pooch.os_cache("regrex") / "tutorial-m1-human-zemke-zarr-v1"
extracted = pooch.retrieve(
    "https://regrex-data.s3.amazonaws.com/tutorial/M1-human-zemke-zarr/v1/M1_human.zarr.tar.gz",
    known_hash="sha256:709fbbfcac924ef64b107b8ebfbd04d34fca482e1257c3d275d34afb59404cf1",
    path=cache_dir,
    processor=pooch.Untar(extract_dir="extracted"),
)
zarr_root = cache_dir / "extracted" / "M1_human"
output_dir = Path("model-zoo/M1_human_DCNN")

# %% [markdown]
# ## Load the dataset and define the train/validation split
#
# The dataset-building tutorial created a Zarr store with all human M1 peaks. We will use
# the same store here, but split the chromosomes into training and validation sets. The `Data`
# API reads the store and binds the input geometry and track names to the model.

# %%
all_chroms = [f"chr{number}" for number in range(1, 23)] + ["chrX", "chrY"]
val_chroms = ["chr8", "chr18"]
train_chroms = [chrom for chrom in all_chroms if chrom not in val_chroms]

data = rr.Data(
    config="single_species",
    zarr_root=str(zarr_root),
    species="human",
    split_config={
        "method": "chromosome",
        "train_chroms": train_chroms,
        "val_chroms": val_chroms,
        "test_chroms": [],
    },
)
logger.info("Dataset summary:\n%s", pformat(data.preview(), sort_dicts=False))

data.preview()

# %% [markdown]
# ## Declare the model
#
# The `dilated_cnn` preset defines a standard 512-filter dilated convolutional neural network architecture
# introduced in Kempynck et al. 2026 and which can be explored in the [model source](https://github.com/AllenOCTO/RegRex/blob/dev/regrex/models/dilated_cnn.py).
# The `Model` API binds the input geometry and ordered track names from the human M1 dataset to create a model
# ready for training.

# %%
model = rr.Model("dilated_cnn", data=data)

# %% [markdown]
# ## Set up Weights & Biases
#
# 1. Sign in to [Weights & Biases](https://wandb.ai/) and create a project named
#    `M1_human_DCNN` under your account or team.
# 2. Put your W&B API key in the repository-root `.env` file, using the name
#    `WANDB_API_KEY`. This local file is ignored by Git; keep the key out of
#    notebook cells and configuration files. Start Jupyter from the repository root:
#
#    ```bash
#    uv run --env-file .env --extra notebooks jupyter lab
#    ```
#
#    See [W&B setup](../../../getting-started/installation/#experiment-tracking-with-wb)
#    for how to obtain the key, load `.env` into an existing notebook, or optionally
#    disable tracking. The recommended path keeps metrics and configuration in W&B.
# 3. Set `wandb_entity` below to your W&B username, and `wandb_project`
#    to the project name you chose. Your account must have permission to write to that project.
#
# The training recipe assumes this setup is complete. `training.run()` uploads metrics
# and run configuration to this project; `training.preview()` does not create a W&B run.
# RegRex manages the run, so no separate `wandb.init()` call is needed.

# %%
wandb_entity = "your-wandb-entity"
wandb_project = "M1_human_DCNN"

# %% [markdown]
# ## Compose a training recipe
#
# The `Training` API combines our model, initialized with the dataset geometry, and a training
# configuration which includes the task, optimizer, scheduler, and other training hyperparameters.
# The `peak_regression` task selects `CosineMSELogLoss` and scalar-regression metrics as defined by
# Kempynck et al. for CREsted. A user can specify overrides to customize the training behavior.
#
# | Setting | Value | Purpose |
# | --- | --- | --- |
# | Epochs | 100 | Full training schedule, without early stopping |
# | Batch size | 128 | Examples per GPU |
# | Optimizer | AdamW, learning rate 0.001 | Decoupled weight decay of 0.01 |
# | Scheduler | Linear warmup, 5000 iterations | Gradually reaches the base learning rate |
# | Augmentation | Reverse complement, stochastic shift | Applies reverse complement and random shifts to the input sequences |
# | Precision | BF16 mixed | Requires a compatible CUDA GPU |
# | Seed | 42 | Seeds initialization and training randomness |
# | Checkpoints | Every epoch plus last | Keeps all epoch checkpoints |
# | Experiment tracking | W&B | Logs metrics and run configuration to your project |

# %%
training = rexp.Training(
    model=model,
    data=data,
    task="peak_regression",
    max_epochs=100,
    batch_size=128,
    learning_rate=1e-3,
    num_workers=8,
    augment=["reverse_complement", "stochastic_shift"],
    seed=42,
    output_dir=output_dir,
    overrides=[
        "name=M1_human_DCNN_128_l2",
        "logger=wandb",
        f"logger.entity={wandb_entity}",
        f"logger.project={wandb_project}",
        "optimizer=adamw",
        "optimizer.weight_decay=1e-2",
        "scheduler=warmup",
        "scheduler.total_iters=5000",
        "trainer.accelerator=gpu",
        "trainer.devices=1",
        "trainer.strategy=auto",
        "trainer.precision=bf16-mixed",
        "++trainer.check_val_every_n_epoch=1",
        "callbacks.model_checkpoint.save_top_k=-1",
        "callbacks.model_checkpoint.save_last=true",
        "callbacks.model_checkpoint.every_n_epochs=1",
        "~callbacks.early_stopping",
        "~callbacks.visualize_tracks",
    ],
)

# %% [markdown]
# ## Preview before training
#
# `preview()` checks metadata and configuration without building the model or
# starting training. Review `failures` and `missing` declarations before moving
# on.

# %%
preview = training.preview()
logger.info("Compatibility:\n%s", pformat(preview["compatibility"], sort_dicts=False))

# %% [markdown]
# ## Kick-off training
#
# To summmarize:
# - We defined the training dataset
# - We configured the model and training parameters
# - We previewed the configuration for compatibility
#
# Now we are ready to start the training run with `training.run()`. Once training is complete a
# summary of the run will be available in the returned `result` object.


# %%
result = training.run()

# %% [markdown]
# ## Inspect results and save the configuration
#
# The returned metrics in `result` describe the training run. Exporting the configuration
# records the run's inputs for replay if needed in the future.

# %%
config_path = training.to_yaml(output_dir / "run.yaml")
logger.info("Metrics:\n%s", pformat(result.metrics, sort_dicts=False))
logger.info("Best checkpoint: %s", result.best_checkpoint)
logger.info("Last checkpoint: %s", result.last_checkpoint)
logger.info("Run configuration: %s", config_path)
