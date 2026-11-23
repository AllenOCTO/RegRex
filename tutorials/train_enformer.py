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
# # Training Enformer from scratch
#
# This tutorial shows how to combine `Data`, `Model` and `Training`, inspect a
# training configuration, run it and reload the resulting checkpoint.
#
# We use the full Enformer architecture and human barnyard dataset, but only
# four training batches: one optimizer step, not a trained predictor. The Python
# API currently supports one species per run.

# %% [markdown]
# ## Inputs
#
# Start with a human barnyard Zarr store with continuous target metadata, or
# convert the TFRecords below. Set the input path to your store and choose a fresh
# training output directory. The executable cells require a CUDA GPU with BF16
# support and sufficient memory for the full Enformer architecture.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

import regrex as rr
from regrex.interpretation import load_target_metadata, style_track_axis
# import problem 

zarr_root = Path("data/enformer_barnyard/dataset.zarr")
output_dir = Path("runs/enformer-human")
prepare_data = False

# %% [markdown]
# ## Convert Enformer data from TFRecords to Zarr
#
# The Enformer training data is distributed as TFRecords, but RegRex's
# stored-data training pipeline reads Zarr. Conversion stores DNA and measured
# targets in chunked arrays, alongside the track names, splits and padding
# metadata that the Data API and training loader need. This is a one-time
# step; later runs can reuse the store.
#
# Leave `prepare_data=False` to reuse a Zarr data store that you have
# previously created. Set it to `True` only when converting the full human
# [barnyard TFRecords](https://console.cloud.google.com/storage/browser/basenji_barnyard/data/human)
# (requester-pays downloads)
# with the matching
# [hg38 FASTA](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz).
# The input directory needs `statistics.json`, `targets.txt`, `sequences.bed`
# and `tfrecords/`; the FASTA needs its `.fai` index. This step requires the `tf`
# dependency group and uses the existing lower-level converter, not the Data API.
#
# For this recipe, 131,072 bp records are extended from hg38 to 196,608 bp, with
# 32 bp shift flanks. Targets and published splits are preserved; pooled signals
# are declared continuous. This conversion runs on CPU and can write hundreds of GB.
# Use a fresh output store with no other readers or writers. Advanced options
# are in the [conversion guide](../../../guides/data-preparation/published-tfrecords/).

# %%
species_dir = Path("data/basenji_barnyard/data/human")
fasta_path = Path("data/genomes/hg38.fa")

if prepare_data:
    import tensorflow as tf

    from regrex.data.preparation.tfr_to_zarr import convert_species
    from regrex.data.storage.target_storage import publish_target_metadata

    # Disable GPU for the conversion process to run on CPU only
    # Save GPU VRAM for RegRex training.
    tf.config.set_visible_devices([], "GPU")
    zarr_root.mkdir(parents=True, exist_ok=False)
    convert_species(
        species_dir=species_dir,
        species_name="human",
        genome_index=0,
        out_zarr=zarr_root,
        source="enformer",
        input_length=196608,
        bin_size=128,
        fasta_path=fasta_path,
        shift_pad=32,
        chunk_size=8,
        verify_every=1,
    )
    publish_target_metadata(zarr_root, "human", {"target": {"kind": "continuous"}})

# %% [markdown]
# ## Open a data view
#
# `select` chooses human; `split` uses the existing partition annotation rather
# than making a new random split. This store has 34,021 training, 2,213 validation
# and 1,937 test windows.

# %%
data = rr.Data(zarr_root).select(species="human").split("split")
data.preview()

# %% [markdown]
# ## Declare the model
#
# `data` supplies the ordered track names and checks the geometry: 196,608 bp
# input, 896 output bins of 128 bp, and 5,313 human tracks. The model is declared
# here; the weights are not initialized until training.

# %%
model = rr.Model("enformer", data=data)

# %% [markdown]
# ## Configure training
#
# `Training` binds the model, data and task. `profile_regression` selects Poisson
# negative log-likelihood and profile metrics. Named arguments set common controls.
# The overrides select Adam and bound the single-GPU run; removing the W&B preset
# lets Lightning use its default local logger.
#
# Four batches accumulated together make one optimizer step. For a full run,
# remove the batch limits and choose an appropriate epoch budget.
#
# For multiple GPUs, set `trainer.devices` to the number of GPUs and add
# `trainer.strategy=ddp` to `overrides`. Run the exported configuration from a
# terminal rather than launching DDP inside this notebook.
# `batch_size` is per GPU: the effective batch is
# `batch_size * devices * accumulate_grad_batches` (8 sequences per update
# with two GPUs and the settings below). See
# [multi-GPU training](../../../guides/training/#multi-gpu-training).

# %%
training = rr.experiments.Training(
    model=model,
    data=data,
    task="profile_regression",
    max_epochs=1,
    batch_size=1,
    learning_rate=5e-4,
    num_workers=0,
    augment=[{"stochastic_shift": {"max_shift": 3, "p_no_shift": 1 / 7}}],
    seed=2137,
    output_dir=output_dir,
    overrides=[
        "optimizer=adam",
        "trainer.accelerator=gpu",
        "trainer.devices=1",
        "+trainer.accumulate_grad_batches=4",
        "+trainer.limit_train_batches=4",
        "+trainer.limit_val_batches=1",
        "~logger",
        "callbacks.visualize_tracks=null",
        "callbacks.correlation_heatmap=null",
    ],
)

# %% [markdown]
# ## Preview and run
#
# `preview()` checks compatibility without building the model or starting
# training. Resolve any failures or missing declarations before continuing.

# %%
preview = training.preview()
preview["compatibility"]

# %% [markdown]
# `to_yaml()` saves a replayable configuration. `run()` starts training,
# validates and saves checkpoints, then returns a `TrainingResult`.

# %%
output_dir.mkdir(parents=True, exist_ok=True)
training.to_yaml(output_dir / "training.yaml")

# %%
result = training.run()
{
    "validation_loss": float(result.metrics["val__loss"]),
    "best_checkpoint": result.best_checkpoint,
    "last_checkpoint": result.last_checkpoint,
}

# %% [markdown]
# ## Reload and predict
#
# `load_model("best")` returns a new `Model` loaded from the selected checkpoint.
# Use a new Data view to read one unpadded test window; this does not change the
# training view. `seq()` and `target()` read only that selection.

# %%
trained_model = result.load_model("best")
sequences = data.sequences
test_rows = sequences["split"].eq("test") & sequences[["left_pad", "right_pad"]].eq(0).all(axis=1)
test_data = data.select(sequences=test_rows).isel(sequences=[0])

inputs = torch.as_tensor(test_data.seq(), device="cuda")
network = trained_model.module.to("cuda").eval()
with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    predictions = network(inputs).float().cpu()
network.to("cpu")

# %% [markdown]
# Predictions have shape `(B, output_bins, C)`. Evaluate this held-out window
# with the same Poisson objective; `result.metrics` contains validation results,
# not test results.

# %%
targets = torch.as_tensor(test_data.target(), dtype=torch.float32)
# Both arrays must describe one sequence with the model's output bins and tracks.
assert predictions.shape == targets.shape == (1, model.output_bins, len(model.target_names))
# Predictions must contain no NaN or infinite values.
assert torch.isfinite(predictions).all()
test_loss = torch.nn.functional.poisson_nll_loss(predictions, targets, log_input=False, full=False)
{
    "prediction_shape": tuple(predictions.shape),
    "test_poisson_nll": test_loss.item(),
}

# %% [markdown]
# ## Compare with a pretrained model
#
# The four-batch run teaches the workflow, not prediction accuracy.
# `Model.from_checkpoint("enformer-pretrained")` loads the public Enformer
# trained at large scale. It is a separate reference, not the result of our run.
# Predict the same held-out window using its human output head.

# %%
pretrained = rr.Model.from_checkpoint("enformer-pretrained")
metadata = load_target_metadata("human")
# Stored track IDs must match the pretrained model's published track order.
assert data.tracks["track_id"].tolist() == metadata["identifier"].tolist()
# Both models must use the same input length, output-bin count and bin width.
assert (pretrained.input_length, pretrained.output_bins, pretrained.bin_size) == (
    model.input_length,
    model.output_bins,
    model.bin_size,
)

pretrained_network = pretrained.module.to("cuda").eval()
with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    pretrained_predictions = pretrained_network(inputs)["human"].float().cpu()
pretrained_network.to("cpu")
# Pretrained predictions must match the measured array's sequence, bin and track dimensions.
assert pretrained_predictions.shape == targets.shape
# Pretrained predictions must contain no NaN or infinite values.
assert torch.isfinite(pretrained_predictions).all()

# %% [markdown]
# Plot the first DNase track (open chromatin) and first CAGE track (transcription
# initiation), selected from metadata rather than agreement with predictions.
# The two assays have different signal scales.

# %% tags=["hide-input"] jupyter={"source_hidden": true}
def plot_pretrained_profiles(
    targets: torch.Tensor,
    predictions: torch.Tensor,
    metadata: pd.DataFrame,
    *,
    bin_size: int,
    sequence_id: str,
    output_path: Path,
) -> None:
    """Plot measured and pretrained profiles shaped ``(1, output_bins, C)``."""
    # Plot exactly one sequence from a three-dimensional (B, output_bins, C) array.
    assert targets.ndim == 3 and targets.shape[0] == 1
    # Prediction dimensions must match targets, with one metadata row per track.
    assert predictions.shape == targets.shape and targets.shape[2] == len(metadata)
    track_indices = [
        metadata.loc[metadata["description"].str.startswith(assay), "index"].iloc[0]
        for assay in ("DNASE:", "CAGE:")
    ]
    output_bins = targets.shape[1]
    positions_kb = (torch.arange(output_bins) + 0.5 - output_bins / 2) * bin_size / 1000
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
    for ax, track_index in zip(axes, track_indices, strict=True):
        ax.plot(positions_kb, targets[0, :, track_index], color="black", label="Measured")
        ax.plot(positions_kb, predictions[0, :, track_index], color="tab:blue", label="Pretrained Enformer")
        ax.set_title(metadata.loc[track_index, "description"], fontsize=10)
        ax.set_ylabel("Signal")
        style_track_axis(ax)
    axes[0].legend()
    axes[-1].set_xlabel("Position relative to sequence centre (kb)")
    fig.suptitle(sequence_id)
    fig.savefig(output_path, dpi=150)
    plt.show()


# %%
plot_pretrained_profiles(
    targets,
    pretrained_predictions,
    metadata,
    bin_size=model.bin_size,
    sequence_id=test_data.sequences["id"].iloc[0],
    output_path=output_dir / "pretrained_profiles.png",
)

# %% [markdown]
# The pretrained model recovers some measured peaks, but not their exact heights.
# This single-window illustration is not a benchmark.

# %% [markdown]
# ## More complicated training recipes
#
# The Python API above supports one species per run. For two-phase human/mouse
# training, use the Hydra-based RegRex CLI.
#
# These illustrative configs train for one epoch per phase. Replace the epoch,
# learning-rate and batch settings, and tune the scheduler for your experiment.
# They demonstrate configuration and checkpoint handoff, not a published training
# recipe or an accuracy benchmark. One epoch on the full barnyard store can still
# be expensive; these CLI commands are not launched by the notebook.
#
# Phase 1 averages human and mouse losses within each optimizer update.
# Phase 2 loads the final phase-1 weights, keeps both species heads, and starts
# with a fresh optimizer, scheduler and step counter. It does not resume the
# phase-1 training state.
#
# Phase 1 composes the standard training presets; phase 2 inherits it and changes
# the species and learning-rate schedule.
#
# | Setting | Phase 1 | Phase 2 |
# |---|---|---|
# | Training species | human and mouse | human |
# | Epochs | 1 | 1 |
# | Adam learning rate | 0.0001 with the warmup preset | constant 0.00001 |
# | Batch size per GPU / accumulation | 1 / 1 | 1 / 1 |
#
# Both examples use one GPU, BF16, seed 2137 and activation checkpointing.
# The multi-GPU section below identifies the settings to change for your hardware.
#
# Set `ZARR_ROOT` to a complete human/mouse barnyard store and `RUN_ROOT` to a
# fresh, absolute output location of your choice. The human-only store prepared above is not
# sufficient. Both species need continuous target declarations, the published
# `split` annotation, shift flanks and correct strand/pair metadata for the
# published loader's shift and reverse-complement augmentations. See
# [dataset preparation](../../../guides/data-preparation/published-tfrecords/)
# and [scientific metadata requirements](../../../guides/training/#scientific-metadata-requirements).
#
# ### Where to save the configs
#
# Keep these example configs in a directory of your choice, outside the package's
# `conf/` directory.
# In the terminal where you will run training, create their directory:
#
# ```bash
# export CONFIG_DIR="$RUN_ROOT/configs"
# mkdir -p "$CONFIG_DIR"
# ```
#
# Copy each YAML block below (without the Markdown fences) into its named file:
#
# ```text
# $RUN_ROOT/configs/
#   enformer_phase1.yaml
#   enformer_phase2.yaml
# ```
#
# Keep both files together: phase 2 inherits `enformer_phase1` from this directory.
# The commands use `--config-dir "$CONFIG_DIR"` to find them and still load the
# bundled RegRex presets. No package config files need to be copied or edited.
# The notebook does not create these files or launch these training jobs.
#
# ### Phase 1: train on human and mouse
#
# Adam uses the bundled warmup scheduler. Validation runs each epoch, and the
# standard checkpoint callback saves the latest weights as `checkpoints/last.ckpt`.
#
# `enformer_phase1.yaml`:
#
# ```yaml
# defaults:
#   - /config_train
#   - override /data: enformer_barnyard
#   - override /datamodule: published
#   - override /optimizer: adam
#   - _self_
#
# name: enformer_phase1
# seed: 2137
# learning_rate: 0.0001
# logger: null
#
# model:
#   use_checkpointing: true
#
# data:
#   species: [human, mouse]
#   batch_size: 1
#   num_workers: 0
#
# trainer:
#   accelerator: gpu
#   devices: 1
#   strategy: auto
#   max_epochs: 1
#   accumulate_grad_batches: 1
#
# callbacks:
#   early_stopping: null
#   visualize_tracks: null
#   correlation_heatmap: null
# ```
#
# ```bash
# uv run python -m regrex.train \
#   --config-dir "$CONFIG_DIR" --config-name enformer_phase1 \
#   "data.zarr_root=$ZARR_ROOT" "hydra.run.dir=$RUN_ROOT/phase1"
# ```
#
# ### Phase 2: continue on human
#
# Start a new one-epoch run at a constant learning rate of 0.00001. `warm_start_from`
# strictly reloads the phase-1 architecture and weights without restoring its
# optimizer state. Use fresh output directories to avoid automatic full-state
# resume.
#
# `enformer_phase2.yaml`:
#
# ```yaml
# defaults:
#   - enformer_phase1
#   - override /scheduler: constant_lr
#   - _self_
#
# name: enformer_phase2
# warm_start_from: ???
# learning_rate: 0.00001
#
# data:
#   species: [human]
#
# trainer:
#   max_epochs: 1
# ```
#
# ```bash
# uv run python -m regrex.train \
#   --config-dir "$CONFIG_DIR" --config-name enformer_phase2 \
#   "data.zarr_root=$ZARR_ROOT" "hydra.run.dir=$RUN_ROOT/phase2" \
#   "warm_start_from='$RUN_ROOT/phase1/checkpoints/last.ckpt'"
# ```
#
# The phase-2 weights are saved as `phase2/checkpoints/last.ckpt` under `RUN_ROOT`.
# Evaluate them on held-out data before drawing conclusions.
#
# ### Optional: use multiple GPUs
#
# Use these commands instead of the single-GPU commands above, with a fresh
# `RUN_ROOT` and the same config files. Phase 1 uses ordinary distributed data
# parallel (DDP) training. Phase 2 needs unused-parameter detection because it
# retains the trainable mouse head but computes the loss only on human data.
# Without it, ordinary DDP fails after the first optimizer update.
#
# Adapt these settings when moving from one GPU to multiple GPUs on one node:
#
# | Setting | Single GPU | Multiple GPUs |
# |---|---|---|
# | `trainer.devices` | `1` | Number of GPUs to use |
# | `trainer.strategy` | `auto` | `ddp` for phase 1; `ddp_find_unused_parameters_true` for phase 2 |
# | `data.batch_size` | `1` per GPU | Choose a per-GPU batch that fits memory |
# | `trainer.accumulate_grad_batches` | `1` | Adjust for the desired effective batch |
#
# The values below are placeholders for a two-GPU example. Change `NUM_GPUS`,
# `BATCH_SIZE_PER_GPU` and `ACCUMULATE_GRAD_BATCHES` for your hardware.
#
# ```bash
# NUM_GPUS=2
# BATCH_SIZE_PER_GPU=1
# ACCUMULATE_GRAD_BATCHES=1
#
# uv run python -m regrex.train \
#   --config-dir "$CONFIG_DIR" --config-name enformer_phase1 \
#   "data.zarr_root=$ZARR_ROOT" "hydra.run.dir=$RUN_ROOT/phase1" \
#   trainer.devices="$NUM_GPUS" trainer.strategy=ddp \
#   data.batch_size="$BATCH_SIZE_PER_GPU" \
#   trainer.accumulate_grad_batches="$ACCUMULATE_GRAD_BATCHES"
#
# uv run python -m regrex.train \
#   --config-dir "$CONFIG_DIR" --config-name enformer_phase2 \
#   "data.zarr_root=$ZARR_ROOT" "hydra.run.dir=$RUN_ROOT/phase2" \
#   trainer.devices="$NUM_GPUS" trainer.strategy=ddp_find_unused_parameters_true \
#   data.batch_size="$BATCH_SIZE_PER_GPU" \
#   trainer.accumulate_grad_batches="$ACCUMULATE_GRAD_BATCHES" \
#   "warm_start_from='$RUN_ROOT/phase1/checkpoints/last.ckpt'"
# ```
#
# The effective batch per species is
# `batch_size_per_gpu x NUM_GPUS x ACCUMULATE_GRAD_BATCHES`.
# Adding GPUs while keeping the per-GPU batch and accumulation unchanged increases
# the effective batch. Review the learning rate, scheduler and epoch budget when
# changing it. If you want BatchNorm statistics aggregated across GPUs, also set
# `trainer.sync_batchnorm=true` in the DDP commands. Gradient accumulation does
# not make BatchNorm equivalent to using larger physical batches.
