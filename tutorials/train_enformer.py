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
# enable the optional preparation below. Edit the paths to your scratch
# locations and choose a fresh training output directory.
#
# This tutorial was developed using an NVIDIA H200. No pretrained checkpoint
# or W&B account is needed for training. The final comparison downloads the
# public pretrained Enformer weights on first use.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import torch

import regrex as rr
from regrex.interpretation import load_target_metadata, style_track_axis

zarr_root = Path("data/enformer_barnyard/dataset.zarr")
output_dir = Path("runs/enformer-human")
prepare_data = False

# %% [markdown]
# ## Prepare Enformer data (optional)
#
# Leave `prepare_data=False` to reuse your store. Set it to `True` only when
# converting the full human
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
# are declared continuous. Conversion runs on CPU and can write hundreds of GB.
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
    # Save GPU VRAM for RegRex training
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
# here; fresh weights are initialized when training starts.

# %%
model = rr.Model("enformer", data=data)

# %% [markdown]
# ## Configure training
#
# `Training` binds the model, data and task. `profile_regression` selects Poisson
# NLL and profile metrics. Named arguments set common controls. The overrides
# select Adam and bound the single-GPU run; removing the W&B preset lets
# Lightning use its default local logger.
#
# Four batches accumulated together make one optimizer step. For a full run,
# remove the batch limits and choose an appropriate epoch budget.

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
assert predictions.shape == targets.shape == (1, model.output_bins, len(model.target_names))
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
assert data.tracks["track_id"].tolist() == metadata["identifier"].tolist()
assert (pretrained.input_length, pretrained.output_bins, pretrained.bin_size) == (
    model.input_length,
    model.output_bins,
    model.bin_size,
)

pretrained_network = pretrained.module.to("cuda").eval()
with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    pretrained_predictions = pretrained_network(inputs)["human"].float().cpu()
pretrained_network.to("cpu")
assert pretrained_predictions.shape == targets.shape
assert torch.isfinite(pretrained_predictions).all()

# %% [markdown]
# Plot the first DNase track (open chromatin) and first CAGE track (transcription
# initiation), selected from metadata rather than agreement with predictions.
# The two assays have different signal scales.

# %%
track_indices = [
    metadata.loc[metadata["description"].str.startswith(assay), "index"].iloc[0]
    for assay in ("DNASE:", "CAGE:")
]
positions_kb = (
    (torch.arange(model.output_bins) + 0.5 - model.output_bins / 2) * model.bin_size / 1000
)
fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
for ax, track_index in zip(axes, track_indices, strict=True):
    ax.plot(positions_kb, targets[0, :, track_index], color="black", label="Measured")
    ax.plot(
        positions_kb, pretrained_predictions[0, :, track_index], color="tab:blue", label="Pretrained Enformer"
    )
    ax.set_title(metadata.loc[track_index, "description"], fontsize=10)
    ax.set_ylabel("Signal")
    style_track_axis(ax)
axes[0].legend()
axes[-1].set_xlabel("Position relative to sequence centre (kb)")
fig.suptitle(test_data.sequences["id"].iloc[0])
fig.savefig(output_dir / "pretrained_profiles.png", dpi=150)
plt.show()

# %% [markdown]
# The pretrained model recovers some measured peaks, but not their exact heights.
# This single-window illustration is not a benchmark.

# %% [markdown]
# ## Training Enformer for parity with the Hydra CLI
#
# The CLI can train human and mouse together, then continue on human alone.
# Phase 2 loads the final phase-1 weights, keeps both species heads, and starts
# with a fresh optimizer, scheduler and step counter. It does not resume the
# phase-1 training state.
#
# These are long runs, separate from the short Python example above:
#
# | Setting | Phase 1 | Phase 2 |
# |---|---|---|
# | Training species | human and mouse | human |
# | Optimizer updates | 80,250 | 30,000 new updates |
# | Adam learning rate | 0.0005, warming up over 5,000 updates | constant 0.0001 |
# | Batch size / accumulation | 1 / 64 | 1 / 64 |
#
# Both commands use one GPU, BF16, seed 2137 and activation checkpointing.
# Accumulating 64 batches preserves the reference optimizer batch per species,
# but not the BatchNorm statistics of physical batches across eight GPUs.
# These settings alone therefore do not establish parity.
#
# Set `ZARR_ROOT` to a complete human/mouse barnyard store and `RUN_ROOT` to a
# fresh scratch output location. The human-only store prepared above is not
# sufficient. Both species need continuous target declarations, the published
# `split` annotation, shift flanks and correct strand/pair metadata for the
# published loader's shift and reverse-complement augmentations. See
# [dataset preparation](../../../guides/data-preparation/published-tfrecords/)
# and [scientific metadata requirements](../../../guides/training/#scientific-metadata-requirements).
#
# ### Phase 1: train on human and mouse
#
# Adam reaches 0.0005 after linear warmup from 0.0001 of that rate. Validation
# runs each epoch. Besides the usual epoch checkpoints, a step-based callback
# saves the exact final weights even when training stops mid-epoch.
#
# ```bash
# uv run python -m regrex.train \
#   data=enformer_barnyard datamodule=published model=enformer \
#   "data.zarr_root=$ZARR_ROOT" 'data.species=[human,mouse]' \
#   data.batch_size=1 data.num_workers=0 \
#   optimizer=adam learning_rate=0.0005 seed=2137 \
#   scheduler=warmup scheduler.start_factor=0.0001 \
#   scheduler.end_factor=1 scheduler.total_iters=5000 \
#   trainer.accelerator=gpu trainer.devices=1 trainer.strategy=auto \
#   trainer.precision=bf16-mixed trainer.gradient_clip_val=0.2 \
#   trainer.max_epochs=-1 +trainer.max_steps=80250 \
#   +trainer.accumulate_grad_batches=64 model.use_checkpointing=true \
#   name=enformer_phase1 "hydra.run.dir=$RUN_ROOT/phase1" \
#   '~logger' '~callbacks.early_stopping' \
#   callbacks.visualize_tracks=null callbacks.correlation_heatmap=null \
#   '+callbacks@callbacks.final_checkpoint=model_checkpoint' \
#   'callbacks.final_checkpoint.filename="final-{step}"' \
#   callbacks.final_checkpoint.monitor=null \
#   callbacks.final_checkpoint.save_top_k=1 \
#   callbacks.final_checkpoint.save_last=false \
#   callbacks.final_checkpoint.every_n_epochs=null \
#   +callbacks.final_checkpoint.every_n_train_steps=80250 \
#   +callbacks.final_checkpoint.save_on_train_epoch_end=false
# ```
#
# ### Phase 2: continue on human
#
# Start a new run at a constant learning rate of 0.0001. `warm_start_from`
# strictly reloads the phase-1 architecture and weights without restoring its
# optimizer state. Use fresh output directories to avoid automatic full-state
# resume. The final checkpoint records 30,000 phase-2 updates, not 110,250.
#
# ```bash
# uv run python -m regrex.train \
#   data=enformer_barnyard datamodule=published model=enformer \
#   "data.zarr_root=$ZARR_ROOT" 'data.species=[human]' \
#   data.batch_size=1 data.num_workers=0 \
#   optimizer=adam learning_rate=0.0001 seed=2137 \
#   scheduler=warmup scheduler.start_factor=1 \
#   scheduler.end_factor=1 scheduler.total_iters=1 \
#   trainer.accelerator=gpu trainer.devices=1 trainer.strategy=auto \
#   trainer.precision=bf16-mixed trainer.gradient_clip_val=0.2 \
#   trainer.max_epochs=-1 +trainer.max_steps=30000 \
#   +trainer.accumulate_grad_batches=64 \
#   "+warm_start_from='$RUN_ROOT/phase1/checkpoints/final-step=80250.ckpt'" \
#   name=enformer_phase2 "hydra.run.dir=$RUN_ROOT/phase2" \
#   '~logger' '~callbacks.early_stopping' \
#   callbacks.visualize_tracks=null callbacks.correlation_heatmap=null \
#   '+callbacks@callbacks.final_checkpoint=model_checkpoint' \
#   'callbacks.final_checkpoint.filename="final-{step}"' \
#   callbacks.final_checkpoint.monitor=null \
#   callbacks.final_checkpoint.save_top_k=1 \
#   callbacks.final_checkpoint.save_last=false \
#   callbacks.final_checkpoint.every_n_epochs=null \
#   +callbacks.final_checkpoint.every_n_train_steps=30000 \
#   +callbacks.final_checkpoint.save_on_train_epoch_end=false
# ```
#
# The phase-2 weights are saved as `phase2/checkpoints/final-step=30000.ckpt`
# under `RUN_ROOT`. Evaluate them on held-out data before drawing conclusions;
# full benchmark protocols and results belong in the manuscript repository.
