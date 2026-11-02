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
# or W&B account is needed.

# %%
from pathlib import Path

import torch

import regrex as rr
import regrex.experiments as rexp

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
training = rexp.Training(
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
# ## Training Enformer for parity with the Hydra CLI
#
# The [parity report](../../../guides/enformer-parity/) describes two phases:
# train human and mouse together, then warm-start a human-only run from the final
# phase-1 weights with fresh optimizer, scheduler and step state.
#
# These commands adapt that recipe to one GPU without new YAML files. Batch size
# 1 accumulated 64 times preserves the reference optimizer batch of 64 sequences
# per species. It does **not** preserve eight-GPU synchronized BatchNorm statistics
# and has not been validated for scientific parity.
#
# | Parameter | Phase 1 | Phase 2 |
# |---|---|---|
# | Species | human + mouse | human |
# | Optimizer steps | 80,250 | 30,000 new steps |
# | Adam learning rate | 0.0005, 5,000-step linear warmup | constant 0.0001 |
# | Physical batch / accumulation | 1 / 64 | 1 / 64 |
#
# Both use the full Enformer, BF16, non-reentrant activation checkpointing, seed
# 2137 and gradient clipping at norm 0.2. Unlike the short Python run, these are
# long training jobs. They require a complete human/mouse store with continuous
# targets and correct strand/pair metadata for reverse-complement augmentation;
# the human-only store prepared above is insufficient.
#
# Set `ZARR_ROOT` to that store and `RUN_ROOT` to a fresh scratch run location.
# The shared arguments retain epoch checkpoints and add an exact final-step
# checkpoint so phase 2 does not start from a stale epoch-boundary snapshot.
#
# ```bash
# common=(
#   data=enformer_barnyard datamodule=published model=enformer
#   metrics=enformer_aggregate optimizer=adam
#   "data.zarr_root=$ZARR_ROOT" data.batch_size=1 data.num_workers=0
#   trainer.accelerator=gpu trainer.devices=1 trainer.strategy=auto
#   trainer.precision=bf16-mixed trainer.max_epochs=-1
#   +trainer.accumulate_grad_batches=64 trainer.gradient_clip_val=0.2
#   model.use_checkpointing=true seed=2137
#   '~logger' '~callbacks.early_stopping'
#   callbacks.visualize_tracks=null callbacks.correlation_heatmap=null
#   '+callbacks@callbacks.final_checkpoint=model_checkpoint'
#   'callbacks.final_checkpoint.filename="final-{step}"'
#   callbacks.final_checkpoint.monitor=null
#   callbacks.final_checkpoint.save_top_k=1
#   callbacks.final_checkpoint.save_last=false
#   callbacks.final_checkpoint.every_n_epochs=null
#   +callbacks.final_checkpoint.save_on_train_epoch_end=false
# )
#
# uv run python -m regrex.train "${common[@]}" \
#   name=enformer_parity_phase1 "hydra.run.dir=$RUN_ROOT/phase1" \
#   'data.species=[human,mouse]' learning_rate=0.0005 \
#   scheduler=warmup scheduler.start_factor=0.0001 \
#   scheduler.end_factor=1 scheduler.total_iters=5000 \
#   +trainer.max_steps=80250 \
#   +callbacks.final_checkpoint.every_n_train_steps=80250
#
# uv run python -m regrex.train "${common[@]}" \
#   name=enformer_parity_phase2 "hydra.run.dir=$RUN_ROOT/phase2" \
#   'data.species=[human]' learning_rate=0.0001 \
#   scheduler=warmup scheduler.start_factor=1 \
#   scheduler.end_factor=1 scheduler.total_iters=1 \
#   +trainer.max_steps=30000 \
#   +callbacks.final_checkpoint.every_n_train_steps=30000 \
#   "+warm_start_from='$RUN_ROOT/phase1/checkpoints/final-step=80250.ckpt'"
# ```
#
# **TBD:** Run the full held-out comparison for this single-GPU adaptation before
# claiming parity. A short training run verifies the workflow, not model accuracy.
