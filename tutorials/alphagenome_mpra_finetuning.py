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
# # Fine-tuning the AlphaGenome encoder on lentiMPRA activity
#
# We turn the pretrained **AlphaGenome** sequence encoder into a **sequence-to-value** predictor
# of lentiMPRA reporter activity in **HepG2** cells, through the Python API only:
#
# 1. open the prepared lentiMPRA dataset store (`regrex.Data`);
# 2. load the pretrained encoder with a scalar MPRA head attached at its cut point (`regrex.Model`);
# 3. fine-tune the **encoder and the head** with `Training.run`, and check that the encoder weights
#    really moved while every other published tensor stayed put;
# 4. reload the selected best checkpoint into an independent model;
# 5. score the held-out test fold and plot measured against predicted activity.
#
# The data and recipe follow [autosome-ru/human_legnet](https://github.com/autosome-ru/human_legnet)
# and its `alphagenome_FT_MPRA` reproduction (background:
# [genomicsxai.github.io/blogs/2026-002](https://genomicsxai.github.io/blogs/2026-002/); original
# tutorial by Alan Murphy, Alejandra Durán and Peter K. Koo). That reference probes the frozen
# encoder for 100 epochs and then unfreezes it for 50 more, reaching a test-fold Pearson of
# **~0.86** (probe) and **~0.89** (fine-tuned); the same two-stage schedule is still available on the
# command line as `config_finetune_alphagenome_mpra`. Here we fine-tune the encoder directly from
# the pretrained weights for a few epochs, which is enough to show every step working on the real
# data and gets close to the reference without the probe stage.
#
# **Modes.** The published preview sets `REGREX_TUTORIAL_MODE=preview`: a short real fine-tuning
# run (96 batches, one epoch) and a small test subset, enough to exercise the complete path on a
# GPU in a few minutes. Its figure shows a model that has barely started training, not a result.
# Set `REGREX_TUTORIAL_MODE=full` for the complete training split, several epochs and the whole
# held-out fold; the numbers quoted below come from that mode.
#
# **Requirements.** Run this notebook from within a RegRex checkout: data preparation uses
# the checkout-only `scripts/mpra/prepare_lentimpra.py`, which is not included in package
# installations. Open the notebook from a subdirectory of the checkout so its kernel's
# working directory is inside the checkout. The checkout needs writable `data/` and `outputs/`
# directories, a CUDA GPU, and network access to download the dataset and model weights.
# A package-only install in an unrelated analysis directory is not sufficient.
# See the [installation guide](../../../getting-started/installation/) for checkout setup
# and notebook export.

# %% [markdown]
# ## Setup
# %%
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from pprint import pformat

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

import regrex as rr
import regrex.experiments as rexp
from regrex.data.preparation.mpra_preparation import prepare_mpra_store
from regrex.data.preparation.table_preparation import generated_ids
from regrex.plotting import plot_measured_predicted
from regrex.training.metrics import PearsonCorrAcrossBatchPerTarget
from regrex.utils.logger import setup_logger

logger = setup_logger("alphagenome_mpra_finetuning")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TUTORIAL_MODE = os.environ.get("REGREX_TUTORIAL_MODE", "preview")
if TUTORIAL_MODE not in {"preview", "full"}:
    msg = f"REGREX_TUTORIAL_MODE must be 'preview' or 'full', got {TUTORIAL_MODE!r}"
    logger.error(msg)
    raise ValueError(msg)
PREVIEW = TUTORIAL_MODE == "preview"

CELL_TYPE = "HepG2"  # human_legnet also provides K562 and WTC11
SPECIES = "Homo_sapiens"
SEED = 42


def find_repo_root(start: Path) -> Path:
    """Find the repository root from a notebook or command-line working directory."""
    for candidate in (start, *start.parents):
        if (candidate / "scripts" / "mpra" / "prepare_lentimpra.py").is_file():
            return candidate
    msg = (
        f"Could not find the RegRex repository above {start}; run this notebook from a RegRex checkout "
        "containing scripts/mpra/prepare_lentimpra.py."
    )
    logger.error(msg)
    raise FileNotFoundError(msg)


REPO = find_repo_root(Path.cwd().resolve())
DATA_DIR = REPO / "data" / "lentimpra"
RAW_CSV = DATA_DIR / f"{CELL_TYPE}_all.csv"  # prepare_lentimpra.py output: both orientations
RAW_RECORD = DATA_DIR / f"{CELL_TYPE}_all.provenance.json"  # its source and output identity
CSV = DATA_DIR / f"{CELL_TYPE}_train.csv"  # forward-strand constructs, one row per CRE
STORE = DATA_DIR / f"{CELL_TYPE}.zarr"  # the persistent dataset store regrex.Data opens
RUN_DIR = REPO / "outputs" / f"alphagenome_mpra_{CELL_TYPE}_{TUTORIAL_MODE}"

# Training budget per mode. The preview trains on 96 batches of 32 constructs (3,072 of the
# 98,336 in the training split) for one epoch, under a minute on one H200 GPU; full mode uses the
# complete split for a few epochs, about 3 minutes per epoch on one L40S GPU.
BATCH_SIZE = 32 if PREVIEW else 256
MAX_EPOCHS = 1 if PREVIEW else 4
NUM_WORKERS = 0 if PREVIEW else 4
PREVIEW_TRAIN_BATCHES, PREVIEW_VAL_BATCHES, PREVIEW_TEST_ROWS = 96, 4, 512
# Pearson r on the held-out constructs must clear this floor, or the evaluation cell raises. The
# full-mode floor sits well under the 0.887 this tutorial reached, so normal hardware and
# dependency variation passes while a broken head or evaluation path does not. The preview floor
# only rules out an uncorrelated or inverted prediction.
MIN_PEARSON_R = 0.1 if PREVIEW else 0.8
logger.info("Running the %s tutorial in %s mode on %s", CELL_TYPE, TUTORIAL_MODE, DEVICE)

# %% [markdown]
# ## Data: the 281 bp reporter constructs as a dataset store
#
# `scripts/mpra/prepare_lentimpra.py` downloads `datasets/original/HepG2.tsv` from human_legnet
# at a pinned commit (an MIT-licensed repository; the measurements are from
# [Agarwal et al.](https://doi.org/10.1101/2023.03.05.531189), cite them when using the data). It
# checks the file's SHA-256 before parsing it, on the first download and on every later run
# against the cached copy, and stops on a mismatch instead of using the file. It then rebuilds the
# sequence the assay actually measures: each 230 bp candidate regulatory element plus the minimal
# promoter and barcode, **281 bp** in total. It also derives the `split` column from the published
# cross-validation `fold` (fold 10 is the test fold, fold 1 validation, the rest training). We keep
# one orientation per element (`rev == 0`), as the reference does, which leaves 12,298 test
# constructs.
#
# `prepare_mpra_store` then writes those rows to a Zarr store: constructs are stored exactly as
# supplied (a construct that is not 281 bp is an error, never padded or cropped), the activity
# `mean_value` becomes the single continuous track, the split column is checked against the fold
# mapping, and every row keeps its source row number and sequence digest. Writing the store is a
# one-off step. A later run reuses it only if its construct IDs, which start with the first 12 hex
# digits of the source table's SHA-256, match the table just rebuilt from the verified download
# (see the [tables guide](../../../guides/data-preparation/tables/#mpra-constructs)).
# %%
subprocess.run(  # verifies the cached download (or downloads it) and rebuilds RAW_CSV, every run
    [
        sys.executable,
        str(REPO / "scripts" / "mpra" / "prepare_lentimpra.py"),
        "--cell-type",
        CELL_TYPE,
        "--data-dir",
        str(DATA_DIR),
        "--out",
        str(RAW_CSV),
    ],
    cwd=REPO,
    check=True,
)
inputs = json.loads(RAW_RECORD.read_text())
table = pd.read_csv(RAW_CSV)
forward = table[table["rev"] == 0].reset_index(drop=True)
forward.to_csv(CSV, index=False)
csv_sha256 = hashlib.sha256(CSV.read_bytes()).hexdigest()
inputs["forward_table"] = {"name": CSV.name, "sha256": csv_sha256, "rows": len(forward)}
logger.info("Kept %d of %d rows (forward strand) in %s", len(forward), len(table), CSV.name)
if not STORE.exists():
    prepare_mpra_store(CSV, STORE, species=SPECIES)

data = rr.Data(STORE).split("split")
sequences = data.sequences  # the stored per-construct annotation: id, fold, split, source row, digest
if sequences["id"].tolist() != generated_ids(np.arange(len(forward)), len(forward), csv_sha256):
    msg = f"{STORE} was not written from {CSV.name} (sha256 {csv_sha256}); move or remove it and rerun"
    logger.error(msg)
    raise ValueError(msg)
logger.info(
    "Inputs: %s@%s %s (sha256 %s)",
    inputs["source"]["repository"],
    inputs["source"]["revision"],
    inputs["source"]["path"],
    inputs["source"]["sha256"],
)
split_sizes = sequences["split"].value_counts().to_dict()
logger.info(
    "%s: %d constructs of %d bp, track %s, splits %s",
    STORE.name,
    len(sequences),
    data.input_length,
    data.tracks["track_id"].tolist(),
    split_sizes,
)
sequences[["id", "fold", "split", "source_row"]].head()

# %% [markdown]
# The activity is the published `mean_value`: the log-scale RNA/DNA ratio averaged over the
# element's barcodes, so it is a **signed** quantity around zero. The `mpra_regression` task
# trains it with a mean-squared-error loss on an unconstrained scalar output and forbids
# reverse-complement augmentation, because the reporter construct has a fixed orientation.
# %%
activity = pd.Series(data.target()[:, 0, 0], name="mean_value")
activity.describe().to_frame().transpose()

# %% [markdown]
# ## Model: the pretrained encoder with an MPRA head at its cut point
#
# `alphagenome_all_folds` is the published all-folds AlphaGenome checkpoint (DeepMind's weights,
# ported to PyTorch as `gtca/alphagenome_pytorch`, file `model_all_folds.safetensors`). The
# `mpra` head (`conf/head/mpra.yaml`) is a `ScalarReadoutHead` attached at the wrapper's
# `encoder` **cut point**: the convolutional encoder that turns the sequence into one 1,536-channel
# vector per 128 bp, before the transformer tower. At 281 bp that is `ceil(281 / 128) = 3` bins,
# which the head flattens (`FlattenPool`, `n_bins: auto`) into a 4,608-dimensional input for a
# `[1024]` hidden layer with 0.1 dropout and one output.
#
# The cut point is what makes the short input legitimate. The full AlphaGenome model needs at least
# 2,048 bp because its transformer builds a pairwise grid over 2,048 bp blocks, but a head at the
# encoder never runs the transformer, so the encoder's own geometry applies: `ceil(L / 128)` bins
# at any length, verified against the real module in
# `tests/models/test_alphagenome_encoder_geometry.py`. Nothing is padded to another length.
#
# `Model` only declares this now; the weights are loaded when training starts. The checkpoint
# fixes the architecture, the Data supplies the 281 bp input length and the track name.
# %%
model = rr.Model("alphagenome", checkpoint="alphagenome_all_folds", head="mpra", data=data)
logger.info("Model declaration:\n%s", pformat(dict(model.config), sort_dicts=False))
# After `Training.run`, `model.config["checkpoint"]` points at the selected local checkpoint, so
# keep the pretrained reference now for the provenance record at the end.
PRETRAINED = dict(model.config["checkpoint"])
model.config["head"]

# %% [markdown]
# ## Training: fine-tune the encoder and the head
#
# A `Model` that starts from a checkpoint composes the packaged `finetune` setup (Adam, linear
# warm-up, best-by-validation-loss checkpoints, early stopping, BF16 mixed precision, gradient
# clipping at 0.2). We change three things, all through public arguments:
#
# | Setting | Value | Why |
# | --- | --- | --- |
# | `freezing` | `unfreeze_groups: [encoder, head]` | The `encoder` group is the cut point's encoder; `head` is the new readout. Everything else in the checkpoint (transformer, decoder, output heads) stays frozen and is never run. |
# | `augment` | `[]` | The task forbids reverse-complement augmentation; the setup's default would be refused. |
# | `learning_rate` | `1e-4` | The setup's default, stated explicitly; the warm-up is shortened to one epoch of steps (`scheduler.total_iters`) so a short run reaches it. |
#
# The remaining overrides keep the run local and small: no experiment tracker, one device, and
# one best checkpoint plus the last one (each holds the whole module, about 2.5 GB). The
# preview additionally limits the number of batches. `training.preview()` checks the whole
# composition against the Data and task before anything is built; the `stages` entry shows the
# trainable groups the run will apply.
# %%
steps_per_epoch = min(split_sizes["train"] // BATCH_SIZE, PREVIEW_TRAIN_BATCHES if PREVIEW else sys.maxsize)
overrides = [
    "~logger",
    "trainer.devices=1",
    "trainer.enable_progress_bar=false",
    "trainer.enable_model_summary=false",
    f"scheduler.total_iters={steps_per_epoch}",
    "callbacks.model_checkpoint.save_top_k=1",
    "+trainer.num_sanity_val_steps=0",
]
if PREVIEW:
    overrides += [
        f"+trainer.limit_train_batches={PREVIEW_TRAIN_BATCHES}",
        f"+trainer.limit_val_batches={PREVIEW_VAL_BATCHES}",
    ]
if DEVICE.type != "cuda":
    overrides += ["trainer.accelerator=cpu", "trainer.precision=32"]

if RUN_DIR.exists():  # never overwrite an earlier execution: its checkpoints and run.yaml are results
    msg = f"{RUN_DIR} holds an earlier execution of this tutorial; move or remove it, or point RUN_DIR elsewhere"
    logger.error(msg)
    raise FileExistsError(msg)
training = rexp.Training(
    model=model,
    data=data,
    task="mpra_regression",
    max_epochs=MAX_EPOCHS,
    batch_size=BATCH_SIZE,
    learning_rate=1e-4,
    num_workers=NUM_WORKERS,
    augment=[],
    seed=SEED,
    freezing={"unfreeze_groups": ["encoder", "head"]},
    output_dir=RUN_DIR,
    overrides=overrides,
)
preview = training.preview()
logger.info("Setup %s, stages %s", preview["setup"], pformat(preview["stages"], sort_dicts=False))
logger.info("Compatibility: %s", preview["compatibility"]["status"])
if preview["compatibility"]["failures"]:
    msg = f"The composition is not runnable: {preview['compatibility']['failures']}"
    logger.error(msg)
    raise RuntimeError(msg)
RUN_DIR.mkdir(parents=True)
training.to_yaml(RUN_DIR / "run.yaml")  # the complete, replayable run configuration
(RUN_DIR / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")  # the verified input identity
preview["stages"]

# %%
result = training.run()
metrics = {
    name: round(float(value), 4) for name, value in result.metrics.items() if not name.endswith(("_step", "_epoch"))
}
logger.info("Final-epoch metrics:\n%s", pformat(metrics, sort_dicts=False))
logger.info("Best checkpoint: %s", result.best_checkpoint)
pd.Series(metrics, name="value").to_frame()

# %% [markdown]
# `result.metrics` are the trainer's final-epoch values. `result.model` is the same `Model` we
# declared, now live and holding the weights of the **selected best** checkpoint (lowest
# validation loss), which is what `best_checkpoint` points to.

# %% [markdown]
# ## What trained, and what stayed pretrained
#
# The freezing groups of the attached model name the encoder under the backbone and the readout
# as `head`. We check three things against the published weights file itself:
#
# * only encoder and readout parameters were trainable;
# * every encoder parameter changed;
# * every other published tensor, the frozen transformer, decoder and output heads as well as the
#   encoder's normalization buffers, is still bit-identical to the file.
# %%
module = result.model.module
logger.info("Freezing groups: %s", module.freezing_structure)
trainable = {name for name, parameter in module.named_parameters() if parameter.requires_grad}
by_group = {
    group: sum(parameter.numel() for name, parameter in module.named_parameters() if name.startswith(f"{paths[0]}."))
    for group, paths in module.freezing_structure.items()
}
logger.info("Parameters by group: %s; trainable tensors: %d", by_group, len(trainable))


def group_parameters(group: str) -> set[str]:
    """Names of the module's parameters under the paths of one freezing group, independent of requires_grad."""
    paths = module.freezing_structure[group]
    return {name for name, _ in module.named_parameters() if any(name.startswith(f"{path}.") for path in paths)}


encoder_parameters = group_parameters("encoder")
readout_parameters = group_parameters("head")
if not encoder_parameters or not readout_parameters or encoder_parameters & readout_parameters:
    msg = f"Unexpected freezing structure: {module.freezing_structure}"
    logger.error(msg)
    raise RuntimeError(msg)
if trainable != encoder_parameters | readout_parameters:
    msg = f"Unexpected trainable set: {sorted(trainable ^ (encoder_parameters | readout_parameters))[:5]}..."
    logger.error(msg)
    raise RuntimeError(msg)

published_file = Path(hf_hub_download("gtca/alphagenome_pytorch", "model_all_folds.safetensors"))
published = load_file(str(published_file), device="cpu")
state = {name: tensor.detach().cpu() for name, tensor in [*module.named_parameters(), *module.named_buffers()]}
changed = {
    f"base_model.model.{name}"
    for name, value in published.items()
    if not torch.equal(state[f"base_model.model.{name}"], value)
}
if changed != encoder_parameters:  # every encoder parameter moved, nothing else did
    msg = f"Unexpected update scope: {sorted(changed ^ encoder_parameters)[:5]}..."
    logger.error(msg)
    raise RuntimeError(msg)
logger.info(
    "Published file %s (content hash %s): %d tensors, %d changed (all encoder parameters), %d unchanged",
    published_file.name,
    Path(os.path.realpath(published_file)).name[:12],
    len(published),
    len(changed),
    len(published) - len(changed),
)
pd.DataFrame(
    {
        "group": list(by_group),
        "parameters": list(by_group.values()),
        # from the parameters themselves: at this cut point `backbone` is an alias of `encoder`, so it trained too
        "trainable": [group_parameters(group) <= trainable for group in by_group],
    }
)

# %% [markdown]
# ## Reload the selected best checkpoint
#
# `result.load_model("best")` rebuilds the module from the checkpoint file as a new, independent
# `Model`, as a later session would with `rr.Model.from_checkpoint(path, checkpoint_source="local")`.
# Its predictions on the same constructs must match the trained model exactly.
# %%
reloaded = result.load_model("best")
module.to(DEVICE).eval()
reloaded.module.to(DEVICE).eval()
check_rows = sequences.index[sequences["split"] == "val"][:8].tolist()
check = torch.as_tensor(data.seq()[check_rows]).to(DEVICE)
with torch.no_grad():
    trained_predictions = module(check)
    torch.testing.assert_close(reloaded.module(check), trained_predictions)
logger.info(
    "Reloaded %s: %d tensors, predictions on %d validation constructs identical",
    Path(result.best_checkpoint).name,
    len(list(reloaded.module.state_dict())),
    len(check_rows),
)
pd.DataFrame(
    {
        "id": sequences.loc[check_rows, "id"].tolist(),
        "measured": data.target()[check_rows, 0, 0],
        "predicted": trained_predictions[:, 0, 0].float().cpu().numpy(),
    }
)

# %% [markdown]
# ## Evaluate on the held-out test fold
#
# The test rows are selected by the stored `split` annotation (fold 10), so the evaluation uses
# exactly the constructs the reference holds out, in store order. Predictions come from the
# reloaded model in evaluation mode; Pearson's *r* is the pooled correlation over constructs,
# the same metric the validation loop logs as `val__corr`. The preview scores a subset.
# %%
held_out = data.select(sequences=sequences["split"] == "test")
if PREVIEW:
    held_out = held_out.isel(sequences=list(range(PREVIEW_TEST_ROWS)))
test_ids = held_out.sequences["id"].tolist()
test_seq = torch.as_tensor(held_out.seq())
measured = torch.as_tensor(held_out.target()).float()

predictions = []
with torch.no_grad():
    for start in range(0, len(test_seq), 256):
        predictions.append(reloaded.module(test_seq[start : start + 256].to(DEVICE)).float().cpu())
predicted = torch.cat(predictions)
if predicted.shape != measured.shape or not torch.isfinite(predicted).all():
    msg = (
        f"Evaluation produced shape {tuple(predicted.shape)} for {tuple(measured.shape)} targets, or non-finite values"
    )
    logger.error(msg)
    raise RuntimeError(msg)
pearson = PearsonCorrAcrossBatchPerTarget()
pearson.update(predicted, measured)
r = float(pearson.compute())
scope = (
    f"first {len(test_ids)} test constructs (preview)"
    if PREVIEW
    else f"complete held-out test fold ({len(test_ids)} constructs)"
)
logger.info("%s: Pearson r = %.3f (reference two-stage recipe: 0.864 probe, 0.887 fine-tuned)", scope, r)
if not r > MIN_PEARSON_R:
    msg = f"Pearson r = {r:.3f} on the {scope} is below the {TUTORIAL_MODE}-mode floor of {MIN_PEARSON_R}"
    logger.error(msg)
    raise RuntimeError(msg)
pd.DataFrame({"id": test_ids, "measured": measured[:, 0, 0].numpy(), "predicted": predicted[:, 0, 0].numpy()}).head()

# %% [markdown]
# ## Measured against predicted
#
# Each point is one held-out construct: its published activity on the x axis and the model's
# prediction on the y axis. The dashed line is **`y = x`**, where a perfect predictor would place
# every point; it is a reference, not a fit to the data. Points below it are under-predicted,
# points above it over-predicted, and the Pearson *r* in the corner is computed on exactly the
# points drawn.
#
# What to expect depends on the mode. In **preview** mode the model has taken 96 optimizer steps
# while the learning rate was still warming up, so the cloud is loose and sits roughly along the
# line with an *r* well below the reference; that is the expected picture of a model that has only
# just started training. In **full** mode the points tighten along the diagonal and *r* reaches
# the values quoted below.
# %%
fig = plot_measured_predicted(
    measured[:, 0, 0].numpy(),
    predicted[:, 0, 0].numpy(),
    xlabel="measured activity (log2)",
    ylabel="predicted activity",
    title=f"{CELL_TYPE} {'preview subset' if PREVIEW else 'held-out test fold'}",
)
plt.show()

# %% [markdown]
# In full mode (4 epochs, batch 256, learning rate 1e-4 warmed up over the first epoch, about
# 11 minutes on one L40S GPU) this direct encoder fine-tune reached a Pearson *r* of **0.887** on the
# 12,298 held-out constructs (validation `val__corr` 0.892 at the selected epoch), the value the
# reference's 150-epoch two-stage schedule reports for its fine-tuned model. The preview numbers
# only show that the path works; the seeded preview gave *r* = 0.32 on the 512 constructs on one
# H200, and a value far below the reference is normal for so few steps. To go further: train for more epochs (early stopping on the validation loss
# is already configured), run the two-stage recipe (`config_finetune_alphagenome_mpra`), or
# fine-tune the head only first by passing `freezing={"unfreeze_groups": ["head"]}` and starting a
# second `Training` from `result.load_model("best")`.

# %% [markdown]
# ## Provenance in one place
#
# Everything needed to reproduce or audit this run is written or recorded by the API:
#
# * **data**: `inputs.json` next to `run.yaml` records the upstream repository, commit, path,
#   license and SHA-256 of the downloaded table and the SHA-256 of the tables built from it;
#   `data.config` names the store, species and split column; the store's annotations keep each
#   construct's source row, fold and sequence digest;
# * **pretrained weights**: the `checkpoint` entry of `model.config` as declared (captured above
#   as `PRETRAINED`, since the run points the entry at the selected checkpoint) and the Hub file's
#   content hash logged above;
# * **run**: `run.yaml` next to the checkpoints is the complete composed configuration;
#   `result.config` and `result.provenance` describe the execution, and each checkpoint carries
#   them, so `Model.from_checkpoint` can report `training_config` and `provenance` later.
# %%
provenance = {
    "source_table": f"{inputs['source']['url']} (sha256 {inputs['source']['sha256']})",
    "data": dict(data.config),
    "pretrained_checkpoint": PRETRAINED,
    "best_checkpoint": str(result.best_checkpoint),
    "trainable_groups": ["encoder", "head"],
    "trained_rows": split_sizes["train"] if not PREVIEW else PREVIEW_TRAIN_BATCHES * BATCH_SIZE,
    "held_out_rows": len(test_ids),
    "pearson_r": round(r, 4),
}
logger.info("Provenance:\n%s", pformat(provenance, sort_dicts=False))
pd.Series(provenance, name="value").to_frame()
