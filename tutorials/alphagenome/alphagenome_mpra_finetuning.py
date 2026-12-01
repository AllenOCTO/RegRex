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
# # Finetuning the AlphaGenome encoder on lentiMPRA activity
#
# Can a pretrained genome model learn what a short reporter construct does? Here we finetune the
# **AlphaGenome** sequence encoder to predict lentiMPRA reporter activity in **HepG2** cells from the
# 281 bp construct alone, then score it on held-out elements. It takes four calls:
#
# ```python
# data = rr.Data(store).split("split")
# model = rr.Model("alphagenome", checkpoint="alphagenome_all_folds", head="mpra", data=data)
# result = rr.experiments.Training(model=model, data=data, task="mpra_regression", ...).run()
# result.load_model("best")
# ```
#
# With the full training split (about 10 minutes on one L40S GPU) the finetuned encoder reaches a
# test-fold Pearson *r* of **0.89**, on par with the published two-stage reference by Alan Murphy,
# Alejandra Durán and Peter K. Koo ([blog post](https://genomicsxai.github.io/blogs/2026-002/),
# [results](https://huggingface.co/Al-Murphy/alphagenome-encoder-ft)).
#
# **Modes.** By default this page runs a short `preview`: a few training batches and 512 test
# constructs, enough to exercise every step on one GPU in a few minutes. Set
# `REGREX_TUTORIAL_MODE=full` for the complete run.
#
# **Requirements.** Install RegRex with the [notebooks extra](../../../getting-started/installation/#from-github-into-your-own-project)
# and open this page from the rendered docs or as a downloaded notebook. The data and model
# weights download automatically on first use; no RegRex checkout is required once the package is
# installed.
#
# * one CUDA GPU with BF16 support and about 17 GB of memory for the full run, such as an NVIDIA
#   L40S, A100, H100 or H200;
# * network access for the data (5–21 MB per cell type) and the pretrained weights (about 1 GB);
# * about 6 GB of free disk: each checkpoint holds the whole model (about 2.5 GB) and a new best
#   one is written before the previous one is removed, and the pretrained weights (about 1 GB)
#   are cached twice (see the test-fold evaluation).
#
# On an older GPU without BF16 (for example a T4 or V100), add `"trainer.precision=32"` to
# `overrides` in the training cell; it runs slower and uses more memory.

# %%
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch
import torch

import regrex as rr
from regrex.plotting import paired_metrics, plot_measured_predicted
from regrex.utils.logger import setup_logger

logger = setup_logger("alphagenome_mpra_finetuning")
TUTORIAL_MODE = os.environ.get("REGREX_TUTORIAL_MODE", "preview")
if TUTORIAL_MODE not in {"preview", "full"}:
    message = f"REGREX_TUTORIAL_MODE must be 'preview' or 'full', got {TUTORIAL_MODE!r}"
    logger.error(message)
    raise ValueError(message)
PREVIEW = TUTORIAL_MODE == "preview"

CELL_TYPE = "HepG2"  # the bundle also holds "K562" and "WTC11"
RUN_DIR = Path("outputs") / f"alphagenome_mpra_{CELL_TYPE}_{TUTORIAL_MODE}"
DEVICE = torch.device("cuda")
SEED = 42
# The test-fold Pearson r must clear this floor, or the evaluation cell raises. It sits well below
# the expected result, so it only catches a broken model or evaluation path.
MIN_PEARSON_R = 0.1 if PREVIEW else 0.8

# %% [markdown]
# ## Data
#
# The [lentiMPRA tutorial bundle](https://regrex-data.s3.amazonaws.com/tutorial/mpra/lentimpra/v1/README.md)
# holds one prepared dataset store per cell type. The measurements are from
# [Agarwal et al. 2025](https://doi.org/10.1038/s41586-024-08430-9) (cite them when you use the
# data), in the table and cross-validation folds of
# [autosome-ru/human_legnet](https://github.com/autosome-ru/human_legnet). Each row is one
# candidate regulatory element in the orientation it was measured, extended with the reporter's
# minimal promoter and barcode to the **281 bp** the assay reads. Fold 10 is the test fold and
# fold 1 the validation fold. IDs ending in `_Reversed:` are separate library members designed in
# the opposite orientation, with their own measurements. The bundle README records every preparation step and the
# upstream checksums.
#
# `pooch` downloads the store once, checks it against the SHA-256 pinned below and caches it.

# %%
BUNDLE = "https://regrex-data.s3.amazonaws.com/tutorial/mpra/lentimpra/v1/"
STORE_SHA256 = {
    "HepG2": "bbb24f902591e024561fb590ba6b951116d84bfecd950f334d3a44ac2aea52fd",
    "K562": "cb4676c0c7ac9c2d67fe171209968b41584832d4e0d8b54c7fc909a613726b67",
    "WTC11": "e98874006e0b812fb50dcebb9c5e17fd89d41a8c4b8d72be0f04e9a6ee65c923",
}
cache = pooch.os_cache("regrex") / "tutorial-mpra-lentimpra-v1"
pooch.retrieve(
    f"{BUNDLE}{CELL_TYPE}.zarr.zip",
    known_hash=f"sha256:{STORE_SHA256[CELL_TYPE]}",
    fname=f"{CELL_TYPE}.zarr.zip",
    path=cache,
    processor=pooch.Unzip(extract_dir=CELL_TYPE),
)
data = rr.Data(cache / CELL_TYPE / f"{CELL_TYPE}.zarr").split("split")
logger.info(
    "%d constructs of %d bp, track %s", len(data.sequences), data.input_length, data.tracks["track_id"].tolist()
)
data.sequences["split"].value_counts().to_frame()

# %% [markdown]
# The activity is the published `mean_value`, the log2 RNA/DNA ratio averaged over each element's
# barcodes, so it is a signed value around zero:

# %%
pd.DataFrame(
    {
        "id": data.sequences["id"],
        "split": data.sequences["split"],
        "activity": data.target()[:, 0, 0],
    }
).head()

# %% [markdown]
# ## Model
#
# `alphagenome_all_folds` is DeepMind's published all-folds AlphaGenome checkpoint, ported to
# PyTorch. The `mpra` head is a small readout attached at the model's **encoder**: the
# convolutional stack that turns each 128 bp of sequence into one 1,536-channel vector. At 281 bp
# that is 3 vectors, which the head flattens and maps through one hidden layer to a single
# activity value. Because the head sits before the transformer, the full model's 2,048 bp
# minimum input does not apply and nothing is padded.
#
# `Model` only declares the model here; the weights load when training starts. The checkpoint
# fixes the architecture, and `data` supplies the input length and track name.

# %%
model = rr.Model("alphagenome", checkpoint="alphagenome_all_folds", head="mpra", data=data)
model.config["head"]

# %% [markdown]
# ## Training
#
# The `mpra_regression` task trains the scalar output with a mean-squared-error loss. Starting
# from a checkpoint selects the packaged `finetune` setup: Adam with a linear warm-up, BF16 mixed
# precision, early stopping and best-by-validation-loss checkpoints. We change only:
#
# | Argument | Value | Why |
# | --- | --- | --- |
# | `freezing` | `unfreeze_groups: [encoder, head]` | Train the encoder and the new head. The rest of the checkpoint stays frozen and is never run. |
# | `augment` | `[]` | The reporter has a fixed orientation, so the task refuses reverse-complement augmentation. |
# | `overrides` | see below | Shorten the warm-up to one epoch, train locally without W&B, keep only the best checkpoint (it holds the whole model, about 2.5 GB) and, in the preview, stop after a few batches. |
#
# `training.preview()` checks the composition against the data and task without building
# anything; its `stages` entry shows which groups will train. During `run`, a progress bar
# tracks each epoch (in Jupyter it needs `ipywidgets`, part of the `notebooks` extra).

# %%
BATCH_SIZE = 32 if PREVIEW else 256
train_batches = 24 if PREVIEW else (data.sequences["split"] == "train").sum() // BATCH_SIZE
overrides = [
    f"scheduler.total_iters={train_batches}",  # warm up over the first epoch
    "~logger",
    "trainer.devices=1",
    "trainer.enable_model_summary=false",
    "callbacks.model_checkpoint.save_top_k=1",
    "callbacks.model_checkpoint.save_last=false",
]
if PREVIEW:
    overrides += [f"+trainer.limit_train_batches={train_batches}", "+trainer.limit_val_batches=4"]

training = rr.experiments.Training(
    model=model,
    data=data,
    task="mpra_regression",
    max_epochs=1 if PREVIEW else 4,
    batch_size=BATCH_SIZE,
    learning_rate=1e-4,
    num_workers=0 if PREVIEW else 4,
    augment=[],
    seed=SEED,
    freezing={"unfreeze_groups": ["encoder", "head"]},
    output_dir=RUN_DIR,
    overrides=overrides,
)
training.preview()["stages"]

# %%
result = training.run()
pd.Series({name: float(result.metrics[name]) for name in ("val__loss", "val__corr")}, name="value")

# %% [markdown]
# `run` writes the checkpoints under `RUN_DIR` and refuses a directory that already holds some, so
# move it before running again. The table shows the last epoch's validation loss (mean squared
# error) and `val__corr`, Pearson's *r* over the validation constructs; `result.metrics` holds
# every logged metric. `result.model` now holds the weights of the selected best checkpoint (lowest validation
# loss).
#
# The log shows two expected warnings. "Target placement metadata is incomplete" means the store
# does not yet declare that its target is one value per construct; with one output per construct
# the assumed placement is correct. "Found … module(s) in eval mode" counts the frozen parts of
# the checkpoint, which stay in evaluation mode on purpose.

# %% [markdown]
# ## Evaluate on the held-out test fold
#
# `result.load_model("best")` rebuilds an independent model from the checkpoint file, as a later
# session would with `rr.Model.from_checkpoint(path)`. The checkpoint does not yet record the
# architecture, so the rebuild first loads the pretrained AlphaGenome weights again (into the
# Hugging Face cache, so it needs network access on first use) before the finetuned weights
# replace them. We predict the test constructs with it in
# evaluation mode; the model takes the integer-encoded sequences and returns one value per
# construct, shaped `(constructs, 1, 1)`. The preview scores a seeded random sample of 512 test
# constructs, so it covers every element class rather than the first rows in ID order.

# %%
trained = result.load_model("best")
test = data.select(sequences=data.sequences["split"] == "test")
if PREVIEW:
    sample = np.random.default_rng(SEED).choice(len(test.sequences), size=512, replace=False)
    test = test.isel(sequences=np.sort(sample))

module = trained.module.to(DEVICE).eval()
with torch.inference_mode():
    predicted = torch.cat([module(batch.to(DEVICE)).float().cpu() for batch in torch.as_tensor(test.seq()).split(256)])
measured = test.target()[:, 0, 0]
predicted = predicted[:, 0, 0].numpy()
test_metrics = paired_metrics(measured, predicted)
if not test_metrics["pearson"] > MIN_PEARSON_R:
    message = (
        f"Test Pearson r = {test_metrics['pearson']:.3f} is below the {TUTORIAL_MODE}-mode floor of {MIN_PEARSON_R}"
    )
    logger.error(message)
    raise RuntimeError(message)
pd.Series(test_metrics, name="value")

# %%
plot_measured_predicted(
    measured,
    predicted,
    metrics=("pearson", "spearman"),
    xlabel="measured activity (log2 RNA/DNA)",
    ylabel="predicted activity",
    title=f"{CELL_TYPE} {'preview subset' if PREVIEW else 'held-out test fold'}",
)
plt.show()

# %% [markdown]
# The preview trains on 768 constructs for a minute, so its correlation only shows that the path
# works. In full mode (4 epochs over 98,336 training constructs, batch 256) this direct finetune
# reached Pearson *r* = **0.890** on the 12,298 test constructs (validation `val__corr` 0.894) in
# a single run with seed 42. The reference's two-stage schedule reports 0.889 on HepG2 after
# finetuning the encoder and 0.864 with the frozen encoder (JAX checkpoints; its PyTorch ports
# give 0.888 and 0.868), per its
# [published checkpoints](https://huggingface.co/Al-Murphy/alphagenome-encoder-ft). The full-mode
# test fold looks like this:
#
# ![Measured against predicted lentiMPRA activity for the 12,298 HepG2 test-fold constructs after the full run: points follow the y = x line, Pearson r 0.89, Spearman rho 0.88](../../../assets/alphagenome-mpra-hepg2-full.png)
#
# ## Next steps
#
# * **Another cell type:** set `CELL_TYPE = "K562"` or `"WTC11"`.
# * **The reference's two-stage schedule** (train the head on the frozen encoder, then unfreeze):
#   pass `freezing={"unfreeze_groups": ["head"]}` first, then start a second `Training` from
#   `result.load_model("best")`.
# * **Run the two-stage schedule from the command line:** download and decompress the table
#   (`HepG2.csv.gz` in the [bundle](https://regrex-data.s3.amazonaws.com/tutorial/mpra/lentimpra/v1/README.md)),
#   then run the two-stage `config_finetune_alphagenome_mpra` preset on it:
#
#   ```bash
#   curl -O https://regrex-data.s3.amazonaws.com/tutorial/mpra/lentimpra/v1/HepG2.csv.gz
#   gunzip HepG2.csv.gz
#   python -m regrex.train --config-name config_finetune_alphagenome_mpra data.table_path=HepG2.csv
#   ```
#
# * **Replay this run from the command line:** write the complete configuration with
#   `training.to_yaml("run.yaml")`, then run it into a new output directory (the file records
#   this run's `output_dir`, and the command line resumes from a checkpoint it finds there):
#   `python -m regrex.train --config-dir . --config-name run hydra.run.dir=hydraruns/replay`.
