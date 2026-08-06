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
# # Fine-tuning AlphaGenome on lentiMPRA activity (two-stage)
#
# We fine-tune the pretrained **AlphaGenome** encoder into a **sequence-to-value** predictor
# of lentiMPRA reporter activity for a single cell type (**HepG2** here), reproducing the
# [autosome-ru/human_legnet](https://github.com/autosome-ru/human_legnet) + `alphagenome_FT_MPRA`
# recipe. The held-out fold reaches a pooled Pearson of **~0.86** (linear probe) and **~0.89**
# (full fine-tune). Background and results writeup:
# [genomicsxai.github.io/blogs/2026-002](https://genomicsxai.github.io/blogs/2026-002/).
#
# Every piece is standard regrex functionality:
#
# * data — `scripts/mpra/prepare_lentimpra.py` (download + 281 bp construct + fold split) →
#   `SequenceRegressionDataModule`
# * head — the `alphagenome_mpra` adapter (`AlphaGenomeAdapter` scalar readout: encoder →
#   `ScalarReadoutHead` → one value per sequence)
# * loss / metrics — `conf/loss/mse.yaml`, pooled Pearson from `conf/metrics/dilated_cnn.yaml`
# * schedule — the two-stage trainer in `regrex/train.py` (probe the frozen encoder, reload
#   the best probe, then unfreeze the encoder), all wired by
#   `conf/config_finetune_alphagenome_mpra.yaml`

# %% [markdown]
# ## The recommended way: `train.py`
#
# Fine-tuning is a normal training run. Prepare the data, then launch the two-stage config:
#
# ```bash
# # download + build the 281 bp construct + fold split
# uv run python scripts/mpra/prepare_lentimpra.py --cell-type HepG2 --out data/lentimpra/HepG2_all.csv
# # keep forward-strand rows only (this tutorial shows the one-line filter), then:
# uv run python regrex/train.py --config-name config_finetune_alphagenome_mpra \
#   data.table_path=data/lentimpra/HepG2_train.csv
# ```
#
# The rest of this tutorial runs those same steps so you can inspect the data, run the two
# stages, and score the held-out fold.

# %% [markdown]
# ## Setup
# %%
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from regrex.data.sequence_regression import SequenceRegressionDataModule
from regrex.data.splitters import ColumnSplitter
from regrex.models.model_zoo import load_model
from regrex.training.metrics import PearsonCorrAcrossBatchPerTarget
from regrex.utils.logger import setup_logger

logger = setup_logger("alphagenome_mpra_finetuning")
torch.manual_seed(2301)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CELL_TYPE = "HepG2"  # also available in human_legnet: K562, WTC11
# QUICK=1 runs a fast end-to-end smoke (1 epoch/stage, a few batches) to check the pipeline.
# Leave it unset for the faithful reference recipe (config defaults: 100/50 epochs, early stopping).
QUICK = os.environ.get("TUTORIAL_QUICK") == "1"

# Resolve the repo root so the script + data paths work regardless of the notebook's cwd.
REPO = Path.cwd()
while not (REPO / "scripts" / "mpra" / "prepare_lentimpra.py").exists() and REPO != REPO.parent:
    REPO = REPO.parent
if not (REPO / "scripts" / "mpra" / "prepare_lentimpra.py").exists():
    raise FileNotFoundError("Could not find scripts/mpra/prepare_lentimpra.py; run this tutorial from within the RegRex repository.")
DATA_DIR = REPO / "data" / "lentimpra"
RUN_DIR = REPO / "outputs" / f"alphagenome_mpra_{CELL_TYPE}"
RAW_CSV = DATA_DIR / f"{CELL_TYPE}_all.csv"  # prep output (both strands)
CSV = DATA_DIR / f"{CELL_TYPE}_train.csv"  # forward-strand-only, model-ready

# %% [markdown]
# ## Data — download, build the 281 bp construct, keep forward strand
#
# `prepare_lentimpra.py` downloads the human_legnet table, appends the minimal
# promoter + barcode so each 230 bp CRE becomes the **281 bp** reporter construct the assay
# actually measures, and derives a `split` from the cross-validation `fold` (fold 10 → test,
# fold 1 → val, else train). We then keep one orientation per CRE (`rev == 0`), matching the
# reference — this is what makes the test fold 12,298 sequences.
# %%
subprocess.run(
    [
        sys.executable,
        str(REPO / "scripts/mpra/prepare_lentimpra.py"),
        "--cell-type", CELL_TYPE,
        "--data-dir", str(DATA_DIR),
        "--out", str(RAW_CSV),
    ],
    cwd=REPO,
    check=True,
)
df = pd.read_csv(RAW_CSV)
n_before = len(df)
df = df[df["rev"] == 0].reset_index(drop=True)  # forward strand only
df.to_csv(CSV, index=False)
logger.info(f"Kept {len(df)}/{n_before} forward-strand rows; construct length = {len(df['seq'].iloc[0])} bp")
logger.info(f"Split sizes: {df['split'].value_counts().to_dict()}")

# %% [markdown]
# ## Inspect a batch
#
# The datamodule center-crops/pads sequences to `input_length=281` (padding with neutral `N`)
# and yields integer-encoded sequences `[B, L]` plus one scalar activity per sequence `[B, 1, 1]`.
# %%
datamodule = SequenceRegressionDataModule(
    table_path=str(CSV),
    sequence_column="seq",
    target_columns=["mean_value"],
    input_length=281,
    splitter=ColumnSplitter(split_column="split"),
    batch_size=64,
    num_workers=4,
)
datamodule.setup()
batch = next(iter(datamodule.train_dataloader()))
logger.info(
    f"seq {tuple(batch['seq'].shape)}  target {tuple(batch['target'].shape)}  |  "
    f"train={len(datamodule.train_dataset)}  val={len(datamodule.val_dataset)}  test={len(datamodule.test_dataset)}"
)

# %% [markdown]
# ## Two-stage fine-tuning — run the canonical pipeline
#
# The two stages (probe the frozen encoder → reload the best probe → unfreeze the encoder)
# are orchestrated by `regrex/train.py` from `config_finetune_alphagenome_mpra.yaml`, which
# pins the reference hyperparameters: 281 bp input, `flatten` pooling over 3 encoder bins,
# a `[1024]` hidden head with 0.1 dropout, a constant LR of 3e-4 in both stages, effective
# batch 1024, and best-by-val checkpoint selection. Rather than reimplement that here, we
# invoke the real entrypoint (needs a GPU).
# %%
overrides = [
    "--config-name", "config_finetune_alphagenome_mpra",
    f"data.table_path={CSV}",
    f"hydra.run.dir={RUN_DIR}",
]
if QUICK:
    overrides += [
        "trainer.max_epochs=1",
        "two_stage.second_stage_epochs=1",
        "+trainer.limit_train_batches=4",
        "+trainer.limit_val_batches=4",
        "+trainer.num_sanity_val_steps=0",
        "callbacks.early_stopping.patience=1",
    ]
subprocess.run([sys.executable, str(REPO / "regrex/train.py"), *overrides], cwd=REPO, check=True)

# %% [markdown]
# ## Evaluate on the held-out test fold
#
# We load each stage's best-by-val checkpoint and predict the whole test split, then score
# with `PearsonCorrAcrossBatchPerTarget`.
# %%
def predict_test(ckpt: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (predictions, targets) over the full test split for a checkpoint."""
    model = load_model(str(ckpt)).to(DEVICE).eval()
    preds, targets = [], []
    with torch.no_grad():
        for b in datamodule.test_dataloader():
            preds.append(model(b["seq"].to(DEVICE)).cpu())
            targets.append(b["target"])
    return torch.cat(preds), torch.cat(targets)


def pooled_pearson(preds: torch.Tensor, targets: torch.Tensor) -> float:
    metric = PearsonCorrAcrossBatchPerTarget()
    metric.update(preds, targets)
    return metric.compute().item()


stage1_ckpt = max((RUN_DIR / "checkpoints").glob("*.ckpt"), key=lambda p: p.stat().st_mtime, default=None)
stage2_ckpt = max((RUN_DIR / "checkpoints" / "stage2").glob("*.ckpt"), key=lambda p: p.stat().st_mtime, default=None)
if stage1_ckpt is None or stage2_ckpt is None:
    raise FileNotFoundError(f"No stage checkpoint(s) found under {RUN_DIR / 'checkpoints'}; did training finish successfully?")
p1, t1 = predict_test(stage1_ckpt)
p2, t2 = predict_test(stage2_ckpt)
r_probe, r_finetune = pooled_pearson(p1, t1), pooled_pearson(p2, t2)
logger.info(f"Test Pearson — Stage 1 (probe): {r_probe:.3f}   Stage 2 (fine-tuned): {r_finetune:.3f}")
logger.info("Reference (alphagenome_FT_MPRA HepG2): 0.864 probe / 0.887 fine-tuned")

# %% [markdown]
# ## Predicted vs measured — fine-tuned model, test fold
# %%
pred = p2.flatten().numpy()
meas = t2.flatten().numpy()
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(meas, pred, s=3, alpha=0.15)
ax.axline((meas.mean(), meas.mean()), slope=1, color="k", ls="--", alpha=0.4, label="y = x")
ax.set(xlabel="measured activity", ylabel="predicted activity", title=f"{CELL_TYPE} test fold — Pearson r = {r_finetune:.3f}")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
plt.show()
