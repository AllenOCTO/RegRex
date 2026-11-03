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
# *By Alan Murphy, Alejandra Durán, and Peter K. Koo.*
#
# Every piece is standard regrex functionality:
#
# * data — `scripts/mpra/prepare_lentimpra.py` (download + 281 bp construct + fold split) →
#   `SequenceRegressionDataModule`
# * head — the `mpra` head (`conf/head/mpra.yaml`): a `ScalarReadoutHead` attached at the
#   AlphaGenome encoder cut point → one value per sequence
# * loss / metrics — `conf/loss/mse.yaml`, pooled Pearson from `conf/metrics/scalar_regression.yaml`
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

from regrex.data.loading.sequence_regression import SequenceRegressionDataModule
from regrex.data.preparation.splitters import ColumnSplitter
from regrex.models.model_zoo import load_model
from regrex.training.metrics import PearsonCorrAcrossBatchPerTarget
from regrex.utils.logger import setup_logger

logger = setup_logger("alphagenome_mpra_finetuning")
torch.manual_seed(2301)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TUTORIAL_MODE = os.environ.get("REGREX_TUTORIAL_MODE", "preview")
if TUTORIAL_MODE not in {"preview", "full"}:
    msg = f"REGREX_TUTORIAL_MODE must be 'preview' or 'full', got {TUTORIAL_MODE!r}"
    logger.error(msg)
    raise ValueError(msg)
PREVIEW = TUTORIAL_MODE == "preview"

CELL_TYPE = "HepG2"  # also available in human_legnet: K562, WTC11


def find_repo_root(start: Path) -> Path:
    """Find the repository root from a notebook or command-line working directory."""
    for candidate in (start, *start.parents):
        if (candidate / "scripts" / "mpra" / "prepare_lentimpra.py").is_file():
            return candidate
    msg = f"Could not find the RegRex repository above {start}"
    logger.error(msg)
    raise FileNotFoundError(msg)


REPO = find_repo_root(Path.cwd().resolve())
DATA_DIR = REPO / "data" / "lentimpra"
RUN_DIR = REPO / "outputs" / f"alphagenome_mpra_{CELL_TYPE}_{TUTORIAL_MODE}"
RAW_CSV = DATA_DIR / f"{CELL_TYPE}_all.csv"  # prep output (both strands)
CSV = DATA_DIR / f"{CELL_TYPE}_train.csv"  # forward-strand-only, model-ready
TUTORIAL_BATCH_SIZE = 1 if PREVIEW else 64
PREVIEW_TEST_BATCHES = 8
logger.info("Running the %s tutorial in %s mode on %s", CELL_TYPE, TUTORIAL_MODE, DEVICE)

# %% [markdown]
# ## Data — download, build the 281 bp construct, keep forward strand
#
# `prepare_lentimpra.py` downloads the human_legnet table, appends the minimal
# promoter + barcode so each 230 bp CRE becomes the **281 bp** reporter construct the assay
# actually measures, and derives a `split` from the cross-validation `fold` (fold 10 → test,
# fold 1 → val, else train). Run it from the repo root:
#
# ```bash
# uv run python scripts/mpra/prepare_lentimpra.py \
#   --cell-type HepG2 --data-dir data/lentimpra --out data/lentimpra/HepG2_all.csv
# ```
#
# We then keep one orientation per CRE (`rev == 0`), matching the reference — this is what
# makes the test fold 12,298 sequences.
# %%
if not RAW_CSV.exists():
    subprocess.run(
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
df = pd.read_csv(RAW_CSV)
n_before = len(df)
df = df[df["rev"] == 0].reset_index(drop=True)  # forward strand only
df.to_csv(CSV, index=False)
logger.info(
    "Kept %d/%d forward-strand rows; construct length = %d bp",
    len(df),
    n_before,
    len(df["seq"].iloc[0]),
)
logger.info(f"Split sizes: {df['split'].value_counts().to_dict()}")

# %% [markdown]
# ## Inspect a batch
#
# The datamodule center-crops/pads sequences to `input_length=281` (padding with neutral `N`)
# and yields integer-encoded sequences `[B, L]` plus one scalar activity per sequence `[B, 1, 1]`.
# %%
# Map the CSV's sequence/target/split columns into the datamodule and crop/pad to the 281 bp construct.
datamodule = SequenceRegressionDataModule(
    table_path=str(CSV),
    sequence_column="seq",
    target_columns=["mean_value"],
    input_length=281,
    splitter=ColumnSplitter(split_column="split"),
    batch_size=TUTORIAL_BATCH_SIZE,
    num_workers=0 if PREVIEW else 4,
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
# batch 1024, and best-by-val checkpoint selection. This cell invokes that real entrypoint
# rather than duplicating its training logic.
#
# Published previews set `REGREX_TUTORIAL_MODE=preview`: one training and validation batch
# per stage, batch size 1, and one epoch per stage. These smoke-test metrics do **not** claim
# to reproduce the reference result. Set `REGREX_TUTORIAL_MODE=full` to use the configured
# 100/50 epochs and evaluate the complete held-out fold.
# %%
train_command = [
    sys.executable,
    str(REPO / "regrex" / "train.py"),
    "--config-name",
    "config_finetune_alphagenome_mpra",
    f"data.table_path={CSV}",
    f"hydra.run.dir={RUN_DIR}",
]
if PREVIEW:
    train_command.extend(
        [
            "data.batch_size=1",
            "data.num_workers=0",
            "data.pin_memory=false",
            "trainer.max_epochs=1",
            "trainer.accumulate_grad_batches=1",
            "trainer.enable_progress_bar=false",
            "trainer.enable_model_summary=false",
            "+trainer.limit_train_batches=1",
            "+trainer.limit_val_batches=1",
            "+trainer.num_sanity_val_steps=0",
            "callbacks.early_stopping.patience=1",
            "two_stage.second_stage_epochs=1",
        ]
    )
subprocess.run(train_command, cwd=REPO, check=True)

# %% [markdown]
# The preview deliberately checks orchestration, checkpointing, reload/unfreeze, inference,
# and plotting with minimal compute. Use full mode for scientifically comparable metrics.


# %% [markdown]
# ## Evaluate on the held-out test fold
#
# We load each stage's best-by-val checkpoint and score with
# `PearsonCorrAcrossBatchPerTarget`. Preview mode uses the first eight test sequences; full
# mode uses the complete test split.
# %%
def predict_test(ckpt: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Return predictions and targets with shape ``(N, 1, 1)`` for a checkpoint."""
    model = load_model(str(ckpt)).to(DEVICE).eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch_index, b in enumerate(datamodule.test_dataloader()):
            if PREVIEW and batch_index >= PREVIEW_TEST_BATCHES:
                break
            preds.append(model(b["seq"].to(DEVICE)).cpu())
            targets.append(b["target"])
    return torch.cat(preds), torch.cat(targets)


def pooled_pearson(preds: torch.Tensor, targets: torch.Tensor) -> float:
    metric = PearsonCorrAcrossBatchPerTarget()
    metric.update(preds, targets)
    return metric.compute().item()


def latest_checkpoint(directory: Path) -> Path:
    """Return the newest checkpoint in a training-stage directory."""
    checkpoints = list(directory.glob("*.ckpt"))
    if not checkpoints:
        msg = f"No checkpoint found in {directory}"
        logger.error(msg)
        raise FileNotFoundError(msg)
    return max(checkpoints, key=lambda checkpoint: checkpoint.stat().st_mtime)


stage1_ckpt = latest_checkpoint(RUN_DIR / "checkpoints")
stage2_ckpt = latest_checkpoint(RUN_DIR / "checkpoints" / "stage2")
p1, t1 = predict_test(stage1_ckpt)
p2, t2 = predict_test(stage2_ckpt)
r_probe, r_finetune = pooled_pearson(p1, t1), pooled_pearson(p2, t2)
if not all(torch.isfinite(tensor).all() for tensor in (p1, t1, p2, t2)):
    msg = "Evaluation produced non-finite predictions or targets"
    logger.error(msg)
    raise RuntimeError(msg)
scope = f"first {len(t2)} test sequences (preview smoke test)" if PREVIEW else "complete held-out test fold"
logger.info("%s Pearson — Stage 1: %.3f  Stage 2: %.3f", scope, r_probe, r_finetune)
logger.info("Reference (alphagenome_FT_MPRA HepG2): 0.864 probe / 0.887 fine-tuned")
pd.DataFrame(
    {"stage": ["Stage 1 (probe)", "Stage 2 (fine-tuned)"], "Pearson r": [r_probe, r_finetune]},
).style.format({"Pearson r": "{:.3f}"}).set_caption(scope)

# %% [markdown]
# ## Predicted vs measured — fine-tuned model, test fold
# %%
pred = p2.flatten().numpy()
meas = t2.flatten().numpy()
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(meas, pred, s=3, alpha=0.15)
ax.axline((meas.mean(), meas.mean()), slope=1, color="k", ls="--", alpha=0.4, label="y = x")
plot_scope = "preview subset" if PREVIEW else "held-out test fold"
ax.set(
    xlabel="measured activity",
    ylabel="predicted activity",
    title=f"{CELL_TYPE} {plot_scope} — Pearson r = {r_finetune:.3f}",
)
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# In preview mode, this scatter plot verifies the complete executable path and is not an
# estimate of full-fold performance. In full mode, compare the two-stage Pearson values with
# the published ~0.864 probe / ~0.887 fine-tuned reference; normal variation is expected from
# hardware and dependency differences.
