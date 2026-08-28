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
# # Finetuning a Dilated CNN into a sequence classifier
#
# We adapt the pretrained `BG-human-dilatedCNN` accessibility model into a
# **classifier** of validated-enhancer properties — here L5ET enhancer **strength**
# (5 classes) or **specificity** (3 classes) — from a table of (sequence, label) pairs.
#
# All the pieces are standard regrex functionality:
#
# * data — `SequenceClassificationDataModule` (CSV/TSV → integer sequence + one-hot label)
# * loss — `conf/loss/cross_entropy.yaml`
# * metrics — `conf/metrics/classification_multiclass.yaml`
# * head — `DilatedCNNAdapter(..., disable_output_activation=True)` so the head emits
#   raw logits (the pretrained regression model applies `Softplus`, invalid for
#   `CrossEntropyLoss`).

# %% [markdown]
# ## The recommended way: `train.py`
#
# Finetuning is a normal training run — no bespoke script:
#
# ```bash
# uv run python regrex/train.py --config-name config_finetune_classification_dilated_cnn \
#   data.table_path=/path/to/L5ET_scoring_complete.csv \
#   data.sequence_column=enhancer_sequence data.label_column=strength
# ```
#
# 5-fold cross-validation is a Hydra multirun over the fold index (each run writes its
# own checkpoints + metrics under its Hydra run dir):
#
# ```bash
# uv run python regrex/train.py -m --config-name config_finetune_classification_dilated_cnn \
#   data.table_path=/path/to/L5ET_scoring_complete.csv \
#   data.sequence_column=enhancer_sequence data.label_column=strength \
#   data.splitter.fold=0,1,2,3,4
# ```
#
# The rest of this tutorial runs the **same building blocks** programmatically so you
# can inspect each step and evaluate the result (metrics + ROC) on a held-out fold.

# %% [markdown]
# ## Setup
# %%
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import auc, roc_curve

from regrex.data.sequence_classification import SequenceClassificationDataModule
from regrex.data.splitters import KFoldSplitter
from regrex.models.head_adapters import DilatedCNNAdapter
from regrex.models.model_zoo import load_model
from regrex.training.finetune_policy import FinetunePolicy
from regrex.training.metrics import (
    MulticlassAUROCMetric,
    MulticlassBalancedAccuracyMetric,
    MulticlassF1Metric,
    MulticlassMCCMetric,
)
from regrex.utils.logger import setup_logger

logger = setup_logger("classification_finetuning")
torch.manual_seed(2301)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Set to your table (columns: a sequence column + one categorical label column).
TABLE = "/s3_data/s2f-data/benchmarks/L5ET_scoring_complete.csv"
SEQUENCE_COLUMN = "enhancer_sequence"
TARGET = "strength"  # or "specificity"
INPUT_LENGTH = 2114  # BG-human-dilatedCNN input length
EPOCHS = 50

# %% [markdown]
# ## Data — one fold of a stratified split
#
# The datamodule center crops/pads sequences to `input_length` (padding with `N`, which
# is neutral one-hot `[0,0,0,0]`) and returns `{"seq": [B, L], "target": [B, 1, C]}`.
# We take `fold=0` as validation; sweep `fold` for full cross-validation.
# %%
datamodule = SequenceClassificationDataModule(
    table_path=TABLE,
    sequence_column=SEQUENCE_COLUMN,
    label_column=TARGET,
    input_length=INPUT_LENGTH,
    splitter=KFoldSplitter(n_splits=5, fold=0),
    batch_size=16,
    num_workers=4,
)
datamodule.setup()
class_names = datamodule.train_dataset.celltype_names
logger.info(f"{len(class_names)} classes: {class_names}")
logger.info(f"train={len(datamodule.train_dataset)}  val={len(datamodule.val_dataset)}")

# %% [markdown]
# ## Model — pretrained backbone + a fresh logit head
#
# `load_model` resolves `BG-human-dilatedCNN` from the model registry. `DilatedCNNAdapter`
# replaces `output_linear` with a head sized to the number of classes and, with
# `disable_output_activation=True`, drops the `Softplus` so the head returns logits.
# We do a **linear probe**: freeze the backbone, train only the head.
# %%
pretrained = load_model("BG-human-dilatedCNN", mode="train")
adapter = DilatedCNNAdapter(pretrained, num_tracks=len(class_names), disable_output_activation=True).to(DEVICE)
adapter.target_names = class_names
# The head_only policy freezes the backbone *and* puts it in eval(), so its BatchNorm
# running stats are not updated by finetuning; the head still receives gradients.
head_only = FinetunePolicy(mode="head_only").resolve(adapter)
head_only.apply()
logger.info(head_only.describe())
trainable = [p for p in adapter.parameters() if p.requires_grad]
logger.info(f"Trainable params: {sum(p.numel() for p in trainable)}")

# %% [markdown]
# ## Finetune — the training loop `train.py` runs for you
# %%
loss_fn = nn.CrossEntropyLoss()  # accepts one-hot (class-probability) targets
optimizer = torch.optim.Adam(trainable, lr=1e-4)

train_loader = datamodule.train_dataloader()
for epoch in range(EPOCHS):
    epoch_loss = 0.0
    for batch in train_loader:
        seq = batch["seq"].to(DEVICE)
        target = batch["target"].squeeze(1).to(DEVICE)  # [B, C] one-hot
        logits = adapter(seq).squeeze(1)  # [B, C]
        loss = loss_fn(logits, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    if epoch % 10 == 0 or epoch == EPOCHS - 1:
        logger.info(f"epoch {epoch:3d}  train_loss={epoch_loss / len(train_loader):.4f}")

# %% [markdown]
# ## Evaluate — classification metrics on the held-out fold
#
# The metrics are the same `torchmetrics`-backed classes used in training/eval. Macro
# scores are `nanmean` over classes that have both positives and negatives (a class
# absent from this small fold contributes `NaN`, not a misleading `0`).
# %%
adapter.eval()
logits_list, targets_list = [], []
with torch.no_grad():
    for batch in datamodule.val_dataloader():
        logits_list.append(adapter(batch["seq"].to(DEVICE)).cpu())  # [B, 1, C]
        targets_list.append(batch["target"])  # [B, 1, C]
logits = torch.cat(logits_list)
targets = torch.cat(targets_list)

for name, metric_cls in {
    "AUROC": MulticlassAUROCMetric,
    "macro-F1": MulticlassF1Metric,
    "MCC": MulticlassMCCMetric,
    "balanced acc": MulticlassBalancedAccuracyMetric,
}.items():
    metric = metric_cls()
    metric.update(logits, targets)
    logger.info(f"{name:>14}: {metric.compute().item():.3f}")

# %% [markdown]
# ## ROC — one-vs-rest per class
# %%
probs = torch.softmax(logits.squeeze(1), dim=-1).numpy()
y_true = targets.squeeze(1).argmax(dim=-1).numpy()

fig, ax = plt.subplots(figsize=(6, 6))
for c, name in enumerate(class_names):
    binary = (y_true == c).astype(int)
    if binary.sum() in (0, binary.size):
        continue  # AUROC undefined for a single-class column
    fpr, tpr, _ = roc_curve(binary, probs[:, c])
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.2f})")
ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="chance")
ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"{TARGET} — held-out fold ROC")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Cross-validation and next steps
#
# * For a robust estimate on this small dataset, run all five folds (the multirun command
#   above, or loop `fold=0..4` here) and pool the held-out predictions before scoring.
# * A **linear probe** on the frozen accessibility backbone is the quick baseline and
#   tends to score near chance here. To let the model actually fit the task, unfreeze the
#   backbone — `FinetunePolicy(mode="full").resolve(adapter).apply()`
#   above, or `finetune_policy@finetuning.policy=full` on the `train.py`
#   command — ideally as a longer GPU job.
