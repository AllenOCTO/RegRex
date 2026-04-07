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
# # MPRA Activity Prediction
#
# Train a sequence-to-activity model on MPRA (Massively Parallel Reporter
# Assay) data, then run inference on new sequences.
#
# This tutorial covers:
#
# 1. Loading and inspecting the Gosai 2024 MPRA dataset
# 2. Training a model with the command-line entry point
# 3. Loading a trained checkpoint and predicting on new sequences
# 4. Evaluating predictions with per-cell-line Pearson correlation

# %% [markdown]
# ## Setup

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr

from enhancerdesigner.mpra import MPRADataModule, MPRABaseModel, MPRALightningModule
from enhancerdesigner.mpra.lightning_datamodule import collate_mpra
from enhancerdesigner.mpra.mpra_dataset import MPRADataset
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import seq_to_indices, indices_to_onehot

logger = setup_logger("mpra_training_tutorial")

# %% [markdown]
# ## Configuration

# %%
DATA_PATH = "../data/mpra/gosai_2024/41586_2024_8070_MOESM4_ESM.txt"
CHECKPOINT_PATH = None  # set to a .ckpt path to skip training and go straight to inference
TARGET_COLS = ["K562_log2FC", "HepG2_log2FC", "SKNSH_log2FC"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1024
SEED = 2137

# %% [markdown]
# ## Explore the data
#
# The Gosai *et al.* 2024 dataset contains ~798 k enhancer sequences
# (~200 bp each) with log2 fold-change activity measured across three cell
# lines: K562 (erythroid), HepG2 (liver), and SK-N-SH (neuroblastoma).

# %%
df = pd.read_csv(DATA_PATH, sep="\t")
logger.info(f"Dataset shape: {df.shape}")
logger.info(f"Columns: {df.columns.tolist()}")

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 3))
for ax, col in zip(axes, TARGET_COLS, strict=True):
    ax.hist(df[col].dropna(), bins=100, edgecolor="none")
    ax.set_xlabel("log2 fold-change")
    ax.set_title(col)
axes[0].set_ylabel("count")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Train
#
# Training uses the `mpra_train.py` entry point with Hydra config overrides.
# The Gosai 2024 dataset and Enformer backbone are the defaults.
#
# ```bash
# uv run python enhancerdesigner/mpra_train.py \
#     data.csv_path=data/mpra/gosai_2024/41586_2024_8070_MOESM4_ESM.txt \
#     trainer.max_epochs=10
# ```
#
# To use Borzoi as the backbone instead:
#
# ```bash
# uv run python enhancerdesigner/mpra_train.py \
#     model.feature_extractor_name=borzoi \
#     trainer.max_epochs=10
# ```
#
# To disable W&B logging during experimentation:
#
# ```bash
# uv run python enhancerdesigner/mpra_train.py logger=null
# ```
#
# Checkpoints are saved to `hydraruns/mpra/<date>/<time>/checkpoints/`.
# Set `CHECKPOINT_PATH` above to the best checkpoint before continuing.

# %% [markdown]
# ## Load a trained checkpoint

# %%
if CHECKPOINT_PATH is None:
    raise RuntimeError(
        "Set CHECKPOINT_PATH to a trained .ckpt file before running inference. "
        "Train with: uv run python enhancerdesigner/mpra_train.py"
    )

module = MPRALightningModule.load_from_checkpoint(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
module.eval()
model: MPRABaseModel = module.model
target_names = module.target_names
logger.info(f"Loaded checkpoint from {CHECKPOINT_PATH}")
logger.info(f"Targets: {target_names}")

# %% [markdown]
# ## Evaluate on the test set
#
# Recreate the data module with the same seed used during training so the
# test split is identical.

# %%
datamodule = MPRADataModule(
    csv_path=DATA_PATH,
    sep="\t",
    target_cols=TARGET_COLS,
    batch_size=BATCH_SIZE,
    seed=SEED,
)
datamodule.setup("test")
test_loader = datamodule.test_dataloader()

all_preds = []
all_targets = []

model.to(DEVICE)
with torch.no_grad():
    for seqs, targets in test_loader:
        seqs = seqs.to(DEVICE)
        preds = model(seqs)  # (B, 1, num_outputs)
        all_preds.append(preds.squeeze(1).cpu())
        all_targets.append(targets.squeeze(1).cpu())

preds_np = torch.cat(all_preds).numpy()    # (N, num_outputs)
targets_np = torch.cat(all_targets).numpy()  # (N, num_outputs)

# %%
for i, name in enumerate(target_names):
    r, _ = pearsonr(preds_np[:, i], targets_np[:, i])
    logger.info(f"{name}: Pearson r = {r:.4f}")

# %%
fig, axes = plt.subplots(1, len(target_names), figsize=(5 * len(target_names), 4))
for ax, name, i in zip(axes, target_names, range(len(target_names)), strict=True):
    ax.scatter(targets_np[:, i], preds_np[:, i], s=1, alpha=0.2, rasterized=True)
    r, _ = pearsonr(preds_np[:, i], targets_np[:, i])
    ax.set_xlabel("measured log2FC")
    ax.set_ylabel("predicted log2FC")
    ax.set_title(f"{name}  (r = {r:.3f})")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Predict on new sequences
#
# Any DNA sequences (A/C/G/T/N, any length up to the model's `input_length`)
# can be passed directly.

# %%
sequences = [
    "ACGTACGTACGTACGTACGT" * 10,  # synthetic repeat
    "TATAAAT" * 28 + "ACGT" * 7,  # TATA-rich
    "CCGGCCGGCCGG" * 16 + "ACGT",  # CpG-rich
]

encoded = [
    torch.from_numpy(seq_to_indices(s).astype(np.int64)) for s in sequences
]
# Pad to same length using the project collate function
dummy_targets = [torch.zeros(1, len(target_names)) for _ in sequences]
seqs_padded, _ = collate_mpra(list(zip(encoded, dummy_targets, strict=True)))
with torch.no_grad():
    preds = model(seqs_padded.to(DEVICE))  # (3, 1, num_outputs)

preds_df = pd.DataFrame(
    preds.squeeze(1).cpu().numpy(),
    columns=target_names,
)
preds_df.insert(0, "sequence_preview", [s[:20] + "..." for s in sequences])
logger.info(f"\n{preds_df.to_string(index=False)}")
