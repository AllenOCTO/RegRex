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
# # Dilated CNN Inference from AnnData regions
#
# Run inference on the dilated CNN model ported from CREsted (Keras) to
# enhancerdesigner (PyTorch).
#
# The model predicts accessibility across 59 brain cell types for 2114 bp
# DNA input sequences. We load regions from a CREsted-style AnnData object,
# fetch the corresponding genomic sequences from hg38, and compare predictions
# against measured accessibility.

# %% [markdown]
# ## Setup

# %%
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pysam
import torch
from scipy.stats import pearsonr

from enhancerdesigner.models.dilated_cnn import DilatedCNN
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import seq_to_indices

logger = setup_logger("dilated_cnn_inference")

# %% [markdown]
# ## Configuration

# %%
CHECKPOINT_PATH = "/data/kasia/models/brain/crested/human_BG_20260204_finetune_epoch_12_pytorch.pt"
ADATA_PATH = "/data/kasia/models/brain/crested/human_basalganglia_hmba_pre-print_crested.h5ad"
GENOME_FASTA = "/data/kasia/data/genomes/fasta/hg38.fa"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEQ_LEN = 2114
BATCH_SIZE = 256

# %% [markdown]
# ## Load AnnData
#
# The AnnData object stores:
# - **obs** (rows): 59 brain cell types (= model output classes)
# - **var** (columns): ~1.36M genomic regions with `chr`, `start`, `end`, `split`
# - **X**: measured accessibility matrix (cell types x regions)

# %%
adata = ad.read_h5ad(ADATA_PATH, backed="r")
logger.info(f"AnnData shape: {adata.shape} (cell types x regions)")
logger.info(f"Cell types: {len(adata.obs_names)}")
logger.info(f"Regions: {len(adata.var_names)}")

cell_type_names = list(adata.obs_names)
logger.info(f"Cell type names: {cell_type_names[:5]} ... ({len(cell_type_names)} total)")

# %% [markdown]
# ## Build model and load checkpoint
#
# Architecture parameters match `conf/model/crested_dilated_cnn.yaml`, with
# `output_activation="softplus"` to match the original Keras model.
#
# TODO: build from hydra config instead of hardcoding.

# %%
NUM_CLASSES = len(cell_type_names)

model = DilatedCNN(
    seq_len=SEQ_LEN,
    num_classes=NUM_CLASSES,
    target_names=cell_type_names,
    output_length=1,
    first_conv_filters=512,
    first_conv_filter_size=5,
    first_conv_activation={"_target_": "torch.nn.GELU"},
    first_conv_normalization={"_target_": "torch.nn.BatchNorm1d", "momentum": 0.1, "eps": 0.001},
    first_conv_pool=None,
    first_conv_dropout={"_target_": "torch.nn.Dropout", "p": 0.1},
    n_dil_layers=8,
    num_filters=512,
    filter_size=3,
    activation={"_target_": "torch.nn.ReLU"},
    normalization={"_target_": "torch.nn.BatchNorm1d", "momentum": 0.1, "eps": 0.001},
    dropout={"_target_": "torch.nn.Dropout", "p": 0.1},
    output_activation={"_target_": "torch.nn.Softplus"},
    dense_bias=True,
)

state_dict = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()
logger.info(f"Loaded model onto {DEVICE}")

# %% [markdown]
# ## Select regions for inference
#
# Pick test-split regions (unseen during training). Adjust `N_REGIONS` as needed.

# %%
test_regions = adata.var[adata.var["split"] == "test"]
logger.info(f"Test regions available: {len(test_regions)}")

N_REGIONS = 1000
selected = test_regions.head(N_REGIONS).copy()
logger.info(f"Selected {len(selected)} regions for inference")
selected.head()

# %% [markdown]
# ## Fetch sequences from genome

# %%
genome = pysam.FastaFile(GENOME_FASTA)


def fetch_and_encode(
    regions_df: pd.DataFrame,
    fasta: pysam.FastaFile,
    seq_len: int = SEQ_LEN,
) -> torch.Tensor:
    """Fetch genomic sequences for regions and integer-encode them.

    Parameters
    ----------
    regions_df
        DataFrame with 'chr', 'start', 'end' columns.
    fasta
        Open pysam.FastaFile handle.
    seq_len
        Expected sequence length (asserted per region).

    Returns
    -------
    torch.Tensor
        Integer-encoded sequences, shape ``(N, seq_len)``, dtype ``int64``.
    """
    encoded = []
    for _, row in regions_df.iterrows():
        seq = fasta.fetch(row["chr"], int(row["start"]), int(row["end"]))
        assert len(seq) == seq_len, (
            f"Region {row['chr']}:{row['start']}-{row['end']} "
            f"has length {len(seq)}, expected {seq_len}"
        )
        idx = seq_to_indices(seq.upper())
        encoded.append(torch.from_numpy(idx.astype(np.int64)))
    return torch.stack(encoded)


x = fetch_and_encode(selected, genome)
logger.info(f"Encoded tensor: {x.shape}")

# %% [markdown]
# ## Run batched inference

# %%
all_preds = []

with torch.no_grad():
    for i in range(0, len(x), BATCH_SIZE):
        batch = x[i : i + BATCH_SIZE].to(DEVICE)
        preds = model(batch).cpu().numpy()
        all_preds.append(preds)

predictions = np.concatenate(all_preds, axis=0)  # (N_REGIONS, 1, NUM_CLASSES)
# for compatibility all models output (B, output_bins, num_classes) even if output_bins=1,
# so we squeeze that dimension here from (N_REGIONS, 1, NUM_CLASSES) to (N_REGIONS, NUM_CLASSES)
predictions = predictions.squeeze(1)  # remove length-1 dimension
logger.info(f"Predictions shape: {predictions.shape}")
logger.info(f"Value range: [{predictions.min():.2f}, {predictions.max():.2f}]")

# %% [markdown]
# ## Predictions as DataFrame

# %%
pred_df = pd.DataFrame(predictions, index=selected.index, columns=cell_type_names)
pred_df.index.name = "region"
pred_df.head()

# %% [markdown]
# ## Compare to measured accessibility
#
# Load the ground-truth values from the adata X matrix for the selected regions.

# %%
# adata.X is (cell_types, regions) — transpose to (regions, cell_types) to match pred_df
selected_var_indices = selected_var_indices = adata.var_names.get_indexer(selected.index)
measured = adata.X[:, selected_var_indices].T
if hasattr(measured, "toarray"):
    measured = measured.toarray()
measured = np.array(measured, dtype=np.float32)

measured_df = pd.DataFrame(measured, index=selected.index, columns=cell_type_names)
logger.info(f"Measured shape: {measured_df.shape}")

# %% [markdown]
# ## Per-cell-type correlation

# %%
correlations = {}
for ct in cell_type_names:
    r, _ = pearsonr(measured_df[ct].values, pred_df[ct].values)
    correlations[ct] = r

corr_series = pd.Series(correlations).sort_values(ascending=False)
logger.info(f"Mean Pearson r across cell types: {corr_series.mean():.4f}")
corr_series

# %%
fig, ax = plt.subplots(figsize=(16, 5))
corr_series.plot.bar(ax=ax, color="steelblue")
ax.set_ylabel("Pearson r")
ax.set_title("Prediction vs measured accessibility (per cell type)")
ax.axhline(corr_series.mean(), color="red", linestyle="--", label=f"mean = {corr_series.mean():.3f}")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Scatter plots for top cell types

# %%
top_n = 4
top_celltypes = corr_series.head(top_n).index.tolist()

fig, axes = plt.subplots(1, top_n, figsize=(4 * top_n, 4))
for ax, ct in zip(axes, top_celltypes):
    ax.scatter(measured_df[ct], pred_df[ct], alpha=0.3, s=5)
    ax.set_xlabel("Measured")
    ax.set_ylabel("Predicted")
    ax.set_title(f"{ct}\nr = {correlations[ct]:.3f}")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Heatmap of predictions

# %%
fig, ax = plt.subplots(figsize=(16, 6))
im = ax.imshow(predictions[:50].T, aspect="auto", cmap="viridis")
ax.set_xlabel("Region index")
ax.set_ylabel("Cell type")
ax.set_yticks(range(NUM_CLASSES))
ax.set_yticklabels(cell_type_names, fontsize=5)
ax.set_title("Predicted accessibility (first 50 regions)")
plt.colorbar(im, ax=ax, label="Predicted value")
plt.tight_layout()
plt.show()

# %%
genome.close()
