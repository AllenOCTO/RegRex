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
# regrex (PyTorch).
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
import torch

from regrex.data import GenomicData
from regrex.models import load_model
from regrex.plotting import PUBLICATION_RC, paired_metrics, plot_grouped_bars, plot_heatmap, plot_measured_predicted
from regrex.utils.logger import setup_logger

logger = setup_logger("dilated_cnn_inference")
plt.style.use(PUBLICATION_RC)  # the shared publication style for figures composed in this notebook

# %% [markdown]
# ## Configuration

# These paths don't exist 
# consider updating away from anndata
# %%
ADATA_PATH = "/data/kasia/models/brain/crested/human_basalganglia_hmba_pre-print_crested.h5ad"
GENOME_FASTA = "/data/kasia/data/genomes/fasta/hg38.fa"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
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

# %% [markdown]
# ## Load model from Lightning checkpoint
#
# The checkpoint contains the full model config (architecture, target names)
# so no manual reconstruction is needed.

# %%
model = load_model("BG-human-dilatedCNN")
model.to(DEVICE)
cell_type_names = model.target_names
SEQ_LEN = model.input_length
logger.info(f"Loaded model onto {DEVICE} ({len(cell_type_names)} cell types, input_length={SEQ_LEN})")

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
#
# Build a :class:`GenomicData` container that fetches each region from
# the FASTA, centres it within the model's input window, and exposes a
# memory-bounded one-hot iterator for inference.

# %%
selected = selected.assign(
    Coordinates=selected["chr"].astype(str)
    + ":"
    + selected["start"].astype(int).astype(str)
    + "-"
    + selected["end"].astype(int).astype(str),
)

genomic_data = GenomicData.from_model(
    selected,
    genome_path=GENOME_FASTA,
    model=model,
    coord_column="Coordinates",
)
logger.info(f"Encoded {len(genomic_data)} regions to length {genomic_data.target_length}")

# %% [markdown]
# ## Run batched inference

# %%
all_preds = []

with torch.no_grad():
    for _start, _end, batch in genomic_data.iter_onehot_batches(BATCH_SIZE, desc="Inference"):
        # ``batch`` is already on the model's device, padded to input_length, dtype float32.
        preds = model.forward_onehot(batch).cpu().numpy()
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
selected_var_indices = adata.var_names.get_indexer(selected.index)
measured = adata.X[:, selected_var_indices].T
if hasattr(measured, "toarray"):
    measured = measured.toarray()
measured = np.array(measured, dtype=np.float32)

measured_df = pd.DataFrame(measured, index=selected.index, columns=cell_type_names)
logger.info(f"Measured shape: {measured_df.shape}")

# %% [markdown]
# ## Per-cell-type correlation

# %%
correlations = {ct: paired_metrics(measured_df[ct], pred_df[ct], metrics=("pearson",))["pearson"] for ct in cell_type_names}

corr_series = pd.Series(correlations).sort_values(ascending=False)
logger.info(f"Mean Pearson r across cell types: {corr_series.mean():.4f}")
corr_series

# %%
fig = plot_grouped_bars(
    corr_series,
    ylabel="Pearson r",
    title="Prediction vs measured accessibility (per cell type)",
    reference=corr_series.mean(),
    reference_label=f"mean = {corr_series.mean():.3f}",
    figsize=(7.2, 2.8),
)
plt.show()

# %% [markdown]
# ## Scatter plots for top cell types

# %%
top_n = 4
top_celltypes = corr_series.head(top_n).index.tolist()

fig, axes = plt.subplots(1, top_n, figsize=(2.4 * top_n, 2.6))
for ax, ct in zip(axes, top_celltypes, strict=True):
    plot_measured_predicted(measured_df[ct], pred_df[ct], ax=ax, title=ct)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Heatmap of predictions

# %%
fig = plot_heatmap(
    predictions[:50].T,
    row_labels=cell_type_names,
    colorbar_label="Predicted value",
    xlabel="Region index",
    ylabel="Cell type",
    title="Predicted accessibility (first 50 regions)",
    figsize=(7.2, 4.5),
)
plt.show()
