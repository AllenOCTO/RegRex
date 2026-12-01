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
# # Dilated CNN inference: predicting accessibility across brain cell types
#
# **Question:** how well does a pretrained model predict chromatin accessibility in 59
# human basal ganglia cell types from DNA sequence alone, for regions it never saw in
# training? Load 1,000 held-out regions, predict them, and compare with the measurements.
#
# **Expected result:** for D1 matrix medium spiny neurons (`STRd_D1_Matrix_MSN`, the most
# common striatal neuron), predictions follow the measurements with Pearson r ≈ 0.6 on a
# log scale. Agreement is lowest for rare cell types such as midbrain dopaminergic neurons
# and immune cells. For the region most specific to D1 matrix MSNs, the model also predicts
# its highest accessibility in that cell type.
#
# **Requirements:** install RegRex with the
# [notebooks extra](../../../getting-started/installation/#from-github-into-your-own-project)
# (`regrex-bio[notebooks]`, or `uv sync --extra notebooks` in a checkout), which provides
# `pooch` for the download. Runs on a CPU in about a minute (prediction takes about
# 40 seconds; under a second on a GPU). Downloads the public 25 MB
# [`BG-human-dilatedCNN`](https://huggingface.co/AllenInstitute/BG-human-dilatedCNN)
# checkpoint and a checksum-verified 0.9 MB table of regions.

# %% [markdown]
# ## Load held-out regions
#
# Each row of the table is one 2,114 bp region of `hg38`: its coordinates, its sequence and
# its measured accessibility (snATAC-seq) in each of the 59 cell types. The regions are a
# random sample of the atlas test split (chromosome 18), which was held out from training.
# The [bundle README](https://regrex-data.s3.amazonaws.com/tutorial/basal-ganglia/v1/README.md)
# records the sources and how the sample was drawn. `pooch` checks and caches the download.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch
import torch

from regrex.data import SequenceData
from regrex.models import load_model
from regrex.plotting import plot_grouped_bars, plot_measured_predicted

path = pooch.retrieve(
    "https://regrex-data.s3.amazonaws.com/tutorial/basal-ganglia/v1/bg_human_test_regions.tsv.gz",
    known_hash="sha256:8a5699ae8950edcf1b34162d31b6a6c25ad9c79847c5a6678ccce8b2211f1e5f",
)
regions = pd.read_csv(path, sep="\t", index_col="region")
regions.iloc[:5, :6]

# %% [markdown]
# ## Predict
#
# `load_model` downloads the checkpoint and returns the model in evaluation mode. Its
# `target_names` are the 59 cell types, in the same order as the measured columns.
# `SequenceData` encodes the sequences for the model; predicting in batches of 128 keeps
# memory bounded. The model returns one value per region and cell type, in the same units
# as the measurements.

# %%
device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model("BG-human-dilatedCNN", device=device)
sequences = SequenceData.from_model(regions["sequence"].tolist(), model=model)
with torch.inference_mode():
    batches = [model.forward_onehot(batch) for _, _, batch in sequences.iter_onehot_batches(128)]
output = torch.cat(batches).squeeze(1)  # (regions, output_bins=1, cell types) -> (regions, cell types)

measured = regions[model.target_names]
predicted = pd.DataFrame(output.cpu().numpy(), index=regions.index, columns=model.target_names)

# %% [markdown]
# ## Compare with measurements for one cell type
#
# Accessibility spans three orders of magnitude, so both axes show `log(1 + value)`; on the
# raw scale a few very open regions dominate the correlation. Change `CELL_TYPE` to any
# name in `model.target_names`, for example `"Astrocyte"` or `"Microglia"`, and rerun the
# cells below.

# %%
CELL_TYPE = "STRd_D1_Matrix_MSN"

log_measured, log_predicted = np.log1p(measured), np.log1p(predicted)
plot_measured_predicted(
    log_measured[CELL_TYPE],
    log_predicted[CELL_TYPE],
    xlabel="Measured, log(1 + x)",
    ylabel="Predicted, log(1 + x)",
    title=f"{CELL_TYPE}: {len(regions):,} held-out regions",
)
plt.show()

# %% [markdown]
# Each point is a region. Every region in the table is a peak in at least one cell type,
# so measured values start well above zero. Most regions are only weakly open in D1 MSNs and
# the model places them in a tight band; the strongly open regions spread along the
# diagonal, with predictions somewhat below the measurements at the top.
#
# ## Compare all cell types
#
# One Pearson r per cell type, on the same log scale.

# %%
pearson = log_measured.corrwith(log_predicted).sort_values().rename("Pearson r")
plot_grouped_bars(
    pearson,
    ylabel="Pearson r of log(1 + x) values",
    title="Measured vs predicted accessibility, per cell type",
    reference=pearson.mean(),
    reference_label=f"mean = {pearson.mean():.2f}",
    figsize=(7.2, 4.5),
)
plt.show()

# %% [markdown]
# Most cell types reach r of 0.5 to 0.7. The lowest are rare populations, such as the
# midbrain dopaminergic neurons (`SN-VTR_*_Dopa`) and B cells. Few nuclei per cell type make
# their measurements noisier, which caps the achievable correlation.
#
# ## Does the model find the right cell type?
#
# Correlation across regions does not show whether the model knows *where* a region is
# active. Pick the region whose measured accessibility in `CELL_TYPE` is highest relative
# to its mean over all cell types. The choice uses the measurements only. The plot then
# compares its measured and predicted profiles across all 59 cell types, sorted by the
# measured value.

# %%
specificity = measured[CELL_TYPE] / measured.mean(axis=1)
region = specificity.idxmax()
profile = pd.DataFrame({"Measured": measured.loc[region], "Predicted": predicted.loc[region]})
profile = profile.sort_values("Measured", ascending=False)
plot_grouped_bars(profile, ylabel="Accessibility", title=f"{region}, most specific to {CELL_TYPE}", figsize=(7.2, 4.5))
plt.show()
profile.head(5).round(1)

# %% [markdown]
# For `STRd_D1_Matrix_MSN` both profiles peak in that cell type, followed by the other
# dorsal striatal MSNs (D1 and D2), and stay low in non-neuronal cells. The predicted
# values are lower than the measured ones, but the ranking of cell types matches.
#
# The model does not always get this right. With `CELL_TYPE = "Microglia"` it ranks
# Microglia fourth, behind vascular cells (`VLMC`, `Pericyte`) and border-associated
# macrophages (`BAM`), and predicts about an eighth of the measured value.
#
# ## Check the result
#
# These checks hold for this checkpoint and these 1,000 regions, whatever `CELL_TYPE` is
# set to. They would fail if predictions lost their agreement with the measurements, or if
# the D1-specific region were predicted most open in another cell type.

# %%
D1 = "STRd_D1_Matrix_MSN"
d1_region = (measured[D1] / measured.mean(axis=1)).idxmax()
assert predicted.shape == measured.shape == (1000, 59)
assert np.isfinite(predicted.to_numpy()).all()
assert pearson.mean() > 0.45, f"mean Pearson r {pearson.mean():.3f} dropped"
assert pearson[D1] > 0.55, f"{D1} Pearson r {pearson[D1]:.3f} dropped"
assert predicted.loc[d1_region].idxmax() == D1, f"{d1_region} is predicted most open in another cell type"
pearson.describe().round(3)

# %% [markdown]
# A model trained on accessibility atlases scores any 2,114 bp sequence the same way: pass
# your own sequences to `SequenceData.from_model` in place of `regions["sequence"]`. To see
# which bases drive a prediction, continue to the
# [promoter-attribution tutorial](../gradient_attribution/); to adapt this same
# `BG-human-dilatedCNN` checkpoint to real enhancers, see
# [Dilated CNN classification finetuning](../dilated_cnn_classification_finetuning/).
