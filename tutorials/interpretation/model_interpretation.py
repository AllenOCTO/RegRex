# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: regrex
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Which Enformer layer knows an enhancer's cell type?
#
# **Question:** each enhancer in the Allen Institute enhancer AAV screen was tested in mouse
# cortex and labels one target cell type, such as layer 5 extratelencephalic neurons or
# astrocytes. Enformer never saw these AAV labeling results. Its mouse training tracks do include
# single-cell chromatin accessibility of broad brain cell types: astrocytes, oligodendrocytes,
# microglia, endothelial cells, and excitatory and inhibitory neurons. They do not include most
# of the finer types here, such as Lamp5, Vip or Sst Chodl interneurons. Do its internal
# representations separate the enhancers by the cell type they label, and at which depth of
# the network?
#
# **Approach:** embed each enhancer at every layer of the pretrained Enformer, then ask how well
# a linear classifier (a *probe*) recovers the target cell type from that layer alone.
#
# **Expected result:** across nine cell types, probe balanced accuracy at the first layer is
# no better than counting 6-mers. It roughly doubles through the convolutional tower, peaks
# near its end, and stays there through the transformer.
#
# **Requirements:** install RegRex with the
# [notebooks extra](../../../getting-started/installation/#from-github-into-your-own-project)
# (`regrex-bio[notebooks]`, or `uv sync --extra notebooks` in a checkout), which provides
# `pooch` for the download. One CUDA GPU: Enformer embeds four enhancers per pass, which
# needs roughly 16 GB of GPU memory; lower `batch_size` in `extract_pooled_embeddings` on a
# smaller GPU. The page runs in about 2 minutes on an L40S once the weights are cached. A CPU
# works but takes much longer. Downloads the public Enformer weights (about 1 GB) and a
# checksum-verified 0.15 MB table of enhancers.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch
import torch
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import PredefinedSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from regrex.data import SequenceData
from regrex.interpretation import extract_pooled_embeddings
from regrex.models import load_model
from regrex.plotting import SIGNAL_COLORS, category_colors, legend_below, style_axis

# %% [markdown]
# ## Load the enhancers
#
# The [cortical enhancer bundle](https://regrex-data.s3.amazonaws.com/tutorial/cortical-enhancers/v1/README.md)
# holds Table S2 of [Ben-Simon et al. 2025](https://www.cell.com/cell/fulltext/S0092-8674(25)00513-6) with each
# tested sequence: one row per enhancer, its genome (`mm10` or `hg38`), its target cell type
# (`primary_tcp`), the labeling outcome and a `fold` (0–4). Human and mouse versions of the same
# enhancer share a fold, so a probe is never tested on the ortholog of a training enhancer.
#
# We keep enhancers that labeled their target cell type (`On_Target_strong` or
# `On_Target_weak`), drop repeated sequences and keep cell types with at least
# `MIN_ENHANCERS` examples. The table counts each cell type's enhancers by genome. Most are
# mouse, and the human share varies by cell type.

# %%
MIN_ENHANCERS = 15

path = pooch.retrieve(
    "https://regrex-data.s3.amazonaws.com/tutorial/cortical-enhancers/v1/cortical_enhancers.tsv.gz",
    known_hash="sha256:42fce06f7aba4506fa698115ff384f72320101a98293214d83afe8fa605454a8",
)
table = pd.read_csv(path, sep="\t")
on_target = table[table["labeling"].str.startswith("On_Target", na=False)].drop_duplicates("sequence")
counts = on_target["primary_tcp"].value_counts()
enhancers = on_target[on_target["primary_tcp"].isin(counts.index[counts >= MIN_ENHANCERS])].reset_index(drop=True)
cell_types = enhancers["primary_tcp"].value_counts()
pd.crosstab(enhancers["genome"], enhancers["primary_tcp"], margins=True)[[*cell_types.index, "All"]]

# %% [markdown]
# ## Embed every enhancer at every layer
#
# `load_model` downloads Enformer and returns it in evaluation mode. `SequenceData.from_model`
# centres each enhancer in Enformer's 196,608 bp input and pads the rest. Each AAV tested the
# enhancer on its own, outside its genome, so the model sees it the same way.
#
# A layer outputs one vector per bin (a stretch of the input). `extract_pooled_embeddings`
# averages each layer over the bins that hold the enhancer, ignoring the padding, and captures
# all layers in one forward pass. It needs each layer's layout: Enformer's convolutions output
# `(B, channels, bins)` and its transformer blocks `(B, bins, channels)`. We take the stem
# (2 bp bins), the six convolution blocks (4 bp to 128 bp bins) and the eleven transformer
# blocks (128 bp bins). The final pointwise layer is cropped to the centre of the input and
# cannot be pooled this way, so we leave it out. Enformer's forward pass needs a species head;
# every layer we read comes before the heads, so `species="mouse"` does not change the
# embeddings of the human enhancers.

# %%
device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model("enformer-pretrained", device=device)
sequences = SequenceData.from_model(enhancers["sequence"].tolist(), model=model)

LAYERS = {
    "model.stem": "channels_first",
    **{f"model.conv_tower.{block}": "channels_first" for block in range(6)},
    **{f"model.transformer.{block}": "channels_last" for block in range(11)},
}
embeddings = extract_pooled_embeddings(model, sequences, LAYERS, species="mouse", batch_size=4)
assert set(embeddings) == set(LAYERS)  # stem + 6 convolution blocks + 11 transformer blocks
{name: tuple(values.shape) for name, values in list(embeddings.items())[::6]}

# %% [markdown]
# ## Probe each layer
#
# For every layer we standardise the embeddings, reduce them to 32 principal components and fit
# a logistic regression. We score it with balanced accuracy, the mean recall over cell types,
# so the many L5 ET enhancers do not dominate. `cross_val_predict` holds out one `fold` at a
# time, so each enhancer is predicted by a probe that never saw it or its ortholog.
#
# Two baselines use no model. The first reads only each enhancer's GC content and length,
# which differ between cell types and between genomes. The second reads the frequency of every
# 6-mer.

# %%
labels = enhancers["primary_tcp"]
folds = PredefinedSplit(enhancers["fold"])


def probe_accuracy(features: np.ndarray) -> float:
    components = min(32, features.shape[1])
    probe = make_pipeline(StandardScaler(), PCA(components, random_state=0), LogisticRegression(max_iter=2000))
    predicted = cross_val_predict(probe, features, labels, cv=folds)
    return balanced_accuracy_score(labels, predicted)


kmer_counts = CountVectorizer(analyzer="char", ngram_range=(6, 6), lowercase=False).fit_transform(enhancers["sequence"])
kmer_counts = kmer_counts.toarray()  # (enhancers, distinct 6-mers)
kmer_frequency = kmer_counts / kmer_counts.sum(axis=1, keepdims=True)
kmer_accuracy = probe_accuracy(kmer_frequency)
gc_length = np.column_stack(
    [enhancers["sequence"].str.count("[GC]") / enhancers["sequence"].str.len(), enhancers["sequence"].str.len()]
)
gc_length_accuracy = probe_accuracy(gc_length)
accuracy = pd.Series({name: probe_accuracy(values.numpy()) for name, values in embeddings.items()})
accuracy.index = accuracy.index.str.removeprefix("model.")
baselines = pd.Series({"GC and length": gc_length_accuracy, "6-mer counts": kmer_accuracy})
assert len(accuracy) == len(LAYERS) and np.isfinite(pd.concat([baselines, accuracy])).all()
pd.concat([baselines, accuracy]).round(2).to_frame("balanced accuracy").transpose()

# %%
chance = 1 / len(cell_types)
fig, ax = plt.subplots(figsize=(7.2, 3.6))
conv_layers = accuracy.index.str.startswith(("stem", "conv_tower")).sum()
ax.axvspan(-0.5, conv_layers - 0.5, color=SIGNAL_COLORS["shade"], alpha=0.12, label="convolutions")
ax.plot(range(len(accuracy)), accuracy, marker="o", color=SIGNAL_COLORS["predicted"], label="Enformer layer")
ax.axhline(kmer_accuracy, color=SIGNAL_COLORS["highlight"], linestyle="--", label="6-mer counts")
ax.axhline(gc_length_accuracy, color=SIGNAL_COLORS["alternative"], linestyle="-.", label="GC and length")
ax.axhline(chance, color=SIGNAL_COLORS["neutral"], linestyle=":", label="chance")
ax.set_xticks(range(len(accuracy)), accuracy.index, rotation=60, ha="right")
ax.set_ylim(0, None)
ax.set_ylabel("Balanced accuracy")
ax.set_title(f"Decoding the target cell type of {len(enhancers)} enhancers ({len(cell_types)} cell types)")
style_axis(ax, bottom_spine=True)
legend_below(ax)
plt.show()

# %% [markdown]
# The stem, which mostly detects short motifs, is about as good as 6-mer counts, and GC content
# with length alone does no better. Accuracy climbs through the convolution blocks, which
# combine motifs over longer stretches, and levels off in the last of them. The transformer
# adds little here. Its strength is relating distant parts of the 196 kb input, and here the
# input holds one isolated enhancer.
#
# These scores are descriptive. With 16 to 40 enhancers per cell type, neighbouring layers
# differ by a few correct calls, so read the shape of the curve rather than the exact peak.
#
# ## See the difference
#
# t-SNE places enhancers with similar embeddings close together. We compare the stem with the
# best layer, colouring each enhancer by the broad class of its target cell type, because the
# palette has eight colours and there are nine cell types. t-SNE never sees the labels, so any
# grouping by colour comes from the embeddings.

# %%
best_layer = accuracy.idxmax()
cell_class = enhancers["cell_class"]
colors = category_colors(sorted(cell_class.unique()))

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
for ax, layer in zip(axes, ["stem", best_layer], strict=True):
    standardised = StandardScaler().fit_transform(embeddings[f"model.{layer}"].numpy())
    coordinates = TSNE(random_state=0).fit_transform(PCA(32, random_state=0).fit_transform(standardised))
    for name, color in colors.items():
        selected = (cell_class == name).to_numpy()
        ax.scatter(*coordinates[selected].T, s=10, color=color, label=name)
    ax.set_title(f"{layer} (balanced accuracy {accuracy[layer]:.2f})")
    ax.set_xticks([])
    ax.set_yticks([])
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(colors), frameon=False)
fig.subplots_adjust(bottom=0.12)
plt.show()

# %% [markdown]
# At the stem the three classes overlap. At the best layer the non-neuronal enhancers (mostly
# astrocyte and oligodendrocyte) form their own group, and glutamatergic and GABAergic
# enhancers lean apart. Enformer was trained on astrocyte and oligodendrocyte accessibility,
# which likely helps it separate the non-neuronal group. The probe, which sees 32 principal
# components rather than two map coordinates, separates them better than these maps show.
#
# ## Try next
#
# - Set `MIN_ENHANCERS = 8` to probe more and rarer cell types. Chance drops and the curve gets noisier.
# - Probe the broad `cell_class` instead of `primary_tcp`; set `labels = enhancers["cell_class"]`.
# - The same probe works for any model: pick layer names from `model.list_layers()`, which
#   returns names only, and give each the layout of its output, `"channels_first"` for
#   `(B, channels, bins)` or `"channels_last"` for `(B, bins, channels)`.
# - Embed each enhancer in its genomic context with `regrex.data.GenomicData`, which reads the
#   surrounding genome from a FASTA file, to give the transformer distant sequence to relate.
