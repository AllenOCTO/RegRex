# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: enhancerdesigner
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Model interpretation tutorial
# This tutorial demonstrates how to extract and visualise embeddings and
# contribution scores from a pretrained Enformer model.
#
# It covers:
#
# 1. Load a pretrained Enformer model
# 2. Fetch enhancer sequences from a genome FASTA using coordinates from a CSV
# 3. Extract layer embeddings and visualise them with UMAP
# 4. Compute gradient-based contribution scores and plot them per sequence

# %% [markdown]
# ## Setup

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import tfmindi as tm
from umap import UMAP

from enhancerdesigner.data import GenomicData
from enhancerdesigner.interpretation import (
    contribution_scores,
    extract_layer_embeddings,
)
from enhancerdesigner.models.enformer import EnformerWrapper
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import to_one_hot
from enhancerdesigner.utils.visualize_contributions import plot_contribution_scores

logger = setup_logger("enformer_interpretation")

# %% [markdown]
# ## Configuration

# %%
CSV_PATH = "../data/enhancers/motor_cortex_enhancers.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4
N_CONTRIB_SEQUENCES = 5
RANDOM_SEED = 42

# %% [markdown]
# ## Load model

# %%
model = EnformerWrapper.from_pretrained()
model.to(DEVICE)
model.eval()

INPUT_LENGTH = model.input_length
BIN_SIZE = model.bin_size
logger.info(
    f"Loaded pretrained Enformer on {DEVICE} "
    f"(input_length={INPUT_LENGTH}, bin_size={BIN_SIZE})"
)
logger.info(f"Species heads: { {k: len(v) for k, v in model.target_names.items()} }")

# %% [markdown]
# ## Load enhancer metadata

# %%
enhancers = pd.read_csv(CSV_PATH)
logger.info(f"Loaded {len(enhancers)} enhancers")

# Drop rows with missing coordinates or class
enhancers = enhancers.dropna(subset=["Coordinates", "Class", "Primary TCP"])
logger.info(f"After dropping NAs: {len(enhancers)} enhancers")
enhancers.head()

# %% [markdown]
# ## Fetch and encode sequences
#
# Each enhancer has a short coordinate (a few hundred bp).  Enformer needs
# 196 608 bp of context, so we centre the enhancer within that window and
# pad with flanking genomic sequence.

# %%
GENOME_PATHS = {
    "hg38": "/data/kasia/data/genomes/fasta/hg38.fa",
    "mm10": "/data/kasia/data/genomes/fasta/mm10.fa",
}

genomic_data = GenomicData.from_model(
    enhancers,
    genome_path=GENOME_PATHS,
    model=model,
    assembly_column="Species",
)

# ``genomic_data`` now owns the encoded sequences, the model binding,
# and per-region metadata.  Downstream code should slice it with
# ``genomic_data[indices_or_mask]`` rather than manipulating the raw
# integer tensor.
meta = genomic_data.metadata_df

# %% [markdown]
# ## Map species column to Enformer head names
#
# The CSV uses ``hg38`` / ``mm10`` assembly names; Enformer heads use
# ``human`` / ``mouse``.

# %%
ASSEMBLY_TO_SPECIES = {"hg38": "human", "mm10": "mouse"}
meta["enformer_species"] = meta["Species"].map(ASSEMBLY_TO_SPECIES)

# %% [markdown]
# ## Extract layer embeddings
#
# We hook into one of the transformer tower layers and extract the
# hidden-state activations.  Because Enformer is multi-species, we process
# human and mouse sequences separately (each needs `species` passed to the
# forward call).

# %%
layers = model.list_layers()
logger.info(f"Total named layers: {len(layers)}")
# you can inspect the layers to pick a suitable one
layers[-5:]

# %% [markdown]
# For Enformer specifically, the meaningful extraction points are:
#
# - **`model.final_pointwise`** — 3072-dim, the canonical embedding. Best general-purpose choice.
# - **`model.transformer`** — 1536-dim, post-transformer but pre-pointwise projection. Same information content, just before the upproject + nonlinearity. Useful if you want a lower-dim representation without PCA.
# - **`model.transformer.N`** — individual transformer block outputs (N=0..10). Useful for probing how representations evolve across depth — earlier blocks capture more local grammar, later blocks more long-range regulatory logic.
# - **`model.conv_tower`** — 1536-dim, pre-transformer. Pure local motif features, no long-range attention. Good baseline to measure what the transformer adds.
# - **`model.stem`** — 768-dim, very low-level. Mostly k-mer detectors. Rarely useful except for probing.
#
# In practice, for most downstream tasks (variant effect prediction, enhancer classification, etc.), `final_pointwise` and `model.transformer` (last block output) are the two worth comparing. The rest are mainly useful for interpretability/probing experiments.

# %%
EMBED_LAYER = "model.transformer" # the final transformer block output

logger.info(f"Extracting embeddings from: {EMBED_LAYER}")

embeddings_list = []

for species_assembly, species_name in ASSEMBLY_TO_SPECIES.items():
    mask = meta["Species"] == species_assembly
    if not mask.any():
        continue
    # Slice the GenomicData directly: returns a new GenomicData bound
    # to the same model, with metadata preserved.
    species_data = genomic_data[torch.from_numpy(mask.values)]
    logger.info(f"  {species_name}: {len(species_data)} sequences")
    emb = extract_layer_embeddings(
        model,
        species_data,
        layer_name=EMBED_LAYER,
        species=species_name,
        batch_size=BATCH_SIZE,
    )
    embeddings_list.append((mask, emb.cpu()))

# Assemble into a single matrix — pool over the sequence/bin dimension
# to get one vector per sequence.
all_embeddings = torch.zeros(len(meta), embeddings_list[0][1].shape[-1])
for mask, emb in embeddings_list:
    # emb shape is typically (n, bins, channels) — mean-pool over bins
    if emb.ndim == 3:
        emb = emb.mean(dim=1)
    all_embeddings[mask.values] = emb

del embeddings_list
logger.info(f"Embedding matrix: {all_embeddings.shape}")

# %% [markdown]
# ## UMAP visualisation
#
# Two panels: coloured by **Primary TCP** (cell-type class) and by
# **Class** (on-target / off-target labelling status).

# %%
reducer = UMAP(n_components=2, random_state=RANDOM_SEED, n_neighbors=30, min_dist=0.3)
umap_coords = reducer.fit_transform(all_embeddings.numpy())
meta["UMAP1"] = umap_coords[:, 0]
meta["UMAP2"] = umap_coords[:, 1]

# %%
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

# -- config per column --
CLASS_ORDER = [
    "On_Target_strong",
    "On_Target_weak",
    "Mixed_Target_strong",
    "Mixed_Target_weak",
    "Off_Target_strong",
    "Off_Target_weak",
    "No_Labeling_none",
]

col_configs = {
    "Primary TCP": {"top_n": 12, "palette": "tab20"},
    "Class": {"order": CLASS_ORDER, "palette": "Set2"},
    "enformer_species": {"palette": "Set1"},
}

fig, axes = plt.subplots(1, len(col_configs), figsize=(8 * len(col_configs), 6))

for ax, (col, cfg) in zip(axes, col_configs.items(), strict=False):
    df = meta.copy()
    kw = {"s": 15, "alpha": 0.7, "edgecolor": "none"}

    # collapse rare categories if top_n specified
    if "top_n" in cfg:
        top = df[col].value_counts().head(cfg["top_n"]).index
        df[col] = df[col].where(df[col].isin(top), "Other")
        cats = top.tolist() + ["Other"]
        kw["palette"] = dict(zip(cats, sns.color_palette(cfg["palette"], len(top)) + [(0.8, 0.8, 0.8)], strict=True))
    else:
        order = cfg.get("order", sorted(df[col].dropna().unique()))
        kw["hue_order"] = order
        kw["palette"] = dict(zip(order, sns.color_palette(cfg["palette"], len(order)), strict=True))

    sns.scatterplot(data=df, x="UMAP1", y="UMAP2", hue=col, ax=ax, **kw)
    ax.set_title(f"Coloured by {col}")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, markerscale=2, fontsize=9)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Contribution scores for the first sequences
#
# We compute saliency-based contribution scores for the first
# few sequences.  Because enhancers are short (a few hundred bp) relative
# to the full 196 608 bp input, we plot only the enhancer region.

# %%
# Round-trip the model through CPU to force PyTorch to release any
# fragmented GPU allocations left over from embedding extraction.
# Without this, the saliency forward pass below tends to OOM on
# Enformer even at batch_size=1.
if DEVICE == "cuda":
    model.cpu()
    torch.cuda.empty_cache()
    model.to(DEVICE)

# %% [markdown]
# The `plot_contribution_scores` utility from the package supports two styles:
#
# - **`style="logo"`** (default) — publication-quality sequence logo via *logomaker*
# - **`style="bar"`** — coloured bar chart (one bar per position)

# %%
# Subset the GenomicData to the first N sequences and use
# ``crop_to_regions`` to compute the windows that re-centre each
# enhancer within the padded input.  contribution_scores accepts the
# data class directly and runs one batched pass per species.
contrib_data = genomic_data[: N_CONTRIB_SEQUENCES]
contrib_meta = contrib_data.metadata_df
CROP_SIZE = 600  # fixed window around the enhancer centre
crops = contrib_data.crop_to_regions(CROP_SIZE)

logger.info(f"Computing contribution scores for {N_CONTRIB_SEQUENCES} sequences …")

# Pre-compute per-species scores in a single batched call each.
scores_by_idx: dict[int, np.ndarray] = {}
for species_assembly, species_name in ASSEMBLY_TO_SPECIES.items():
    mask = contrib_meta["Species"] == species_assembly
    if not mask.any():
        continue
    sub_data = contrib_data[torch.from_numpy(mask.values)]
    sub_scores, _ = contribution_scores(
        model,
        sub_data,
        target_idx=None,
        method="saliency_map",
        species=species_name,
        batch_size=1,  # Enformer is memory-hungry; batch one sequence at a time
    )
    # sub_scores: (n_sub, 1, L, 4) on CPU. Map back to global indices.
    sub_scores_np = sub_scores[:, 0].numpy()  # (n_sub, L, 4)
    for local_i, global_i in enumerate(np.where(mask.values)[0]):
        scores_by_idx[int(global_i)] = sub_scores_np[local_i]

all_scores_crop = []
all_seq_crop = []
seq_int_np = contrib_data.integer_encoded.numpy()  # (N, L)

for i, (crop_start, crop_end) in enumerate(crops):
    row = contrib_meta.iloc[i]
    species_name = ASSEMBLY_TO_SPECIES[row["Species"]]

    scores_crop = scores_by_idx[i][crop_start:crop_end]
    seq_crop = seq_int_np[i, crop_start:crop_end]

    all_scores_crop.append(scores_crop)
    all_seq_crop.append(seq_crop)

    fig = plot_contribution_scores(
        scores_crop,
        seq_crop,
        style="logo",
        title=f"{row['Enhancer ID']}  |  {row['Coordinates']}  |  {row['Primary TCP']}  ({species_name})",
    )
    plt.show()

# %% [markdown]
# ## Annotate contribution scores with TF-motif databases using tf-mindi
#
# To further explore the contribution scores of each enhancer regions we identify seqlets and annotate with TF-motif databases such as JASPAR. We use tf-mindi to identify seqlets, annotate them and then re-visualize the contribution score tracks but now with annotations!

# %%
# Stack and transpose: (N, length, 4) -> (N, 4, length)
all_scores_crop = np.array(all_scores_crop).transpose(0, 2, 1)  # (N, 4, length)
all_seq_crop = np.array(all_seq_crop)  # (N, length)

# Convert integer-encoded sequences to one-hot: (N, length, 4) -> (N, 4, length)
all_seq_onehot = np.stack([to_one_hot(s) for s in all_seq_crop]).transpose(0, 2, 1)  # (N, 4, length)

# Extract seqlets from contribution scores
seqlets_df, seqlet_matrices = tm.pp.extract_seqlets(
    contrib=all_scores_crop,  # (n_examples, 4, length)
    oh=all_seq_onehot,        # (n_examples, 4, length)
    threshold=0.1
)

# Calculate motif similarity
motif_collection = tm.load_motif_collection(
    tm.fetch_motif_collection()
)
motif_annotations = tm.load_motif_annotations(
    tm.fetch_motif_annotations()
)
motif_to_db = tm.load_motif_to_dbd(motif_annotations)

similarity_matrix = tm.pp.calculate_motif_similarity(
    seqlet_matrices,
    motif_collection,
    chunk_size=10000
)

# Create AnnData object for analysis
adata = tm.pp.create_seqlet_adata(
    similarity_matrix,
    seqlets_df,
    seqlet_matrices=seqlet_matrices,
    oh_sequences=all_seq_onehot,
    contrib_scores=all_scores_crop,
    motif_collection=motif_collection,
    motif_annotations=motif_annotations,
    motif_to_dbd=motif_to_db,
)

## Cluster seqlets and tf database based on motif similarity
tm.tl.cluster_seqlets(adata, resolution=3.0)

# %%
for idx in sorted(adata.obs.example_idx.unique()):
    fig = tm.pl.region_contributions(adata,
        example_idx=idx,
        region_name=None,
        overlap_threshold=25, ## Minimum distance (in base pairs) between seqlet labels to avoid overlap. Labels will be stacked vertically if they are too close together.
        show_unannotated=True,
        dbd_names=None,
        cmap='tab20',
        show=False,
        height=1)
    ## Add a title with the enhancer ID and class
    row = contrib_meta.iloc[idx]
    fig.suptitle(f"{row['Enhancer ID']}  |  {row['Coordinates']}  |  {row['Primary TCP']}  ({species_name})", fontsize=8)
    plt.show()
