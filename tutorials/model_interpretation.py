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
from pyfaidx import Fasta
from umap import UMAP

from enhancerdesigner.interpretation import (
    contribution_scores,
    extract_layer_embeddings,
)
from enhancerdesigner.models.enformer import EnformerWrapper
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import to_one_hot
from enhancerdesigner.utils.sequence_utils import fetch_sequence, parse_region
from enhancerdesigner.utils.visualize_contributions import plot_contribution_scores

logger = setup_logger("enformer_interpretation")

# %% [markdown]
# ## Configuration

# %%
CSV_PATH = "../data/enhancers/motor_cortex_enhancers.csv"
GENOME_PATHS = {
    "hg38": "/data/kasia/data/genomes/fasta/hg38.fa",
    "mm10": "/data/kasia/data/genomes/fasta/mm10.fa",
}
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
genomes: dict[str, Fasta] = {}
for assembly, path in GENOME_PATHS.items():
    genomes[assembly] = Fasta(path)
    logger.info(f"Opened {assembly}: {path}")


def _centre_and_fetch(
    genome: Fasta,
    chrom: str,
    start: int,
    end: int,
    target_length: int,
) -> np.ndarray:
    """Centre a short region within *target_length* and fetch from genome.

    Returns integer-encoded array of shape ``(target_length,)``.
    """
    region_length = end - start
    pad_total = target_length - region_length
    left_pad = pad_total // 2
    new_start = max(start - left_pad, 0)
    new_end = new_start + target_length
    # Clamp to chromosome length
    chrom_len = len(genome[chrom])
    if new_end > chrom_len:
        new_end = chrom_len
        new_start = new_end - target_length
    return fetch_sequence(genome, chrom, new_start, new_end)


encoded_sequences = []
valid_indices = []

for idx, row in enhancers.iterrows():
    assembly = row["Species"]
    if assembly not in genomes:
        continue
    chrom, start, end = parse_region(row["Coordinates"])
    seq = _centre_and_fetch(genomes[assembly], chrom, start, end, INPUT_LENGTH)
    if len(seq) != INPUT_LENGTH:
        logger.warning(f"Skipping {row['Enhancer ID']}: got length {len(seq)}")
        continue
    encoded_sequences.append(torch.from_numpy(seq.astype(np.int64)))
    valid_indices.append(idx)

sequences = torch.stack(encoded_sequences)  # (N, INPUT_LENGTH)
meta = enhancers.loc[valid_indices].reset_index(drop=True)
logger.info(f"Encoded {len(sequences)} sequences, shape {sequences.shape}")

# %%
for _assembly, genome in genomes.items():
    genome.close()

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
    species_seqs = sequences[mask.values]
    logger.info(f"  {species_name}: {len(species_seqs)} sequences")
    emb = extract_layer_embeddings(
        model,
        species_seqs.to(DEVICE),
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

# %% [markdown]
# The `plot_contribution_scores` utility from the package supports two styles:
#
# - **`style="logo"`** (default) — publication-quality sequence logo via *logomaker*
# - **`style="bar"`** — coloured bar chart (one bar per position)

# %%
# Pre-parse enhancer coordinates so we know which slice of the padded
# input corresponds to the actual enhancer.
contrib_meta = meta.head(N_CONTRIB_SEQUENCES).copy()
contrib_seqs = sequences[: N_CONTRIB_SEQUENCES]

logger.info(f"Computing contribution scores for {N_CONTRIB_SEQUENCES} sequences …")

CROP_SIZE = 600  # fixed window around the enhancer centre
all_scores_crop = []
all_seq_crop = []

for i in range(N_CONTRIB_SEQUENCES):
    row = contrib_meta.iloc[i]
    species_name = ASSEMBLY_TO_SPECIES[row["Species"]]
    chrom, start, end = parse_region(row["Coordinates"])
    enhancer_len = end - start

    # Where the enhancer centre sits within the padded input
    pad_total = INPUT_LENGTH - enhancer_len
    left_pad = pad_total // 2
    enhancer_centre = left_pad + enhancer_len // 2

    # Fixed bp crop centred on the enhancer
    crop_start = max(enhancer_centre - CROP_SIZE // 2, 0)
    crop_end = min(crop_start + CROP_SIZE, INPUT_LENGTH)
    crop_start = crop_end - CROP_SIZE

    # Compute scores for this single sequence
    seq_tensor = contrib_seqs[i : i + 1].to(DEVICE)
    scores_tensor, onehot = contribution_scores(
        model,
        seq_tensor,
        target_idx=None,
        method="saliency_map",
        species=species_name,
    )
    # scores_tensor: (1, C, L, 4) — C=1 for target_idx=None
    scores_np = scores_tensor[0, 0].cpu().numpy()  # (L, 4)
    seq_np = contrib_seqs[i].numpy()  # (L,)

    # Crop to the CROP_SIZE region around the enhancer
    scores_crop = scores_np[crop_start:crop_end]
    seq_crop = seq_np[crop_start:crop_end]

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
