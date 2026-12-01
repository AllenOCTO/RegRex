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
# # Genomic region visualization
#
# This tutorial covers the `regrex.interpretation.genomic` module:
#
# - `regrex.plotting.plot_tracks` — stack any signals as browser-style tracks
# - `plot_genomic_region` — render a multi-track browser-style locus plot
# - `plot_variant_effect` — compare WT and ALT model predictions at a SNP
# - `load_genes_from_gtf`, `load_enhancers_from_tsv`, `extract_bigwig_values`,
#   `extract_cell_type_from_bigwig` — annotation loaders (APIs shown, real
#   files not required)
#
# This tutorial uses the **pretrained Enformer** model and **fully simulated
# data** — no genome FASTA, GTF, or BigWig files are needed.  Predictions
# come from running Enformer on a synthetic 196 608 bp sequence; gene
# annotations and signal tracks are constructed in-memory.
#
# **Requirements:** one CUDA GPU with about 16 GB of memory (the CPU fallback works
# but is much slower), and network access for the first run,
# which downloads about 1 GB of Enformer weights from Hugging Face. Every signal here
# is synthetic or simulated, so the figures show how to read each track type, not
# biology at a real locus; the `chr7` coordinates only label the axes.

# %% [markdown]
# ## Setup

# %%
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import Image, display
from omegaconf import OmegaConf

from regrex.data import SequenceData, generate_synthetic_sequence
from regrex.interpretation import (
    contribution_scores,
    plot_genomic_region,
    plot_variant_effect,
)
from regrex.models.enformer import EnformerWrapper
from regrex.plotting import PUBLICATION_RC, SIGNAL_COLORS, plot_tracks
from regrex.utils.logger import setup_logger

logger = setup_logger("genomic_region_visualization")
plt.style.use(PUBLICATION_RC)  # the shared publication style for figures composed in this notebook

# %% [markdown]
# ## Configuration

# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = Path(os.environ.get("REGREX_TUTORIAL_OUTPUT_DIR", "output")) / "genomic_region_visualization"
RANDOM_SEED = 42

# Coordinates used for axis labels — the sequence itself is synthetic
CHROM = "chr7"
REGION_START = 117_550_000
REGION_END = REGION_START + 196_608

# %% [markdown]
# ## Load model

# %%
model = EnformerWrapper.from_pretrained()
torch.cuda.empty_cache()  # free stale allocations if kernel was previously run
model.to(DEVICE)
model.eval()

BIN_SIZE = model.bin_size
INPUT_LENGTH = model.input_length
OUTPUT_BINS = model.output_bins
MODEL_DEVICE = next(model.parameters()).device  # e.g. cuda:0, not just "cuda"
logger.info(f"Enformer on {DEVICE} — input={INPUT_LENGTH:,} bp, bin_size={BIN_SIZE}, output_bins={OUTPUT_BINS}")

# %% [markdown]
# ## Generate a synthetic sequence and run inference
#
# We embed a CTCF motif and an E-box near the sequence centre so the
# attribution track has visible signal.

# %%
MOTIFS = {"CCGCGAGGAGGCAG": [98_000], "CACGTG": [100_500]}  # CTCF core, E-box

seq_str = generate_synthetic_sequence(INPUT_LENGTH, motifs=MOTIFS, random_seed=RANDOM_SEED)
seq_data = SequenceData(
    [seq_str],
    input_length=INPUT_LENGTH,
    bin_size=BIN_SIZE,
    device=MODEL_DEVICE,
)
logger.info(f"Synthetic sequence: {INPUT_LENGTH:,} bp")

with torch.no_grad():
    onehot = seq_data.prepare_onehot().to(DEVICE)  # (1, L, 4)
    predictions = model.forward_onehot(onehot, species="human")  # (1, bins, tracks)

predictions_np = predictions[0].cpu().numpy()  # (output_bins, num_tracks)
logger.info(f"Predictions shape: {predictions_np.shape}")
assert predictions_np.shape == (OUTPUT_BINS, len(model.target_names["human"]))
assert np.isfinite(predictions_np).all()

# %% [markdown]
# ## Compute attribution scores

# %%
TARGET_IDX = 0  # first human track of pretrained Enformer
TARGET_NAME = model.target_names["human"][TARGET_IDX]
logger.info(f"Computing saliency attribution for track {TARGET_IDX}: {TARGET_NAME}")

scores, _ = contribution_scores(
    model,
    seq_data,
    target_idx=TARGET_IDX,
    method="saliency",
    species="human",
    batch_size=1,
)
# scores: (1, 1, L, 4) — aggregate over bases → (L,) magnitude
attributions_np = scores[0, 0].abs().sum(axis=-1).numpy()
logger.info(f"Attribution shape: {attributions_np.shape}")
assert attributions_np.shape == (INPUT_LENGTH,) and np.isfinite(attributions_np).all()

# %% [markdown]
# ## Simulate experimental tracks
#
# In real usage these come from BigWig files loaded via `extract_bigwig_values`.
# Here we simulate:
# - **targets_full** — a stand-in for a real experimental signal over the full
#   1,536-bin input region. Enformer predicts only the central 896 bins, so the
#   prediction plus Gaussian noise fills that central slice and noise alone fills
#   the 320 cropped bins on each side. Keeping the slice aligned puts each simulated
#   peak at the same genomic position as the predicted one.
# - **phylop_scores** — random conservation-like scores

# %%
n_input_bins = INPUT_LENGTH // BIN_SIZE  # 1536

rng = np.random.default_rng(RANDOM_SEED)

# Place the 896 predicted bins in the matching central slice; noise only on the flanks
pred_track = predictions_np[:, TARGET_IDX]  # (output_bins,)
edge_crop_bins = (n_input_bins - OUTPUT_BINS) // 2  # 320 input bins cropped on each side
noise_scale = pred_track.std() * 0.3
targets_full = np.abs(rng.normal(0, noise_scale, n_input_bins))  # background signal
center = slice(edge_crop_bins, edge_crop_bins + OUTPUT_BINS)
targets_full[center] = np.abs(pred_track + rng.normal(0, noise_scale, OUTPUT_BINS))
assert targets_full.shape == (n_input_bins,)

phylop_scores = rng.normal(1.5, 0.8, n_input_bins).clip(0, 8)  # plausible PhyloP range

logger.info(f"targets_full shape: {targets_full.shape}, max={targets_full.max():.3f}")
logger.info(f"phylop_scores shape: {phylop_scores.shape}")

# %% [markdown]
# ## Annotation loading APIs
#
# The functions below load annotations from real files.  Their signatures are
# shown here for reference; they are not called since no files are required
# for this tutorial.
#
# ```python
# from regrex.interpretation import (
#     extract_bigwig_values,       # bin a BigWig over a region
#     extract_cell_type_from_bigwig,  # infer cell type from filename
#     load_genes_from_gtf,         # parse genes from a GTF file
#     load_enhancers_from_tsv,     # load enhancer-promoter links
# )
# from regrex.interpretation.genomic.visualization import load_ccres_from_bed
#
# targets_full = extract_bigwig_values(
#     "/path/to/track.bw", chrom=CHROM, start=REGION_START, end=REGION_END,
#     n_bins=n_input_bins, bin_size=BIN_SIZE,
# )
# cell_type = extract_cell_type_from_bigwig("/path/to/CD8__T__cell.bw")
# genes    = load_genes_from_gtf("/path/to/gencode.gtf.gz", CHROM, REGION_START, REGION_END)
# enhancers = load_enhancers_from_tsv("/path/to/links.tsv", CHROM, REGION_START, REGION_END)
# all_ccres = load_ccres_from_bed("/path/to/cCREs.bed", CHROM, REGION_START, REGION_END)
# ```

# %% [markdown]
# ## Build minimal in-memory gene annotations

# %%
# Two synthetic genes centred in the output region
edge_crop = (INPUT_LENGTH - OUTPUT_BINS * BIN_SIZE) // 2
output_start = REGION_START + edge_crop
output_end = REGION_START + INPUT_LENGTH - edge_crop

genes = [
    {
        "gene_name": "GENE_A",
        "start": output_start + 10_000,
        "end": output_start + 40_000,
        "strand": "+",
        "exons": [
            (output_start + 10_000, output_start + 20_000),
            (output_start + 28_000, output_start + 40_000),
        ],
    },
    {
        "gene_name": "GENE_B",
        "start": output_start + 55_000,
        "end": output_start + 80_000,
        "strand": "-",
        "exons": [
            (output_start + 55_000, output_start + 65_000),
            (output_start + 70_000, output_start + 80_000),
        ],
    },
]
logger.info(f"Created {len(genes)} synthetic gene annotations")

# %% [markdown]
# ## Stacked tracks with `plot_tracks`
#
# `regrex.plotting.plot_tracks` draws one filled row per track with the same
# styling `plot_genomic_region` applies internally. The target and the
# prediction live on different bin grids here, so each gets its own call on a
# shared pair of axes.

# %%
pred_start_coord = REGION_START + edge_crop
bin_centers = pred_start_coord + (np.arange(OUTPUT_BINS) + 0.5) * BIN_SIZE
input_bin_centers = REGION_START + (np.arange(n_input_bins) + 0.5) * BIN_SIZE

fig, axes = plt.subplots(2, 1, figsize=(7.2, 2.6), sharex=True)
plot_tracks(
    targets_full[:, None], ["Simulated target"], x=input_bin_centers, colors=SIGNAL_COLORS["observed"], axes=[axes[0]], xlabel=""
)
plot_tracks(
    pred_track[:, None],
    ["Prediction"],
    x=bin_centers,
    colors=SIGNAL_COLORS["predicted"],
    axes=[axes[1]],
    xlabel=f"{CHROM} position (bp)",
)
fig.suptitle(f"Synthetic locus — {CHROM}:{REGION_START:,}–{REGION_END:,}")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Multi-track genomic region plot
#
# `plot_genomic_region` assembles all tracks into a single figure, saves it to
# `output_dir` and closes it; the cell then displays the saved PNG.
#
# Read it top to bottom: the grey flanks mark input that Enformer reads but does
# not predict; the target and prediction rows should peak together inside the
# central region; the attribution row shows which bases drive the prediction of
# track 0. Look for attribution peaks near the motifs inserted at the centre.

# %%
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

viz_cfg = OmegaConf.create(
    {
        "output_file": "genomic_region_simulated.png",
        "dpi": 150,
        "figsize_width": 16,
        "figsize_per_track": 1.5,
        "show_target": True,
        "show_prediction": True,
        "show_attribution": True,
        "show_genes": True,
        "show_enhancers": False,
        "show_phylop": True,
        "show_ccres": False,
        "show_flanking_grey": True,
        "show_input_region": True,
        "gene_track": {
            "show_gene_names": True,
            "font_size": 8,
            "max_gene_name_length": 20,
        },
        "attribution_track": {
            "plot_type": "line",
            "color": "purple",
        },
    }
)

plot_genomic_region(
    chrom=CHROM,
    start=REGION_START,
    end=REGION_END,
    predictions=pred_track,
    targets_full=targets_full,
    attributions=attributions_np,
    genes=genes,
    phylop_scores=phylop_scores,
    viz_cfg=viz_cfg,
    output_dir=OUTPUT_DIR,
    cell_type="Synthetic sequence",
    enhancers=None,
    ccre_tracks=None,
    bin_size=BIN_SIZE,
)
region_png = OUTPUT_DIR / viz_cfg.output_file
assert region_png.is_file()
display(Image(filename=str(region_png)))

# %% [markdown]
# ## Variant effect plot
#
# `plot_variant_effect` compares WT and ALT model predictions at a SNP and
# renders WT, ALT, and Δ = ALT − WT tracks in one figure.
#
# We simulate a SNP by substituting one base near the sequence centre and
# running a second forward pass. The reference base is read from the sequence,
# and the alternative is the next base in A, C, G, T order.
#
# Pass the full input window with the model's `bin_size`: the function centres
# the output bins in that window, matching Enformer's crop of the input edges.

# %%
SNP_OFFSET = INPUT_LENGTH // 2  # position within the input window
REF_BASE = seq_str[SNP_OFFSET]
ALT_BASE = "ACGT"[("ACGT".index(REF_BASE) + 1) % 4]

seq_str_alt = seq_str[:SNP_OFFSET] + ALT_BASE + seq_str[SNP_OFFSET + 1 :]
alt_data = SequenceData(
    [seq_str_alt],
    input_length=INPUT_LENGTH,
    bin_size=BIN_SIZE,
    device=MODEL_DEVICE,
)

with torch.no_grad():
    alt_onehot = alt_data.prepare_onehot().to(DEVICE)
    alt_predictions = model.forward_onehot(alt_onehot, species="human")

alt_np = alt_predictions[0, :, TARGET_IDX].cpu().numpy()  # (output_bins,)
wt_np = pred_track

var_genomic_pos = REGION_START + SNP_OFFSET
logger.info(f"Variant {CHROM}:{var_genomic_pos:,} {REF_BASE}→{ALT_BASE}: mean Δ = {(alt_np - wt_np).mean():.4f}")

# %%
fig = plot_variant_effect(
    chrom=CHROM,
    window_start=REGION_START,
    window_end=REGION_END,
    var_pos=SNP_OFFSET,
    ref_base=REF_BASE,
    alt_allele=ALT_BASE,
    wt_bins=wt_np,
    alt_bins=alt_np,
    bin_size=BIN_SIZE,
    title=f"Simulated variant: {CHROM}:{var_genomic_pos:,} {REF_BASE}→{ALT_BASE}",
    genes=genes,
    phylop_scores=phylop_scores,
    figsize_width=14,
    figsize_per_track=2.0,
)
plt.show()

logger.info("Tutorial complete.")
