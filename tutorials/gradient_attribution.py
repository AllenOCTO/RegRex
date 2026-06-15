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
# # Gradient-based attribution methods
#
# This tutorial demonstrates gradient-based attribution methods available in
# `enhancerdesigner.interpretation.gradient`, using the **pretrained Enformer**
# model and fully **synthetic sequences** (no genome files required):
#
# 1. **Saliency map** — gradient × input, fastest method
# 2. **Integrated gradients** — path-integrated gradient, more accurate
# 3. **In-silico mutagenesis (ISM)** — exhaustive single-base substitutions,
#    no gradient required (discussed but not run due to Enformer's 196 608 bp input)
#
# It also covers target metadata utilities (`load_target_metadata`,
# `get_target_info`, `search_targets`, `print_target_summary`) and how to load
# a finetuned Enformer checkpoint via `load_model_from_checkpoint`.
#
# All gradient methods return scores of shape `(B, C, L, 4)` —
# batch × targets × length × bases.

# %% [markdown]
# ## Setup

# %%
import matplotlib.pyplot as plt
import numpy as np
import torch

from enhancerdesigner.data import SequenceData, generate_synthetic_sequence
from enhancerdesigner.interpretation import (
    get_target_info,
    integrated_gradients,
    load_target_metadata,
    print_target_summary,
    saliency_map,
    search_targets,
)
from enhancerdesigner.interpretation.tangermeme import load_model_from_checkpoint
from enhancerdesigner.models.enformer import EnformerWrapper
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.visualize_contributions import plot_contribution_scores

logger = setup_logger("gradient_attribution")

# %% [markdown]
# ## Configuration

# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_SEED = 42

# %% [markdown]
# ## Load model
#
# We use the pretrained Enformer (196 608 bp input, 5313 human + 1643 mouse tracks).
# Swap to any other `BaseModel` without changing the attribution code.

# %%
model = EnformerWrapper.from_pretrained()
torch.cuda.empty_cache()  # free stale allocations if kernel was previously run
model.to(DEVICE)
model.eval()
MODEL_DEVICE = next(model.parameters()).device  # e.g. cuda:0, not just "cuda"

INPUT_LENGTH = model.input_length
BIN_SIZE = model.bin_size
logger.info(
    f"Loaded pretrained Enformer on {DEVICE} "
    f"(input_length={INPUT_LENGTH:,}, bin_size={BIN_SIZE})"
)
logger.info(f"Tracks per species: { {k: len(v) for k, v in model.target_names.items()} }")

# %% [markdown]
# ## Create synthetic sequences with embedded motifs
#
# We embed two motifs — a GATA-family site and an E-box — near the centre
# of the 196 608 bp window.  This lets us verify that attribution methods
# correctly highlight those positions.

# %%
# Positions are near the centre of the 196 608 bp input window
MOTIFS = {
    "GATAAG": [98_000],   # GATA family, slightly left of centre
    "CACGTG": [100_000],  # E-box / MYC, slightly right of centre
}
CROP_SIZE = 200  # window around each motif for visualisation

sequences = [
    generate_synthetic_sequence(INPUT_LENGTH, motifs=MOTIFS, random_seed=RANDOM_SEED + i)
    for i in range(2)
]
seq_data = SequenceData(
    sequences,
    input_length=INPUT_LENGTH,
    bin_size=BIN_SIZE,
    device=MODEL_DEVICE,
)
logger.info(f"Created {len(seq_data)} synthetic sequences, each {INPUT_LENGTH:,} bp")

# %% [markdown]
# ## Explore target metadata
#
# `load_target_metadata` returns a DataFrame of all Enformer tracks.
# `get_target_info` looks up one track by index.
# `print_target_summary` logs a summary of a list of tracks.
#
# These utilities are primarily for Enformer-based models; the DilatedCNN
# target names are accessed directly via `model.target_names`.

# %%
# For Enformer targets (requires the bundled metadata file)
try:
    meta = load_target_metadata("human")
    logger.info(f"Loaded metadata for {len(meta)} human tracks")
    meta[["index", "description"]].head(5)
except FileNotFoundError:
    logger.info("Enformer target metadata not available — skipping metadata exploration")
    meta = None

# %%
if meta is not None:
    # Look up a single track
    info = get_target_info(12, species="human", metadata=meta)
    logger.info(f"Track 12: {info['description']}")

    # Search by keyword
    k562_tracks = search_targets("DNASE:K562", species="human")
    logger.info(f"Found {len(k562_tracks)} K562 DNase tracks")

    # Print a formatted summary for a selection
    print_target_summary(k562_tracks["index"].tolist()[:5], species="human")

# %% [markdown]
# ## Choose a target track
#
# We pick the first K562 DNase track for Enformer.
# Set `target_idx=None` to sum contributions across all tracks.

# %%
meta = load_target_metadata("human")
k562_tracks = search_targets("DNASE:K562", species="human")
TARGET_IDX = int(k562_tracks["index"].iloc[0])
logger.info(f"Explaining track {TARGET_IDX}: {k562_tracks['description'].iloc[0]}")

# %% [markdown]
# ## Saliency map
#
# Gradient × input — the fastest method.  Scores have shape `(B, C, L, 4)`
# where `C=1` (one target) here.

# %%
saliency_scores = saliency_map(
    model,
    seq_data,
    target_idx=TARGET_IDX,
    species="human",
    reduce_bins="sum",
    batch_size=1,   # Enformer is memory-intensive; one sequence at a time
)
# saliency_scores: (N, 1, L, 4) on CPU
logger.info(f"Saliency scores shape: {saliency_scores.shape}")

# %% [markdown]
# ## Integrated gradients
#
# Path-integrates the gradient from a baseline to the input.  More accurate
# than saliency but slower.  `baseline_type="random"` (expected IG) averages
# over multiple dinucleotide-shuffled baselines.

# %%
ig_scores = integrated_gradients(
    model,
    seq_data,
    target_idx=TARGET_IDX,
    species="human",
    baseline_type="random",
    num_baselines=5,    # use more (e.g. 25) for publication-quality results
    num_steps=10,       # use more (e.g. 50) for publication-quality results
    batch_size=32,
    seed=RANDOM_SEED,
)
# ig_scores: (N, 1, L, 4) on CPU
logger.info(f"Integrated-gradients scores shape: {ig_scores.shape}")

# %% [markdown]
# ## In-silico mutagenesis (ISM)
#
# ISM exhaustively substitutes each position with every alternative base and
# measures the prediction change.  No gradients are required, making it a
# useful complement to gradient methods.
#
# For Enformer's 196 608 bp input, ISM would require ~590 000 forward passes
# per sequence (~10 h on a single GPU), so it is not run here.  The API is
# identical for any model — swap in a shorter-input model and use:
#
# ```python
# from enhancerdesigner.interpretation import in_silico_mutagenesis
#
# ism_scores = in_silico_mutagenesis(
#     model, seq_data,
#     target_idx=TARGET_IDX,
#     species="human",   # or None for single-species models
#     reduce_bins="sum",
#     batch_size=256,
# )
# # ism_scores: (N, 1, L, 4) on CPU
# ```
#
# ISM is practical for short-sequence models (e.g. a DilatedCNN with 2114 bp
# input completes in seconds per sequence).

# %% [markdown]
# ## Visualise and compare methods
#
# We crop a 200 bp window around the GATA motif and plot both score tracks.

# %%
MOTIF_POS = list(MOTIFS["GATAAG"])[0]   # 98 000
crop_start = MOTIF_POS - CROP_SIZE // 2
crop_end   = MOTIF_POS + CROP_SIZE // 2

seq_int_np = seq_data.integer_encoded.numpy()  # (N, L)

fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

methods = [
    ("Saliency map",         saliency_scores[0, 0].numpy()),
    ("Integrated gradients", ig_scores[0, 0].numpy()),
]

for ax, (name, scores) in zip(axes, methods, strict=True):
    crop = scores[crop_start:crop_end]
    seq_crop = seq_int_np[0, crop_start:crop_end]
    plot_contribution_scores(crop, seq_crop, style="bar", ax=ax)
    ax.set_title(name)

axes[-1].set_xlabel("Position (bp)")
fig.suptitle(f"Attribution methods — GATA motif at position {MOTIF_POS:,}", y=1.01)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Compare max attribution near each motif
#
# Summarise attribution magnitude in a 50 bp window centred on each embedded
# motif across both gradient methods.

# %%
WINDOW = 25  # half-width around each motif

results = {}
for method_name, scores_tensor in [
    ("saliency_map", saliency_scores),
    ("integrated_gradients", ig_scores),
]:
    results[method_name] = {}
    scores_np = scores_tensor[:, 0].abs().sum(axis=-1).numpy()  # (N, L) magnitude
    for motif, positions in MOTIFS.items():
        pos = positions[0]
        region = scores_np[:, pos - WINDOW : pos + WINDOW]
        results[method_name][motif] = region.max(axis=1).mean()

for method_name, per_motif in results.items():
    for motif, val in per_motif.items():
        logger.info(f"[{method_name}] {motif} max attribution: {val:.4f}")

# %% [markdown]
# ## Loading a finetuned Enformer checkpoint
#
# `load_model_from_checkpoint` wraps a saved checkpoint in `EnformerWrapper`
# and disables gradient checkpointing so that DeepLIFT/SHAP works correctly.
# Replace the path and config with your own files:
#
# ```python
# from omegaconf import OmegaConf
# model_cfg = OmegaConf.load("../conf/model/enformer_finetuned.yaml")
# finetuned = load_model_from_checkpoint(
#     checkpoint_path="/path/to/checkpoint.ckpt",
#     model_config=model_cfg,
#     device=DEVICE,
# )
# # Ready for saliency_map / deep_lift_shap without further configuration.
# ```

logger.info("Tutorial complete.")
