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
# # Motif marginalization analysis
#
# This tutorial demonstrates the high-level marginalization utilities in
# `regrex.interpretation.marginalization_analysis`, using the
# **pretrained Enformer** model and fully **synthetic sequences**
# (no genome files required).
#
# ## What is motif marginalization?
#
# Motif marginalization is a model-agnostic, sequence-level perturbation test.
# For each motif in a panel, the method:
#
# 1. Takes a set of background sequences.
# 2. Substitutes the motif into a fixed position (default: sequence centre).
# 3. Runs the model on both the original and the substituted sequence.
# 4. Records the signed mean and the largest absolute prediction change across all
#    sequences, bins and tracks.
#
# Because it only requires forward passes (no gradients), it works with any
# `BaseModel` — including non-differentiable wrappers.
#
# **Requirements:** one CUDA GPU with about 24 GB of memory, and network access for the
# first run, which downloads about 1 GB of Enformer weights from Hugging Face. The
# background sequences are random synthetic DNA, so the effects below show how the
# method works, not biological findings: a motif inserted into random sequence lacks
# the cooperating sites it would have in a real enhancer.
#
# Sequences must fill the model's input length with bases or N. The analysis
# runs on tangermeme, which has no representation for padding, so padded
# `SequenceData` is refused with an error that lists the alternatives (crop to
# content, extend with flanking genome, or use the native gradient methods).
# The synthetic sequences below are full length, so this does not arise here.
#
# ## Library functions used in this tutorial
#
# | Function | Source | Type |
# |---|---|---|
# | `run_marginalization_analysis` | `regrex.interpretation` | **Library** |
# | `compare_motif_effects` | `regrex.interpretation` | **Library** |
# | `generate_synthetic_sequence` | `regrex.data` | **Library** |
# | `SequenceData` | `regrex.data` | **Library** |
# | `plot_signed_bars` | `regrex.plotting` | **Library** |

# %% [markdown]
# ## Setup

# %%
import matplotlib.pyplot as plt
import torch

from regrex.data import SequenceData, generate_synthetic_sequence
from regrex.interpretation import compare_motif_effects, run_marginalization_analysis
from regrex.models.enformer import EnformerWrapper
from regrex.plotting import plot_signed_bars
from regrex.utils.logger import setup_logger

logger = setup_logger("marginalization_tutorial")

# %% [markdown]
# ## Configuration
#
# - `DEVICE` — automatically selects GPU if available; Enformer inference is
#   ~10× faster on GPU than CPU.
# - `BATCH_SIZE` — number of (sequence, motif-substituted) pairs per forward
#   pass. At 8 the run peaked at about 24 GB of GPU memory on an L40S; at 32
#   Enformer runs out of memory on a 24 GB GPU once `N_SEQUENCES` exceeds 8.
#   Lower it to 4 on a smaller GPU.
# - `RANDOM_SEED` — ensures the synthetic sequences are reproducible.

# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
RANDOM_SEED = 42

# %% [markdown]
# ## Load model
#
# `EnformerWrapper.from_pretrained()` downloads the EleutherAI Enformer weights
# from HuggingFace Hub on first run (cached to `~/.cache/huggingface` afterwards).
#
# `torch.cuda.empty_cache()` frees any GPU allocations left by a previous
# kernel run before moving the model to device — avoids spurious OOM errors
# when re-running cells.
#
# `MODEL_DEVICE` is derived from the model's actual parameter device
# (`cuda:0`, not just `"cuda"`) so that `SequenceData` compatibility checks
# pass without a device-string mismatch.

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
    f"(input_length={INPUT_LENGTH:,}, tracks: { {k: len(v) for k, v in model.target_names.items()} })"
)

# %% [markdown]
# ## Create sequences
#
# `generate_synthetic_sequence` produces a random ACGT string of the requested
# length.  Each call uses a different seed so the 8 sequences are independent.
#
# `SequenceData` wraps the list of strings and handles:
# - integer encoding (A=0, C=1, G=2, T=3)
# - one-hot conversion on demand via `prepare_onehot()`
# - compatibility checks against the model (`input_length`, `bin_size`, device)
#
# The `bin_size` and `device` arguments must match the model exactly — passing
# `MODEL_DEVICE` (e.g. `cuda:0`) rather than the string `"cuda"` avoids a
# device-string mismatch in the compatibility check.
#
# For a real experiment, replace this block with `GenomicData.from_model()` to
# load actual genomic intervals from a FASTA file.

# %%
N_SEQUENCES = 8  # keep small — Enformer inference is slow
raw_seqs = [generate_synthetic_sequence(INPUT_LENGTH, random_seed=RANDOM_SEED + i) for i in range(N_SEQUENCES)]
seq_data = SequenceData(
    raw_seqs,
    input_length=INPUT_LENGTH,
    bin_size=BIN_SIZE,
    device=MODEL_DEVICE,
)
logger.info(f"Created {len(seq_data)} background sequences ({INPUT_LENGTH:,} bp each)")

# %% [markdown]
# ## Define motifs to test
#
# Motifs may contain `A`, `C`, `G`, `T` and `N`. An `N` is a wildcard: that position
# is left out of the substitution and keeps the background base, so a motif with `N`
# tests a partially specified site, not an unknown base. Other IUPAC ambiguity codes
# (S, W, R, …) raise a `ValueError`, so resolve them to concrete bases first, as the
# AP-1 motif below does.
#
# Choose consensus sequences for the motifs you want to test.  The examples
# below cover five TF families commonly studied in enhancer biology:
# GATA, E-box/MYC, AP-1, CTCF and OCT.

# %%
MOTIFS = [
    "AGATAA",  # GATA (WGATAR)
    "CACGTG",  # E-box / MYC
    "TGACTCA",  # AP-1 / TRE (TGASTCA, S resolved to C)
    "CCACCAGGGGGCGC",  # CTCF core of the JASPAR MA0139.1 consensus
    "ATGCAAAT",  # OCT octamer
]

# %% [markdown]
# ## Run marginalization analysis
#
# **Library function:** `run_marginalization_analysis`
# (`regrex.interpretation.marginalization_analysis`)
#
# For each motif the function:
# 1. Substitutes the motif centred on the sequence midpoint in every sequence.
# 2. Runs a batched forward pass on both the original and substituted sequences.
# 3. Computes `mean_effect = mean(after − before)` and
#    `max_effect = max(|after − before|)` over all sequences, bins and tracks.
#
# The returned dict is keyed by motif string.  Each value contains:
# - `mean_effect` — scalar, signed mean prediction change
# - `max_effect` — scalar, largest absolute prediction change
#
# `mean_effect` averages over all 896 bins and 5,313 human tracks, so increases
# and decreases in different tracks cancel and the value stays small. Use it for a
# quick ranking only; the per-track view at the end of this tutorial shows which
# tracks respond.
# - `predictions_before` — tensor `(B, output_bins, num_tracks)`
# - `predictions_after`  — tensor `(B, output_bins, num_tracks)`
#
# `species="human"` selects Enformer's human output head; omit for
# single-species models.
# Set `output_dir` to a `Path` to also write a text summary of the effects there;
# when `position_testing` is enabled, the position-effect plot is saved there too.

# %%
results = run_marginalization_analysis(
    model=model,
    seq_data=seq_data,
    motifs=MOTIFS,
    device=DEVICE,
    batch_size=BATCH_SIZE,
    species="human",  # ignored for single-species models; required for Enformer
)

# Each entry in `results` is keyed by motif sequence and contains:
#   mean_effect, max_effect, predictions_before, predictions_after
for motif, data in results.items():
    logger.info(f"{motif:12s}  mean_effect={data['mean_effect']:+.6f}  max_effect={data['max_effect']:.6f}")

# Sanity checks: one entry per motif, finite effects, predictions shaped (B, output_bins, C).
expected_shape = (N_SEQUENCES, model.output_bins, len(model.target_names["human"]))
assert set(results) == set(MOTIFS)
for data in results.values():
    assert torch.isfinite(torch.tensor([data["mean_effect"], data["max_effect"]])).all()
    assert tuple(data["predictions_before"].shape) == expected_shape
    assert tuple(data["predictions_after"].shape) == expected_shape

# %% [markdown]
# ## Position-specific testing
#
# **Library function:** `run_marginalization_analysis` with `position_testing`
#
# This re-calls `run_marginalization_analysis` for the single strongest motif,
# passing a `position_testing` config dict.  The function inserts the motif at
# five evenly-spaced fractions of the input length and records the effect at
# each position.
#
# Enformer predicts only the central 114,688 bp of its 196,608 bp input: 896
# output bins of 128 bp, covering input fractions of about 0.21 to 0.79. Motifs at
# 0.15 and 0.85 therefore lie outside the predicted region and can change the
# output only through long-range context.
#
# `position_testing` fields:
# - `motif_index` — index into the `motifs` list passed to this call (always
#   `0` here because we pass `[best_motif]` as a single-element list)
# - `positions` — list of `{name, fraction}` dicts; fraction is relative to
#   `input_length`

# %%
best_motif = max(results, key=lambda k: abs(results[k]["mean_effect"]))
logger.info(f"Strongest motif: {best_motif}  (mean_effect={results[best_motif]['mean_effect']:+.6f})")

position_cfg = {
    "enabled": True,
    "motif_index": 0,  # index into the motifs list passed to run_marginalization_analysis
    "positions": [
        {"name": "left_flank", "fraction": 0.15},
        {"name": "left_mid", "fraction": 0.30},
        {"name": "center", "fraction": 0.50},
        {"name": "right_mid", "fraction": 0.70},
        {"name": "right_flank", "fraction": 0.85},
    ],
}

results_pos = run_marginalization_analysis(
    model=model,
    seq_data=seq_data,
    motifs=[best_motif],
    device=DEVICE,
    batch_size=BATCH_SIZE,
    position_testing=position_cfg,
)

pos_effects = results_pos[best_motif].get("position_effects", {})
logger.info(f"\nPosition effects for {best_motif}:")
for pos_name, pos_data in pos_effects.items():
    logger.info(f"  {pos_name}: {pos_data['mean_effect']:+.6f}")

# %% [markdown]
# ### Position effect bar chart
#
# `plot_signed_bars` draws the `position_effects` returned by
# `run_marginalization_analysis`. Bars above zero (red) mean the motif increases the
# mean prediction at that position; bars below zero (blue) mean it decreases it.
#
# Compare the two flank bars with the three central ones. The flanks lie outside
# Enformer's predicted window, so a flank bar as large as a central one means the
# motif acts through long-range context rather than through local signal.

# %%
if pos_effects:
    names = list(pos_effects.keys())
    effects = [pos_effects[n]["mean_effect"] for n in names]
    fig = plot_signed_bars(
        effects, names, value_label="Mean prediction change", title=f"Position effect: {best_motif}", figsize=(5, 2.6)
    )
    plt.show()

# %% [markdown]
# ## Compare all motif effects
#
# **Library function:** `compare_motif_effects`
# (`regrex.interpretation.marginalization_analysis`)
#
# Creates a horizontal bar chart ranking all tested motifs by absolute mean
# effect — the canonical library visualisation for a marginalization run.
# Bars are coloured red (positive mean effect) or blue (negative).
#
# Read the length of each bar as the motif's net pull on the model's output. On
# random background sequences, all mean effects are small because responses in
# thousands of tracks cancel; the per-track view below separates them.
#
# Pass `output_dir=Path("...")` to save the figure there as
# `motif_effects_comparison.png` instead: the figure is then closed, not shown inline.

# %%
compare_motif_effects(results, top_k=len(MOTIFS))

# %% [markdown]
# ## Inspect raw predictions per track
#
# `run_marginalization_analysis` returns full prediction tensors under
# `predictions_before` and `predictions_after`, both of shape
# `(B, output_bins, num_tracks)`.  The library reports a single scalar
# `mean_effect` aggregated over all tracks; this cell goes one level deeper
# and shows *which* tracks were most affected.
#
# Steps:
# 1. Subtract before from after and average over sequences and bins → shape
#    `(num_tracks,)`.
# 2. Rank by absolute value and take the top 10.
# 3. Plot as a horizontal bar chart with track names from
#    `model.target_names["human"]` (Enformer-specific).
#
# For the CTCF motif, the most affected tracks are CTCF ChIP-seq tracks across cell
# types: the model recognises the inserted site.
#
# For a different model use
# `model.target_names` directly (single-species models return a flat list).

# %%
y_before = results[best_motif]["predictions_before"]  # (B, bins, tracks)
y_after = results[best_motif]["predictions_after"]

# Mean over sequences and bins → per-track activity change
track_delta = (y_after - y_before).mean(dim=(0, 1)).cpu().numpy()  # (num_tracks,)
top_k = 10
top_indices = abs(track_delta).argsort()[-top_k:][::-1]

human_track_names = model.target_names["human"]
fig = plot_signed_bars(
    track_delta[top_indices],
    [human_track_names[i] for i in top_indices],
    horizontal=True,
    value_label="Mean prediction change (after − before)",
    title=f"Top {top_k} tracks affected by {best_motif}",
    figsize=(5, 3.2),
)
plt.show()
