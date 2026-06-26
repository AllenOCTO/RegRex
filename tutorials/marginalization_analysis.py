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
# # Motif marginalization analysis
#
# This tutorial demonstrates the high-level marginalization utilities in
# `enhancerdesigner.interpretation.marginalization_analysis`, using the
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
# 4. Records the mean and max prediction change across all sequences and tracks.
#
# Because it only requires forward passes (no gradients), it works with any
# `BaseModel` — including non-differentiable wrappers.
#
# ## Library functions used in this tutorial
#
# | Function | Source | Type |
# |---|---|---|
# | `run_marginalization_analysis` | `enhancerdesigner.interpretation` | **Library** |
# | `compare_motif_effects` | `enhancerdesigner.interpretation` | **Library** |
# | `generate_synthetic_sequence` | `enhancerdesigner.data` | **Library** |
# | `SequenceData` | `enhancerdesigner.data` | **Library** |
# | Position effect bar chart | This notebook | Ad-hoc matplotlib |
# | Per-track delta bar chart | This notebook | Ad-hoc matplotlib |

# %% [markdown]
# ## Setup

# %%
import matplotlib.pyplot as plt
import torch

from enhancerdesigner.data import SequenceData, generate_synthetic_sequence
from enhancerdesigner.interpretation import compare_motif_effects, run_marginalization_analysis
from enhancerdesigner.models.enformer import EnformerWrapper
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger("marginalization_tutorial")

# %% [markdown]
# ## Configuration
#
# - `DEVICE` — automatically selects GPU if available; Enformer inference is
#   ~10× faster on GPU than CPU.
# - `BATCH_SIZE` — number of (sequence, motif-substituted) pairs per forward
#   pass.  32 fits comfortably in GPU memory for Enformer.
# - `RANDOM_SEED` — ensures the synthetic sequences are reproducible.

# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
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
raw_seqs = [
    generate_synthetic_sequence(INPUT_LENGTH, random_seed=RANDOM_SEED + i)
    for i in range(N_SEQUENCES)
]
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
# Motifs must contain only unambiguous ACGT bases — **no IUPAC ambiguity
# codes** (S, W, N, etc.).  `generate_synthetic_sequence` and the underlying
# `tangermeme.substitute()` both require concrete bases.
#
# Choose consensus sequences for the motifs you want to test.  The examples
# below cover four TF families commonly studied in enhancer biology:
# GATA, E-box/MYC, AP-1, CTCF, and OCT.

# %%
MOTIFS = [
    "GATAAG",   # GATA family
    "CACGTG",   # E-box / MYC
    "TGACTCA",  # AP-1 / TRE (T replaced ambiguous S=C/G)
    "CCACAATG", # CTCF core (N replaced with A)
    "AGATAA",   # GATA extended
    "ATGCAAAT", # OCT motif core
]

# %% [markdown]
# ## Run marginalization analysis
#
# **Library function:** `run_marginalization_analysis`
# (`enhancerdesigner.interpretation.marginalization_analysis`)
#
# For each motif the function:
# 1. Substitutes the motif at `position = input_length // 2` in every sequence.
# 2. Runs a batched forward pass on both the original and substituted sequences.
# 3. Computes `mean_effect = mean(|after − before|)` and
#    `max_effect = max(|after − before|)` aggregated over all sequences,
#    bins, and tracks.
#
# The returned dict is keyed by motif string.  Each value contains:
# - `mean_effect` — scalar, mean absolute prediction change
# - `max_effect` — scalar, maximum absolute prediction change
# - `predictions_before` — tensor `(B, output_bins, num_tracks)`
# - `predictions_after`  — tensor `(B, output_bins, num_tracks)`
#
# `species="human"` selects Enformer's human output head; omit for
# single-species models.
# Set `output_dir` to a `Path` to also save per-motif plots and a text summary.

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
    logger.info(
        f"{motif:12s}  mean_effect={data['mean_effect']:+.6f}  "
        f"max_effect={data['max_effect']:.6f}"
    )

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
# Enformer is position-sensitive: its 896 output bins each correspond to a
# 128 bp genomic window, and the model's attention layers down-weight signal
# from the flanks relative to the centre.  A motif near position 0.5 (centre)
# typically has a larger effect than one at 0.15 or 0.85.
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
        {"name": "left_flank",  "fraction": 0.15},
        {"name": "left_mid",    "fraction": 0.30},
        {"name": "center",      "fraction": 0.50},
        {"name": "right_mid",   "fraction": 0.70},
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
# **Ad-hoc tutorial plot — not a library function.**
# This is plain matplotlib code written for this notebook to visualise the
# `position_effects` dict returned by `run_marginalization_analysis`.  There is
# no `plot_position_effects` function in `enhancerdesigner.interpretation`.
#
# Bars above zero (green) mean the motif increases predicted activity at that
# position; bars below zero (red) mean it decreases it.

# %%
if pos_effects:
    names = list(pos_effects.keys())
    effects = [pos_effects[n]["mean_effect"] for n in names]

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["forestgreen" if e > 0 else "crimson" for e in effects]
    ax.bar(names, effects, color=colors, alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Mean prediction change")
    ax.set_title(f"Position effect: {best_motif}")
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## Compare all motif effects
#
# **Library function:** `compare_motif_effects`
# (`enhancerdesigner.interpretation.marginalization_analysis`)
#
# Creates a horizontal bar chart ranking all tested motifs by absolute mean
# effect — the canonical library visualisation for a marginalization run.
# Bars are coloured green (positive mean effect) or red (negative).
#
# Pass `output_dir=Path("...")` to save the figure to disk in addition to
# displaying it inline.

# %%
compare_motif_effects(results, top_k=len(MOTIFS))

# %% [markdown]
# ## Inspect raw predictions per track
#
# **Ad-hoc tutorial plot — not a library function.**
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
# This is optional diagnostic code; for a different model use
# `model.target_names` directly (single-species models return a flat list).

# %%
y_before = results[best_motif]["predictions_before"]  # (B, bins, tracks)
y_after = results[best_motif]["predictions_after"]

# Mean over sequences and bins → per-track activity change
track_delta = (y_after - y_before).mean(dim=(0, 1)).cpu().numpy()   # (num_tracks,)
top_k = 10
top_indices = abs(track_delta).argsort()[-top_k:][::-1]

fig, ax = plt.subplots(figsize=(10, 4))
colors = ["forestgreen" if d > 0 else "crimson" for d in track_delta[top_indices]]
human_track_names = model.target_names["human"]
ax.barh(range(top_k), track_delta[top_indices], color=colors, alpha=0.8)
ax.set_yticks(range(top_k))
ax.set_yticklabels([human_track_names[i] for i in top_indices], fontsize=9)
ax.axvline(0, color="black", linewidth=0.5)
ax.set_xlabel("Mean prediction change (after − before)")
ax.set_title(f"Top {top_k} tracks affected by {best_motif}")
plt.tight_layout()
plt.show()

logger.info("Tutorial complete.")
