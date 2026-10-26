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
# # Contribution scores with `regrex.contributions`
#
# Which bases in a DNA sequence drive a model's prediction? This tutorial explains
# the **pretrained Enformer** prediction for one track on a fully **synthetic
# sequence** (no genome files) with three methods behind one call,
# `rr.contributions`:
#
# 1. **Saliency**: the input gradient, fastest.
# 2. **Integrated gradients (IG)**: gradients averaged along paths from shuffled
#    baselines to the input; the default.
# 3. **In-silico mutagenesis (ISM)**: substitute each base and measure the change in
#    prediction. It needs no gradients, so we run it on a short window.
#
# The result is a `Contributions` record. Its `scores` have shape
# `(N, C, L, 4)`: sequences x tracks x positions x bases.

# %% [markdown]
# ## Setup

# %%
import matplotlib.pyplot as plt
import torch

import regrex as rr
from regrex.data import generate_synthetic_sequence
from regrex.interpretation import get_target_info, load_target_metadata, search_targets
from regrex.utils.logger import setup_logger

logger = setup_logger("gradient_attribution")

# %% [markdown]
# ## Configuration

# %%
RANDOM_SEED = 42
SPECIES = "human"
# Output bins (128 bp each) whose summed prediction we explain; (447, 449) is the
# 256 bp at the centre of Enformer's output.
BINS = (447, 449)
# Embedded motifs, as {motif: start position in the 196,608 bp input}.
MOTIFS = {"GATAAG": [98_260], "CACGTG": [98_340]}  # GATA family; E-box / MYC
# Short window of input positions for ISM (150 bp = 450 mutants).
ISM_WINDOW = (98_230, 98_380)
NUM_BASELINES = 4  # IG baselines; use more for publication-quality scores
NUM_STEPS = 64  # IG path intervals; raise it if the residual warning below appears

# %% [markdown]
# ## Load model
#
# `Model.from_checkpoint` loads the pretrained Enformer (196,608 bp input, 5,313
# human tracks). `contributions` runs on the module's current device, so we move it
# to the GPU first. Any other `BaseModel` works without changing the attribution code.

# %%
model = rr.Model.from_checkpoint("enformer_official")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model.module.to(DEVICE).eval()
INPUT_LENGTH = model.module.input_length
logger.info(f"Loaded pretrained Enformer on {DEVICE} (input_length={INPUT_LENGTH:,})")

# %% [markdown]
# ## Choose a track
#
# Tracks are chosen by name (or index). The metadata helpers `search_targets` and
# `get_target_info` find Enformer tracks by keyword; the track name used by
# `contributions` is the entry of `model.module.target_names` at that index.

# %%
k562_dnase = search_targets("DNASE:K562", species=SPECIES)
logger.info(f"Found {len(k562_dnase)} K562 DNase tracks")
TRACK_INDEX = int(k562_dnase["index"].iloc[0])
logger.info(
    f"Track {TRACK_INDEX}: {get_target_info(TRACK_INDEX, species=SPECIES, metadata=load_target_metadata(SPECIES))['description']}"
)
TRACK = model.module.target_names[SPECIES][TRACK_INDEX]
logger.info(f"Track name for contributions: {TRACK}")

# %% [markdown]
# ## Create a synthetic sequence with embedded motifs
#
# We embed a GATA-family site and an E-box a few bases apart at the centre of the
# input window as landmarks. The sequence is random apart from the motifs and the
# model was not trained on it, so the motifs need not dominate the scores; the
# tutorial compares how the methods agree with each other.

# %%
sequence = generate_synthetic_sequence(INPUT_LENGTH, motifs=MOTIFS, random_seed=RANDOM_SEED)
logger.info(f"Created a synthetic sequence of {len(sequence):,} bp")

# %% [markdown]
# ## Quick start: integrated gradients
#
# One call explains one track at the chosen output bins. The logo below shows the
# score of each position's observed base for a 200 bp window around the motifs.

# %%
ig = rr.contributions(
    model,
    [sequence],
    tracks=TRACK,
    species=SPECIES,
    bins=BINS,
    num_baselines=NUM_BASELINES,
    num_steps=NUM_STEPS,
    batch_size=1,  # Enformer backward activations need one path point at a time
    seed=RANDOM_SEED,
)
logger.info(f"IG scores shape: {ig.scores.shape}")
PLOT_START, PLOT_END = 98_200, 98_400
fig = ig.plot(0, TRACK, start=PLOT_START, end=PLOT_END)
fig.set_size_inches(14, 3)
plt.show()

# %% [markdown]
# `scores` hold a *hypothetical* score for every base at every position: the
# estimated effect of having that base there. `observed` keeps only the score of the
# base that is actually in the sequence, which is what a logo draws.
#
# For IG, `completeness_residual` checks the integration. The observed scores should
# sum to `f(input) - mean f(baseline)` (the prediction change from baseline to
# input); the residual is the shortfall, in model-output units. If it is large
# relative to that change (a warning is logged when the median exceeds 10%), raise
# `num_steps`. Fewer steps are cheaper but leave a larger residual.

# %%
observed_total = float(ig.observed[0, 0].sum())
logger.info(f"Sum of observed scores: {observed_total:.4f}")
logger.info(f"Completeness residual: {float(ig.completeness_residual[0, 0]):.4f}")

# %% [markdown]
# ## Saliency
#
# `method="saliency"` returns the input gradient: how the prediction changes with a
# small change of each base. It takes a single backward pass, so it is orders of
# magnitude faster than IG, but it only reflects the local slope at the sequence, so
# it can be noisy. `observed` is gradient x input.

# %%
saliency = rr.contributions(model, [sequence], tracks=TRACK, species=SPECIES, bins=BINS, method="saliency")
logger.info(f"Saliency scores shape: {saliency.scores.shape}")

# %% [markdown]
# ## In-silico mutagenesis on a window
#
# ISM over the whole 196,608 bp input would need about 590,000 forward passes, so we
# mutate only `positions=ISM_WINDOW`, 150 bp around the motifs (450 mutants). Scores
# outside the window are zero. ISM scores are prediction changes, mean-centred over
# the four bases.

# %%
ism = rr.contributions(
    model,
    [sequence],
    tracks=TRACK,
    species=SPECIES,
    bins=BINS,
    method="ism",
    positions=ISM_WINDOW,
    batch_size=8,
)
logger.info(f"ISM scores shape: {ism.scores.shape}")

# %% [markdown]
# ## Compare methods on the ISM window
#
# All three logos cover the same 150 bp ISM window; the embedded motifs are shaded.
# Scores of different methods have different units, so compare the shapes, not the heights.

# %%
fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
for ax, (name, result) in zip(axes, [("Saliency", saliency), ("Integrated gradients", ig), ("ISM", ism)], strict=True):
    result.plot(0, TRACK, start=ISM_WINDOW[0], end=ISM_WINDOW[1], ax=ax)
    ax.set_title(name)
    ax.set_xlabel("")
    for motif, (start,) in MOTIFS.items():
        ax.axvspan(start - ISM_WINDOW[0], start - ISM_WINDOW[0] + len(motif), color="grey", alpha=0.15)
axes[-1].set_xlabel("Position in window (bp); shaded: embedded motifs")
plt.tight_layout()
plt.show()

# %% [markdown]
# Compare the methods quantitatively with the Pearson correlation of observed
# scores across the window.

# %%
start, end = ISM_WINDOW
window_scores = {
    name: result.observed[0, 0, start:end].sum(axis=-1)
    for name, result in [("saliency", saliency), ("ig", ig), ("ism", ism)]
}
for name in ("saliency", "ig"):
    r = float(
        torch.corrcoef(torch.stack([torch.from_numpy(window_scores[name]), torch.from_numpy(window_scores["ism"])]))[
            0, 1
        ]
    )
    logger.info(f"Pearson r (observed scores) {name} vs ISM over the window: {r:.3f}")

# %% [markdown]
# ## Loading a finetuned checkpoint
#
# A checkpoint saved by finetuning loads the same way, and the architecture comes
# from the checkpoint:
#
# ```python
# finetuned = rr.Model.from_checkpoint("/path/to/checkpoint.ckpt")
# finetuned.module.to(DEVICE)
# scores = rr.contributions(finetuned, [sequence], tracks="my_track")
# ```

logger.info("Tutorial complete.")
