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
# # How context fill affects signal prediction
#
# A design shorter than a model's `input_length` must be filled out to the full
# window before the model can run. This tutorial compares how different **fill
# strategies** change the predicted signal for the *same* insert, using a
# pretrained model from the model zoo (`enformer-pretrained`).
#
# See [`regrex.utils.fill_strategies`](../regrex/utils/fill_strategies.py) and
# the [inference guide](../docs/guides/inference.md#filling-short-sequences-at-inference).

# %% [markdown]
# ## Setup

# %%
import matplotlib.pyplot as plt
import numpy as np
import torch

from regrex.models import load_model
from regrex.utils.fill_strategies import FillConfig
from regrex.utils.logger import setup_logger

logger = setup_logger("inference_fill_strategies")

# %% [markdown]
# ## Configuration

# %%
DESIGN_LENGTH = 2048  # bp of "real" insert (< model.input_length)
TRACKS = [4675, 5110, 4799]  # a few Enformer human tracks to inspect
SPECIES = "human"
SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Fill strategies that need only the design itself (genomic / quiet_locus also
# exist but need a FASTA — see the end of this tutorial).
STRATEGIES = ["pad_token", "N", "random", "dinucleotide_shuffle"]

# %% [markdown]
# ## Load a model from the zoo
#
# Any `BaseModel` works — swap in `borzoi-pretrained` or a checkpoint model.

# %%
model = load_model("enformer-pretrained", device=DEVICE)
model.eval()
logger.info(f"input_length={model.input_length}, bin_size={model.bin_size}, output_bins={model.output_bins}")

# %% [markdown]
# ## Build a short design
#
# `predict_on_design` expects channels-first one-hot `(B, 4, design_length)`.
# Here we use one random insert; in practice this is your enhancer/CRE of interest.

# %%
torch.manual_seed(SEED)
idx = torch.randint(0, 4, (1, DESIGN_LENGTH))
design = torch.nn.functional.one_hot(idx, num_classes=4).float().permute(0, 2, 1).to(DEVICE)  # (1, 4, L)

# %% [markdown]
# ## Predict under each fill strategy
#
# For each strategy we fill the flanks, run the model, and mean-pool the bins of
# the insert region (`include_fill_in_signal` defaults to insert-only). The
# `content_mask` marks which input positions are the insert.

# %%
signals = {}
for strategy in STRATEGIES:
    fill = FillConfig(strategy=strategy, placement="center", seed=SEED)
    with torch.no_grad():
        y, content_mask = model.predict_on_design(
            design,
            reduce="mean",
            target_tracks=TRACKS,
            species=SPECIES,
            fill=fill,
            return_content_mask=True,
        )
    signals[strategy] = y.squeeze(0).cpu().numpy()  # (n_tracks,)
    logger.info(f"{strategy}: insert = {int(content_mask.sum(dim=1)[0])} bp of {model.input_length} bp window")

# %% [markdown]
# ## Compare strategies
#
# Same insert, different flanks: the predicted signal shifts with how the
# context is filled.

# %%
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(TRACKS))
width = 0.8 / len(STRATEGIES)
for i, strategy in enumerate(STRATEGIES):
    ax.bar(x + i * width, signals[strategy], width, label=strategy)
ax.set_xticks(x + width * (len(STRATEGIES) - 1) / 2)
ax.set_xticklabels([f"track {t}" for t in TRACKS])
ax.set_ylabel("predicted signal (insert mean)")
ax.set_title(f"Fill-strategy effect on a {DESIGN_LENGTH} bp insert")
ax.legend(title="fill")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Reproducibility
#
# Stochastic strategies (`random`, `dinucleotide_shuffle`) are seeded, so a fixed
# seed reproduces the fill exactly; a different seed gives a different context.

# %%
with torch.no_grad():
    a = model.predict_on_design(design, reduce="mean", target_tracks=TRACKS, species=SPECIES,
                                fill=FillConfig(strategy="random", seed=SEED))
    b = model.predict_on_design(design, reduce="mean", target_tracks=TRACKS, species=SPECIES,
                                fill=FillConfig(strategy="random", seed=SEED))
    c = model.predict_on_design(design, reduce="mean", target_tracks=TRACKS, species=SPECIES,
                                fill=FillConfig(strategy="random", seed=SEED + 1))
assert torch.equal(a, b), "same seed must reproduce"
logger.info(f"same seed identical: {torch.equal(a, b)}; different seed differs: {not torch.equal(a, c)}")

# %% [markdown]
# ## Endogenous context: `genomic` and `quiet_locus`
#
# `genomic` extends each design with its own real up/downstream genome (per
# sequence); `quiet_locus` samples flanks from a silent background region. Both
# need a FASTA. Point `GENOME` at your reference and set the design's coordinates:
#
# ```python
# fill = FillConfig(
#     strategy="genomic",
#     strategy_kwargs={"genome": GENOME, "chrom": "chr1", "start": 1_000_000,
#                      "end": 1_000_000 + DESIGN_LENGTH},
# )
# y = model.predict_on_design(design, reduce="mean", target_tracks=TRACKS, fill=fill)
# ```
#
# To compare the spread across background loci, run `quiet_locus` once per locus
# (vary `start` or `seed`) and compare the predictions.

# %% [markdown]
# ## Generation experiments
#
# Ledidi keeps fill fixed within one optimization run by default, so changes in its
# objective come from insert edits rather than a moving background. To measure context
# sensitivity, run the same design objective several times with different fill seeds or
# quiet loci, then compare the optimized sequences and their predictions across runs.
