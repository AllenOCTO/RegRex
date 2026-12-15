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
# # Variant effects against experiment: LDLR promoter substitutions
#
# !!! tip "TL;DR"
#     ```python
#     variants = VariantData.from_sequences(reference_windows, alternate_windows, table)
#     effects = rr.score_variants(model, variants, tracks=track, species="human", bins=(447, 450), batch_size=2)
#     predicted = effects.log2_fold_change()
#     ```
#
# **Question:** do Enformer's predicted effects of real single-base substitutions in
# the *LDLR* promoter agree with the effects an experiment measured?
#
# [Predicting the effect of a single-base variant](../variant_effect_prediction/)
# introduces `rr.score_variants` on synthetic DNA. This page uses it on measured
# variants. [Kircher et al. 2019](https://doi.org/10.1038/s41467-019-11526-w) measured
# almost every substitution in a 318 bp *LDLR* promoter fragment with a
# saturation-mutagenesis massively parallel reporter assay (MPRA) in HepG2 liver cells.
# We score those 945 substitutions with the pretrained Enformer and compare.
#
# **Expected result.** The predictions agree with the reporter for the strongest
# loss-of-function variants and not for most others: Pearson r is about 0.47 and
# Spearman rho about 0.2, against 0.97 between two independent MPRA libraries. The
# page then changes two scoring options and shows what each does to that agreement.
#
# **Requirements.** One CUDA GPU with at least 16 GB of memory, about 3 GB of host
# memory for the variant windows, and network access for the Enformer weights and under
# 1 MB of prepared data, both downloaded automatically. On one NVIDIA A100 (40 GB) the
# notebook runs in about 10 minutes: the first two scoring calls take about 105 seconds
# each and the reverse-complement call about 280 seconds, at a peak of 23 GB of GPU
# memory with `BATCH_SIZE = 4`. On a GPU with less than 30 GB the setup cell lowers
# `BATCH_SIZE` to 2, which reduces memory and does not change the scores.
#
# To run it, download [the notebook](variant_effect_ldlr.ipynb) and open it in a
# Jupyter environment where `regrex-bio[notebooks]` is installed (the `notebooks` extra
# provides `pooch` for the downloads), or execute it from a RegRex checkout:
#
# ```bash
# uv run --group tutorials --extra notebooks python scripts/tutorial_docs.py execute --execution gpu \
#   --name variant_effect_ldlr --output-dir executed
# ```

# %% [markdown]
# ## The comparison
#
# The locus, track, bins, variant set and metrics are those of
# [Attribution against experiment](../attribution_validation_ldlr/), which chose them
# before comparing any prediction with the measurements. That page predicts the same
# substitutions by in-silico mutagenesis; this one scores them as a variant table.
#
# | Choice | Value |
# |---|---|
# | Input | the 196,608 bp of `hg38` around the *LDLR* transcription start site (TSS; chr19:11,089,463, + strand) |
# | Track | Enformer human track 5109, FANTOM5 CAGE of HepG2 (`CNhs12328`) |
# | Output bins | 447-449 summed: the TSS bin and one 128 bp bin on each side |
# | Measured effects | Kircher et al. library `LDLR`, substitutions with at least 10 tags (the paper's threshold) |
# | Predicted effect | log2(alternative / reference) of the summed window prediction |
# | Metrics | Pearson and Spearman correlation over all variants; sign agreement for variants with measured P < 1e-5 |

# %% [markdown]
# ## Setup
#
# The inputs are version 2 of the public bundle
# `s3://regrex-data/tutorial/attribution/v2/`; its
# [README](https://regrex-data.s3.amazonaws.com/tutorial/attribution/v2/README.md) lists
# the sources, licences and the checks made while preparing them. `pooch` downloads each
# file once, checks its SHA-256 and caches it.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch
import torch
from scipy import stats

import regrex as rr
from regrex.data.inputs.variant_data import VariantData
from regrex.interpretation import load_target_metadata
from regrex.interpretation.variant_effects import variant_bin_windows
from regrex.plotting import PUBLICATION_RC, SIGNAL_COLORS, mark_position, plot_measured_predicted, plot_signed_bars
from regrex.utils.logger import setup_logger

logger = setup_logger("variant_effect_ldlr")
plt.style.use(PUBLICATION_RC)  # the shared publication style for figures composed in this notebook

TRACK_INDEX = 5109  # FANTOM5 CAGE, HepG2 (CNhs12328)
BINS = (447, 450)  # TSS bin 448 +/- 1, end exclusive

gpu_memory = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0
if gpu_memory < 16e9:
    message = "This tutorial needs a CUDA GPU with at least 16 GB of memory."
    logger.error(message)
    raise RuntimeError(message)
# Variants per forward pass; each pass holds 2 * BATCH_SIZE windows. 4 peaks at about 23 GB.
BATCH_SIZE = 4 if gpu_memory >= 30e9 else 2

# %% jupyter={"source_hidden": true}
inputs = pooch.create(
    path=pooch.os_cache("regrex") / "tutorial-attribution-v2",
    base_url="https://regrex-data.s3.amazonaws.com/tutorial/attribution/v2/",
    registry={
        "loci.tsv": "sha256:81b0af43fd65a28ee9fca2872a605fcfab705ac0509e10f3ba52f5b3462b5e4e",
        "ldlr_mpra.tsv": "sha256:67f42d67f95e41009340477f26f50374030aa399733b55f5a7fe3c89fa2ee7e8",
    },
)

# %% [markdown]
# ## The measured variants
#
# `log2_effect` is the log2 expression effect of the alternative allele relative to the
# reference; `input_position` is the 0-based position in the Enformer input. Preparation
# checked that every reference allele equals the GRCh38 base. The input window overlaps
# only Enformer test regions, so the model was not trained on this human locus, and the
# MPRA was not used for training.

# %%
ldlr = pd.read_csv(inputs.fetch("loci.tsv"), sep="\t", index_col="name").loc["LDLR"]
sequence = ldlr["sequence"]
tss_input = ldlr["tss"] - ldlr["window_start"]  # input position of the TSS

measurements = pd.read_csv(inputs.fetch("ldlr_mpra.tsv"), sep="\t")
measurements = measurements[measurements["tags"] >= 10]
mpra = measurements[measurements["library"] == "LDLR"].reset_index(drop=True)
logger.info(f"{len(mpra)} LDLR substitutions with at least 10 tags")
mpra.head()

# %% [markdown]
# ## From a table to paired windows
#
# `score_variants` compares a reference window with an alternative window per variant.
# A VCF and a genome FASTA give those windows through `VariantData.from_vcf`; here the
# reference window is already in the bundle, so we write each alternative window
# ourselves and need no genome download. `VariantData.from_sequences` pairs them and
# keeps the table as the variants' metadata.
#
# Every variant keeps the *LDLR* TSS at the centre of its window, as in the comparison
# above. `VariantData.from_vcf` centres each window on its variant instead.

# %%
alternate_windows = [
    sequence[:position] + alt + sequence[position + 1 :]
    for position, alt in zip(mpra["input_position"], mpra["alt"], strict=True)
]
variants = VariantData.from_sequences([sequence] * len(mpra), alternate_windows, mpra)
assert (variants.variant_offsets() == mpra["input_position"].to_numpy()).all()
logger.info(f"{len(variants)} paired windows of {variants.input_length:,} bp")

# %% [markdown]
# ## Score the variants
#
# `score_variants` runs on the module's current device, so we move Enformer to the GPU.
# All 945 variants share one reference window, so the model predicts 946 sequences
# instead of 1,890. Each forward pass holds up to `2 * BATCH_SIZE` sequences.

# %%
model = rr.Model.from_checkpoint("enformer_official")
model.module.to("cuda").eval()

metadata = load_target_metadata("human").set_index("index")
assert metadata.loc[TRACK_INDEX, "identifier"] == "CNhs12328"
track = model.module.target_names["human"][TRACK_INDEX]

effects = rr.score_variants(model, variants, tracks=track, species="human", bins=BINS, batch_size=BATCH_SIZE)
logger.info(f"Reference prediction, bins {BINS[0]}-{BINS[1] - 1} summed: {effects.reference[0, 0]:.1f}")

# %% [markdown]
# `effects.delta` is the difference of the two predictions and
# `effects.log2_fold_change()` their ratio. The reporter measured a log2 fold change, so
# we compare ratios. A ratio needs positive predictions, which a CAGE track gives.

# %%
mpra["predicted_log2"] = effects.log2_fold_change()[:, 0]
mpra["from_tss"] = mpra["input_position"] - tss_input
columns = ["from_tss", "ref", "alt", "log2_effect", "p_value", "predicted_log2"]
mpra.sort_values("predicted_log2", key=np.abs, ascending=False)[columns].head(10).round(3)

# %% [markdown]
# These are the ten largest predicted effects, with what the MPRA measured.

# %% [markdown]
# ## Predicted versus measured effects
#
# First along the fragment, as the mean over the three substitutions at each position:

# %%
by_position = mpra.groupby("from_tss")[["log2_effect", "predicted_log2"]].mean()
fig, axes = plt.subplots(2, 1, figsize=(14, 4), sharex=True)
for ax, column, label, colour in zip(
    axes,
    ("predicted_log2", "log2_effect"),
    ("Enformer\n(predicted log2)", "MPRA\n(measured log2)"),
    (SIGNAL_COLORS["predicted"], SIGNAL_COLORS["observed"]),
    strict=True,
):
    plot_signed_bars(
        by_position[column].to_numpy(), x=by_position.index.to_numpy(), color=colour, value_label=label, ax=ax
    )
    mark_position(ax, 0)
axes[-1].set_xlabel("Position relative to the LDLR TSS (bp); mean effect of the three substitutions")
plt.tight_layout()
plt.show()

# %% [markdown]
# Both show a strong loss around -55 to -48, where the largest predicted effects lie. The
# reporter also loses activity in blocks near -140, -100 and -70 that Enformer predicts
# weakly or not at all, and Enformer predicts effects of both signs downstream of the TSS
# that the reporter does not show.
#
# Then variant by variant. The second library, `LDLR.2`, measured the same variants
# independently; their agreement is a reproducibility benchmark for the reporter.

# %%
measured = mpra["log2_effect"].to_numpy()
significant = (mpra["p_value"] < 1e-5).to_numpy()


def agreement(predicted: np.ndarray) -> dict[str, float]:
    """Return the agreement of *predicted* log2 effects with the measured ones."""
    return {
        "Pearson r": stats.pearsonr(predicted, measured).statistic,
        "Spearman rho": stats.spearmanr(predicted, measured).statistic,
        "sign agreement, P < 1e-5": float((np.sign(predicted) == np.sign(measured))[significant].mean()),
    }


replicate = measurements[measurements["library"] == "LDLR.2"].merge(mpra, on=["position", "alt"], suffixes=("_2", ""))
replicate_r = stats.pearsonr(replicate["log2_effect_2"], replicate["log2_effect"]).statistic
logger.info(
    f"n = {len(mpra)} variants ({significant.sum()} with P < 1e-5); "
    f"library LDLR vs LDLR.2: Pearson r = {replicate_r:.3f} (n = {len(replicate)})"
)

fig = plot_measured_predicted(
    measured,
    mpra["predicted_log2"].to_numpy(),
    identity=False,  # reporter and CAGE log2 effects are on different scales
    zero_lines=True,
    highlight=significant,
    highlight_label="P < 1e-5",
    base_label="P >= 1e-5",
    xlabel="Measured effect, MPRA log2(alt / ref)",
    ylabel="Predicted effect, Enformer log2(alt / ref)",
    title="LDLR promoter substitutions",
    figsize=(4.0, 3.8),
)
plt.show()

# %%
baseline = agreement(mpra["predicted_log2"].to_numpy())
pd.DataFrame({"HepG2 CAGE, bins 447-449": baseline}).T.round(3)

# %% [markdown]
# The Pearson correlation of about 0.47 comes mostly from the strongest loss-of-function
# variants, at the lower left, which Enformer ranks correctly. The Spearman correlation
# is much lower (about 0.2): most substitutions change neither prediction nor measurement
# much, and their ranks are mostly noise. About 59% of the measured-significant variants
# get the right sign, while the two MPRA libraries agree at r = 0.97. Replicate
# variability alone does not explain the gap. The scales differ too: measured effects
# reach -2.8 log2, predicted ones -0.6.
#
# These are the numbers the [attribution page](../attribution_validation_ldlr/) obtains
# by in-silico mutagenesis: scoring a variant table and mutating a sequence in place are
# two routes to the same predictions. That page shows where along the promoter the two
# disagree and why a reporter assay and Enformer can differ.

# %% [markdown]
# ## Change an option and compare
#
# Two scoring options change what is compared. The all-bin call predicts the 946
# sequences again; the both-strands call predicts each sequence twice. This is the
# slow part of the page.
#
# | Option | What it changes |
# |---|---|
# | `bins` | which output bins are summed; omitted, all 896 bins (114,688 bp) are summed |
# | `average_reverse_complement` | also predicts the reverse complement of every window and averages the two |
#
# **All output bins.** Without `bins`, the prediction is the sum over the whole output,
# so signal far from the promoter enters both alleles.

# %%
everywhere = rr.score_variants(model, variants, tracks=track, species="human", batch_size=BATCH_SIZE)
logger.info(
    f"Reference prediction: {everywhere.reference[0, 0]:.1f} over all bins, "
    f"{effects.reference[0, 0]:.1f} over bins {BINS[0]}-{BINS[1] - 1}"
)

# %% [markdown]
# **Both strands.** Enformer is not strand-symmetric: a sequence and its reverse
# complement get different predictions. Averaging the two removes that arbitrary choice.
# The track is averaged as it is, which suits a CAGE track that pools both strands.

# %%
both_strands = rr.score_variants(
    model,
    variants,
    tracks=track,
    species="human",
    bins=BINS,
    batch_size=BATCH_SIZE,
    average_reverse_complement=True,
)

# %%
options = {
    "bins 447-449 (the comparison above)": effects,
    "all output bins": everywhere,
    "bins 447-449, both strands": both_strands,
}
comparison = pd.DataFrame({name: agreement(result.log2_fold_change()[:, 0]) for name, result in options.items()}).T
comparison["largest |predicted log2|"] = [np.abs(result.log2_fold_change()).max() for result in options.values()]
comparison.round(3)

# %% [markdown]
# - **All output bins** leaves the correlations about where they were (Pearson 0.46) but
#   halves the predicted effect sizes: the largest drops from 0.59 to 0.28 log2. The
#   promoter window holds 333 of the 863 summed units, so the same change in the
#   numerator is divided by a denominator more than twice as large. A fold change over
#   the whole output understates a local effect; choose the bins the question is about.
# - **Both strands** changes little here: Pearson 0.48 against 0.47, sign agreement 62%
#   against 59%. The differences are a few variants out of 945, so read them as no clear
#   change at this locus, at twice the compute.
#
# Neither option closes the gap to the reporter. The disagreement is in what the model
# predicts for these variants, not in how the predictions are summarised.

# %% [markdown]
# ### Variants at many loci
#
# Here every variant shares one window with the TSS at its centre, so a fixed `bins`
# range fits them all. Variants loaded from a VCF each get their own window, centred on
# the variant, and a fixed range would point at a different place for each. For those,
# `variant_flank_bins=1` sums the bin that holds each variant and one bin on each side.
# The bins it would use for the *LDLR* variants show the difference: they follow each
# variant, so they are not the TSS window for variants in the other bins.

# %%
windows = variant_bin_windows(model.module, variants, flank_bins=1)  # (variants, 2), end exclusive
pd.DataFrame(windows, columns=["first_bin", "end_bin"]).value_counts().sort_index().rename("variants").to_frame()

# %% [markdown]
# ## What this shows
#
# - `rr.score_variants` scores a table of measured substitutions directly:
#   `VariantData.from_sequences` pairs the windows, `bins` chooses what is summed and
#   `log2_fold_change()` puts the predictions on the reporter's scale.
# - Enformer's HepG2 CAGE predictions agree with the *LDLR* reporter for the strongest
#   losses and not beyond them: Pearson r about 0.47, Spearman about 0.2, against 0.97
#   between the two MPRA libraries.
# - Summing all output bins halves the predicted effect sizes; averaging both strands
#   changes little at this locus.
# - This is one held-out locus, one track and one window. It does not measure
#   Enformer's accuracy in general, and the predictions are not measured effects.

# %% [markdown]
# ## Checks
#
# These fail if the behaviour shown above regresses.

# %%
assert len(mpra) == 945, "the variant set changed"
for name, result in options.items():
    assert np.isfinite(result.log2_fold_change()).all(), f"{name}: a predicted effect is not finite"
assert baseline["Pearson r"] > 0.3, f"unexpectedly low agreement: Pearson r = {baseline['Pearson r']:.3f}"
assert replicate_r > 0.9, "the two MPRA libraries should agree closely"
assert np.abs(everywhere.log2_fold_change()).max() < np.abs(effects.log2_fold_change()).max(), (
    "summing all bins should shrink the largest predicted effect"
)
np.testing.assert_allclose(effects.delta, effects.alternate - effects.reference, rtol=1e-5)

# %% [markdown]
# ## From a VCF
#
# With a VCF and a genome FASTA the same call needs no window building, and reports the
# records it could not score:
#
# ```python
# effects = rr.score_variants(
#     model, "variants.vcf.gz", fasta="hg38.fa", tracks=track, species="human",
#     variant_flank_bins=1, batch_size=2,
# )
# effects.skipped  # for example {"not_a_snp": 12, "reference_mismatch": 3}
# ```
