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
# # Enformer attribution against experiment: LDLR saturation mutagenesis
#
# **Part 2 of 2.** [Part 1](../gradient_attribution/) introduces integrated gradients,
# baselines and the completeness residual at a promoter; this page assumes them and
# asks whether the model's explanation matches what experiments measure.
#
# **Question:** which bases does Enformer use to predict activity at the *LDLR*
# promoter, and do its predicted mutation effects agree with experiments?
#
# *LDLR* encodes the low-density lipoprotein receptor; promoter mutations cause
# familial hypercholesterolemia. [Kircher et al. 2019](https://doi.org/10.1038/s41467-019-11526-w)
# measured almost every single-nucleotide substitution of a 318 bp *LDLR* promoter
# fragment with a saturation-mutagenesis massively parallel reporter assay (MPRA) in
# HepG2 liver cells ([data portal](https://kircherlab.bihealth.org/satMutMPRA/)).
# [Karollus et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10045630/) reported a
# Pearson correlation of 0.64 between Enformer and these measurements, with a different
# protocol; that number motivates this example but is not a target.
#
# We explain one prediction, the pretrained Enformer's HepG2 CAGE signal at the *LDLR*
# transcription start site (TSS), with `rr.contributions`:
#
# 1. **Integrated gradients (IG)** shows which bases of the real 196,608 bp genomic
#    input the prediction uses.
# 2. **In-silico mutagenesis (ISM)** predicts every substitution in the 318 bp tested
#    fragment, which we compare with the measured effects.
#
# !!! info "Requirements"
#     One CUDA GPU with about 24 GB of memory, and network access for the Enformer
#     weights and under 1 MB of prepared data, both downloaded automatically. On one
#     NVIDIA L40S the notebook runs in about 4 minutes: IG takes about 1.5 minutes (peak
#     14 GB allocated at `batch_size=1`) and ISM about 2 minutes (peak 23 GB at
#     `ISM_BATCH_SIZE = 8`; lower it on a smaller GPU).
#
#     To run it, download [the notebook](attribution_validation_ldlr.ipynb) and open it in a Jupyter
#     environment where `regrex-bio` is installed, or execute it from a RegRex checkout:
#
#     ```bash
#     uv run --group tutorials python scripts/tutorial_docs.py execute --execution gpu \
#       --name attribution_validation_ldlr --output-dir executed
#     ```

# %% [markdown]
# ## The comparison
#
# The locus, track, bins, variant set and metric were chosen before any prediction was
# compared with the measurements, and are not tuned afterwards.
#
# | Choice | Value |
# |---|---|
# | Input | the 196,608 bp of `hg38` around the *LDLR* TSS (chr19:11,089,463, + strand), the window Karollus et al. used |
# | Track | Enformer human track 5109, FANTOM5 CAGE of HepG2 (`CNhs12328`) |
# | Output bins | 447-449 summed: the TSS bin and one 128 bp bin on each side |
# | Measured effects | Kircher et al. library `LDLR` (the first of two independent libraries), substitutions with at least 10 tags (the paper's threshold) |
# | Predicted effect | log2(alternative / reference) of the summed window prediction, from ISM |
# | Metrics | Pearson correlation over all those variants; Spearman correlation; sign agreement for variants with measured P < 1e-5 |

# %% [markdown]
# ## Setup

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch
import torch
from scipy import stats

import regrex as rr
from regrex.interpretation import load_target_metadata, search_targets
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import seq_to_indices

logger = setup_logger("attribution_validation_ldlr")

TRACK_INDEX = 5109  # FANTOM5 CAGE, HepG2 (CNhs12328)
BINS = (447, 450)  # TSS bin 448 +/- 1, end exclusive
ISM_BATCH_SIZE = 8  # mutants per forward pass; about 23 GB of GPU memory at 8

if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 16e9:
    message = "This tutorial needs a CUDA GPU with at least 16 GB of memory (24 GB at ISM_BATCH_SIZE = 8)."
    logger.error(message)
    raise RuntimeError(message)

# %% [markdown]
# ## Inputs
#
# The *LDLR* sequence and the measured effects of both MPRA libraries are published as
# version 1 of the public bundle `s3://regrex-data/tutorial/attribution/v1/`; its
# [README](https://regrex-data.s3.amazonaws.com/tutorial/attribution/v1/README.md) lists
# the sources, licences and checks. `pooch` downloads each file once, checks its
# SHA-256 and caches it. Preparation checked that every reference allele in
# the variant table equals the GRCh38 base. `enformer_split` records that the input
# window overlaps only Enformer test regions, so the model was not trained on this human
# locus (the mouse *Ldlr* ortholog may be in its mouse data). The MPRA was not used for
# training.

# %%
inputs = pooch.create(
    path=pooch.os_cache("regrex") / "tutorial-attribution-v1",
    base_url="https://regrex-data.s3.amazonaws.com/tutorial/attribution/v1/",
    registry={
        "loci.tsv": "sha256:0532102c841b11e5321874fbb17a0adfd122b8b34e8c58b9b39c0660ed7873ba",
        "ldlr_mpra.tsv": "sha256:67f42d67f95e41009340477f26f50374030aa399733b55f5a7fe3c89fa2ee7e8",
    },
)
ldlr = pd.read_csv(inputs.fetch("loci.tsv"), sep="\t", index_col="name").loc["LDLR"]
sequence = ldlr["sequence"]
tss_input = ldlr["tss"] - ldlr["window_start"]  # input position of the TSS

variants = pd.read_csv(inputs.fetch("ldlr_mpra.tsv"), sep="\t")
variants = variants[variants["tags"] >= 10]
mpra = variants[variants["library"] == "LDLR"].reset_index(drop=True)
fragment = (int(mpra["input_position"].min()), int(mpra["input_position"].max()) + 1)  # input positions
logger.info(f"{len(mpra)} LDLR substitutions with >= 10 tags over input positions {fragment}; TSS at {tss_input:,}")
ldlr.drop("sequence")

# %% [markdown]
# `log2_effect` is the log2 expression effect of the alternative allele relative to the
# reference; `input_position` is the 0-based position in the Enformer input.

# %% [markdown]
# ## Load the model and choose the track
#
# `contributions` runs on the module's current device, so we move Enformer to the GPU.

# %%
model = rr.Model.from_checkpoint("enformer_official")
model.module.to("cuda").eval()
bin_size = model.module.bin_size
output_start = (model.module.input_length - model.module.output_bins * bin_size) // 2  # input position of bin 0

# %% [markdown]
# A substring search is not a safe track choice. `hep` matches liver tissue, hepatic
# stellate cells, other hepatoma lines and HEp-2 cells (a different, HeLa-derived line)
# treated with *Streptococcus*:

# %%
candidates = search_targets(r"^CAGE:.*hep", species="human")
candidates[["index", "identifier", "description"]]

# %% [markdown]
# Track 5109 is the only HepG2 CAGE track. CAGE sequences the 5' capped ends of RNA, so
# its signal in the bins around a TSS measures transcription initiation there; Enformer
# predicts it in the scale of its training targets (FANTOM5 read counts per 128 bp
# bin).

# %%
metadata = load_target_metadata("human").set_index("index")
assert metadata.loc[TRACK_INDEX, "identifier"] == "CNhs12328"
track = model.module.target_names["human"][TRACK_INDEX]
logger.info(f"Track {TRACK_INDEX}: {metadata.loc[TRACK_INDEX, 'description']} -> {track}")

# %% [markdown]
# ## The prediction we explain
#
# One forward pass gives the predicted HepG2 CAGE profile. The shaded window is the
# summed quantity that IG and ISM explain.

# %%
with torch.no_grad():
    output = model.module(torch.from_numpy(seq_to_indices(sequence)).long()[None].to("cuda"))["human"]
profile = output[0, :, TRACK_INDEX].float().cpu().numpy()
reference_window = float(profile[BINS[0] : BINS[1]].sum())
logger.info(f"Predicted HepG2 CAGE, bins {BINS[0]}-{BINS[1] - 1} summed: {reference_window:.1f}")

bin_centres_kb = (output_start + (np.arange(len(profile)) + 0.5) * bin_size - tss_input) / 1e3
fig, axes = plt.subplots(1, 2, figsize=(14, 3), gridspec_kw={"width_ratios": [2, 1]})
for ax, half_width in zip(axes, (57.3, 3.0), strict=True):
    shown = np.abs(bin_centres_kb) <= half_width
    ax.fill_between(bin_centres_kb[shown], profile[shown], step="mid", color="tab:blue")
    window_kb = [(output_start + b * bin_size - tss_input) / 1e3 for b in BINS]
    ax.axvspan(*window_kb, color="tab:orange", alpha=0.3, label="explained window")
    ax.set_xlabel("Distance from LDLR TSS (kb)")
axes[0].set_ylabel("Predicted CAGE")
axes[0].set_title(f"HepG2 CAGE ({metadata.loc[TRACK_INDEX, 'identifier']}), whole output")
axes[1].set_title("+/- 3 kb")
axes[1].legend(loc="upper right")
plt.tight_layout()
plt.show()

# %% [markdown]
# Enformer predicts a single sharp HepG2 CAGE peak at the *LDLR* TSS; the three-bin
# window holds it and its shoulders. The smaller peak about 1.2 kb downstream lies
# outside the window and is not explained.

# %% [markdown]
# ## Integrated gradients
#
# IG integrates the gradient along a straight path from a baseline sequence to the
# input. Each base's score is its share of `f(input) - f(baseline)`: the scores are
# relative to that baseline, so its choice decides what "important" means.
#
# We use 4 **dinucleotide-shuffled** baselines (the default). Each permutes the whole
# 196 kb input while keeping its dinucleotide counts, so input and baseline have the same
# overall CpG frequency and dinucleotide composition. An ordinary shuffle keeps only base
# counts. The shuffle is not local: the promoter's CpGs move into the flanks, so a
# CpG-rich promoter can still be credited for its local CpG content. The scores then
# answer: which bases make this sequence predicted more active than sequences with the
# same overall dinucleotide composition?

# %%
torch.cuda.reset_peak_memory_stats()
started = time.perf_counter()
ig = rr.contributions(
    model,
    sequence,
    tracks=track,
    species="human",
    bins=BINS,
    num_baselines=4,
    num_steps=64,
    batch_size=1,  # Enformer backward activations need one path point at a time
    seed=42,
)
ig_seconds = time.perf_counter() - started
ig_peak_gb = torch.cuda.max_memory_allocated() / 1e9
logger.info(f"IG: {ig_seconds:.0f} s, peak GPU memory {ig_peak_gb:.1f} GB, scores {ig.scores.shape}")

# %% [markdown]
# ### Completeness residual
#
# The observed-base scores should sum to `f(input) - mean f(baseline)`. The residual
# is the difference, in model-output units; relative to the prediction change it shows
# how well 64 steps approximate the integral (a warning is logged above 10%).

# %%
observed_sum = float(ig.observed[0, 0].sum())
residual = float(ig.completeness_residual[0, 0])
prediction_change = observed_sum - residual
relative_residual = abs(residual) / abs(prediction_change)
logger.info(
    f"f(input) - mean f(baseline) = {prediction_change:.1f}; residual {residual:.2f} "
    f"({100 * relative_residual:.1f}% of the change)"
)
assert relative_residual < 0.10, "Integration is inadequate: raise num_steps"

# %% [markdown]
# ### IG logo over the tested fragment
#
# Letters show each observed base's score; positive bases raise the predicted CAGE
# signal. The three 16 bp direct repeats described by
# [Südhof et al. 1987](https://pubmed.ncbi.nlm.nih.gov/3611089/) are shaded: repeats 1 and
# 3 bind Sp1, and repeat 2 contains the sterol regulatory element (SRE-1) bound by SREBP.

# %%
fragment_sequence = sequence[slice(*fragment)]
REPEATS = {"R1": "AAACTCCTCCTCTTGC", "R2 (SRE-1)": "AAAATCACCCCACTGC", "R3": "AAACTCCTCCCCCTGC"}
repeat_starts = {name: fragment_sequence.index(motif) for name, motif in REPEATS.items()}
tss_offset = tss_input - fragment[0]


def mark_fragment(ax: plt.Axes) -> None:
    """Shade the repeats, mark the TSS and label ticks relative to the TSS."""
    for name, start in repeat_starts.items():
        ax.axvspan(start - 0.5, start + len(REPEATS[name]) - 0.5, color="grey", alpha=0.15)
        ax.text(start + len(REPEATS[name]) / 2, 1.0, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom")
    ax.axvline(tss_offset, color="black", linestyle=":", linewidth=1)
    ticks = np.arange(-225, 86, 25)
    ax.set_xticks(ticks + tss_offset, [str(t) for t in ticks])


fig, ax = plt.subplots(figsize=(16, 3.2))
ig.plot(0, track, start=fragment[0], end=fragment[1], ax=ax)
mark_fragment(ax)
ax.set_title(f"IG, HepG2 CAGE at the LDLR TSS (residual {100 * relative_residual:.1f}%)", pad=18)
ax.set_xlabel("Position relative to the LDLR TSS (bp); dotted line: TSS")
plt.tight_layout()
plt.show()

# %% [markdown]
# How much of the explained change comes from the tested fragment, rather than from the
# rest of the 196 kb input?

# %%
per_position = ig.observed[0, 0].sum(axis=-1)
fragment_share = float(per_position[slice(*fragment)].sum()) / observed_sum
logger.info(f"The 318 bp fragment carries {100 * fragment_share:.0f}% of the summed IG scores")

# %% [markdown]
# The 1.1% residual means the scores add up to the prediction change at 64 steps; it
# checks only that total, since errors at individual bases could cancel. About half of
# the prediction change is credited to the 318 bp fragment and the rest to the
# surrounding 196 kb. Within the fragment, the largest positive scores fall on the
# C-rich cores of repeats 1 and 3, a block between -20 and the TSS, and the first 60 bp
# of the transcript; repeat 2 (SRE-1) scores near zero or below.

# %% [markdown]
# ## In-silico mutagenesis of the tested fragment
#
# ISM predicts every substitution directly: 318 positions x 3 alternatives = 954
# forward passes, restricted to the fragment with `positions=`. Its `scores` are
# mean-centred over the four bases at each position, so the raw prediction change of a
# substitution is `score[alt] - score[ref]` (the reference base's own change is zero).
# An IG score is not a substitution effect: it credits the observed base relative to a
# shuffled background and says nothing about which alternative base would do what.
#
# ISM reads every requested track from the same forward passes, so we also request a
# HepG2 DNase track (accessibility rather than initiation) for an optional check at the
# end; it costs almost nothing and leaves the CAGE scores (track 0) unchanged. Enformer
# has three HepG2 DNase tracks, one per ENCODE experiment. We take track 27 (ENCODE file
# `ENCFF136DBS`, experiment `ENCSR000EJV`), the first in Enformer's track order; the
# other two were not compared.

# %%
search_targets(r"^DNASE:HepG2$", species="human")[["index", "identifier", "description"]]

# %%
dnase_index = 27
assert metadata.loc[dnase_index, "identifier"] == "ENCFF136DBS"
dnase_track = model.module.target_names["human"][dnase_index]

torch.cuda.reset_peak_memory_stats()
started = time.perf_counter()
ism = rr.contributions(
    model,
    sequence,
    tracks=[track, dnase_track],
    species="human",
    bins=BINS,
    method="ism",
    positions=fragment,
    batch_size=ISM_BATCH_SIZE,
)
ism_seconds = time.perf_counter() - started
ism_peak_gb = torch.cuda.max_memory_allocated() / 1e9
logger.info(f"ISM: {ism_seconds:.0f} s, peak GPU memory {ism_peak_gb:.1f} GB")

# %% [markdown]
# Each measured variant's predicted effect is the log2 ratio of the summed window with
# and without the substitution:

# %%
BASE_INDEX = {base: i for i, base in enumerate("ACGT")}
positions = mpra["input_position"].to_numpy()
alt_base, ref_base = mpra["alt"].map(BASE_INDEX).to_numpy(), mpra["ref"].map(BASE_INDEX).to_numpy()
references = output[0, BINS[0] : BINS[1], [TRACK_INDEX, dnase_index]].sum(dim=0).float().cpu().numpy()
changes = ism.scores[0][:, positions, alt_base] - ism.scores[0][:, positions, ref_base]  # (tracks, variants)
predicted = np.log2((references[:, None] + changes) / references[:, None])
mpra["predicted_log2"] = predicted[0]
strongest = int(np.argmax(np.abs(changes[0])))
logger.info(
    f"Largest predicted change: {mpra.loc[strongest, 'ref']}>{mpra.loc[strongest, 'alt']} at "
    f"{positions[strongest] - tss_input:+d} bp, {changes[0, strongest]:+.2f} of {reference_window:.1f}"
)

# %% [markdown]
# ## Predicted versus measured effects
#
# Both effects are log2 fold changes of the alternative relative to the reference
# allele: reporter expression for the MPRA, the summed CAGE window for Enformer.
# First along the fragment, as the mean over the three substitutions at each position:

# %%
by_position = mpra.groupby("input_position")[["log2_effect", "predicted_log2"]].mean()
offsets = by_position.index.to_numpy() - fragment[0]
fig, axes = plt.subplots(2, 1, figsize=(16, 5), sharex=True)
for ax, column, label, colour in zip(
    axes,
    ("predicted_log2", "log2_effect"),
    ("Enformer ISM\n(predicted log2)", "MPRA\n(measured log2)"),
    ("tab:blue", "tab:green"),
    strict=True,
):
    ax.bar(offsets, by_position[column], width=1.0, color=colour)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel(label)
    mark_fragment(ax)
axes[0].set_xlim(-0.5, len(fragment_sequence) - 0.5)
axes[-1].set_xlabel("Position relative to the LDLR TSS (bp); mean effect of the three substitutions")
plt.tight_layout()
plt.show()

# %% [markdown]
# Both see repeats 1 and 3 as required, with the strongest effects in repeat 3.
# The reporter also depends strongly on repeat 2 (SRE-1) and on a block from about
# -155 to -125, where Enformer predicts almost nothing. Downstream of the TSS, Enformer
# predicts effects of both signs that the reporter does not show. Note the scales:
# measured effects reach -2.8 log2, predicted ones -0.6.

# %% [markdown]
# Then variant by variant. The second library, `LDLR.2`, measured the same variants
# independently; its agreement with the first is the best a perfect predictor of the
# reporter could expect to reach.

# %%
measured = mpra["log2_effect"].to_numpy()
significant = (mpra["p_value"] < 1e-5).to_numpy()


def agreement(effects: np.ndarray) -> dict[str, float]:
    """Return the agreement of predicted log2 *effects* with the measured ones."""
    return {
        "Pearson r": stats.pearsonr(effects, measured).statistic,
        "Spearman rho": stats.spearmanr(effects, measured).statistic,
        "sign agreement, P < 1e-5": float((np.sign(effects) == np.sign(measured))[significant].mean()),
    }


replicate = variants[variants["library"] == "LDLR.2"].merge(mpra, on=["position", "alt"], suffixes=("_2", ""))
replicate_r = stats.pearsonr(replicate["log2_effect_2"], replicate["log2_effect"]).statistic
pearson = agreement(predicted[0])["Pearson r"]
logger.info(
    f"n = {len(mpra)} variants ({significant.sum()} with P < 1e-5); "
    f"library LDLR vs LDLR.2: Pearson r = {replicate_r:.3f} (n = {len(replicate)})"
)
pd.DataFrame({"HepG2 CAGE (track 5109)": agreement(predicted[0])}).T.round(3)

# %%
fig, ax = plt.subplots(figsize=(6, 5.5))
for subset, colour, size, label in ((~significant, "grey", 8, "P >= 1e-5"), (significant, "tab:red", 12, "P < 1e-5")):
    ax.scatter(measured[subset], mpra["predicted_log2"][subset], s=size, color=colour, alpha=0.6, label=label)
ax.axhline(0, color="black", linewidth=0.5)
ax.axvline(0, color="black", linewidth=0.5)
ax.set_xlabel("Measured effect, MPRA log2(alt / ref)")
ax.set_ylabel("Predicted effect, Enformer log2(alt / ref)")
ax.set_title(f"LDLR promoter substitutions, n = {len(mpra)}, Pearson r = {pearson:.2f}")
ax.legend(loc="upper left", fontsize=8, title="measured")
plt.tight_layout()
plt.show()

# %% [markdown]
# The Pearson correlation of about 0.47 comes mostly from the strongest loss-of-function
# variants in repeat 3, at the lower left, which Enformer ranks correctly. The Spearman
# correlation is much lower (about 0.2): most substitutions change neither prediction
# nor measurement much, and their ranks are mostly noise. Only about 59% of the
# measured-significant variants get the right sign, while the two MPRA libraries agree
# at r = 0.97, so the gap is not measurement noise.
#
# This is lower than the 0.64 of Karollus et al. Their protocol differed: they centred
# the input and the output window on each variant, averaged over neighbouring bins,
# strands and shifts, and matched HepG2 tracks by substring. We did not try to reproduce
# their number.

# %% [markdown]
# ### Where they disagree
#
# Measured-significant substitutions whose predicted effect has the opposite sign, the
# largest measured effects first. They fall in repeat 2 (SRE-1, -75 to -60) and the
# upstream block near -140: strong losses in the reporter, slight gains in Enformer.

# %%
mpra["from_tss"] = mpra["input_position"] - tss_input
columns = ["from_tss", "ref", "alt", "log2_effect", "p_value", "predicted_log2"]
mpra.loc[significant & (np.sign(mpra["predicted_log2"]) != np.sign(mpra["log2_effect"]))].sort_values(
    "log2_effect", key=np.abs, ascending=False
)[columns].head(10).round(3)

# %% [markdown]
# And the largest predicted effects, with what the MPRA measured. All lie in repeat 3
# and are among the strongest measured losses: the direction is right, the size about
# five times too small.

# %%
mpra.sort_values("predicted_log2", key=np.abs, ascending=False)[columns].head(10).round(3)

# %% [markdown]
# ### Optional: another track from the same ISM pass
#
# This check was added after the result above was known, so it is post hoc. Karollus
# et al. found Enformer's CAGE predictions miscalibrated between loci, while DNase
# predictions, used as a proxy for activity, scaled more consistently. The ISM pass
# above already predicted the HepG2 DNase track, so comparing it costs nothing more:

# %%
pd.DataFrame(
    {
        "HepG2 CAGE (track 5109), chosen first": agreement(predicted[0]),
        f"HepG2 DNase (track {dnase_index}), added after": agreement(predicted[1]),
    }
).T.round(3)

# %% [markdown]
# The DNase track agrees better with the reporter: Pearson r = 0.63 and 74% sign
# agreement. It still falls well short of the replicate agreement of 0.97. DNase
# measures accessibility, not transcription initiation, so this says the predicted
# accessibility changes track the reporter better than the predicted initiation changes
# at this locus. The value is near the 0.64 of Karollus et al., but with a different
# protocol and a track chosen after seeing the CAGE result, so it does not reproduce
# their result.

# %% [markdown]
# ## Why a reporter assay and Enformer can disagree
#
# | | MPRA (Kircher et al.) | Enformer prediction |
# |---|---|---|
# | DNA | the 318 bp fragment on an episomal plasmid (modified pGL4.11) | 196,608 bp of the native chromosome |
# | Context | no native chromatin or distal elements; the fragment's first 85 bp of 5' UTR followed by a luciferase reporter | native chromatin, distal elements, the *LDLR* gene, and the antisense *LDLR-AS1* starting about 200 bp downstream |
# | Readout | reporter RNA/DNA tag ratio after transient transfection | CAGE 5' ends summed over 384 bp around the TSS |
# | Effect | linear-model coefficient, log2 fold change | log2 fold change of one track for the forward-strand input, without averaging over shifted or reverse-complemented inputs |
#
# A mutation that changes chromatin state, which TSS is used within the window, or the
# transcribed sequence can therefore score differently in the two.

# %% [markdown]
# ## What this shows
#
# - Enformer's HepG2 CAGE prediction at *LDLR* uses the core promoter: repeats 1 and 3,
#   the region just upstream of the TSS and the start of the transcript.
# - Its substitution effects agree with the reporter for the strongest repeat 3 losses,
#   but it misses SRE-1 and the upstream block near -140, and underestimates effect
#   sizes. Overall r is about 0.47 for CAGE, against 0.97 between the two MPRA
#   libraries; the post-hoc DNase track reaches 0.63.
# - The IG residual says the explanation adds up to the model's own prediction; whether
#   that prediction matches the reporter is a question about the model, answered here
#   with ISM, not about the explanation.
# - The locus is in Enformer's test regions, so this is a held-out sequence, but one
#   locus, one track and one window; it does not measure Enformer's accuracy in general.

# %% [markdown]
# ## Runtime

# %%
logger.info(f"IG {ig_seconds:.0f} s (peak {ig_peak_gb:.1f} GB); ISM {ism_seconds:.0f} s (peak {ism_peak_gb:.1f} GB)")

# %% [markdown]
# ## Loading a finetuned checkpoint
#
# A finetuned checkpoint loads the same way, and the attribution calls do not change:
#
# ```python
# finetuned = rr.Model.from_checkpoint("runs/my_run/best.ckpt")
# finetuned.module.to("cuda")
# scores = rr.contributions(finetuned, sequence, tracks="my_track", bins=BINS)
# ```
