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
# baselines and the completeness residual on two promoters; this page assumes them and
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
# The pre-registered comparison comes first. Sensitivity checks added after it, with
# other tracks and a reverse-complemented input, follow in a separate, labelled section.
#
# !!! info "Requirements"
#     One GPU with about 24 GB of memory, and network access for the Enformer weights
#     and about 4 MB of public data. On one NVIDIA L40S (46 GB) the notebook runs in
#     about 7 minutes: IG takes about 1.5 minutes (peak 14 GB allocated at
#     `batch_size=1`) and each of the two ISM passes about 2 minutes (peak 23 GB at
#     `batch_size=8`; lower it on a smaller GPU).

# %% [markdown]
# ## Protocol, fixed before any comparison
#
# The locus, track, bins, variant set and metric were chosen before any prediction was
# compared with the measurements, and are not tuned afterwards.
#
# | Choice | Value |
# |---|---|
# | Assembly and sequence | GRCh38 (UCSC `hg38`), chr19:10,991,095-11,187,702, the 196,608 bp Enformer input with the *LDLR* TSS at its centre |
# | Tested fragment | chr19:11,089,231-11,089,548 (318 bp, + strand), TSS-relative -232 to +85 |
# | TSS | chr19:11,089,463, RefSeq NM_000527.5, + strand |
# | Track | Enformer human track 5109, FANTOM5 CAGE of HepG2, library `CNhs12328` |
# | Output bins | 447-449 summed: the TSS bin and one 128 bp bin on each side (384 bp) |
# | Measured effects | Kircher et al. library `LDLR` (the first of two independent libraries), single-nucleotide variants with at least 10 tags (the paper's threshold) |
# | Predicted effect | log2(alternative / reference) of the summed window prediction, from ISM |
# | Primary metric | Pearson correlation over all those variants |
# | Secondary | Spearman correlation; sign agreement for variants with measured P < 1e-5; the correlation between the two libraries (replicate agreement) |
#
# Coordinates in the table are 1-based and inclusive, as in the portal; code uses
# 0-based half-open intervals.

# %% [markdown]
# ## Setup

# %%
import hashlib
import io
import json
import time
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

import regrex as rr
from regrex.interpretation import load_target_metadata, search_targets
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import seq_to_indices

logger = setup_logger("attribution_validation_ldlr")

# %% [markdown]
# ## Configuration

# %%
RANDOM_SEED = 42
SPECIES = "human"
CACHE_DIR = Path.home() / ".cache" / "regrex" / "tutorials" / "ldlr"

# Enformer input window, 0-based half-open GRCh38 coordinates.
CHROM = "chr19"
WINDOW_START = 10_991_094
INPUT_LENGTH = 196_608
TSS = 11_089_462  # 0-based position of the LDLR TSS (1-based 11,089,463)
FRAGMENT = (11_089_230, 11_089_548)  # tested promoter fragment (1-based 11,089,231-11,089,548)
SEQUENCE_SHA256 = "2736cd85407eda45a336df80248565689f80c8a4a82a114f7ce8a7226d328792"

TRACK_INDEX = 5109  # FANTOM5 CAGE, HepG2 (CNhs12328)
BINS = (447, 450)  # TSS bin 448 +/- 1, end exclusive
NUM_BASELINES = 4
NUM_STEPS = 64

MIN_TAGS = 10  # Kircher et al. analysis threshold
SIGNIFICANCE = 1e-5  # Kircher et al. significance level

# Kircher et al. variant table, pinned to release v0.1.18 of the portal repository.
MPRA_URL = (
    "https://raw.githubusercontent.com/kircherlab/MPRA_SaturationMutagenesis/"
    "beb4e110664699b95713825d29e4ed2d6fa18069/data/elements.tsv.gz"
)
MPRA_SHA256 = "fec2eed91fe27af3aae07ebce2eca65e9bad4bb6abba5d8c27f478887dd7b134"
SEQUENCE_URL = (
    f"https://api.genome.ucsc.edu/getData/sequence?genome=hg38;chrom={CHROM};"
    f"start={WINDOW_START};end={WINDOW_START + INPUT_LENGTH}"
)
# Basenji2/Enformer human train/valid/test regions.
SPLIT_URL = "https://storage.googleapis.com/basenji_barnyard2/sequences_human.bed"
SPLIT_SHA256 = "42a81b3240ad9e7868053101f166b71f1da8db6c757abb8bb407b9d7cb2024c2"

# %% [markdown]
# ## Inputs
#
# | Input | Source | Version and checksum |
# |---|---|---|
# | Reference sequence | [UCSC REST API](https://api.genome.ucsc.edu/), `hg38` (GRCh38 primary assembly) | SHA-256 of the upper-case 196,608 bp sequence below |
# | MPRA variant effects | [kircherlab/MPRA_SaturationMutagenesis](https://github.com/kircherlab/MPRA_SaturationMutagenesis) `data/elements.tsv.gz`, the table the portal serves | tag `v0.1.18`, commit `beb4e110`, file SHA-256 `fec2eed9...b7134` |
# | Enformer training split | [`sequences_human.bed`](https://storage.googleapis.com/basenji_barnyard2/sequences_human.bed), Basenji2/Enformer regions | file SHA-256 `42a81b32...24c2` (object generation of 2022-10-31) |
# | Enformer weights | `enformer_official` checkpoint alias | downloaded by `Model.from_checkpoint` |
#
# Both files are cached under `~/.cache/regrex/tutorials/ldlr` and re-verified on every
# run. Cite Kircher et al. 2019 when using the MPRA data, as the portal's data-usage
# note asks.


# %%
def cached_bytes(url: str, name: str, sha256: str, extract=None) -> bytes:
    """Return the payload at *url*, cached as *name*, after checking its SHA-256."""
    path = CACHE_DIR / name
    if not path.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 (fixed HTTPS URL)
            payload = response.read()
        path.write_bytes(payload if extract is None else extract(payload))
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != sha256:
        msg = f"{path} has SHA-256 {digest}, expected {sha256}; delete it and rerun, or check whether {url} changed."
        logger.error(msg)
        raise ValueError(msg)
    return payload


sequence = cached_bytes(
    SEQUENCE_URL,
    "hg38_chr19_10991094_11187702.txt",
    SEQUENCE_SHA256,
    extract=lambda payload: json.loads(payload)["dna"].upper().encode(),
).decode()
mpra_path = CACHE_DIR / "kircher2019_elements.tsv.gz"
cached_bytes(MPRA_URL, mpra_path.name, MPRA_SHA256)
logger.info(f"Sequence {CHROM}:{WINDOW_START:,}-{WINDOW_START + len(sequence):,}: {len(sequence):,} bp")

# %% [markdown]
# ### Check the variant table against the genome
#
# The table has one row per variant; `Pos` is 1-based on GRCh38, and `Coefficient` is
# the log2 expression effect of the alternative allele relative to the reference. We
# keep library `LDLR`, substitutions only (ISM makes substitutions, not deletions) with
# at least `MIN_TAGS` tags. Every reference allele must equal the + strand genome base,
# which confirms the coordinate convention and the strand.

# %%
table = pd.read_csv(mpra_path, sep="\t", dtype={"Chrom": str})
grch38 = table[
    table["Element"].isin(["LDLR", "LDLR.2"]) & (table["Release"] == "GRCh38") & table["Alt"].isin(list("ACGT"))
].copy()
grch38["index"] = grch38["Pos"].astype(int) - 1 - WINDOW_START  # position in the Enformer input
grch38["genome_ref"] = [sequence[i] for i in grch38["index"]]
libraries = {name: grch38[grch38["Element"] == name] for name in ("LDLR", "LDLR.2")}
for name, library in libraries.items():
    if not (library["Ref"] == library["genome_ref"]).all():
        msg = f"Library {name}: reference alleles differ from GRCh38; check the coordinate convention."
        logger.error(msg)
        raise ValueError(msg)
mpra = libraries["LDLR"][libraries["LDLR"]["Barcodes"] >= MIN_TAGS].reset_index(drop=True)
FRAGMENT_INPUT = (FRAGMENT[0] - WINDOW_START, FRAGMENT[1] - WINDOW_START)
TSS_INPUT = TSS - WINDOW_START
assert (mpra["index"].min(), mpra["index"].max() + 1) == FRAGMENT_INPUT
logger.info(
    f"{len(mpra)} of {len(libraries['LDLR'])} LDLR substitutions have >= {MIN_TAGS} tags; "
    f"all {len(grch38)} reference alleles of both libraries match GRCh38"
)
logger.info(f"Fragment = input positions {FRAGMENT_INPUT}; TSS at input position {TSS_INPUT:,}")

# %% [markdown]
# ### Is the locus held out?
#
# Enformer was trained on 131,072 bp human regions, each assigned to train, validation
# or test. These regions overlap the input window (0-based coordinates):

# %%
split = pd.read_csv(
    io.BytesIO(cached_bytes(SPLIT_URL, "sequences_human.bed", SPLIT_SHA256)),
    sep="\t",
    names=["chrom", "start", "end", "split"],
)
on_chrom = split[split["chrom"] == CHROM]
window_regions = on_chrom[(on_chrom["start"] < WINDOW_START + INPUT_LENGTH) & (on_chrom["end"] > WINDOW_START)]
assert set(window_regions["split"]) == {"test"}, "The input window overlaps training or validation regions"
window_regions.assign(
    contains_fragment=(window_regions["start"] <= FRAGMENT[0]) & (window_regions["end"] >= FRAGMENT[1])
).reset_index(drop=True)

# %% [markdown]
# The fragment lies in a test region, and every region overlapping the input window is a
# test region, so Enformer was not trained on this human locus. The mouse *Ldlr*
# ortholog may still be in the jointly trained mouse data. The MPRA was not used for
# training.

# %% [markdown]
# ## Load the model and choose the track
#
# `contributions` runs on the module's current device, so we move Enformer to the GPU.

# %%
model = rr.Model.from_checkpoint("enformer_official")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model.module.to(DEVICE).eval()
assert model.module.input_length == INPUT_LENGTH
BIN_SIZE = model.module.bin_size
OUTPUT_START = (INPUT_LENGTH - model.module.output_bins * BIN_SIZE) // 2  # input position of output bin 0
logger.info(
    f"Enformer on {DEVICE}: {model.module.output_bins} bins of {BIN_SIZE} bp from input position {OUTPUT_START:,}"
)

# %% [markdown]
# A substring search is not a safe track choice. `hep` matches liver tissue, hepatic
# stellate cells, other hepatoma lines and HEp-2 cells (a different, HeLa-derived line)
# treated with *Streptococcus*:

# %%
candidates = search_targets(r"^CAGE:.*hep", species=SPECIES)
candidates[["index", "identifier", "description"]]

# %% [markdown]
# Track 5109 is the only HepG2 CAGE track. CAGE sequences the 5' capped ends of RNA, so
# its signal in the bins around a TSS measures transcription initiation there; Enformer
# predicts it in the scale of its training targets (FANTOM5 read counts per 128 bp
# bin). A HepG2 DNase track would measure chromatin accessibility instead, a proxy at
# best for promoter activity.

# %%
metadata = load_target_metadata(SPECIES).set_index("index")
assert metadata.loc[TRACK_INDEX, "identifier"] == "CNhs12328"
TRACK = model.module.target_names[SPECIES][TRACK_INDEX]
logger.info(f"Track {TRACK_INDEX}: {metadata.loc[TRACK_INDEX, 'description']} -> {TRACK}")
assert OUTPUT_START + BINS[0] * BIN_SIZE <= TSS_INPUT < OUTPUT_START + BINS[1] * BIN_SIZE

# %% [markdown]
# ## The prediction we explain
#
# One forward pass gives the predicted HepG2 CAGE profile. The shaded window is the
# summed quantity that IG and ISM explain.

# %%
x = torch.from_numpy(seq_to_indices(sequence)).long()[None].to(DEVICE)
with torch.no_grad():
    output = model.module(x)
profile = (output[SPECIES] if isinstance(output, dict) else output)[0, :, TRACK_INDEX].float().cpu().numpy()
reference_window = float(profile[BINS[0] : BINS[1]].sum())
logger.info(f"Predicted HepG2 CAGE, bins {BINS[0]}-{BINS[1] - 1} summed: {reference_window:.1f}")

bin_centres_kb = (WINDOW_START + OUTPUT_START + (np.arange(len(profile)) + 0.5) * BIN_SIZE - TSS) / 1e3
fig, axes = plt.subplots(1, 2, figsize=(14, 3), gridspec_kw={"width_ratios": [2, 1]})
for ax, half_width in zip(axes, (57.3, 3.0), strict=True):
    shown = np.abs(bin_centres_kb) <= half_width
    ax.fill_between(bin_centres_kb[shown], profile[shown], step="mid", color="tab:blue")
    window_kb = [(WINDOW_START + OUTPUT_START + b * BIN_SIZE - TSS) / 1e3 for b in BINS]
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
if DEVICE == "cuda":
    torch.cuda.reset_peak_memory_stats()
started = time.perf_counter()
ig = rr.contributions(
    model,
    sequence,
    tracks=TRACK,
    species=SPECIES,
    bins=BINS,
    num_baselines=NUM_BASELINES,
    num_steps=NUM_STEPS,
    batch_size=1,  # Enformer backward activations need one path point at a time
    seed=RANDOM_SEED,
)
ig_seconds = time.perf_counter() - started
ig_peak_gb = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else float("nan")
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
assert relative_residual < 0.10, "Integration is inadequate: raise NUM_STEPS"

# %% [markdown]
# ### IG logo over the tested fragment
#
# Letters show each observed base's score; positive bases raise the predicted CAGE
# signal. The three 16 bp direct repeats described by
# [Südhof et al. 1987](https://pubmed.ncbi.nlm.nih.gov/3611089/) are shaded: repeats 1 and
# 3 bind Sp1, and repeat 2 contains the sterol regulatory element (SRE-1) bound by SREBP.

# %%
fragment_sequence = sequence[slice(*FRAGMENT_INPUT)]
REPEATS = {"R1": "AAACTCCTCCTCTTGC", "R2 (SRE-1)": "AAAATCACCCCACTGC", "R3": "AAACTCCTCCCCCTGC"}
repeat_starts = {name: fragment_sequence.index(motif) for name, motif in REPEATS.items()}
tss_offset = TSS_INPUT - FRAGMENT_INPUT[0]


def mark_fragment(ax: plt.Axes) -> None:
    """Shade the repeats, mark the TSS and label ticks relative to the TSS."""
    for name, start in repeat_starts.items():
        ax.axvspan(start - 0.5, start + len(REPEATS[name]) - 0.5, color="grey", alpha=0.15)
        ax.text(start + len(REPEATS[name]) / 2, 1.0, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom")
    ax.axvline(tss_offset, color="black", linestyle=":", linewidth=1)
    ticks = np.arange(-225, 86, 25)
    ax.set_xticks(ticks + tss_offset, [str(t) for t in ticks])


fig, ax = plt.subplots(figsize=(16, 3.2))
ig.plot(0, TRACK, start=FRAGMENT_INPUT[0], end=FRAGMENT_INPUT[1], ax=ax)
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
fragment_share = float(per_position[slice(*FRAGMENT_INPUT)].sum()) / observed_sum
logger.info(f"The 318 bp fragment carries {100 * fragment_share:.0f}% of the summed IG scores")

# %% [markdown]
# The 1.1% residual means the scores add up to the prediction change at 64 steps. It
# checks only that total: errors at individual bases could cancel, so the per-base
# comparison with ISM below is the check on positions. About half of the prediction change is credited to the 318 bp fragment
# and the rest to the surrounding 196 kb. Within the fragment, the largest positive
# scores fall on the C-rich cores of repeats 1 and 3, a block between -20 and the TSS,
# and the first 60 bp of the transcript; repeat 2 (SRE-1) scores near zero or below.

# %% [markdown]
# ## In-silico mutagenesis of the tested fragment
#
# ISM predicts every substitution directly: 318 positions x 3 alternatives = 954
# forward passes, restricted to the fragment with `positions=`. Its `scores` are
# mean-centred over the four bases at each position, so the raw prediction change of a
# substitution is `score[alt] - score[ref]` (the reference base's own change is zero).
#
# An IG score is not a substitution effect: it credits the observed base relative to a
# shuffled background and says nothing about which alternative base would do what.
#
# The call also explains the three HepG2 DNase tracks, which only the sensitivity checks
# at the end of the page use.
# ISM reads every requested track from the same forward passes, so the extra tracks
# cost almost nothing and leave the CAGE scores (track 0) unchanged.

# %%
DNASE_INDICES = search_targets(r"^DNASE:HepG2$", species=SPECIES)["index"].tolist()
assert DNASE_INDICES == [27, 91, 234]
ISM_TRACKS = [TRACK, *(model.module.target_names[SPECIES][i] for i in DNASE_INDICES)]

if DEVICE == "cuda":
    torch.cuda.reset_peak_memory_stats()
started = time.perf_counter()
ism = rr.contributions(
    model,
    sequence,
    tracks=ISM_TRACKS,
    species=SPECIES,
    bins=BINS,
    method="ism",
    positions=FRAGMENT_INPUT,
    batch_size=8,
)
ism_seconds = time.perf_counter() - started
ism_peak_gb = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else float("nan")
logger.info(f"ISM: {ism_seconds:.0f} s, peak GPU memory {ism_peak_gb:.1f} GB")

# %% [markdown]
# Recover each measured variant's predicted change, and check one against a direct
# prediction of the mutant sequence.

# %%
BASE_INDEX = {base: i for i, base in enumerate("ACGT")}
alt_base = mpra["Alt"].map(BASE_INDEX).to_numpy()
ref_base = mpra["Ref"].map(BASE_INDEX).to_numpy()
positions = mpra["index"].to_numpy()
delta = ism.scores[0, 0, positions, alt_base] - ism.scores[0, 0, positions, ref_base]
mpra["predicted_log2"] = np.log2((reference_window + delta) / reference_window)

strongest = int(np.argmax(np.abs(delta)))
mutant = sequence[: positions[strongest]] + mpra.loc[strongest, "Alt"] + sequence[positions[strongest] + 1 :]
with torch.no_grad():
    mutant_output = model.module(torch.from_numpy(seq_to_indices(mutant)).long()[None].to(DEVICE))
mutant_window = (mutant_output[SPECIES] if isinstance(mutant_output, dict) else mutant_output)[
    0, BINS[0] : BINS[1], TRACK_INDEX
].sum()
torch.testing.assert_close(
    mutant_window.float().cpu(), torch.tensor(reference_window + delta[strongest]), rtol=1e-3, atol=1e-2
)
logger.info(
    f"Largest predicted change: {mpra.loc[strongest, 'Ref']}>{mpra.loc[strongest, 'Alt']} at "
    f"{positions[strongest] - TSS_INPUT:+d} bp, {delta[strongest]:+.2f} (direct prediction agrees)"
)

# %% [markdown]
# ### IG and ISM agree on which positions matter?
#
# ISM's observed-base score is minus the mean change over the four bases, comparable in
# sign with an IG observed-base score: positive where mutating the base lowers the
# prediction.

# %%
ig_fragment = ig.observed[0, 0, slice(*FRAGMENT_INPUT)].sum(axis=-1)
ism_fragment = ism.observed[0, 0, slice(*FRAGMENT_INPUT)].sum(axis=-1)
ig_ism_r = stats.pearsonr(ig_fragment, ism_fragment).statistic
logger.info(f"IG vs ISM observed-base scores over the fragment: Pearson r = {ig_ism_r:.2f} (n = 318 positions)")

# %% [markdown]
# The two methods broadly agree (r about 0.65). They need not match: IG compares the
# sequence with shuffled backgrounds along a path, ISM changes one base at a time.

# %% [markdown]
# ## Predicted versus measured effects
#
# Both effects are log2 fold changes of the alternative relative to the reference
# allele: reporter expression for the MPRA, the summed CAGE window for Enformer.
# First along the fragment, as the mean over the three substitutions at each position:

# %%
by_position = mpra.groupby("index")[["Coefficient", "predicted_log2"]].mean()
offsets = by_position.index.to_numpy() - FRAGMENT_INPUT[0]
fig, axes = plt.subplots(2, 1, figsize=(16, 5), sharex=True)
for ax, column, label, colour in zip(
    axes,
    ("predicted_log2", "Coefficient"),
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
# Then variant by variant, with the pre-registered metrics:

# %%
significant = mpra["pValue"] < SIGNIFICANCE
pearson = stats.pearsonr(mpra["predicted_log2"], mpra["Coefficient"]).statistic
spearman = stats.spearmanr(mpra["predicted_log2"], mpra["Coefficient"]).statistic
sign_agreement = float((np.sign(mpra["predicted_log2"]) == np.sign(mpra["Coefficient"]))[significant].mean())
replicate = libraries["LDLR.2"][libraries["LDLR.2"]["Barcodes"] >= MIN_TAGS].merge(
    mpra, on=["Pos", "Alt"], suffixes=("_2", "")
)
replicate_r = stats.pearsonr(replicate["Coefficient_2"], replicate["Coefficient"]).statistic
summary = pd.DataFrame(
    {
        "value": [pearson, spearman, sign_agreement, replicate_r],
        "n": [len(mpra), len(mpra), int(significant.sum()), len(replicate)],
    },
    index=[
        "Pearson r, predicted vs measured",
        "Spearman rho, predicted vs measured",
        f"sign agreement, measured P < {SIGNIFICANCE:g}",
        "Pearson r, library LDLR vs LDLR.2 (replicate agreement)",
    ],
)
summary.round(3)

# %%
fig, ax = plt.subplots(figsize=(6, 5.5))
ax.scatter(
    mpra.loc[~significant, "Coefficient"],
    mpra.loc[~significant, "predicted_log2"],
    s=8,
    color="grey",
    alpha=0.5,
    label=f"measured P >= {SIGNIFICANCE:g}",
)
ax.scatter(
    mpra.loc[significant, "Coefficient"],
    mpra.loc[significant, "predicted_log2"],
    s=12,
    color="tab:red",
    label=f"measured P < {SIGNIFICANCE:g}",
)
ax.axhline(0, color="black", linewidth=0.5)
ax.axvline(0, color="black", linewidth=0.5)
ax.set_xlabel("Measured effect, MPRA log2(alt / ref)")
ax.set_ylabel("Predicted effect, Enformer log2(alt / ref)")
ax.set_title(f"LDLR promoter substitutions, n = {len(mpra)}\nPearson r = {pearson:.2f}, Spearman rho = {spearman:.2f}")
ax.legend(loc="upper left", fontsize=8)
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
mpra["position"] = mpra["index"] - TSS_INPUT
columns = ["position", "Ref", "Alt", "Coefficient", "pValue", "predicted_log2"]
mpra.loc[significant & (np.sign(mpra["predicted_log2"]) != np.sign(mpra["Coefficient"]))].sort_values(
    "Coefficient", key=np.abs, ascending=False
)[columns].head(10).round(3)

# %% [markdown]
# And the largest predicted effects, with what the MPRA measured. All lie in repeat 3
# and are among the strongest measured losses: the direction is right, the size about
# five times too small.

# %%
mpra.sort_values("predicted_log2", key=np.abs, ascending=False)[columns].head(10).round(3)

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
# transcribed sequence can therefore score differently in the two. The
# library-to-library correlation in the summary table is the agreement a perfect
# predictor of the reporter could reach.

# %% [markdown]
# ## What the pilot shows
#
# - Enformer's HepG2 CAGE prediction at *LDLR* uses the core promoter: repeats 1 and 3,
#   the region just upstream of the TSS and the start of the transcript. IG and ISM
#   agree on this.
# - Its substitution effects agree with the reporter for the strongest repeat 3 losses,
#   but it misses SRE-1 and the upstream block near -140, and underestimates effect
#   sizes. Overall r is about 0.47. The two libraries agree at r = 0.97; if both carry
#   equal, independent noise, a predictor of the true effects would reach about
#   sqrt(0.97) = 0.99 against one library.
# - The locus is in Enformer's test regions, so this is a held-out sequence, but one
#   locus, one track and one window; it does not measure Enformer's accuracy in general.

# %% [markdown]
# ## Sensitivity checks (added after the pre-registered result)
#
# !!! warning "Not part of the protocol"
#     These checks were chosen after the result above was known. They show how much the
#     agreement depends on two analysis choices; they do not replace the pre-registered
#     numbers.
#
# Both checks are cheap:
#
# 1. **Other tracks from the same ISM pass.** [Karollus et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10045630/)
#    found Enformer's CAGE predictions "miscalibrated between loci": at *F9* and *LDLR*,
#    both tested in HepG2, the correlations were r = 0.3 and r = 0.64, but the slopes
#    differed so much that pooling both loci dropped r to 0.1. DNase predictions, used
#    as a proxy for activity, were too small but scaled consistently between loci. The
#    ISM pass above already explained the three HepG2 DNase tracks. We use the first,
#    track 27 (ENCODE `ENCFF136DBS`, experiment `ENCSR000EJV`), and the mean of all
#    four HepG2 CAGE and DNase tracks, the tracks Karollus et al. matched by the
#    substring "HepG2" and averaged. ENCODE records no treatment for any of the three
#    DNase experiments. The 262 HepG2 ChIP-seq tracks measure factor binding, not
#    activity, and are left out.
# 2. **Reverse-complement average.** Enformer was trained with reverse-complemented
#    inputs, but its predictions are not exactly strand-symmetric. One more ISM pass on
#    the reverse-complemented input, mapped back to forward positions and complemented
#    bases, is averaged with the forward pass.
#
# Karollus et al. also centred the input and output window on each variant and averaged
# over shifted inputs. We did not reproduce that: it needs a separate input window,
# reference and alternative, for each of the 954 substitutions, and again for every
# shift and strand, more than ten times the forward passes of one ISM pass.

# %%
COMPLEMENT = str.maketrans("ACGT", "TGCA")
rc_sequence = sequence[::-1].translate(COMPLEMENT)
OUTPUT_BINS = model.module.output_bins
RC_BINS = (OUTPUT_BINS - BINS[1], OUTPUT_BINS - BINS[0])  # output bins reverse with the input
RC_FRAGMENT = (INPUT_LENGTH - FRAGMENT_INPUT[1], INPUT_LENGTH - FRAGMENT_INPUT[0])

if DEVICE == "cuda":
    torch.cuda.reset_peak_memory_stats()
started = time.perf_counter()
ism_rc = rr.contributions(
    model,
    rc_sequence,
    tracks=ISM_TRACKS,
    species=SPECIES,
    bins=RC_BINS,
    method="ism",
    positions=RC_FRAGMENT,
    batch_size=8,
)
rc_seconds = time.perf_counter() - started
rc_peak_gb = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else float("nan")
logger.info(f"Reverse-complement ISM: {rc_seconds:.0f} s, peak GPU memory {rc_peak_gb:.1f} GB")

# Position i, base b of the reverse complement is position L - 1 - i, base 3 - b of the
# input (A, C, G, T = 0, 1, 2, 3), so reversing both axes maps the scores back.
rc_scores = ism_rc.scores[0][:, ::-1, ::-1]
assert (3 - ism_rc.sequences[0][::-1] == ism.sequences[0]).all()

# %% [markdown]
# Each predicted effect is `log2((reference + change) / reference)` of the summed
# window. For a mean over tracks or strands, the references and changes are averaged
# first, in model-output units, as for a single averaged prediction.

# %%
ISM_INDICES = [TRACK_INDEX, *DNASE_INDICES]


def window_values(dna: str, bins: tuple[int, int]) -> np.ndarray:
    """Return the summed output window of every ISM track for one input, ``(tracks,)``."""
    with torch.no_grad():
        out = model.module(torch.from_numpy(seq_to_indices(dna)).long()[None].to(DEVICE))
    out = out[SPECIES] if isinstance(out, dict) else out
    return out[0, bins[0] : bins[1], ISM_INDICES].sum(dim=0).float().cpu().numpy()


references = {"forward": window_values(sequence, BINS), "reverse complement": window_values(rc_sequence, RC_BINS)}
changes = {
    "forward": ism.scores[0][:, positions, alt_base] - ism.scores[0][:, positions, ref_base],  # (tracks, variants)
    "reverse complement": rc_scores[:, positions, alt_base] - rc_scores[:, positions, ref_base],
}
assert np.isclose(references["forward"][0], reference_window, rtol=1e-4)
logger.info(
    "Summed window, forward vs reverse complement: "
    + ", ".join(
        f"{metadata.loc[i, 'identifier']} {f:.1f} vs {r:.1f}"
        for i, f, r in zip(ISM_INDICES, references["forward"], references["reverse complement"], strict=True)
    )
)

TRACK_CHOICES = {
    f"HepG2 CAGE, track {TRACK_INDEX}": np.array([1.0, 0, 0, 0]),
    f"HepG2 DNase, track {DNASE_INDICES[0]}": np.array([0, 1.0, 0, 0]),
    "mean of 4 HepG2 CAGE and DNase tracks": np.full(4, 0.25),
}
STRAND_CHOICES = {"forward": ["forward"], "forward + reverse complement": ["forward", "reverse complement"]}


def agreement(predicted: np.ndarray) -> dict[str, float]:
    """Return the pre-registered metrics of *predicted* log2 effects against the MPRA."""
    measured = mpra["Coefficient"].to_numpy()
    return {
        "Pearson r": stats.pearsonr(predicted, measured).statistic,
        "Spearman rho": stats.spearmanr(predicted, measured).statistic,
        f"sign agreement, P < {SIGNIFICANCE:g}": float(
            (np.sign(predicted) == np.sign(measured))[significant.to_numpy()].mean()
        ),
    }


rows = {}
for track_label, weights in TRACK_CHOICES.items():
    for strand_label, strands in STRAND_CHOICES.items():
        reference = np.mean([weights @ references[s] for s in strands])
        change = np.mean([weights @ changes[s] for s in strands], axis=0)
        rows[(track_label, strand_label)] = agreement(np.log2((reference + change) / reference))
sensitivity = pd.DataFrame(rows).T.rename_axis(["tracks", "input strands"])
assert np.isclose(sensitivity.iloc[0]["Pearson r"], pearson)  # the pre-registered row is unchanged
sensitivity.round(3)

# %% [markdown]
# The HepG2 DNase track agrees best with the reporter: Pearson r = 0.63, Spearman 0.39
# and 74% sign agreement, against 0.47, 0.20 and 59% for the pre-registered CAGE track.
# This fits Karollus et al.'s observation that DNase-based effects behave more
# consistently, and is close to the r = 0.64 they report at *LDLR*, though with a
# different protocol. Averaging in the reverse-complemented input changes each
# correlation by at most 0.02. The mean of the four tracks stays close to CAGE because
# tracks are averaged in model-output units, where the CAGE window (333) is twenty to
# fifty times larger than the DNase windows (6 to 16). No choice approaches the
# replicate agreement of 0.97, and all of them were made after the result above.
#
# ## Explaining the model is not the same as matching the experiment
#
# The two questions on this page have separate answers. The 1.1% completeness residual
# says the IG scores add up to the model's own prediction change; it checks the total,
# not each base. The comparison with the reporter uses ISM, which computes every
# substitution's predicted effect directly, so its disagreements are the model's, not
# an artefact of the explanation. Whether Enformer's predicted effects match the reporter
# is a question about the model and about how close its native-chromatin CAGE readout is
# to a plasmid assay. Here the model misses SRE-1 and the upstream block near -140.

# %% [markdown]
# ## Summary and runtime

# %%
logger.info(
    f"Track {TRACK_INDEX} ({metadata.loc[TRACK_INDEX, 'identifier']}), bins {BINS[0]}-{BINS[1] - 1}; "
    f"IG residual {100 * relative_residual:.1f}%; IG vs ISM r = {ig_ism_r:.2f}; "
    f"predicted vs measured Pearson r = {pearson:.2f} (n = {len(mpra)}), replicate agreement {replicate_r:.2f}"
)
logger.info(
    f"IG {ig_seconds:.0f} s (peak {ig_peak_gb:.1f} GB); ISM {ism_seconds:.0f} s (peak {ism_peak_gb:.1f} GB); "
    f"reverse-complement ISM {rc_seconds:.0f} s (peak {rc_peak_gb:.1f} GB)"
)

# %% [markdown]
# ## Loading a finetuned checkpoint
#
# A finetuned checkpoint loads the same way, and the attribution calls do not change:
#
# ```python
# finetuned = rr.Model.from_checkpoint("runs/my_run/best.ckpt")
# finetuned.module.to(DEVICE)
# scores = rr.contributions(finetuned, sequence, tracks="my_track", bins=BINS)
# ```
