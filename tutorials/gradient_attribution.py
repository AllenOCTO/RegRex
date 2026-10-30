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
# # Enformer attribution: which factors drive a gene, by cell type
#
# **Part 1 of 2.** **Question:** which transcription factors does Enformer use at a
# gene's promoter, and does that depend on the cell type it predicts for?
#
# Enformer predicts thousands of tracks from one 196,608 bp DNA sequence. We explain two
# of them, CAGE in K562 (an erythroleukemia line) and CAGE in HepG2 (a liver cancer
# line), at two promoters with a well-known cell type:
#
# - ***HBE1***, embryonic ε-globin, active in erythroid cells such as K562;
# - ***ALB***, albumin, active in hepatocytes such as HepG2.
#
# `rr.contributions` scores every input base with **integrated gradients (IG)**. We then
# ask whether the bases each track relies on fall on binding sites of the factors known
# for that cell type more often than expected by chance.
#
# The two promoters were chosen as clear examples where the model and the motif
# annotation agree; this page shows how to ask the question, not how often the answer
# is yes. [Part 2](../attribution_validation_ldlr/) checks Enformer's predicted mutation
# effects against measurements at the *LDLR* promoter.
#
# !!! info "Requirements"
#     One GPU with about 14 GB of memory, and network access for the Enformer weights
#     and under 1 MB of prepared data. On one NVIDIA L40S (46 GB) the notebook runs in
#     about 4 minutes, almost all of it IG: about 1.5 minutes per locus, with a
#     peak of 13.5 GB allocated at `batch_size=1`.

# %% [markdown]
# ## The example
#
# | Choice | Value |
# |---|---|
# | Input | for each gene, the 196,608 bp of `hg38` centred on its TSS (RefSeq Select transcript) |
# | Tracks | 4828, FANTOM5 CAGE of K562 (`CNhs11250`); 5109, FANTOM5 CAGE of HepG2 (`CNhs12328`); both explained at both loci |
# | Output | bins 447-449 summed: the TSS bin and one 128 bp bin on each side |
# | Motifs | JASPAR 2024. Erythroid set: GATA1, KLF1 and NFYA (the CCAAT box). Liver set: HNF1A, FOXA2, CEBPB and HNF4A |
# | Metric | the share of positive IG on a factor set's motif hits near the TSS, divided by the share of positions those hits cover (the **enrichment**; 1 means no preference) |
#
# CAGE counts the 5' ends of capped RNAs, so the three bins around the TSS measure
# transcription initiation at the promoter, not expression of the whole gene.

# %% [markdown]
# ## Setup

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from memelite import fimo

import regrex as rr
from regrex.interpretation import load_target_metadata
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import indices_to_onehot, seq_to_indices
from regrex.utils.visualize_contributions import plot_contribution_scores

logger = setup_logger("gradient_attribution")
notebook_started = time.perf_counter()

TRACKS = {"K562": (4828, "CNhs11250"), "HepG2": (5109, "CNhs12328")}  # Enformer index, FANTOM5 library
BINS = (447, 450)  # TSS bin 448 +/- 1, end exclusive
CELL_SET = {"K562": "erythroid", "HepG2": "liver"}  # the factor set expected for each cell type
# One colour per cell type and its factor set, distinct from the logo letters.
COLOURS = {"K562": "#AA3377", "HepG2": "#8C510A", "erythroid": "#AA3377", "liver": "#8C510A"}

# %% [markdown]
# ## Inputs
#
# The promoter sequences and motif matrices are prepared once and served from the public
# bucket `s3://regrex-data/tutorial/attribution/`. Its README lists the sources,
# versions and the checks made while preparing them, such as that each transcript
# starts at its TSS.

# %%
DATA_URL = "https://regrex-data.s3.amazonaws.com/tutorial/attribution/"
loci = pd.read_csv(f"{DATA_URL}loci.tsv", sep="\t", index_col="name").loc[["HBE1", "ALB"]]
loci["tss_input"] = loci["tss"] - loci["window_start"]  # input position of the TSS
loci["direction"] = np.where(loci["strand"] == "+", 1, -1)
sequences = loci["sequence"].to_dict()

motif_table = pd.read_csv(f"{DATA_URL}motifs.tsv", sep="\t")
motifs = {name: rows[list("ACGT")].to_numpy().T for name, rows in motif_table.groupby("motif", sort=False)}
motif_set = motif_table.drop_duplicates("motif").set_index("motif")["factor_set"]
loci.drop(columns=["sequence", "direction"])

# %% [markdown]
# Both windows overlap Enformer's training regions (`enformer_split`), so the model has
# seen these sequences; the *LDLR* locus of Part 2 is held out.

# %% [markdown]
# ## Load the model and the two tracks
#
# `contributions` runs on the module's current device, so we move Enformer to the GPU.

# %%
model = rr.Model.from_checkpoint("enformer_official")
device = "cuda" if torch.cuda.is_available() else "cpu"
model.module.to(device).eval()
bin_size = model.module.bin_size
output_start = (model.module.input_length - model.module.output_bins * bin_size) // 2  # input position of bin 0

metadata = load_target_metadata("human").set_index("index")
track_names = {}
for cell_type, (index, library) in TRACKS.items():
    assert metadata.loc[index, "identifier"] == library
    track_names[cell_type] = model.module.target_names["human"][index]
    logger.info(f"{cell_type}: track {index}, {metadata.loc[index, 'description']}")

# %% [markdown]
# ## What Enformer predicts at each promoter
#
# One forward pass per locus predicts both tracks. The x axis runs in the gene's
# direction (upstream negative) and the shaded window is the summed prediction we
# explain.

# %%
profiles, reference_windows = {}, {}
for name, dna in sequences.items():
    with torch.no_grad():
        output = model.module(torch.from_numpy(seq_to_indices(dna)).long()[None].to(device))["human"]
    profiles[name] = {cell: output[0, :, index].float().cpu().numpy() for cell, (index, _) in TRACKS.items()}
    reference_windows[name] = {cell: float(p[BINS[0] : BINS[1]].sum()) for cell, p in profiles[name].items()}

fig, axes = plt.subplots(2, 2, figsize=(13, 4), sharex=True, gridspec_kw={"hspace": 0.15})
for column, (name, locus) in enumerate(loci.iterrows()):
    bin_offsets = output_start + (np.arange(model.module.output_bins) + 0.5) * bin_size - locus["tss_input"]
    distance_kb = locus["direction"] * bin_offsets / 1e3
    order = np.argsort(distance_kb)
    shown = np.abs(distance_kb[order]) <= 10
    window_kb = sorted(locus["direction"] * (output_start + np.array(BINS) * bin_size - locus["tss_input"]) / 1e3)
    ymax = 1.1 * max(p.max() for p in profiles[name].values())
    for row, cell in enumerate(TRACKS):
        ax = axes[row, column]
        ax.fill_between(
            distance_kb[order][shown], profiles[name][cell][order][shown], step="mid", color=COLOURS[cell], lw=0
        )
        ax.axvspan(*window_kb, color="grey", alpha=0.25)
        ax.set_ylim(0, ymax)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        label = f"{cell} CAGE\nwindow {reference_windows[name][cell]:.1f}"
        ax.text(-0.01, 0.5, label, transform=ax.transAxes, ha="right", va="center", color=COLOURS[cell])
    axes[0, column].set_title(f"{name} (shared y scale per locus)")
    axes[1, column].set_xlabel(f"Distance from the {name} TSS (kb), in the gene's direction")
plt.subplots_adjust(left=0.1, wspace=0.25)
plt.show()

# %% [markdown]
# Each locus's own cell type predicts a peak at its TSS, and the other cell type
# predicts almost nothing there. `window` is the summed prediction in bins 447-449, the
# value IG explains.

# %% [markdown]
# ## Integrated gradients at *HBE1*
#
# IG integrates the gradient along a straight path from a baseline sequence to the
# input; each base's score is its share of `f(input) - f(baseline)`. With
# **dinucleotide-shuffled** baselines, which keep the whole input's dinucleotide
# composition (not the promoter's own), a positive score means the base makes this
# sequence predicted more active than sequences of the same overall composition.
#
# The **completeness residual** checks the integration: the observed-base scores should
# sum to `f(input) - mean f(baseline)`. We report it relative to that prediction change.
#
# Each locus gets two calls: 4 baselines × 64 steps for its own cell type, and a
# cheaper 2 × 32 for the other cell type, which only provides a contrast. A list of
# tracks in one call would explain both from the same forward passes, but IG still
# needs one backward pass per track, so a second track adds about half the cost of the
# first.


# %%
def relative_residual(result: rr.ContributionScores) -> float:
    """Return |residual| / |f(input) - mean f(baseline)| of a one-track result."""
    residual = float(result.completeness_residual[0, 0])
    return abs(residual) / abs(float(result.observed[0, 0].sum()) - residual)


def ig_settings(name: str, cell: str) -> dict[str, int]:
    """Return the IG baselines and steps for *cell*'s track at locus *name*."""
    own = cell == loci.loc[name, "cell_type"]
    return {"num_baselines": 4, "num_steps": 64} if own else {"num_baselines": 2, "num_steps": 32}


def explain(name: str) -> tuple[dict[str, rr.ContributionScores], float, float]:
    """Explain both tracks at *name*; return the scores by cell type, seconds and peak GPU GB."""
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    results = {}
    for cell in TRACKS:
        results[cell] = rr.contributions(
            model,
            sequences[name],
            tracks=track_names[cell],
            species="human",
            bins=BINS,
            batch_size=1,  # Enformer backward activations need one path point at a time
            seed=42,
            **ig_settings(name, cell),
        )
        logger.info(f"{name}, {cell} CAGE: relative residual {100 * relative_residual(results[cell]):.1f}%")
    seconds = time.perf_counter() - started
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else float("nan")
    logger.info(f"{name}: IG {seconds:.0f} s, peak GPU memory {peak_gb:.1f} GB")
    return results, seconds, peak_gb


ig, ig_seconds, ig_peak_gb = {}, {}, {}
ig["HBE1"], ig_seconds["HBE1"], ig_peak_gb["HBE1"] = explain("HBE1")

# %% [markdown]
# Motif hits come from a FIMO scan (as implemented by `memelite`, both strands) of the
# 601 bp from 300 bp upstream to 300 bp downstream of each TSS. The scan uses p < 1e-3
# rather than FIMO's default of 1e-4 because these motifs are only 7-8 bp long: at 1e-4
# a 7 bp motif admits little more than its consensus.

# %%
SCAN_HALF_WIDTH = 300  # motif scan and enrichment window: TSS -300 to +300


def scan(name: str) -> pd.DataFrame:
    """Return the factor-set motif hits within SCAN_HALF_WIDTH of the TSS, in input positions."""
    first = loci.loc[name, "tss_input"] - SCAN_HALF_WIDTH
    window = sequences[name][first : first + 2 * SCAN_HALF_WIDTH + 1]
    onehot = indices_to_onehot(torch.from_numpy(seq_to_indices(window)).long()).T[None].numpy()  # (1, 4, 601)
    hits = pd.concat([h for h in fimo(motifs, onehot, threshold=1e-3) if len(h)], ignore_index=True)
    return pd.DataFrame(
        {
            "factor": hits["motif_name"].str.split().str[1],
            "set": hits["motif_name"].map(motif_set),
            "start": hits["start"] + first,
            "end": hits["end"] + first,
            "strand": hits["strand"],
            "p_value": hits["p-value"],
        }
    )


hits = {name: scan(name) for name in loci.index}


def plot_logos(name: str, half_width: int = 150) -> None:
    """Plot both tracks' IG logos over the core promoter, in the gene's direction, with motif hits."""
    locus = loci.loc[name]
    start, end = locus["tss_input"] - half_width, locus["tss_input"] + half_width + 1
    # Distinct motif intervals overlapping the logo (a palindrome hits both strands once).
    boxes = hits[name].drop_duplicates(["factor", "start", "end"])
    boxes = boxes[(boxes["end"] > start) & (boxes["start"] < end)]
    # Plot coordinates of each box, left to right in the gene's direction.
    if locus["direction"] == 1:
        boxes = boxes.assign(a=boxes["start"] - start, b=boxes["end"] - start)
    else:
        boxes = boxes.assign(a=end - boxes["end"], b=end - boxes["start"])
    boxes = boxes.assign(a=boxes["a"].clip(lower=0), b=boxes["b"].clip(upper=end - start)).sort_values("a")
    fig, axes = plt.subplots(len(TRACKS), 1, figsize=(16, 2.6 * len(TRACKS)), sharex=True)
    for ax, cell in zip(axes, TRACKS, strict=True):
        result = ig[name][cell]
        scores, sequence = result.scores[0, 0, start:end], result.sequences[0, start:end]
        if locus["direction"] == 1:
            plot_contribution_scores(scores, sequence, ax=ax)
        else:  # reverse complement: reversing both axes maps base b at i to base 3 - b at L - 1 - i
            plot_contribution_scores(scores[::-1, ::-1], 3 - sequence[::-1], ax=ax)
        level_ends: list[float] = []
        for hit in boxes.itertuples():
            a, b = hit.a, hit.b
            ax.axvspan(a - 0.5, b - 0.5, color=COLOURS[hit.set], alpha=0.15, lw=0)
            half_label = 0.8 * len(hit.factor) + 1  # label half-width in positions at fontsize 8
            left, right = (a + b) / 2 - half_label, (a + b) / 2 + half_label
            level = next((i for i, e in enumerate(level_ends) if e < left), len(level_ends))
            if level == len(level_ends):
                level_ends.append(right)
            level_ends[level] = right  # stack overlapping labels on separate rows
            ax.text(
                (a + b) / 2,
                1.02 + 0.13 * level,
                hit.factor,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=8,
                color=COLOURS[hit.set],
            )
        ax.axvline(half_width, color="black", linestyle=":", linewidth=1)
        role = "own" if cell == locus["cell_type"] else "contrast"
        total = float(result.observed[0, 0].sum())
        ax.set_ylabel(f"{cell} CAGE, {role}\nIG sum {total:+.1f}", color=COLOURS[cell])
        ax.set_xlabel("")
    ticks = np.arange(-half_width, half_width + 1, 25)
    axes[-1].set_xticks(ticks + half_width, [str(t) for t in ticks])
    axes[-1].set_xlabel(
        f"Position relative to the {name} TSS (bp), in the gene's direction; dotted line: TSS. "
        "Boxes: motif hits (purple erythroid, brown liver). y scales differ between rows."
    )
    fig.suptitle(f"IG at the {name} promoter", y=1.0)
    plt.tight_layout()
    plt.show()


plot_logos("HBE1")

# %% [markdown]
# Under K562 CAGE, the largest positive scores sit on the CCAAT box (NFYA hit, −83 to
# −76) and the CACCC box (KLF1 hit, −115 to −108), the two classic upstream elements of
# the ε-globin promoter, and on a few bases just downstream of the TSS. The HepG2 row
# explains a prediction of almost nothing: its scores sum to −0.5, against +245 for
# K562, so its y scale is about a hundred times smaller and its scores show no
# structure.

# %% [markdown]
# ## Integrated gradients at *ALB*
#
# The same calls at the albumin promoter, where HepG2 is the own cell type.

# %%
ig["ALB"], ig_seconds["ALB"], ig_peak_gb["ALB"] = explain("ALB")
plot_logos("ALB")

# %% [markdown]
# Under HepG2 CAGE, positive scores concentrate upstream of the TSS: on the proximal
# HNF1A hit (−61 to −49), on the overlapping HNF4A and CEBPB hits near −105, and on a
# G/C-rich stretch near −120 that no factor set covers. K562 CAGE predicts almost no
# initiation at *ALB*, and its contrast scores are near zero.

# %% [markdown]
# ## Completeness residuals
#
# The residual is in model-output units; relative to the prediction change it shows how
# well the steps approximate the integral in total (errors at single bases can cancel).

# %%
residuals = pd.DataFrame(
    [
        {
            "locus": name,
            "track": cell,
            "role": "own" if cell == loci.loc[name, "cell_type"] else "contrast",
            "baselines x steps": "{num_baselines} x {num_steps}".format(**ig_settings(name, cell)),
            "prediction change": float(result.observed[0, 0].sum() - result.completeness_residual[0, 0]),
            "residual": float(result.completeness_residual[0, 0]),
            "relative residual": relative_residual(result),
        }
        for name in loci.index
        for cell, result in ig[name].items()
    ]
)
own = residuals[residuals["role"] == "own"]
assert (own["relative residual"] < 0.10).all(), "Integration is inadequate: raise num_steps"
residuals.round(3)

# %% [markdown]
# Both own-track explanations are complete to within 10% (7.0% at *HBE1*, 3.9% at
# *ALB*), which the cell above asserts. The contrast tracks are not checked: their
# predictions are close to zero, so a residual below one output unit is several times
# the prediction change, and the relative residual says nothing about the integration.

# %% [markdown]
# ## Do the scores fall on the expected factors' motifs?
#
# The motif hits of each set, positions relative to the TSS in the gene's direction:

# %%
hit_table = []
for name, h in hits.items():
    locus = loci.loc[name]
    ends = locus["direction"] * (np.stack([h["start"], h["end"] - 1]) - locus["tss_input"])  # first and last base
    hit_table.append(h.assign(locus=name, tss_start=ends.min(axis=0), tss_end=ends.max(axis=0)))
hit_table = pd.concat(hit_table)
hit_table[["locus", "set", "factor", "strand", "tss_start", "tss_end", "p_value"]].sort_values(
    ["locus", "set", "tss_start"]
).reset_index(drop=True)

# %% [markdown]
# For each locus, track and factor set, the enrichment is the share of the positive IG
# mass in the 601 bp window that falls on the set's hits, divided by the share of window
# positions the hits cover.

# %%
rows = []
for name in loci.index:
    first = loci.loc[name, "tss_input"] - SCAN_HALF_WIDTH
    scan_window = slice(first, first + 2 * SCAN_HALF_WIDTH + 1)
    for cell, result in ig[name].items():
        positive = np.clip(result.observed[0, 0, scan_window].sum(axis=-1), 0, None)
        for set_name in CELL_SET.values():
            covered = np.zeros(positive.shape, dtype=bool)
            for hit in hits[name][hits[name]["set"] == set_name].itertuples():
                covered[hit.start - first : hit.end - first] = True
            mass_share = positive[covered].sum() / positive.sum()
            coverage = covered.mean()
            rows.append(
                {
                    "locus": name,
                    "track": cell,
                    "factor set": set_name,
                    "hits": int((hits[name]["set"] == set_name).sum()),
                    "coverage": coverage,
                    "IG mass share": mass_share,
                    "enrichment": mass_share / coverage if coverage > 0 else np.nan,
                }
            )
enrichment = pd.DataFrame(rows)
enrichment.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
width = 0.38
for ax, name in zip(axes, loci.index, strict=True):
    for i, cell in enumerate(TRACKS):
        values = enrichment[(enrichment["locus"] == name) & (enrichment["track"] == cell)]
        x = np.arange(len(CELL_SET)) + (i - 0.5) * width
        ax.bar(x, values["enrichment"], width=width, color=COLOURS[cell], label=f"{cell} CAGE")
    ax.axhline(1, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(np.arange(len(CELL_SET)), [f"{s} motifs" for s in CELL_SET.values()])
    own_cell = loci.loc[name, "cell_type"]
    ax.set_title(f"{name} (own: {CELL_SET[own_cell]} motifs, {own_cell} CAGE)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Enrichment of positive IG\non motif hits (1 = none)")
axes[0].legend(frameon=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# At each locus, the own cell type's factor set should be enriched under the own track,
# and more than under the other track:

# %%
lookup = enrichment.set_index(["locus", "track", "factor set"])["enrichment"]
for name, own_cell in loci["cell_type"].items():
    own_set = CELL_SET[own_cell]
    other_cell = next(cell for cell in TRACKS if cell != own_cell)
    own_value, other_value = lookup[name, own_cell, own_set], lookup[name, other_cell, own_set]
    logger.info(
        f"{name}: {own_set} enrichment {own_value:.2f} under {own_cell} CAGE, {other_value:.2f} under {other_cell}"
    )
    assert own_value > 1 and own_value > other_value, f"{name}: the {own_set} motifs are not enriched"

# %% [markdown]
# At *HBE1*, positive K562 IG falls on erythroid motifs 4.8 times as often as their
# coverage predicts, against 0.37 under HepG2 CAGE. At *ALB*, positive HepG2 IG falls on
# liver motifs 2.2 times as often, against 0.68 under K562 CAGE. The factor sets are not
# exclusive: at *ALB* the erythroid set also scores 1.9 under HepG2, because its NFYA hit
# marks the CCAAT box at −86, which the ubiquitous NF-Y binds in liver too, and one GATA1
# hit lies inside the HNF1A site.
#
# At these two promoters, Enformer's prediction for each cell type uses the factors
# known for that cell type. Attribution shows what the model uses, not what the cells
# use.

# %% [markdown]
# ## Getting better scores
#
# - Raise `num_steps` until `completeness_residual` is small relative to the prediction
#   change (`regrex` warns above 10%); long-input models such as Enformer often need 64
#   or more.
# - Raise `num_baselines` to average over more shuffled backgrounds; the scores then
#   depend less on any one shuffle.
# - Both multiply the cost of integrated gradients, and so does every extra track: each
#   track needs its own backward pass. ISM (`method="ism"`) reads every track from the
#   same forward passes, so extra tracks cost almost nothing there; Part 2 uses that.

# %% [markdown]
# ## Runtime

# %%
logger.info("IG per locus: " + "; ".join(f"{n} {ig_seconds[n]:.0f} s, peak {ig_peak_gb[n]:.1f} GB" for n in loci.index))
logger.info(f"Notebook total: {(time.perf_counter() - notebook_started) / 60:.1f} min")

# %% [markdown]
# ## Next: check attribution against experiment
#
# An explanation shows what the model uses; it cannot show whether the model is right.
# [Part 2](../attribution_validation_ldlr/) compares Enformer's predicted effects of
# every single-base substitution in the *LDLR* promoter with a saturation-mutagenesis
# reporter assay, and looks at where they disagree.
