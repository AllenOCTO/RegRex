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
# # Enformer attribution at a promoter, by cell type
#
# **Part 1 of 2.** **Question:** which bases of a promoter does Enformer's prediction for
# one cell type rely on, and do they overlap motifs of that cell type's transcription
# factors?
#
# `rr.contributions` scores every input base of a pretrained model's input with
# **integrated gradients (IG)**. We explain Enformer's CAGE prediction at the *HBE1*
# promoter (embryonic ε-globin, active in erythroid cells), first for K562 (an
# erythroleukemia line) and then, as a contrast, for HepG2 (a liver cancer line). An
# optional second example does the same at the *ALB* (albumin) promoter, where HepG2 is
# the active cell type.
#
# By the end you will have an attribution logo for one locus, know how to check that the
# scores add up to the prediction, and know what to change to explain your own sequence,
# track or output window.
#
# Both promoters were chosen as clear examples, and both overlap Enformer's training
# regions; this page shows how to ask the question, not how often the answer is yes.
# [Part 2](../attribution_validation_ldlr/) compares Enformer's predicted mutation
# effects with measurements at a held-out promoter.
#
# !!! info "Requirements"
#     One CUDA GPU with at least 14 GB of memory, and network access for the Enformer
#     weights and under 1 MB of prepared data, both downloaded automatically. On one
#     NVIDIA L40S the page runs in about 4 minutes, almost all of it IG: about 1.5
#     minutes per promoter, with a peak of 13.5 GB allocated.
#
#     To run it, download [the notebook](gradient_attribution.ipynb) and open it in a Jupyter
#     environment where `regrex-bio` is installed, or execute it from a RegRex checkout:
#
#     ```bash
#     uv run --group tutorials python scripts/tutorial_docs.py execute --execution gpu \
#       --name gradient_attribution --output-dir executed
#     ```

# %% [markdown]
# ## Setup
#
# The inputs are published as version 1 of the public bundle
# `s3://regrex-data/tutorial/attribution/v1/`; its
# [README](https://regrex-data.s3.amazonaws.com/tutorial/attribution/v1/README.md) lists
# the sources, licences and the checks made while preparing them. `pooch` downloads each
# file once, checks its SHA-256 and caches it.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch
import torch
from memelite import fimo

import regrex as rr
from regrex.interpretation import load_target_metadata
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import indices_to_onehot, seq_to_indices
from regrex.utils.visualize_contributions import plot_contribution_scores

logger = setup_logger("gradient_attribution")
notebook_started = time.perf_counter()

if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 14e9:
    message = "This tutorial needs a CUDA GPU with at least 14 GB of memory; run it on a GPU machine."
    logger.error(message)
    raise RuntimeError(message)

inputs = pooch.create(
    path=pooch.os_cache("regrex") / "tutorial-attribution-v1",
    base_url="https://regrex-data.s3.amazonaws.com/tutorial/attribution/v1/",
    registry={
        "loci.tsv": "sha256:0532102c841b11e5321874fbb17a0adfd122b8b34e8c58b9b39c0660ed7873ba",
        "motifs.tsv": "sha256:87be470a8b46d132f1a32e6c022046ef543f7bb5ac2fe6e28c335f2a2929a311",
    },
)

TRACKS = {"K562": (4828, "CNhs11250"), "HepG2": (5109, "CNhs12328")}  # Enformer index, FANTOM5 library
# One colour per cell type and its motif set, distinct from the logo letters.
COLOURS = {"K562": "#AA3377", "HepG2": "#8C510A", "erythroid": "#AA3377", "liver": "#8C510A"}

# %% [markdown]
# ## Load a promoter, the model and a track
#
# Each row of `loci.tsv` is one promoter: the 196,608 bp of `hg38` that Enformer reads,
# centred on the transcription start site (TSS), and where it lies in the genome.

# %%
loci = pd.read_csv(inputs.fetch("loci.tsv"), sep="\t", index_col="name")
loci["tss_input"] = loci["tss"] - loci["window_start"]  # input position of the TSS
loci.loc[["HBE1", "ALB"]].drop(columns="sequence")

# %% [markdown]
# `contributions` runs on the module's current device, so we move Enformer to the GPU.
# Tracks are chosen by index and checked against their FANTOM5 library, because track
# descriptions are not unique.

# %%
model = rr.Model.from_checkpoint("enformer_official")
model.module.to("cuda").eval()
bin_size = model.module.bin_size  # 128 bp per output bin
output_start = (model.module.input_length - model.module.output_bins * bin_size) // 2  # input position of bin 0

metadata = load_target_metadata("human").set_index("index")
track_names = {}
for cell_type, (index, library) in TRACKS.items():
    assert metadata.loc[index, "identifier"] == library
    track_names[cell_type] = model.module.target_names["human"][index]
    logger.info(f"{cell_type}: track {index}, {metadata.loc[index, 'description']}")

# %% [markdown]
# CAGE counts the 5' ends of capped RNAs, so the bins around a TSS measure transcription
# initiation there. We explain the sum of the TSS bin and one bin on each side:

# %%
hbe1 = loci.loc["HBE1"]
tss_bin = int(hbe1["tss_input"] - output_start) // bin_size
bins = (tss_bin - 1, tss_bin + 2)  # output bins, end exclusive
logger.info(f"HBE1 TSS at input position {hbe1['tss_input']:,}, output bin {tss_bin}; explaining bins {bins}")

# %% [markdown]
# ## Explain one prediction
#
# IG integrates the gradient along a straight path from a baseline sequence to the
# input; each base's score is its share of `f(input) - f(baseline)`. The default
# baselines are **dinucleotide shuffles** of the whole input, so a positive score means
# the base makes this sequence predicted more active than sequences of the same overall
# composition. More baselines and steps give more accurate scores at a proportional cost.

# %%
started = time.perf_counter()
k562 = rr.contributions(
    model,
    hbe1["sequence"],
    tracks=track_names["K562"],
    species="human",
    bins=bins,
    num_baselines=4,
    num_steps=64,
    batch_size=1,  # Enformer's backward pass fits one path point at a time
    seed=42,
)
logger.info(
    f"IG: {time.perf_counter() - started:.0f} s, peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
)

# %% [markdown]
# `k562.scores` has one score per sequence, track, position and base, `(1, 1, 196608, 4)`;
# `plot` draws the observed base at each position. The plot runs along the genome, and
# *HBE1* is on the minus strand, so its upstream region is to the right of the TSS.

# %%
fig, ax = plt.subplots(figsize=(16, 2.6))
k562.plot(start=hbe1["tss_input"] - 150, end=hbe1["tss_input"] + 151, ax=ax)
ax.axvline(150, color="black", linestyle=":", linewidth=1)
ax.set_xlabel("Input position from 150 bp before to 150 bp after the HBE1 TSS (dotted line), genome orientation")
plt.show()

# %% [markdown]
# ### Do the scores add up?
#
# The **completeness residual** is the summed observed-base scores minus
# `f(input) - mean f(baseline)`. It is in model-output units, so we compare it with that
# prediction change; a large relative residual means too few `num_steps`.

# %%
residual = float(k562.completeness_residual[0, 0])
change = float(k562.observed[0, 0].sum()) - residual  # f(input) - mean f(baseline)
logger.info(f"Prediction change {change:.1f}, residual {residual:.2f} ({100 * abs(residual / change):.1f}%)")
assert abs(residual / change) < 0.10, "Integration is inadequate: raise num_steps"

# %% [markdown]
# The scores sum to within 7% of the prediction change; `regrex` warns above 10%. The
# check covers only the total: errors at single bases can cancel.
#
# ## Explaining your own sequence, track or window
#
# - **Sequence:** pass any DNA string. Shorter sequences are centre-padded to the model's
#   input length; a list of strings is explained row by row.
# - **Track:** pass a track name or index, or a list of them. `search_targets(pattern,
#   species="human")` from `regrex.interpretation` lists candidates; check the
#   `identifier` column, because descriptions repeat across experiments.
# - **Window:** `bins=(start, end)` selects the output bins whose sum (or mean, with
#   `reduce_bins="mean"`) is explained. Input position `p` falls in output bin
#   `(p - output_start) // bin_size`.
# - **Accuracy and cost:** raise `num_steps` until the residual is small, and
#   `num_baselines` to depend less on any one shuffle; both multiply the cost, and so does
#   every extra track, since IG needs one backward pass per track.

# %% [markdown]
# ## Where the scores fall: motif annotation
#
# To read the logo, we mark motif hits of two JASPAR 2024 sets: an erythroid set (GATA1,
# KLF1 and NFYA, the CCAAT box) and a liver set (HNF1A, FOXA2, CEBPB and HNF4A). Hits
# come from a FIMO scan (as implemented by `memelite`, both strands) of the 601 bp around
# the TSS at p < 1e-3; FIMO's default of 1e-4 admits little more than the consensus of
# these 7-8 bp motifs.
#
# For contrast we also explain the HepG2 CAGE prediction at the same promoter. It
# predicts almost nothing here, so fewer baselines and steps suffice. `regrex` warns that
# this call's residual is several times its prediction change: when the change is close
# to zero, even a residual below one output unit is a large fraction of it, and the
# contrast is read only as "almost no signal".

# %%
motif_table = pd.read_csv(inputs.fetch("motifs.tsv"), sep="\t")
motifs = {name: rows[list("ACGT")].to_numpy().T for name, rows in motif_table.groupby("motif", sort=False)}
motif_set = motif_table.drop_duplicates("motif").set_index("motif")["factor_set"]
SCAN_HALF_WIDTH = 300  # motif scan window: TSS -300 to +300


def scan(name: str) -> pd.DataFrame:
    """Return the motif hits within SCAN_HALF_WIDTH of the TSS of *name*, in input positions."""
    first = loci.loc[name, "tss_input"] - SCAN_HALF_WIDTH
    window = loci.loc[name, "sequence"][first : first + 2 * SCAN_HALF_WIDTH + 1]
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


def plot_logos(name: str, results: dict[str, rr.ContributionScores], half_width: int = 150) -> None:
    """Plot each track's IG logo over the core promoter, in the gene's direction, with motif hits."""
    locus = loci.loc[name]
    forward = locus["strand"] == "+"
    start, end = locus["tss_input"] - half_width, locus["tss_input"] + half_width + 1
    # Distinct motif intervals overlapping the logo (a palindrome hits both strands once).
    boxes = scan(name).drop_duplicates(["factor", "start", "end"])
    boxes = boxes[(boxes["end"] > start) & (boxes["start"] < end)]
    # Plot coordinates of each box, left to right in the gene's direction.
    if forward:
        boxes = boxes.assign(a=boxes["start"] - start, b=boxes["end"] - start)
    else:
        boxes = boxes.assign(a=end - boxes["end"], b=end - boxes["start"])
    boxes = boxes.assign(a=boxes["a"].clip(lower=0), b=boxes["b"].clip(upper=end - start)).sort_values("a")
    fig, axes = plt.subplots(len(results), 1, figsize=(16, 2.6 * len(results)), sharex=True)
    for ax, (cell, result) in zip(axes, results.items(), strict=True):
        scores, sequence = result.scores[0, 0, start:end], result.sequences[0, start:end]
        if forward:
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
        role = "active" if cell == locus["cell_type"] else "contrast"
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


hepg2 = rr.contributions(
    model,
    hbe1["sequence"],
    tracks=track_names["HepG2"],
    species="human",
    bins=bins,
    num_baselines=2,
    num_steps=32,
    batch_size=1,
    seed=42,
)
plot_logos("HBE1", {"K562": k562, "HepG2": hepg2})

# %% [markdown]
# Under K562 CAGE, the largest positive scores sit on the CCAAT box (NFYA motif hit, −83
# to −76) and the CACCC box (KLF1 motif hit, −115 to −108), the two classic upstream
# elements of the ε-globin promoter, and on a few bases just downstream of the TSS. The
# HepG2 row explains a prediction of almost nothing: its scores sum to −0.5, against
# +245 for K562, so its y scale is about a hundred times smaller and its scores show no
# structure.
#
# High-scoring bases overlap motifs associated with erythroid transcription factors. That
# does not identify the factor the model responds to: related factors share binding
# preferences ([JASPAR documentation](https://jaspar.elixir.no/docs/)), so a KLF1 hit
# is also a site for other KLF and SP factors, and the CCAAT box is bound by the
# ubiquitous NF-Y. Attribution shows what the model uses, not what the cells use.

# %% [markdown]
# ## Optional: a second promoter, *ALB*
#
# The same two calls at the albumin promoter, where HepG2 is the active cell type and
# K562 the contrast. This adds about 1.5 minutes.

# %%
alb = loci.loc["ALB"]
alb_tss_bin = int(alb["tss_input"] - output_start) // bin_size
alb_bins = (alb_tss_bin - 1, alb_tss_bin + 2)
alb_results = {
    cell: rr.contributions(
        model,
        alb["sequence"],
        tracks=track_names[cell],
        species="human",
        bins=alb_bins,
        num_baselines=4 if cell == alb["cell_type"] else 2,
        num_steps=64 if cell == alb["cell_type"] else 32,
        batch_size=1,
        seed=42,
    )
    for cell in TRACKS
}
alb_residual = float(alb_results["HepG2"].completeness_residual[0, 0])
alb_change = float(alb_results["HepG2"].observed[0, 0].sum()) - alb_residual
logger.info(f"ALB, HepG2 CAGE: residual {100 * abs(alb_residual / alb_change):.1f}% of the prediction change")
assert abs(alb_residual / alb_change) < 0.10, "Integration is inadequate: raise num_steps"
plot_logos("ALB", alb_results)

# %% [markdown]
# The HepG2 scores sum to within 4% of the prediction change. Positive scores
# concentrate upstream of the TSS: on the proximal HNF1A motif hit (−61 to −49), on the
# overlapping HNF4A and CEBPB motif hits near −105, and on a G/C-rich stretch near −120
# that neither set covers. K562 CAGE predicts almost no initiation at *ALB*, and its
# contrast scores are near zero. As at *HBE1*, the overlap is with motifs associated
# with liver factors, not an identification of the factor.

# %% [markdown]
# ## Optional: a descriptive motif comparison
#
# How much more of the positive IG falls on each motif set than the set's share of the
# 601 bp window would give? The **enrichment** is the share of positive IG on a set's
# hits divided by the share of positions those hits cover (1 means no preference). It
# describes where the scores fall at these two chosen promoters; because the motif sets
# were picked for these cell types and related factors share motifs, it is not
# independent evidence about which factor the model uses.

# %%
results = {"HBE1": {"K562": k562, "HepG2": hepg2}, "ALB": alb_results}
rows = []
for name, by_cell in results.items():
    hits = scan(name)
    first = loci.loc[name, "tss_input"] - SCAN_HALF_WIDTH
    scan_window = slice(first, first + 2 * SCAN_HALF_WIDTH + 1)
    for cell, result in by_cell.items():
        positive = np.clip(result.observed[0, 0, scan_window].sum(axis=-1), 0, None)
        for set_name in ("erythroid", "liver"):
            covered = np.zeros(positive.shape, dtype=bool)
            for hit in hits[hits["set"] == set_name].itertuples():
                covered[hit.start - first : hit.end - first] = True
            share, coverage = positive[covered].sum() / positive.sum(), covered.mean()
            rows.append(
                {
                    "locus": name,
                    "track": f"{cell} CAGE",
                    "motif set": set_name,
                    "coverage": coverage,
                    "IG share": share,
                    "enrichment": share / coverage if coverage > 0 else np.nan,
                }
            )
enrichment = pd.DataFrame(rows)
enrichment.pivot(index=["locus", "track"], columns="motif set", values="enrichment").round(2)

# %% [markdown]
# At *HBE1*, positive K562 IG falls on erythroid motifs 4.8 times as often as their
# coverage predicts, against 0.37 under HepG2 CAGE. At *ALB*, positive HepG2 IG falls on
# liver motifs 2.2 times as often, against 0.68 under K562 CAGE. The sets are not
# exclusive: at *ALB* the erythroid set also scores 1.9 under HepG2, because its NFYA hit
# marks a CCAAT box, which NF-Y binds in liver too, and one GATA1 hit lies inside the
# HNF1A site.
#
# **Conclusion:** at these two chosen promoters, high-scoring bases under each cell
# type's CAGE track overlap motifs associated with that cell type's transcription
# factors (erythroid for K562 at *HBE1*, liver for HepG2 at *ALB*), and much less so
# under the other cell type's track.

# %%
logger.info(f"Notebook total: {(time.perf_counter() - notebook_started) / 60:.1f} min")

# %% [markdown]
# ## Next: check attribution against experiment
#
# An explanation shows what the model uses; it cannot show whether the model is right.
# [Part 2](../attribution_validation_ldlr/) compares Enformer's predicted effects of
# every single-base substitution in the *LDLR* promoter with a saturation-mutagenesis
# reporter assay, and looks at where they disagree.
