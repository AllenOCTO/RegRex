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
#     and about 1 MB of public data. On one NVIDIA L40S (46 GB) the notebook runs in
#     about 4 minutes, almost all of it IG: about 1.5 minutes per locus, with a
#     peak of 13.5 GB allocated at `batch_size=1`.

# %% [markdown]
# ## The example
#
# | Choice | Value |
# |---|---|
# | Assembly | GRCh38 (UCSC `hg38`) |
# | *HBE1* TSS | chr11:5,269,945, − strand; RefSeq Select (MANE Select) transcript `NM_005330.4` |
# | *ALB* TSS | chr4:73,404,287, + strand; RefSeq Select (MANE Select) transcript `NM_000477.7` |
# | Input | the 196,608 bp centred on the TSS, which sits at input position 98,304 |
# | Tracks | 4828, FANTOM5 CAGE of K562 (`CNhs11250`); 5109, FANTOM5 CAGE of HepG2 (`CNhs12328`); both explained at both loci |
# | Output | bins 447-449 summed (384 bp) |
# | Attribution | IG from dinucleotide-shuffled baselines, seed 42: 4 baselines × 64 steps for each locus's own cell type, 2 × 32 for the other cell type, which serves only as a contrast |
# | Motifs | JASPAR 2024 CORE vertebrates (non-redundant). Erythroid set: GATA1 `MA0035.5`, KLF1 `MA0493.3`, NFYA `MA0060.4` (the CCAAT box). Liver set: HNF1A `MA0046.3`, FOXA2 `MA0047.4`, CEBPB `MA0466.4`, HNF4A `MA0114.5` |
# | Motif scan | FIMO as implemented by `memelite`, both strands, uniform background, p < 1e-3, over the 601 bp from TSS −300 to +300 |
# | Metric | for each locus, track and factor set: the share of positive observed IG mass in the 601 bp window that falls on the set's motif hits, divided by the share of window positions the hits cover (the **enrichment**; 1 means no preference) |
#
# The scan uses p < 1e-3 rather than FIMO's default of 1e-4 because these motifs are
# only 7-8 bp long: at 1e-4 a 7 bp motif admits little more than its consensus.
#
# **Output bins.** Enformer predicts 896 bins of 128 bp for the central 114,688 bp of its
# input, so bin 0 starts at input position 40,960 and bin 448 starts exactly at the TSS
# (input position 98,304). Bins 447-449 cover the TSS bin and one neighbour on each side:
# in genome coordinates, from 128 bp below to 256 bp above the TSS. CAGE counts the 5'
# ends of capped RNAs, so this window measures transcription initiation at the promoter,
# not expression of the whole gene.

# %% [markdown]
# ## Setup

# %%
import hashlib
import json
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from memelite import fimo
from memelite.io import read_meme

import regrex as rr
from regrex.interpretation import load_target_metadata
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import indices_to_onehot, seq_to_indices
from regrex.utils.visualize_contributions import plot_contribution_scores

logger = setup_logger("gradient_attribution")
notebook_started = time.perf_counter()

# %% [markdown]
# ## Configuration

# %%
RANDOM_SEED = 42
SPECIES = "human"
CACHE_DIR = Path.home() / ".cache" / "regrex" / "tutorials" / "attribution_quickstart"

INPUT_LENGTH = 196_608
CENTRE = INPUT_LENGTH // 2  # input position of the TSS
BINS = (447, 450)  # TSS bin 448 +/- 1, end exclusive
OWN_IG = {"num_baselines": 4, "num_steps": 64}  # the locus's own cell type
CONTRAST_IG = {"num_baselines": 2, "num_steps": 32}  # the other cell type, a contrast only
MAX_RELATIVE_RESIDUAL = 0.10

SCAN_HALF_WIDTH = 300  # motif scan and metric window: TSS -300 to +300
SCAN_P_VALUE = 1e-3
LOGO_HALF_WIDTH = 150  # logos show TSS -150 to +150
TSS_CHECK_LENGTH = 40  # 5' bases of each transcript checked against the genome


@dataclass(frozen=True)
class Locus:
    """A promoter: its 0-based TSS, strand, transcript, cell type and input checksums."""

    chrom: str
    tss: int
    strand: int  # +1 or -1
    transcript: str
    cell_type: str
    sequence_sha256: str
    transcript_sha256: str

    @property
    def window_start(self) -> int:
        return self.tss - CENTRE


LOCI = {
    "HBE1": Locus(
        "chr11",
        5_269_944,
        -1,
        "NM_005330.4",
        "K562",
        "d60c921fb6488e65ea574f8a7274c45e5dd04c345f277c39f8484dc7117606a6",
        "8eaadeef062f4fb6442f64ed66ce310842034ba25decc74916e155d5aa7636b2",
    ),
    "ALB": Locus(
        "chr4",
        73_404_286,
        1,
        "NM_000477.7",
        "HepG2",
        "706e45458a04211361fd6e1f668bdd86d35447d7ff28a8d67e5e9b6e672da5e4",
        "7f056d548bc32f8ab89a70aa6e4a032fe96a0cbf62ec23016c39dec6c9d50491",
    ),
}
TRACKS = {"K562": (4828, "CNhs11250"), "HepG2": (5109, "CNhs12328")}  # Enformer index, FANTOM5 library
FACTOR_SETS = {
    "erythroid": ["MA0035.5 GATA1", "MA0493.3 KLF1", "MA0060.4 NFYA"],
    "liver": ["MA0046.3 HNF1A", "MA0047.4 FOXA2", "MA0466.4 CEBPB", "MA0114.5 HNF4A"],
}
CELL_SET = {"K562": "erythroid", "HepG2": "liver"}  # the factor set expected for each cell type
# One colour per cell type and its factor set, distinct from the logo letters.
COLOURS = {"K562": "#AA3377", "HepG2": "#8C510A", "erythroid": "#AA3377", "liver": "#8C510A"}

JASPAR_URL = "https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt"
JASPAR_SHA256 = "dd494278d356a4e170908c74d6d8eb746a2c7504d6210cd51017141f21a65b18"

# %% [markdown]
# ## Inputs
#
# | Input | Source | Version and checksum |
# |---|---|---|
# | Reference sequences | [UCSC REST API](https://api.genome.ucsc.edu/), `hg38` | SHA-256 of each upper-case 196,608 bp sequence, in `LOCI` |
# | Transcripts | [NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25499/), RefSeq `NM_005330.4` and `NM_000477.7` | versioned accessions; SHA-256 of each mRNA sequence |
# | Motifs | [JASPAR 2024](https://jaspar.elixir.no/) CORE vertebrates non-redundant, MEME format | file SHA-256 `dd494278...5b18`; [CC BY 4.0](https://jaspar.elixir.no/faq/), cite Rauluseviciute et al. 2024 |
# | Enformer weights | `enformer_official` checkpoint alias | downloaded by `Model.from_checkpoint` |
#
# All files are cached under `~/.cache/regrex/tutorials/attribution_quickstart` and
# re-verified on every run.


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


def fasta_sequence(payload: bytes) -> bytes:
    """Return the upper-case sequence of a single-record FASTA payload."""
    return b"".join(payload.split(b"\n")[1:]).upper()


def reverse_complement(dna: str) -> str:
    """Return the reverse complement of an A/C/G/T string."""
    return dna[::-1].translate(str.maketrans("ACGT", "TGCA"))


sequences = {}
for name, locus in LOCI.items():
    sequences[name] = cached_bytes(
        "https://api.genome.ucsc.edu/getData/sequence?"
        f"genome=hg38;chrom={locus.chrom};start={locus.window_start};end={locus.window_start + INPUT_LENGTH}",
        f"hg38_{locus.chrom}_{locus.window_start}_{locus.window_start + INPUT_LENGTH}.txt",
        locus.sequence_sha256,
        extract=lambda payload: json.loads(payload)["dna"].upper().encode(),
    ).decode()
    transcript = cached_bytes(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
        f"db=nuccore&id={locus.transcript}&rettype=fasta&retmode=text",
        f"{locus.transcript}.txt",
        locus.transcript_sha256,
        extract=fasta_sequence,
    ).decode()
    # The transcript's 5' end must start at the TSS, read in the gene's direction.
    if locus.strand == 1:
        genomic_start = sequences[name][CENTRE : CENTRE + TSS_CHECK_LENGTH]
    else:
        genomic_start = reverse_complement(sequences[name][CENTRE - TSS_CHECK_LENGTH + 1 : CENTRE + 1])
    if genomic_start != transcript[:TSS_CHECK_LENGTH]:
        msg = f"{name}: the first {TSS_CHECK_LENGTH} bases of {locus.transcript} do not start at the TSS."
        logger.error(msg)
        raise ValueError(msg)
    logger.info(f"{name}: {locus.transcript} starts at {locus.chrom}:{locus.tss + 1:,} ({'+-'[locus.strand < 0]})")

jaspar_path = CACHE_DIR / "JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt"
cached_bytes(JASPAR_URL, jaspar_path.name, JASPAR_SHA256)
jaspar = read_meme(str(jaspar_path))
motifs = {motif: jaspar[motif] for members in FACTOR_SETS.values() for motif in members}
logger.info(f"{len(motifs)} of {len(jaspar)} JASPAR matrices selected")

# %% [markdown]
# ## Load the model and the two tracks
#
# `contributions` runs on the module's current device, so we move Enformer to the GPU.

# %%
model = rr.Model.from_checkpoint("enformer_official")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model.module.to(DEVICE).eval()
assert model.module.input_length == INPUT_LENGTH
BIN_SIZE = model.module.bin_size
OUTPUT_START = (INPUT_LENGTH - model.module.output_bins * BIN_SIZE) // 2  # input position of output bin 0
assert OUTPUT_START + BINS[0] * BIN_SIZE < CENTRE < OUTPUT_START + BINS[1] * BIN_SIZE

metadata = load_target_metadata(SPECIES).set_index("index")
track_names = {}
for cell_type, (index, library) in TRACKS.items():
    assert metadata.loc[index, "identifier"] == library
    track_names[cell_type] = model.module.target_names[SPECIES][index]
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
        output = model.module(torch.from_numpy(seq_to_indices(dna)).long()[None].to(DEVICE))
    output = output[SPECIES] if isinstance(output, dict) else output
    profiles[name] = {cell: output[0, :, index].float().cpu().numpy() for cell, (index, _) in TRACKS.items()}
    reference_windows[name] = {cell: float(p[BINS[0] : BINS[1]].sum()) for cell, p in profiles[name].items()}

bin_offsets = OUTPUT_START + (np.arange(model.module.output_bins) + 0.5) * BIN_SIZE - CENTRE  # bin centres, bp
fig, axes = plt.subplots(2, 2, figsize=(13, 4), sharex=True, gridspec_kw={"hspace": 0.15})
for column, name in enumerate(LOCI):
    distance_kb = LOCI[name].strand * bin_offsets / 1e3
    order = np.argsort(distance_kb)
    shown = np.abs(distance_kb[order]) <= 10
    window_kb = sorted(LOCI[name].strand * (OUTPUT_START + np.array(BINS) * BIN_SIZE - CENTRE) / 1e3)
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
# Each locus gets two calls: the full settings for its own cell type, and cheaper
# settings for the other cell type, which only provides a contrast. A list of tracks in
# one call would explain both from the same forward passes, but IG still needs one
# backward pass per track, so a second track adds about half the cost of the first.


# %%
def relative_residual(result: rr.ContributionScores) -> float:
    """Return |residual| / |f(input) - mean f(baseline)| of a one-track result."""
    residual = float(result.completeness_residual[0, 0])
    return abs(residual) / abs(float(result.observed[0, 0].sum()) - residual)


def ig_settings(name: str, cell: str) -> dict[str, int]:
    """Return the IG baselines and steps for *cell*'s track at locus *name*."""
    return OWN_IG if cell == LOCI[name].cell_type else CONTRAST_IG


def explain(name: str) -> tuple[dict[str, rr.ContributionScores], float, float]:
    """Explain both tracks at *name*; return the scores by cell type, seconds and peak GPU GB."""
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    results = {}
    for cell in TRACKS:
        results[cell] = rr.contributions(
            model,
            sequences[name],
            tracks=track_names[cell],
            species=SPECIES,
            bins=BINS,
            batch_size=1,  # Enformer backward activations need one path point at a time
            seed=RANDOM_SEED,
            **ig_settings(name, cell),
        )
        logger.info(f"{name}, {cell} CAGE: relative residual {100 * relative_residual(results[cell]):.1f}%")
    seconds = time.perf_counter() - started
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else float("nan")
    logger.info(f"{name}: IG {seconds:.0f} s, peak GPU memory {peak_gb:.1f} GB")
    return results, seconds, peak_gb


ig, ig_seconds, ig_peak_gb = {}, {}, {}
ig["HBE1"], ig_seconds["HBE1"], ig_peak_gb["HBE1"] = explain("HBE1")

# %% [markdown]
# Motif hits come from a FIMO scan of the 601 bp around each TSS.


# %%
def scan(name: str) -> pd.DataFrame:
    """Return the factor-set motif hits within SCAN_HALF_WIDTH of the TSS, in input positions."""
    first = CENTRE - SCAN_HALF_WIDTH
    window = sequences[name][first : CENTRE + SCAN_HALF_WIDTH + 1]
    onehot = indices_to_onehot(torch.from_numpy(seq_to_indices(window)).long()).T[None].numpy()  # (1, 4, 601)
    hits = pd.concat([h for h in fimo(motifs, onehot, threshold=SCAN_P_VALUE) if len(h)], ignore_index=True)
    motif_set = {motif: set_name for set_name, members in FACTOR_SETS.items() for motif in members}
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


hits = {name: scan(name) for name in LOCI}


def plot_logos(name: str) -> None:
    """Plot both tracks' IG logos over the core promoter, in the gene's direction, with motif hits."""
    locus = LOCI[name]
    start, end = CENTRE - LOGO_HALF_WIDTH, CENTRE + LOGO_HALF_WIDTH + 1
    # Distinct motif intervals overlapping the logo (a palindrome hits both strands once).
    boxes = hits[name].drop_duplicates(["factor", "start", "end"])
    boxes = boxes[(boxes["end"] > start) & (boxes["start"] < end)]
    # Plot coordinates of each box, left to right in the gene's direction.
    if locus.strand == 1:
        boxes = boxes.assign(a=boxes["start"] - start, b=boxes["end"] - start)
    else:
        boxes = boxes.assign(a=end - boxes["end"], b=end - boxes["start"])
    boxes = boxes.assign(a=boxes["a"].clip(lower=0), b=boxes["b"].clip(upper=end - start)).sort_values("a")
    fig, axes = plt.subplots(len(TRACKS), 1, figsize=(16, 2.6 * len(TRACKS)), sharex=True)
    for ax, cell in zip(axes, TRACKS, strict=True):
        result = ig[name][cell]
        scores, sequence = result.scores[0, 0, start:end], result.sequences[0, start:end]
        if locus.strand == 1:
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
        ax.axvline(LOGO_HALF_WIDTH, color="black", linestyle=":", linewidth=1)
        role = "own" if cell == locus.cell_type else "contrast"
        total = float(result.observed[0, 0].sum())
        ax.set_ylabel(f"{cell} CAGE, {role}\nIG sum {total:+.1f}", color=COLOURS[cell])
        ax.set_xlabel("")
    ticks = np.arange(-LOGO_HALF_WIDTH, LOGO_HALF_WIDTH + 1, 25)
    axes[-1].set_xticks(ticks + LOGO_HALF_WIDTH, [str(t) for t in ticks])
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
            "role": "own" if cell == LOCI[name].cell_type else "contrast",
            "baselines x steps": "{num_baselines} x {num_steps}".format(**ig_settings(name, cell)),
            "prediction change": float(result.observed[0, 0].sum() - result.completeness_residual[0, 0]),
            "residual": float(result.completeness_residual[0, 0]),
            "relative residual": relative_residual(result),
        }
        for name in LOCI
        for cell, result in ig[name].items()
    ]
)
own = residuals[residuals["role"] == "own"]
assert (own["relative residual"] < MAX_RELATIVE_RESIDUAL).all(), "Integration is inadequate: raise num_steps"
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
    ends = LOCI[name].strand * (np.stack([h["start"], h["end"] - 1]) - CENTRE)  # first and last base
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
scan_window = slice(CENTRE - SCAN_HALF_WIDTH, CENTRE + SCAN_HALF_WIDTH + 1)
rows = []
for name in LOCI:
    for cell, result in ig[name].items():
        positive = np.clip(result.observed[0, 0, scan_window].sum(axis=-1), 0, None)
        for set_name in FACTOR_SETS:
            covered = np.zeros(positive.shape, dtype=bool)
            for hit in hits[name][hits[name]["set"] == set_name].itertuples():
                covered[hit.start - scan_window.start : hit.end - scan_window.start] = True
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
for ax, name in zip(axes, LOCI, strict=True):
    for i, cell in enumerate(TRACKS):
        values = enrichment[(enrichment["locus"] == name) & (enrichment["track"] == cell)]
        x = np.arange(len(FACTOR_SETS)) + (i - 0.5) * width
        ax.bar(x, values["enrichment"], width=width, color=COLOURS[cell], label=f"{cell} CAGE")
    ax.axhline(1, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(np.arange(len(FACTOR_SETS)), [f"{s} motifs" for s in FACTOR_SETS])
    own_cell = LOCI[name].cell_type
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
for name, locus in LOCI.items():
    own_cell, own_set = locus.cell_type, CELL_SET[locus.cell_type]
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
logger.info("IG per locus: " + "; ".join(f"{n} {ig_seconds[n]:.0f} s, peak {ig_peak_gb[n]:.1f} GB" for n in LOCI))
logger.info(f"Notebook total: {(time.perf_counter() - notebook_started) / 60:.1f} min")

# %% [markdown]
# ## Next: check attribution against experiment
#
# An explanation shows what the model uses; it cannot show whether the model is right.
# [Part 2](../attribution_validation_ldlr/) compares Enformer's predicted effects of
# every single-base substitution in the *LDLR* promoter with a saturation-mutagenesis
# reporter assay, and looks at where they disagree.
