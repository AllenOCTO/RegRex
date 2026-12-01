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
# # Building a Zarr dataset for peak-regression.
#
# To train a RegRex peak-regression model on your own data, you need:
#
# 1. A consensus regions BED file containing all the regions of interest.
# 2. A set of bigWig files (one per cell type).
# 3. A genome FASTA file.
#
# RegRex reads these into a persistent Zarr dataset store that records for every region: the DNA,
# the signal, track metadata and annotations used during training. This tutorial showcases how to build
# a RegRex dataset from human motor cortex data published in Zemke et al. 2023, inspects the DNA and
# signal arrays, and saves cell-type specificity scores for finetuning.
#
# | Stage | Call | What it does |
# | --- | --- | --- |
# | Build | `Data.from_bigwigs(...)` | Reads FASTA + BED + bigWigs into a dataset |
# | Write | `data.to_zarr(path)` | Persists the dataset as a `.zarr` store |
# | Summarise | `data.preview()` | Counts, input length, target shapes, missing declarations |
# | Score | `data.compute_specificity(persist=True)` | Saves scores and flags on the stored regions |

# %% [markdown]
# ## Setup
#
# This tutorial uses human motor cortex 10X Multiome data from Zemke et al. 2023. The files are in
# the public `regrex-data` S3 bucket, so no AWS account is needed (`--no-sign-request`). Download
# only what the tutorial reads, about 10 GB in total: the hg38 FASTA (3.3 GB), the merged peaks
# (20 MB) and 19 per-cell-type bigWigs (6.8 GB):
#
# ```bash
# S3=s3://regrex-data
# aws s3 cp --no-sign-request $S3/genomes/human/genome.fa ./data/genomes/human/
# aws s3 cp --no-sign-request $S3/genomes/human/genome.fa.fai ./data/genomes/human/
# aws s3 cp --no-sign-request $S3/tutorial/M1-human-zemke/peaks/merged_peaks.bed ./data/M1-human-zemke/peaks/
# aws s3 sync --no-sign-request --exclude "*" --include "*.bw" \
#   $S3/tutorial/M1-human-zemke/bigwigs/subclass_CPM_TSS_insertion_10bp/ \
#   ./data/M1-human-zemke/bigwigs/subclass_CPM_TSS_insertion_10bp/
# ```

# %%
from pathlib import Path
from pprint import pprint

from IPython.display import display

from regrex import Data

# Edit these to the locations you downloaded the tutorial data into.
genome_dir = Path("data/genomes/human")  # from s3://regrex-data/genomes/human/
data_dir = Path("data/M1-human-zemke")  # from s3://regrex-data/tutorial/M1-human-zemke/
out_dir = Path("zarr/M1/human")  # where the built .zarr store is written
out_dir.mkdir(parents=True, exist_ok=True)

zarr_root = str(out_dir.joinpath("M1_human"))  # path to the built .zarr store

# %% [markdown]
# ### Organize input files
#
# The genome FASTA, merged-peaks BED and the per cell-type bigWigs are input to the zarr dataset.

# %%
fasta_file = genome_dir.joinpath("genome.fa")
bed_file = data_dir.joinpath("peaks", "merged_peaks.bed")
bigwig_dir = data_dir.joinpath("bigwigs", "subclass_CPM_TSS_insertion_10bp")

# We identify the `bigwigs` and map track names to file paths.
# %%
bigwigs = {path.stem: str(path) for path in sorted(bigwig_dir.glob("*.bw"))}
print(f"{len(bigwigs)} tracks:", ", ".join(bigwigs))

# %% [markdown]
# ## Configure and build the Zarr dataset
#
# `Data.from_bigwigs` builds the dataset directly from the input files. The arguments below
# describe the shape of each training example:
#
# - Each example spans a `2114`-bp DNA window. The model reads the whole window but only predicts
#   signal over the central `500` bp (`bp_centered` alignment), leaving ~800 bp of context on each
#   side to inform that prediction.
# - Setting `bin_size` equal to `target_length` averages the central region down to a single value
#   per track, so every example produces one number per cell type.
# - `shift_pad` keeps 3 extra bases on each side so you can later jitter the input left or right as
#   a data augmentation, without having to re-read the genome.

# %%
data = Data.from_bigwigs(
    regions=bed_file,  # BED path or coordinate DataFrame
    genome=fasta_file,
    bigwigs=bigwigs,
    species="human",
    sequence_length=2114,  # DNA bases supplied to the model
    target_length=500,  # width of the measured region
    bin_size=500,  # average all 500 bases into one value per track
    target_alignment="bp_centered",  # center the measured region in the DNA sequence
    shift_pad=3,  # enable optional input shifting by up to 3 extra bases
    target_metadata={"target": {"kind": "continuous"}},  # bigWig signal, not class labels
)
data = data.to_zarr(zarr_root)
print("Store written to", zarr_root)

# %% [markdown]
# ## Exploring and summarizing the dataset
#
# `preview()` reports on counts, the input length, target shapes and any undeclared fields.

# %%
summary = data.preview()
pprint(summary, sort_dicts=False)

print("\nTracks (stored order):")
print(data.tracks.to_string(index=False))

# %% [markdown]
# ### Exploring DNA and signal arrays
#
# `seq()` returns the DNA with stored shift flanks removed and no augmentation;
# `target()` returns the aggregated signal with shape `(sequences, bins, tracks)`.

# %%
sample = data.isel(sequences=[0, 1, 2], tracks=[0, 1, 2, 3, 4])
print("DNA preview (first 60 bases):")
for sequence_id, dna in zip(sample.sequences["id"], sample.seq(as_str=True), strict=True):
    print(f"  {sequence_id}: {len(dna)} bases; {dna[:60]}...")

targets = sample.target()
print("\nTarget shape (sequences, bins, tracks):", targets.shape)
print("Track order:", sample.tracks["track_id"].tolist())
print(targets)

# %% [markdown]
# ## Score cell-type specificity
#
# What fraction of a region's signal comes from its most active cell type? The `proportion`
# score answers this question. Among regions with fully valid target windows, those above the
# mean score plus one standard deviation are flagged as specific. Use `persist=True` on the full
# stored species to save `specificity_score` and `is_specific` for later finetuning.
# To explore a subset without changing the store, use
# `sample.compute_specificity(method="proportion", persist=False)` instead; its scores and
# cutoff reflect only the selected cell types and regions.

# %%
specificity, meta = data.compute_specificity(
    method="proportion",
    rule="std",
    std_threshold=1.0,
    aggregator="mean_all",
    chunk_size=8192,
    persist=True,
)
display(
    f"{meta['n_specific']} of {meta['n_valid']} valid regions exceed "
    f"the specificity cutoff of {meta['score_threshold']:.3f}."
)
display(specificity.head())
saved = Data(zarr_root).sequences
assert (saved["is_specific"] == (saved["specificity_score"] > meta["score_threshold"])).all()
