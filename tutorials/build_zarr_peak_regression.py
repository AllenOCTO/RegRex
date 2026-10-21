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
# a RegRex dataset from human motor cortex data published in Zemke et al. 2023, then opens it read-only 
# to inspect the stored DNA and signal arrays and score cell-type specificity.
#
# | Stage | Call | What it does |
# | --- | --- | --- |
# | Build | `build_from_cfg(cfg)` | Reads FASTA + BED + bigWigs, writes the `.zarr` dataset |
# | Read | `Data(path).select(...)` | Opens the store read-only for inspection |
# | Summarise | `data.preview()` | Counts, input length, target shapes, missing declarations |
# | Score | `compute_specificity(...)` | Flags cell-type-specific regions from stored targets |

# %% [markdown]
# ## Setup
#
# This tutorial uses human motor cortex 10X Multiome data from Zemke et al. 2023 which is available from S3:
#
# ```bash
# aws s3 sync s3://regrex-data/genomes/human/ ./data/genomes/human/
# aws s3 sync s3://regrex-data/tutorial/M1-human-zemke/ ./data/M1-human-zemke/
# ```

# %%
from pathlib import Path
from pprint import pprint

from regrex import Data
from regrex.data.specificity import compute_specificity
from regrex.data.zarr_build import build_from_cfg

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
# `build_from_cfg` builds the dataset from Python. We will walk through the config below, which 
#  describes the shape of each training example:
#
# - Each example spans a `2114`-bp DNA window. The model reads the whole window but only predicts
#   signal over the central `500` bp (`bp_centered` alignment), leaving ~800 bp of context on each
#   side to inform that prediction.
# - Setting `bin_size` equal to `target_length` averages the central region down to a single value
#   per track, so every example produces one number per cell type.
# - `shift_pad` keeps 3 extra bases on each side so you can later jitter the input left or right as
#   a data augmentation, without having to re-read the genome.

# %%
cfg = {
    "out_zarr": zarr_root,
    "sequence_length": 2114,  # DNA bases supplied to the model
    "target_length": 500,     # width of the measured region
    "bin_size": 500,          # average all 500 bases into one value per track
    "target_alignment": "bp_centered", # place that region at the center of the DNA sequence.
    "aggregation_method": "mean",
    "shift_pad": 3,  # enable optional input shifting by up to 3 extra bases.
    "store_seq_onehot": False,
    "batch_size": 2048,
    "chunk_size": 8,
    "n_workers": 16,
    "species": {
        "human": {
            "fasta": str(fasta_file),
            "bed": str(bed_file),
            "chrom_mapping": None,
            "bigwigs": bigwigs,
        }
    },
}
build_from_cfg(cfg)
print("Store written to", zarr_root)

# %% [markdown]
# ## Exploring and summarizing the dataset
#
# The `Data` object gives a read-only view; `preview()` reports on counts, the input length, target shapes and
# any undeclared fields.

# %%
data = Data(zarr_root).select(species="human")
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
# To enable finetuning of models `compute_specificity` flags regions whose signal is specific to one cell type. 
# Here we showcase the `proportion` score with the `std` rule one standard deviation above the mean to determine a cutoff.

# %%
specificity, meta = compute_specificity(
    zarr_root,
    "human",
    method="proportion",
    rule="std",
    std_threshold=1.0,
    aggregator="mean_all",
    chunk_size=8192,
)
print("Specificity summary:", meta)
print(specificity.head().to_string(index=False))