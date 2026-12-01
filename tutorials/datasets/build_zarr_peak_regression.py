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
# # Building a Zarr dataset for peak regression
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
# | Build | `Data.from_bigwigs(..., output=path)` | Reads FASTA + BED + bigWigs into a `.zarr` store on disk |
# | Summarise | `data.preview()` | Counts, input length, target shapes, missing declarations |
# | Score | `data.compute_specificity(persist=True)` | Saves scores and flags on the stored regions |

# %% [markdown]
# ## Setup
#
# This tutorial uses human motor cortex 10X Multiome data from Zemke et al. 2023, published in the
# public `regrex-data` bucket. The first run downloads the files it reads, about 10 GB: the hg38
# FASTA and its index (3.3 GB), the merged peaks (20 MB) and 19 per-cell-type bigWigs (6.8 GB).
# `pooch` checks each file's SHA-256 and caches it, so later runs reuse the downloads. Set
# `REGREX_DATA_CACHE` to choose the cache directory; the default is your user cache.
#
# **Requirements:** install RegRex with the
# [notebooks extra](../../../getting-started/installation/#from-github-into-your-own-project)
# (`regrex-bio[notebooks]`, or `uv sync --extra notebooks` in a checkout), which provides `pooch`.
# Runs on a CPU; allow about 10 GB of disk for the downloads plus space for the built store.

# %%
from pathlib import Path
from pprint import pprint

import pooch
from IPython.display import display

from regrex import Data

BIGWIGS = "tutorial/M1-human-zemke/bigwigs/subclass_CPM_TSS_insertion_10bp/"
inputs = pooch.create(
    path=pooch.os_cache("regrex"),
    env="REGREX_DATA_CACHE",  # set this variable to cache the files elsewhere
    base_url="https://regrex-data.s3.amazonaws.com/",
    registry={
        "genomes/human/genome.fa": "sha256:5be01555d98347fdb3714dc84c6f77c9d8bc774adcf32c6f7a8fa06f5baf5e51",
        "genomes/human/genome.fa.fai": "sha256:3b425de206296a5c8053023fa5ca61da43cfe78c1737c12e58c83367c7e83c21",
        "tutorial/M1-human-zemke/peaks/merged_peaks.bed": "sha256:25d5252cad84fd7ffebc816888b665866aaf7adb670a1d34a93abd9410fe086f",
        f"{BIGWIGS}Astro.bw": "sha256:c217599f2ce82bc0d7dc5cfd77c39b2e5a0d8dbe334e4d3ac35a6f0ed8689a06",
        f"{BIGWIGS}Chandelier.bw": "sha256:29a8b1b66b3c0dd5ad7b20e61e7d844dc306c44d28d935aa4a4fee3077987304",
        f"{BIGWIGS}Endo-VLMC.bw": "sha256:f314fbe00c1bc484c1f5c2d75cd57d9f534911e9681f7033abf543d6c863791a",
        f"{BIGWIGS}L2_3_IT.bw": "sha256:90adcb81fc72b68751dc694121b4ccb0c6f32bb5916f913ad9c24ae2ab8705f2",
        f"{BIGWIGS}L5_6_NP.bw": "sha256:9a6b77b17856f68e29ad6bf7198a4f57715b1265507be4d800d10536246d97a9",
        f"{BIGWIGS}L5_ET.bw": "sha256:f42a1c6c0efc968019345935011a19f671ce4d6f0cc40978e57cbd635c6c10f6",
        f"{BIGWIGS}L5_IT.bw": "sha256:4f7db0534b7a30a91616c12e61cc5b837a199f81767576f5ddd776ef7c30d9cd",
        f"{BIGWIGS}L6_CT.bw": "sha256:c169ea58ce0000123fdf961385fb6f4985ed270227a14c3dc0b108bd2547783b",
        f"{BIGWIGS}L6_IT.bw": "sha256:c04f239d075c7c924b9101c896b81700654df48e7cf2c2bdb86a66e880141853",
        f"{BIGWIGS}L6_IT_Car3.bw": "sha256:b839d05bfe68059acef087095848fd5e0e2780bfc2c058570335363c88da0940",
        f"{BIGWIGS}L6b.bw": "sha256:482ab416bc2c6354befcde6cfdbe3c4c7ba766051543f7259a636cd63db587a8",
        f"{BIGWIGS}Lamp5.bw": "sha256:6a2f8d9c462c8af298bcb267d22bcb6c276fad06e9052f0847a8ccf2b7c4f30b",
        f"{BIGWIGS}Micro-PVM.bw": "sha256:28858e8b17e82fa0db4b18322717ee3c2dc98d94d7df33146c79f63b0d2d208c",
        f"{BIGWIGS}OPC.bw": "sha256:ed3cd57287a84f3a9c3976d21f55aeb1d030a63ca08d24f8361967ad801e1026",
        f"{BIGWIGS}Oligo.bw": "sha256:5f64d6555a5897333cc8fdc14e6fdbccd878cc60630115de666416bf3e17d786",
        f"{BIGWIGS}Pvalb.bw": "sha256:f72f4d6e23ac213f7534e7341c8de95c321cb0cacdd8dc7c5428462251c69469",
        f"{BIGWIGS}Sncg.bw": "sha256:ca88f0b55e59bcdac56142f5bbd3d5008ca41e122470ee0240bfd2c16c12a7a6",
        f"{BIGWIGS}Sst.bw": "sha256:1d5dda2ac1b15068a6f81608192bf953d774b7421a94380c847c78b7382e381d",
        f"{BIGWIGS}Vip.bw": "sha256:5a693163090e30e14fba1fd077cb416eb0304e1a2729afda09211dd7c2c85752",
    },
)

out_dir = Path("zarr/M1/human")  # where the built .zarr store is written
out_dir.mkdir(parents=True, exist_ok=True)
zarr_root = str(out_dir.joinpath("M1_human"))  # path to the built .zarr store

# %% [markdown]
# ### Fetch the input files
#
# The genome FASTA, the merged-peaks BED and the per-cell-type bigWigs are the inputs to the
# dataset. The FASTA index is fetched next to the FASTA so the genome can be read without
# re-indexing.

# %%
fasta_file = inputs.fetch("genomes/human/genome.fa", progressbar=True)
inputs.fetch("genomes/human/genome.fa.fai")
bed_file = inputs.fetch("tutorial/M1-human-zemke/peaks/merged_peaks.bed")
bigwigs = {
    Path(name).stem: inputs.fetch(name, progressbar=True) for name in inputs.registry if name.startswith(BIGWIGS)
}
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
# - `track_strands` declares each track's strand. snATAC-seq bigWigs are unstranded, so every
#   track gets `"."`. Training reads this declaration before it enables reverse-complement
#   augmentation: flipping the DNA of a stranded (`+`/`-`) track would also require swapping it
#   with its opposite-strand partner, so a store without strands stops a reverse-complement run
#   with `strandedness is undeclared`.
# - `output` writes the store straight to disk in bounded batches instead of holding the whole
#   dataset in memory. The build never overwrites: re-running over an existing path raises
#   `FileExistsError`, so delete `zarr/M1/human/M1_human` first to rebuild.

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
    track_strands=dict.fromkeys(bigwigs, "."),  # snATAC-seq signal is unstranded
    output=zarr_root,  # build directly on disk; never overwrites an existing store
)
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
