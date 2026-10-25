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
# # Building and exploring a peak-regression dataset in memory
#
# Which regions have signal concentrated in one cell type? Build a dataset from
# regions, FASTA and named bigWigs, inspect it, and score specificity before deciding
# whether to save it. No configuration dictionary or output dataset path is required.
#
# This CPU example uses four **synthetic** regions and three synthetic tracks. It
# demonstrates the API, not evidence of biological specificity. It runs in about a
# minute without downloads. Only the tiny FASTA/BED/bigWig inputs are initially on
# disk; the dataset itself is held in memory until the explicit persistence section.
#
# | Step | Python API |
# | --- | --- |
# | Build in memory | `Data.from_bigwigs(...)` |
# | Inspect selected rows and tracks | `data.isel(...).target()` |
# | Score the selected population | `data.specificity(...)` |
# | Save the prepared data | `data.to_zarr(path)` |
# | Build a large dataset directly on disk | `Data.from_bigwigs(..., output=path)` |

# %% [markdown]
# ## Small reproducible inputs
#
# The measurements are deliberately simple: one broad region, two track-specific
# regions, and one silent region. Change a track selection below to see why the
# population and selected cell types matter.

# %%
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyBigWig

from regrex import Data
from regrex.utils.sequence_encoding import NUC_TO_IDX, NUM_BASES

scratch = TemporaryDirectory(prefix="regrex-genomic-tutorial-")
workdir = Path(scratch.name)
rng = np.random.default_rng(42)
chromosome_length = 12000
bases = [base for base, index in NUC_TO_IDX.items() if index < NUM_BASES]
fasta_file = workdir / "genome.fa"
fasta_file.write_text(">chr1\n" + "".join(rng.choice(bases, chromosome_length)) + "\n")
regions = pd.DataFrame(
    {
        "chromosome": ["chr1"] * 4,
        "start": [1000, 3500, 6500, 9500],
        "end": [1500, 4000, 7000, 10000],
    }
)
bed_file = workdir / "peaks.bed"
regions.to_csv(bed_file, sep="\t", header=False, index=False)
activities = {
    "broad": [4.0, 1.0, 0.0, 0.0],
    "cell_A": [4.0, 9.0, 0.0, 0.0],
    "cell_B": [4.0, 0.0, 10.0, 0.0],
}
bigwigs = {}
for name, signal in activities.items():
    path = workdir / f"{name}.bw"
    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([("chr1", chromosome_length)])
        bw.addEntries(regions.chromosome.tolist(), regions.start.tolist(), ends=regions.end.tolist(), values=signal)
    bigwigs[name] = path

# %% [markdown]
# ## Build and inspect
#
# The model input is 2,114 bp, with signal averaged across the central 500 bp.
# `bp_centered` expresses base-pair centering even though the input is not a
# multiple of 500. Three stored flank bases on each side support later shifting;
# `seq()` returns the unshifted 2,114-bp model input.
#
# Track order follows the `bigwigs` mapping. Targets default explicitly to
# continuous and tracks to unstranded; supply `target_metadata` and `track_strands`
# when those declarations differ. These are defaults, not inferences from values.

# %%
data = Data.from_bigwigs(
    regions=bed_file,
    genome=fasta_file,
    bigwigs=bigwigs,
    species="human",
    sequence_length=2114,
    target_length=500,
    bin_size=500,
    target_alignment="bp_centered",
    aggregation_method="mean",
    shift_pad=3,
)
assert data.preview()["source"] == "memory"
assert data.seq().shape == (4, 2114)
assert data.target().shape == (4, 1, 3)
pd.DataFrame(data.target()[:, 0, :], columns=data.tracks.track_id, index=data.sequences.id)

# %% [markdown]
# Each row has one value per track. The broad region has `[4, 4, 4]`, while the
# cell-B region has `[0, 0, 10]`. This is the contrast the proportion score measures.

# %%
np.testing.assert_allclose(data.target()[:, 0, :], np.array(list(activities.values())).T)
data.preview()

# %% [markdown]
# ## Score and explore specificity
#
# `proportion` is the maximum signal divided by the sum across selected tracks.
# Silent regions score zero. The `std` rule flags scores strictly greater than
# the population mean plus one standard deviation. Scores and flags are returned;
# this call does not modify annotations or automatically filter training data.

# %%
scores, metadata = data.specificity(method="proportion", rule="std", std_threshold=1.0, chunk_size=2)
assert metadata["n_total"] == 4
np.testing.assert_allclose(scores.specificity, [1 / 3, 0.9, 1.0, 0.0])
scores.head()

# %% [markdown]
# Now compare only the first three regions and the broad/cell-A tracks.
# The cell-B-only region becomes silent. The cutoff is recomputed over these
# three regions, not over all rows in the original dataset.

# %%
selected = data.isel(sequences=[0, 1, 2], tracks=[0, 1])
selected_scores, selected_metadata = selected.specificity(method="proportion", chunk_size=2)
assert selected_metadata["track_ids"] == ["broad", "cell_A"]
assert selected_metadata["n_total"] == 3
np.testing.assert_allclose(selected_scores.specificity, [0.5, 0.9, 0.0])
selected_scores.head()

# %% [markdown]
# ## Save only when needed
#
# `to_zarr` saves the already prepared values, annotations, shift flanks and masks.
# It returns a disk-backed `Data`; the original remains in memory. The destination
# must be new. Save before using worker processes or distributed training: in-memory
# objects are process-owned and cannot be pickled. Training also requires an explicit
# split; construction does not invent one.

# %%
saved = data.to_zarr(workdir / "prepared.zarr")
reopened = Data(workdir / "prepared.zarr")
np.testing.assert_array_equal(reopened.seq(), data.seq())
np.testing.assert_array_equal(reopened.target(), data.target())
assert saved.preview()["source"] == "store"

# %% [markdown]
# ### Stream a larger build directly to disk
#
# For inputs too large for RAM, provide `output` during construction instead.
# Both routes use the same extraction and validation code. This form writes DNA
# and targets in bounded batches; coordinates and annotation tables still use RAM.
# `batch_size` controls extraction, `n_workers` controls bigWig readers, and
# `chunk_size` controls storage layout. The sole writer remains in the parent process.
# Memory estimates are checked, but they are not hard process-memory limits.

# %%
streamed = Data.from_bigwigs(
    regions=regions,  # a coordinate-only DataFrame is also accepted
    genome=fasta_file,
    bigwigs=bigwigs,
    species="human",
    sequence_length=2114,
    target_length=500,
    bin_size=500,
    target_alignment="bp_centered",
    shift_pad=3,
    batch_size=2,
    output=workdir / "streamed.zarr",
)
np.testing.assert_array_equal(streamed.seq(), data.seq())
np.testing.assert_array_equal(streamed.target(), data.target())
streamed.preview()

# %% [markdown]
# ## Use your own motor-cortex inputs
#
# For the Zemke motor-cortex workflow, substitute the downloaded genome FASTA,
# merged-peaks BED and sorted cell-type bigWigs in the constructor above:
#
# ```python
# fasta_file = genome_dir / "genome.fa"
# bed_file = data_dir / "peaks" / "merged_peaks.bed"
# bigwigs = {
#     path.stem: path
#     for path in sorted((data_dir / "bigwigs" / "subclass_CPM_TSS_insertion_10bp").glob("*.bw"))
# }
# ```
#
# The synthetic runtime does not predict the cost of a full consensus-peak build.
# Use `output=...` for that build if the DNA, targets and annotations will not fit
# comfortably in RAM. No automatic fallback writes data to disk.
#
# BED coordinates are 0-based and half-open. The DataFrame form requires exactly
# `chromosome`, `start`, `end`; it does not silently carry other columns as annotations.
# Duplicate adjusted regions fail rather than being silently deduplicated.
# Missing FASTA chromosomes are skipped with warnings, as in the existing builder.
# FASTA indexing can create an adjacent `.fai` file even for an in-memory dataset.

# %%
# Remove only this tutorial's temporary input and output directory.
scratch.cleanup()
