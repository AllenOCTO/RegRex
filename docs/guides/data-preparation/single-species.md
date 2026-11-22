# Single-Species Dataset Preparation

This guide walks you through preparing a single-species zarr dataset for training sequence models.

!!! tip "Python first"
    Construct a dataset in memory from existing FASTA, BED and bigWig inputs:

    ```python
    from regrex import Data

    data = Data.from_bigwigs(
        regions="peaks.bed",
        genome="genome.fa",
        bigwigs={"Astro": "Astro.bw", "Vip": "Vip.bw"},
        species="human",
        sequence_length=2114,
        target_length=500,
        bin_size=500,
        target_alignment="bp_centered",
        shift_pad=3,
        target_metadata={"target": {"kind": "continuous"}},
    )
    scores, metadata = data.compute_specificity(method="proportion", persist=False)
    saved = data.to_zarr("prepared.zarr")  # optional; does not change data
    ```

    For a large build, pass `output="prepared.zarr"` directly to `from_bigwigs`
    to stream DNA and targets to disk instead of constructing the full store in RAM.

## Python construction boundaries

Both Python construction destinations and the configuration builder below use
the same extraction, padding, aggregation and annotation publication code.
There is no hidden temporary dataset on disk for an in-memory build. FASTA
indexing may still create an adjacent `.fai` input index.

Construction always reads bigWigs with the Rust-based `pybigtools` core dependency.
Scalar targets reuse the construction `batch_size` for temporary BED queries
(including in-memory builds); profiles use exact raw-value reads, not zoom summaries.
Each raw read is capped at 1,000,000 bases: float64 values require 8,000,000 bytes
(about 8 MB) per worker. This conservative allocation guard is not a tuned optimum
or a total-memory limit. `batch_size` bounds region count, not individual region
length. The read cap does not change bin boundaries or aggregation denominators. Temporary files
and readers are cleaned up on success or failure. With `n_workers > 1`, one process
pool is reused across all batches of a species build; only the parent writes Zarr.
The reader is recorded as `bigwig_backend: pybigtools` in annotation provenance.

Uncovered bases contribute zero, and means divide by the **full bin width**:
100 bp at signal 10 within a 500-bp window gives mean 2; an uncovered window gives
zero. Bins overlapping synthetic padding are instead zero-valued **invalid** bins.
Only BigWig signal files are accepted, not BigBed interval files. Explicitly stored
NaN or infinite measurements overlapping queried biological bins fail with the
track path and genomic coordinates, for both scalar/profile and mean/sum modes.
This check reads original records before aggregation: missing-value filling must
not turn a stored NaN into valid zero signal. Nonfinite records outside the queried
spans are not inspected. Failed public construction does not publish a dataset.
`pybigwig` remains available for writing tracks and independent signal utilities.

| Concern | Behavior |
| --- | --- |
| Regions | BED first three columns, or a DataFrame with exactly `chromosome`, `start`, `end`; 0-based, half-open |
| Identity and order | Input row order and bigWig mapping order are preserved; IDs derive from adjusted coordinates |
| Invalid input | Invalid coordinates and duplicate adjusted regions fail; missing FASTA chromosomes are skipped with warnings |
| Geometry | Stored shift flanks and padding/invalid-target counts survive `to_zarr` and reopen |
| Scientific declarations | Missing target kind and strand remain unknown; declare them with `target_metadata` and `track_strands` when required by the task or augmentation |
| Execution | `batch_size` and `n_workers` control extraction; one parent process writes; `chunk_size` controls storage only |
| Persistence | `output` must be a new local path; staged publication cleans up on failure; no concurrent writers |
| Memory | Estimates include the memory destination and extraction buffers; no silent disk fallback or hard RSS guarantee |
| Large builds | Direct disk construction keeps DNA/target buffers bounded, but region tables and annotations still grow with row count |
| Training | Declare a split explicitly and persist before multiprocessing; in-memory `Data` is process-owned |

`data.compute_specificity()` reads targets in row batches, returns scores, flags and
parameters, and publishes scores and flags for a full stored species by default.
Pass `persist=False` for in-memory data, subset views, or read-only scoring.
Scores use the selected tracks. Only selected rows with fully valid target windows
contribute to the cutoff. Rows with invalid windows keep their IDs and receive a
`NaN` score and an `is_specific` flag of `False`. Selecting different tracks or
rows can therefore change both scores and flags. Negative targets are clipped to
zero, and silent rows score zero. Scoring requires at least one valid row and
rejects non-finite values in valid rows. It is not an automatic finetuning filter.

`Data.to_zarr()` exports already prepared values and geometry; it currently loads
the selected values into memory. Use construction-time `output` for datasets too
large for that export path. Preparation parameters and input-coordinate fingerprints
are recorded in annotation provenance; in-memory `Data.config` cannot replay a
process-local store, while the persisted object's config records its store path.

Keep chunk defaults unchanged until representative local/NFS loader and training
measurements justify a change. Larger extraction batches and hash reads remain
bounded, but region metadata scales with dataset size. FASTA locality/coalescing
and model-training throughput need separate evaluation.

## Fit normalization weights from Zarr

```python
from regrex import Data

data = Data("prepared.zarr").select(species="human")
scores, stats = data.compute_specificity(method="gini", persist=True)
data.fit_peak_normalization(
    input_space="cpm",
    output_space="normalized_cpm",
    fit_scope="dataset",
    fit_population="prepared-v1/all-rows",
)
normalized = Data("prepared.zarr").select(species="human").isel(sequences=[0]).normalized_target()
```

Publish specificity on the full stored species. Publication saves
`specificity_score` and `is_specific` as sequence annotations without changing
targets. Windows with target-invalid bins keep their stored IDs, receive a NaN
score and a false flag, and do not enter the population threshold. Use
`persist=False` to score a selection without writing. To replace scores or
regenerate missing provenance, use `persist=True, overwrite=True`. After a
write, related views of the same `Data` object see the updated annotations;
reopen independently created `Data` objects before reading them again.
The fit uses the saved numeric scores, not the `is_specific` flags, and computes its
low-specificity cutoff over the valid fitting rows. For training-only fitting,
explicitly select the training rows before calling `fit_peak_normalization` and
set `fit_scope="train"`. A split declaration alone does not select training rows.
All tracks must remain in store order. Explicitly selecting all rows or tracks
in their stored order is equivalent to leaving that axis unselected.

Use `method="gini"` for CREsted-style fitting. Proportion scores are also supported
but use a different cutoff statistic. Fitting verifies
that scores describe the current targets by scanning the source in bounded reads,
then saves the weights and fitting provenance as species metadata in Zarr. Use
`return_weights=True` to also get the weights keyed by track ID, or `overwrite=True`
to replace an existing fit. `normalized_target()` reads the saved weights directly
from Zarr and applies them to the selected rows without refitting. It allocates
the selected result and processes at most `chunk_size` rows at once. Select fewer
rows if the result itself is too large. Neither call rewrites the raw target array or
stores a separate normalized array.

### Lower-level target processing

`regrex.data.targets.peak_normalization.PeakNormalizationFitter` implements the
[CREsted peak-scaling approach](https://crested.readthedocs.io/en/latest/api/_autosummary/crested.pp.normalize_peaks.html)
through the shared `TargetFitter` / `TargetTransform` contracts. It consumes a
reusable `TargetChunkSource` of scalar targets `(B, 1, C)` and returns a fitted
`PeakNormalization` stage for `TargetPipeline`. It does not modify source
values or write datasets. There is currently no CLI or automatic training-loader
integration for this stage.

The caller must supply `input_space`, a distinct `output_space`, `fit_scope`
(`"dataset"` or `"train"`), and `fit_population` identifying the dataset revision
and selected rows. The source must contain exactly that population: the fitter
does not perform or verify a split. Dataset-wide fitting uses validation/test
distributions; choose training-only fitting for experiment-learned preprocessing.
Reuse the resulting weights on held-out data and later subsets without refitting.
Keep the recorded track order when applying them.

For each track, fitting selects the top fraction of peaks above `peak_threshold`,
then keeps peaks with Gini strictly below the population mean minus
`gini_std_threshold` standard deviations. As in CREsted, a `1e-7` offset is added
only for Gini scoring, not for thresholds on peak height or for fitting weights.
Each retained mean is scaled to the largest retained mean across tracks. Unlike
CREsted's reversed NumPy sort, RegRex breaks ties at the top-k cutoff by preferring
earlier source rows, so selection is consistent across chunk sizes. This can
change the fitted weights or whether a track has any qualifying peaks.
Empty selections fail explicitly rather than substituting unit weights.
Defaults are `peak_threshold=0`, `gini_std_threshold=1`, and `top_k_percent=0.01`
(a fraction, not a percentage from 0 to 100).

Fitting makes two chunked passes and retains one Gini score per valid row plus
per-track top candidates. It excludes invalid bins and rejects negative or
nonfinite valid measurements. The stage record saves fitting-population provenance,
a digest of the ordered valid fitting values, selection parameters, ordered tracks,
and fitted weights. `TargetPipeline.fingerprint` identifies the fitted processing.
The value digest is not a dataset/row-ID fingerprint; the caller must identify the
source revision and row selection in `fit_population`.

Save `transform.record.to_dict()` as JSON and reconstruct with
`PeakNormalization(TargetStageRecord.from_dict(saved_record))`.
Apply with `TargetPipeline([transform]).forward_chunk(chunk)` to preserve invalid
fill values. The inverse divides by the weights, up to floating-point rounding.
Application is differentiable and preserves floating-point dtype and device.
Scaling uses higher precision for low-precision inputs before casting the result
back, and raises if the result overflows the output dtype.
Normalization-weight plots, persisted derived-target views, and specificity
publication against those views are separate from this low-level fitting API.

## Prerequisites

### Required Software

- Docker installed and running for the optional input-preparation commands below;
  the Python constructor itself does not require Docker.
- `uv` environment synced from the repository

### Required Docker Images

Pull the necessary biocontainer images:

```bash
docker pull quay.io/biocontainers/samtools:1.22.1--h96c455f_0
docker pull quay.io/biocontainers/bedtools:2.31.1--h13024bc_3
docker pull quay.io/biocontainers/ucsc-bigwigaverageoverbed:482--h0b57e2e_0
```

## Input Data Requirements

You will need the following input files:

1. **Genome FASTA file**: Reference genome sequence (e.g., `hg38.fa`)
2. **Genomic windows (BED file)**: Regions to extract sequences and signals from
3. **Signal tracks (bigWig files)**: One file per cell type/assay

## Step-by-Step Guide

### Declare target kind and track strands

Declare scientific meaning under each species, alongside its input paths:

```yaml
species:
  human:
    fasta: /path/to/genome.fa
    bed: /path/to/peaks.bed
    bigwigs:
      Astro: /path/to/Astro.bw
    target_metadata:
      target: {kind: continuous}
    track_strands:
      Astro: "."
```

Omitted or null declarations remain unknown and emit an actionable warning.
Neither `continuous` nor unstranded is inferred. Builds are allowed without them;
training requires kind only when the selected task depends on it, and requires
strandedness when reverse-complement (RC) augmentation is enabled.
Kinds are `counts`, `continuous`, `binary`, or `categorical` (which also requires
`class_order`). Strands must cover exactly the bigWig track IDs: `+`, `-`, or `.`
(explicitly unstranded, not unknown). The builder validates and publishes these
declarations; training reads them automatically. In-place rebuilds must resolve to
the same declarations as the existing store; use a new output path to change them.
Explicit incomplete or invalid mappings are rejected rather than filled in.
Strand declarations do not establish reverse-complement
pairing for stranded tracks.

### Repair missing declarations without rebuilding

First verify the assay's meaning from its source; do not infer it from filenames
or array dtype. Stop all readers and writers (training workers included) and back
up the store. Publication requires **one writer and no concurrent readers**.
For a verified continuous, unstranded assay:

```python
from regrex import Data
from regrex.data.storage.annotation_access import add_annotation_variable
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.target_storage import publish_target_metadata

store, species = "/path/to/dataset.zarr", "human"
tracks = resolve(store, species, "tracks").read()
publish_target_metadata(store, species, {"target": {"kind": "continuous"}})
add_annotation_variable(
  store, species, "tracks", "strand", ["."] * len(tracks),
  description="Verified unstranded assay.", role="strand",
)
# Reopen after publication; reconstruct Training as well, since it captures a snapshot.
data = Data(store).select(species=species)
assert data.stranded is False
assert data.target_metadata["target"]["kind"] == "continuous"
```

Publish only the missing fields; existing declarations are not silently overwritten.
For stranded data supply `+`/`-` values **in the stored track order** shown by
`tracks["track_id"]`, not a list sorted independently. Before RC, also publish
`track_strand_pair` on the source target array: one zero-based reciprocal partner
index per stored track. For example, tracks `[assay_plus, assay_minus, atac]` with
strands `["+", "-", "."]` use `[1, 0, 2]`. Partners must measure the same assay on
opposite strands; unstranded tracks pair to themselves. RegRex checks indices and
strand compatibility, but cannot infer biological assay pairing. Use a task whose
RC policy permits stranded tracks; the packaged scalar peak tasks do not.

```python
import zarr

# Only for the verified three-track example above, under the same exclusive access.
zarr.open_group(store, mode="a")[species]["target"].attrs["track_strand_pair"] = [1, 0, 2]
```

If a prior build already wrote inferred `continuous` / `.` metadata, it cannot be
distinguished automatically from a user declaration. Audit those stores against
their producing configuration and assay documentation. For corrections use
`publish_target_metadata(..., replace=True)` and
`add_annotation_variable(..., overwrite=True)` deliberately, or rebuild to a new
path. Keep the repaired declarations in the build configuration for reproducibility.

### Choose target-window alignment

`sequence_length` is the nominal DNA input width. `target_length` is the measured
region's width, and preprocessing `bin_size` is its signal aggregation width.
Choose `target_alignment` explicitly when preparing cropped targets:

- **`bin_grid` (default):** crop on the model-output bin grid. Both input and
  target lengths must be divisible by `bin_size`. For 2048 bp of input, 128-bp
  bins and seven output bins, the target span is `[512, 1408)`, not the
  bp-centred `[576, 1472)`.
- **`bp_centered`:** centre the measurement in base pairs with
  `start = (sequence_length - target_length) // 2`. Only the target length must
  be divisible by `bin_size`; the input need not cover whole aggregation bins.
  An odd excess base is dropped on the right. This is appropriate for scalar
  measurements such as a central peak mean, not a substitute for profile alignment.

For M1 DilatedCNN, add these fields to your preprocessing preset alongside the
FASTA, BED, BigWig and output paths:

```yaml
sequence_length: 2114
target_length: 500
bin_size: 500
target_alignment: bp_centered
aggregation_method: mean
shift_pad: 3
```

This scores exactly `[807, 1307)` relative to the nominal input start and produces
targets shaped `(N, 1, C)`. The stored sequence contains 2120 bases; the loader
serves the nominal 2114-bp crop. `shift_pad` does not move the target interval.
DilatedCNN's model-interface `bin_size=1` describes its scalar output contract,
not the experimental aggregation width: keep preprocessing `bin_size=500`.
Target bins overlapping chromosome padding remain invalid and are masked.

The sequence annotation records `left_pad`/`right_pad` for the nominal input
and `wide_left_pad`/`wide_right_pad` for the full stored window, including shift
flanks. The loader masks the full window before cropping and reverse complement,
so synthetic flank bases remain invalid even when shifted into the model input.
Real genomic `N` bases remain valid content. A store with a `shift_pad` flank
requires both wide-padding variables for every crop, centered or shifted; without
them, rebuild the dataset or publish the variables with
`regrex.data.storage.annotation_access.set_annotation_variables`.

If `target_length` is omitted, it defaults to `sequence_length`. If **both**
`bin_size` and `target_length` are omitted, BED-region mode scores
each original BED interval as one value; alignment is not applicable.

New stores record `target_alignment` (`null` for BED-region mode), nominal
`sequence_length`, `target_length`, and `bin_size` on the target array. Sequence
annotation provenance records alignment and `shift_pad` as well. These fields
allow the nominal target span to be reconstructed independently of storage
flanks. Stores without alignment metadata must not be assumed to be bp-centred;
consult their producing configuration/revision or rebuild them. Never switch
to bp centering automatically when a profile configuration fails divisibility.

### Coordinate contract: preparation to loss and export

The contract uses the shared crop helpers and the model's own output geometry:

| Concept | Representation | Meaning |
| --- | --- | --- |
| Input length | `sequence_length` | Nominal model input in bp, excluding stored shift flanks. |
| Measured region | `[start, end)` | Half-open bp interval relative to the nominal input. |
| Aggregation width | Preprocessing `bin_size` | Experimental bp aggregated into each stored target bin. |
| Placement | `target_alignment` | Explicit `bp_centered` measurement or `bin_grid` placement. |
| Predictions | Model `output_geometry`, `bin_size`, `output_bins` | Scalar response or spatial bins on the model-output grid. |

The loader resolves the measured region from `target_length`, `bin_size`,
`target_alignment`, and `sequence_length` using the same helper as preparation.
It emits `target_coordinates = [input_length, start, end, aggregation_width]`
per sample (batched shape `(B, 4)`). No redundant coordinate attributes need to
be persisted. Derived target arrays inherit source geometry; conflicting geometry
is invalid, since target transformations do not move bins.

For spatial outputs, training requires equal bin widths, compatible bin origins,
and coverage of the entire prediction interval. Target and target-mask indices
come from the same input-relative mapping, including crops of pre-cropped targets.
A seven-bin `[576, 1472)` measurement is therefore rejected against predictions
over `[512, 1408)`, despite identical shapes. Fine-tuning checks this **before**
the adapter receives targets for its loss. Scalar outputs require one measured
value but do not equate the model interface `bin_size=1` with experimental bp.
Without an explicit target mask, scalar measurement validity is computed over
the measured region, not a one-bp model-interface bin.

Storage flanks do not change this nominal coordinate frame. Stochastic shifting
remains input jitter with fixed labels, not a remeasurement or rebinning of signal;
the served `shift` records that intentional perturbation. Reverse complement is
allowed only for symmetric stored spans and flips targets and masks together.
Full-window padding validation still applies.

**Incomplete metadata:** a store without explicit placement cannot establish this
coordinate contract. The loader warns and retains the historical model-grid
assumption for such stores; it does not write inferred placement back to disk.
This compatibility path cannot detect an incorrectly placed legacy target. Verify
the producing configuration/revision and publish the complete geometry, or rebuild,
before relying on coordinate validation. An explicitly declared placement with
missing or inconsistent companion fields is rejected. BED-region/table scalar
responses have no fixed spatial grid and are not assigned an invented interval.
Track selection, reordering, and export preserve geometry attributes unchanged.

### 1. Index the FASTA File

Before processing, ensure your FASTA file is indexed:

```bash
docker run --rm -v /path/to/fasta/:/path/to/fasta \
  quay.io/biocontainers/samtools:1.22.1--h96c455f_0 \
  samtools faidx /path/to/fasta/<genome>.fa
```

This creates a `.fai` index file alongside your FASTA file.

### 2. Prepare Genomic Windows

You can either:

- Use a pre-defined set of genomic regions (e.g., consensus peak set)
- Generate sliding windows across the genome

#### Option A: Using Pre-defined Regions

If you already have a BED file with your regions of interest, ensure it has 4 columns:

```console
chr1    10000   206608  chr1_10000_206608
chr1    108304  304912  chr1_108304_304912
...
```

#### Option B: Generate Sliding Windows

???+ info "Removing blacklisted regions"

  You might want to remove blacklisted regions or chromosomes before creating windows. To do that, you can use `bedtools subtract` to exclude blacklisted regions from your genome.

  ```bash
  data_dir=/path/to/data
  genome_file=${data_dir}/path/to/genome.fa.fai
  genome_regions_file=${data_dir}/path/to/genome_regions.bed
  blacklisted_file=${data_dir}/path/to/blacklist.bed
  genome_filtered_file=${data_dir}/path/to/genome_regions_filtered.bed

  cat ${genome_file} | awk -v OFS="\t" '{print $1, 0, $2}' > "${genome_regions_file}"
  docker run --rm -v "${data_dir}:${data_dir}" \
    quay.io/biocontainers/bedtools:2.31.1--h13024bc_3 \
    bedtools subtract \
      -a "${genome_regions_file}" \
      -b "${blacklisted_file}" \
    > "${genome_filtered_file}"
  ```

To create sliding windows (196,608 bp windows sliding by 98,304 bp):

=== "Sliding windows from genome"

```bash
data_dir=/path/to/data
genome_file=${data_dir}/path/to/genome.fa.fai
windows_file=${data_dir}/path/to/genome_windows.bed

docker run --rm -v "${data_dir}:${data_dir}" \
  quay.io/biocontainers/bedtools:2.31.1--h13024bc_3 \
  bedtools makewindows \
    -g "${genome_file}" \
    -w 196608 \
    -s 98304 \
  | awk '{print $0"\t"$1"_"$2"_"$3}' \
  > "${windows_file}"

num_windows=$(wc -l < "${windows_file}")
echo "Created ${num_windows} windows"
```

=== "or blacklisted filtered regions"

```bash
data_dir=/path/to/data
genome_filtered_file=${data_dir}/path/to/genome_regions_filtered.bed
windows_file=${data_dir}/path/to/genome_windows.bed

window_size=196608
step_size=65536

docker run --rm -v "${data_dir}:${data_dir}" \
  quay.io/biocontainers/bedtools:2.31.1--h13024bc_3 \
  bedtools makewindows \
    -b "${genome_filtered_file}" \
    -w "${window_size}" \
    -s "${step_size}" \
  | awk '{print $0"\t"$1"_"$2"_"$3}' \
  | awk '($3 - $2) == '"${window_size}"' ' \
  > "${windows_file}"

num_windows=$(wc -l < "${windows_file}")
echo "Created ${num_windows} windows"
```

**Parameters:**

- `-g`: Genome file (FAI format)
- `-w`: Window size in bp (196,608 bp)
- `-s`: Step size in bp (65,536 bp = ~33% overlap)

??? note "Why these sizes?"

  The window sizes in Enformer come from the original Basenji2 setup, with one important modification.

  Basenji2 used 131,072 bp input sequences generated by sliding windows. Enformer extends each input sequence to **196,608 bp**, while keeping the same central prediction target region. Internally, the model crops the central **114,688 bp** for prediction. The extra context (the flanking sequence), according to the paper, improves long-range modeling.

  Importantly, the train/val/test splits are **not** created by simple sliding windows across the genome. Instead, the authors:

  1. Divided both the human and mouse genomes into **1 Mb regions**.
  2. Built a bipartite graph linking human and mouse 1 Mb regions if they shared >100 kb of syntenic alignment (hg38–mm10).
  3. Partitioned connected components of this graph into train/val/test sets.

  This ensures homologous regions from human and mouse end up in the same split.

  The final dataset sizes reported in the paper (human genome) are:

- 34,021 training
- 2,213 validation
- 1,937 test
    (Total: 38,171 sequences)

  When we generate 196,608 bp sliding windows ourselves with a step size of 65,536 bp, we obtain **43,359 windows**, which is larger than the 38,171 reported. This difference is expected because:

- The paper’s dataset is restricted to 1 Mb regions that pass the cross-species alignment (>100 kb synteny).
- Regions are partitioned at the 1 Mb level before extracting sequences.
- Some regions are excluded due to the homology constraint.
- We currently do not apply cross-species filtering.

  When using 196,608 bp windows with a 98,304 bp step (~50% overlap) and without filtering blacklisted regions, we obtained 31,669 windows, which is also different from the published number. This discrepancy likely comes from:

- Not reproducing the 1 Mb partitioning procedure.
- Not enforcing the syntenic alignment requirement.
- Differences in filtering and genome masking steps.

  In our setup, we will generate all windows first and then perform chromosome-based train/val/test splits later. This differs from Enformer’s cross-species graph-based splitting strategy.

### 3. Prepare Signal Tracks

Ensure you have bigWig files for each cell type or assay. These files should contain normalized signal values (e.g., counts per million, RPKM, etc.).

#### File naming convention

```console
celltype_A.bw
celltype_B.bw
celltype_C.bw
```

### 4. Create Configuration File

Create a YAML configuration file describing your dataset. Use `conf/preprocess/demo/single_species.yaml` as a template:

```yaml
sequence_length: 196608      # Length of sequences to extract
bin_size: 128                # Bin size for aggregating signal
batch_size: 8                # Training batch size
n_workers: 4                 # Number of data loading workers
aggregation_method: mean     # How to aggregate signal within bins (mean, or other operation allowed by pyBigWig.stats type)
store_seq_onehot: false      # Whether to store one-hot encoded sequences
alignment_dir: null          # Single-species: no alignments needed
out_zarr: /path/to/output/dataset.zarr

species:
  Homo_sapiens:
    fasta: /path/to/genome.fa
    bed: /path/to/windows.bed
    chrom_mapping: null      # Optional chromosome name mapping
    target_metadata:
      target: {kind: continuous}  # This example uses continuous, unstranded signal.
    track_strands:
      celltype_A: "."
      celltype_B: "."
      celltype_C: "."
    bigwigs:
      celltype_A: /path/to/celltype_A.bw
      celltype_B: /path/to/celltype_B.bw
      celltype_C: /path/to/celltype_C.bw
```

**Key parameters:**

- `sequence_length`: Must match your window size
- `bin_size`: Sequences will be binned at this resolution (196608 bp ÷ 128 bp/bin = 1536 bins)
- `aggregation_method`:
  - `mean`: Average signal in each bin
  - other options allowed by [pyBigWig.stats type](https://github.com/deeptools/pyBigWig/tree/7300b0a4599e7f72085c3c27c19b375e3a2c2cc0?tab=readme-ov-file#compute-summary-information-on-a-range); be careful when choosing `sum` as it is [*not* sum, but sth closer to mean](https://github.com/deeptools/pyBigWig/blob/7300b0a4599e7f72085c3c27c19b375e3a2c2cc0/libBigWig/bwStats.c#L376-L397)

### 5. Build the Zarr Dataset

Run the preprocessing script with your configuration:

```bash
uv run python -m regrex.data.preparation.zarr_build preprocess=single_species
```

This will:

1. Extract sequences from the FASTA file for each window
2. Aggregate signal from bigWig files into bins
3. Store everything in a zarr archive at the specified `out_zarr` path

**Expected output structure:**

```console
dataset.zarr/
└── Homo_sapiens/
    ├── seq/                  # Sequences (if store_seq_onehot=true)
    ├── target/               # Signal values [n_windows, n_bins, n_celltypes]
    ├── id/                   # Window identifiers
    └── annotations/
        ├── sequences/        # Window coordinates (sequence annotation)
        └── tracks/           # Track identity (tracks annotation)
```

See [Datasets](../datasets.md#layout) for the annotation layout.

### 6. Verify the dataset

You can verify the dataset was created correctly by checking dimensions:

```python
import zarr

dataset = zarr.open('/path/to/output/dataset.zarr', mode='r')
print(f"Target shape: {dataset['Homo_sapiens']['target'].shape}")
# Expected: (n_windows, n_bins, n_celltypes)
```

## Loading data for training

Use the data module to load batches during training:

```python
from omegaconf import OmegaConf
import hydra
from pathlib import Path
from regrex.utils import setup_logger

# Setup
logger = setup_logger("data_loader")
with hydra.initialize_config_dir(config_dir=str(Path("conf").resolve()), version_base=None):
    cfg = hydra.compose(
        config_name="config_train",
        overrides=["data=single_species", "datamodule=profile", "data.zarr_root=/path/to/dataset.zarr", "seed=42"],
    ).data

logger.info("Configuration:")
logger.info(OmegaConf.to_yaml(cfg))

# Instantiate data module
datamodule = hydra.utils.instantiate(cfg)
datamodule.setup(stage="train")

# Get data loaders
train_loader = datamodule.train_dataloader()
val_loader = datamodule.val_dataloader()
test_loader = datamodule.test_dataloader()

# Inspect a batch
for batch in train_loader:
    logger.info(f"Batch keys: {list(batch.keys())}")
    logger.info(f"Sequence shape: {batch['seq'].shape}")
    logger.info(f"Target shape: {batch['target'].shape}")
    break
```

**Batch structure:**

- `batch['seq']`: Sequence `[batch_size, seq_length]` (A=0, C=1, G=2, T=3, N=4)
- `batch['target']`: Target data `[batch_size, n_bins, n_celltypes]`
- `batch['index']`: Index id that can be mapped back to genomic coordinates from the `sequences` annotation

Optionally, if similarity data is included:

- `batch['similarity']`: Similarity scores `[batch_size, n_species]`
- `batch['similarity_species']`: Species corresponding to similarity scores

## Example: toy dataset

For a complete working example, see the toy dataset creation in the repository:

```bash
# Create toy genome subset
docker run --rm -v /data/:/data \
  quay.io/biocontainers/samtools:1.22.1--h96c455f_0 \
  samtools faidx /data/genomes/hg38.fa \
    chr20:10000000-12000000 \
    chr21:10000000-12000000 \
    chr22:10000000-12000000 \
  | sed "s/:10000000-12000000//g" \
  > tests/fixtures/toy_dataset/chr20-22_subset.fa

# Build toy dataset
uv run python -m regrex.data.preparation.zarr_build preprocess=demo/single_species
```

See `tests/fixtures/toy_dataset/` for the complete example.

To build a toy dataset without a reference genome, generate one from synthetic sequence.
`scripts/create_toy_dataset.py` writes a random FASTA, two bigWig tracks and tiled BED windows,
then builds a narrow scalar store and a wide binned store:

```bash
uv run python scripts/create_toy_dataset.py --output-dir toy_dataset
uv run python regrex/train.py data=demo/narrow datamodule=demo/synthetic \
    model=dilated_cnn task=peak_regression name=toy \
    data.zarr_root=toy_dataset/narrow/narrow.zarr
```

Use `data=demo/wide` with `data.zarr_root=toy_dataset/wide/wide.zarr` for the binned store.

### Sanity Check (Optional)

First, generate window-level summaries by aggregating the bigWig signal over the windows:

```bash
mkdir -p tests/fixtures/toy_dataset/sanity_checks

for s in signal1 signal2; do
  docker run --rm -v "$PWD:$PWD" -w "$PWD" \
    quay.io/biocontainers/ucsc-bigwigaverageoverbed:482--h0b57e2e_0 \
    bigWigAverageOverBed \
      tests/fixtures/toy_dataset/genomic_data/bigwigs/${s}.bw \
      tests/fixtures/toy_dataset/genomic_data/sliding_windows.bed \
      tests/fixtures/toy_dataset/sanity_checks/${s}.tab
done
```

Then check that the created dataset matches these summaries:

```python
import pandas as pd
import zarr

from regrex.data.storage.annotation_storage import resolve

# Registered sequence annotation from the built dataset
df = resolve("tests/fixtures/toy_dataset/dataset.zarr", "Homo_sapiens", "sequences").read()

# Columns in bigWigAverageOverBed output: name size covered sum mean0 mean
signal1_df = pd.read_csv(
    "tests/fixtures/toy_dataset/sanity_checks/signal1.tab",
    sep="\t",
    header=None,
)
signal2_df = pd.read_csv(
    "tests/fixtures/toy_dataset/sanity_checks/signal2.tab",
    sep="\t",
    header=None,
)

signal1_df.columns = ["id", "size", "covered", "expected_signal1", "mean0", "mean"]
signal2_df.columns = ["id", "size", "covered", "expected_signal2", "mean0", "mean"]

dataset = zarr.open("tests/fixtures/toy_dataset/dataset.zarr", mode="r")
targets = dataset["Homo_sapiens"]["target"][:].sum(axis=1)

df["signal1"] = targets[:, 0]
df["signal2"] = targets[:, 1]

df = df[["id", "signal1", "signal2"]]

# Join expected values from bigWigAverageOverBed outputs
df = df.merge(signal1_df[["id", "expected_signal1"]], on="id")
df = df.merge(signal2_df[["id", "expected_signal2"]], on="id")

# Convert sums to per-bin, if the dataset stores per-bin values aggregated over 128-bp bins
df["es1"] = df["expected_signal1"] / 128
df["es2"] = df["expected_signal2"] / 128

df["correct1"] = df["signal1"].round() == df["es1"].round()
df["correct2"] = df["signal2"].round() == df["es2"].round()

# Inspect any mismatches
df.query("not correct1 or not correct2")
```
