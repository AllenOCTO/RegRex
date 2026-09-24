# Data Preparation Overview

Learn how to prepare your genomic data for training Enformer models.

!!! note "Looking for inference-time data handling?"
    This page covers building **Zarr datasets used during training**. If you
    want to feed DNA strings or genomic coordinates into a *trained* model
    (inference, interpretation, generation), see the
    [Sequence Containers guide](../sequence-containers.md) instead.

## Overview

Data preparation converts raw genomic files (FASTA, BED, BigWig) into ML-ready Zarr datasets that can be efficiently loaded during training.

```mermaid
graph LR
    A[FASTA<br/>Reference Genome] --> D[Zarr Dataset]
    B[BED<br/>Genomic Regions] --> D
    C[BigWig<br/>Signal Tracks] --> D
    D --> E[Training<br/>DataLoader]
```

## Training Modes

RegRex supports two primary training modes:

### Single-Species Training

Train on data from a single species (e.g., human only).

**Use when:**

- You have data for one species
- You want faster training
- Your application targets one species

**See:** [Single-Species Data Preparation](single-species.md)

### Multi-Species Training

Train jointly across multiple species using orthologous regions.

**Use when:**

- You have data for multiple species
- You want to leverage evolutionary conservation
- You need cross-species predictions

**See:** [Multi-Species Data Preparation](multi-species.md)

## Data Requirements

### Input Files

#### 1. Reference Genome (FASTA)

```bash
# Example: Human reference genome (GRCh38/hg38)
genome.fa
# or
genome.fa.gz  # Gzipped is supported
```

**Requirements:**

- Standard FASTA format
- One file per species
- Can be gzipped
- Chromosome names must match BED/BigWig files

#### 2. Genomic Regions (BED)

```bash
# Example BED file format
chr1    1000000    1200000    region1
chr1    2000000    2200000    region2
chr2    500000     700000     region3
```

**Requirements:**

- Standard BED format (at least 3 columns: chr, start, end)
- Coordinates are 0-based, half-open
- Regions should be at least as long as model input (196,608 bp recommended)

#### 3. Signal Tracks (BigWig)

```bash
# Example: Multiple BigWig files for different cell types
tracks/
├── celltype1_chip.bw
├── celltype2_chip.bw
├── celltype3_atac.bw
└── celltype4_cage.bw
```

**Requirements:**

- BigWig format (not BedGraph)
- One file per track/cell type/assay
- Coverage across genomic regions
- Matching chromosome names

### Output Format

A RegRex dataset is **self-describing and self-contained**: one Zarr *store* holds the
aligned arrays **and** the regions and tracks annotations of each species. Open it in one call with
[`open_dataset`](../../api/data.md), inspect it with `.describe()`, and load a split with
`SingleSpecieDataset.from_dataset_dir(...)`. Either the store or the directory containing
it can be passed to readers.

```console
dataset_dir/
└── data.zarr/                         # Zarr store (the dataset root)
    ├── zarr.json                      # root attrs: regrex_dataset_schema_version, regrex_annotations
    ├── human/                         # one group per species
    │   ├── seq        (N, L)          # integer-encoded DNA windows
    │   ├── target     (N, output_bins, C)   # binned signal per output track; attrs bin_size, target_length, target_mode
    │   ├── id         (N,)            # window identifiers; row i of every array and annotation
    │   └── annotations/
    │       ├── regions/<generation>/  # one row per window: chromosome, start, end, split, ...
    │       └── tracks/<generation>/   # one row per output track: track_id, description, ...
    └── mouse/ ...
```

```mermaid
graph TD
    STORE["data.zarr/<br/>store root: schema_version + annotation inventory"] --> SP["human/ &nbsp; mouse/ &nbsp; ...<br/>one group per species"]
    SP --> SEQ["seq (N, L)"]
    SP --> TGT["target (N, output_bins, C)"]
    SP --> ID["id (N,)"]
    SP --> ANN["annotations/"]
    ANN --> REGIONS["regions/&lt;generation&gt;<br/>dim region, indexed by id"]
    ANN --> TRACKS["tracks/&lt;generation&gt;<br/>dim track, indexed by track_id"]
```

| Component | Role |
|-----------|------|
| **store** (`data.zarr/`) | The dataset root; its attrs carry `regrex_dataset_schema_version` and the annotation inventory (`regrex_annotations`). |
| **species group** (`human/`) | One self-contained dataset per species. |
| **`seq`** `(N, L)` | Integer-encoded DNA windows (see the [sequence encoding contract](../../index.md)). |
| **`target`** `(N, output_bins, C)` | Binned regulatory signal per output track `C`. |
| **`annotations/regions/<generation>`** | One row per window: required `chromosome`, `start`, `end`; optional split assignments (e.g. `split`, `fold_0`) and specificity (`specificity_score`, `is_specific`). Aligned row-for-row to the arrays via `id`. |
| **`annotations/tracks/<generation>`** | One row per output track, indexed by `track_id` (the ordered track names), plus identity metadata such as `description`. |

The **schema version** on the store root describes how the arrays are laid out (currently `2`).
The **annotation inventory** (`regrex_annotations`) names, independently, which generation of
`regions` and `tracks` is authoritative for each species.

### Regions and tracks annotations

Each annotation is an [`xarray.Dataset`](https://docs.xarray.dev/) of 1-D variables along its
axis dimension (`region` or `track`), stored under `<species>/annotations/<axis>/<generation>`.
Only integer, float, boolean and string variables are supported. Missing values are explicit:
a float variable may hold `NaN` unless required; integer, boolean and string variables cannot
be missing.

- **`regions`** -- dimension `region`, indexed by `id`. Row *i* describes `seq[i]`, `target[i]`
  and `id[i]`. Requires `chromosome`, `start`, `end`; optional variables include split
  assignments (several schemes may coexist, e.g. `split` and `fold_0`; values are `train`,
  `val`, `test` or `unassigned`) and specificity (`specificity_score`, `is_specific`).
- **`tracks`** -- dimension `track`, indexed by `track_id`. Row *j* describes
  `target[:, :, j]`; optional variables include identity metadata such as `description`.

### Reading annotations

Use `regrex.data.dataset_store.resolve` to read a registered annotation:

```python
from regrex.data.dataset_store import resolve

regions = resolve(store_path, "human", "regions").read()   # pandas.DataFrame
tracks = resolve(store_path, "human", "tracks").dataset()  # xarray.Dataset
```

Presence is always checked. With the default `verify=True`, `resolve` also checks row count,
alignment (`regions` against `id`; `tracks` against `target`'s track axis) and the logical
digest, raising `InvalidAnnotationError` on any violation and `MissingAnnotationError` when
nothing is registered. `SingleSpecieDataset`/`ZarrDataModule` always resolve both `regions` and
`tracks`; their `verify_annotations` argument controls whether the full contract runs once at
construction (`True`, the default) or only presence is checked (`False`, with the loaded
content's cache identity marked `verified: False` instead of reusing the registered digest).

`open_dataset(...)` is a lighter, read-only survey: it discovers whichever `regions`/`tracks`
annotations are registered per species (without requiring or verifying them) and reports their
variables/row counts through `RegRexDataset.describe()`.

With `split_config.method: annotation`, the dataset's own `regions` annotation must carry the
configured split column (default `split`).

### Integrity, replacement and cache identity

Replacing an annotation (recomputing specificity, overwriting a split column, ...) writes a new
generation, verifies it, and only then switches the inventory entry to it; a failed write or
verification leaves the previous generation authoritative, and the superseded generation is
deleted after the switch. This is a preparation step run by one writer while no process reads
the dataset -- concurrent writers, or reading while writing, are unsupported.

- **Digest.** An annotation's digest is a SHA-256 over its *logical* content: variable names,
  order, logical dtypes and values. Rechunking or moving the store leaves it unchanged;
  changing any value, dtype, variable or row order changes it. Provenance attrs are excluded.
- **Verification** happens once per dataset construction (or explicitly via
  `RegRexDataset.verify_annotations()`), never per sample. `open_dataset()` and `.describe()`
  read attributes and array metadata only.
- **Cache identity.** Every annotation a dataset actually reads enters its cache identity as
  `{axis, n_rows, sha256}`, never its filesystem path. A verified reference reuses the
  registered digest; with verification disabled, it is digested from what is on disk and
  marked `verified: False`. A relocated, unchanged dataset keeps its identity.

To convert a dataset with Parquet annotations, see the [conversion instructions](conversion.md).

## Quick Comparison

| Feature | Single-Species | Multi-Species |
|---------|---------------|---------------|
| **Species** | 1 | 2+ |
| **Data Requirement** | Lower | Higher |
| **Training Speed** | Faster | Slower |
| **Model Complexity** | Simpler | More complex |
| **Cross-Species Transfer** | No | Yes |
| **Orthology Required** | No | Yes |

## Workflow

### Single-Species Workflow

1. Prepare input files (FASTA, BED, BigWigs)
2. Create Zarr dataset using data preparation scripts
3. Define chromosome splits for train/val/test
4. Configure DataModule in Hydra
5. Start training

**Time:** ~2-4 hours for typical dataset

### Multi-Species Workflow

1. Prepare input files for each species
2. Obtain orthology mappings (e.g., from Ensembl)
3. Create Zarr datasets for each species
4. Align orthologous regions
5. Create coordinated train/val/test splits
6. Configure multi-species DataModule
7. Start training

**Time:** ~4-8 hours for typical dataset

## Data Preparation Tools

Datasets are built through the Hydra-configured `zarr_build` entry point, not a direct
function call: the build reads a `preprocess` config (genome, regions, bigWigs, window and
bin sizes) from `conf/` and writes the store with its registered `regions`/`tracks` annotations.

```bash
uv run python -m regrex.data.zarr_build preprocess=single_species
```

See the [single-species](single-species.md), [multi-species](multi-species.md), and
[published TFRecords](published-tfrecords.md) guides for the config fields and end-to-end
steps; use `open_dataset` (above) to load and inspect the result.

## Best Practices

### Region Selection

- **Size**: Use regions ≥ 196,608 bp for full context
- **Coverage**: Ensure BigWig coverage across regions
- **Balance**: Balance training set across chromosomes

### Data Splits

- **Train/Val/Test**: Use chromosome-based splits (recommended)
- **Held-out Chromosomes**: Reserve chr1-chr3 for validation/testing
- **Balance**: Ensure similar amounts of data per split

### Quality Control

- **Check Coverage**: Verify BigWig coverage is complete
- **Validate Regions**: Ensure BED regions are within chromosome bounds
- **Test Loading**: Run a quick dataloader test before full training

### Storage

- **Compression**: Zarr automatically compresses data
- **Chunks**: Default chunking is optimized for sequential access
- **Location**: Use fast storage (NVMe SSD) for best performance

## Troubleshooting

### Common Issues

**Chromosome name mismatch:**

```python
# FASTA uses "chr1", but BED/BigWig use "1"
# Solution: Use chromosome name mapping
chromosome_mapping = {"1": "chr1", "2": "chr2", ...}
```

**BigWig coverage gaps:**

```python
# Missing values in BigWig for some regions
# Solution: Fill missing values with zeros (handled automatically)
```

**Memory issues during preparation:**

```python
# Processing large datasets
# Solution: Process chromosomes sequentially, not all at once
```

## Next Steps

Choose your data preparation guide:

- **[Single-Species Guide](single-species.md)**: Step-by-step for single-species data
- **[Multi-Species Guide](multi-species.md)**: Step-by-step for multi-species data

After data preparation:

- **[Training Guide](../training.md)**: Train your first model

## See Also

- [Data Module API](../../api/data.md): API documentation for data loading
