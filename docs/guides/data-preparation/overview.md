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

A RegRex dataset is **self-describing and self-contained**, following the same mental
model as AnnData/`.h5ad`: one Zarr *store* holds the aligned arrays **and** the per-window
coordinate/annotation tables of each species. Open it in one call with
[`open_dataset`](../../api/data.md), inspect it with `.describe()`, and load a split with
`SingleSpecieDataset.from_dataset_dir(...)`. Either the store or the directory containing
it can be passed to readers.

```console
dataset_dir/
└── data.zarr/                         # Zarr store (the dataset root)
    ├── zarr.json                      # root attrs: regrex_dataset_schema_version, regrex_table_inventory
    ├── human/                         # one group per species
    │   ├── seq        (N, L)          # integer-encoded DNA windows
    │   ├── target     (N, output_bins, C)   # binned signal per cell type / track
    │   ├── id         (N,)            # window identifiers; row i of every array and table
    │   ├── tables/
    │   │   ├── coords/                # native table: chrom/start/end/id, padding, fold/split, ...
    │   │   └── specificity/           # optional native table: id, specificity, is_specific
    │   └── attrs      celltype_names, bin_size, target_length, target_mode, ...
    └── mouse/ ...
```

```mermaid
graph TD
    STORE["data.zarr/<br/>store root: schema_version + table inventory"] --> SP["human/ &nbsp; mouse/ &nbsp; ...<br/>one group per species"]
    SP --> SEQ["seq (N, L)"]
    SP --> TGT["target (N, output_bins, C)"]
    SP --> ID["id (N,)"]
    SP --> TABLES["tables/"]
    SP --> ATTR["attrs: celltype_names, bin_size, ..."]
    TABLES --> COORDS["coords (native table)"]
    TABLES --> SPEC["specificity (native table, optional)"]
```

Reading the layout in AnnData terms:

| Component | Role | AnnData analogue |
|-----------|------|------------------|
| **store** (`data.zarr/`) | The dataset root; its attrs carry `regrex_dataset_schema_version` and the table inventory. | The `.h5ad` file |
| **species group** (`human/`) | One self-contained dataset per species. | One `AnnData` object |
| **`seq`** `(N, L)` | Integer-encoded DNA windows (see the [sequence encoding contract](../../index.md)). | `.obs`-indexed inputs |
| **`target`** `(N, output_bins, C)` | Binned regulatory signal per cell type / track `C`. | `.X` |
| **`attrs`** | `celltype_names`, `bin_size`, `target_length`, `target_mode`, and source-specific keys. | `.uns` |
| **`tables/<kind>`** | Per-window coordinates/padding (`coords`) and optional specificity (`specificity`), aligned row-for-row to the arrays via `id`. | `.obs` |

The **schema version** on the store root describes how the arrays were built.
The table inventory is versioned independently; both describe the dataset's structure.

### Native tables

Each table is a Zarr group of ordinary Zarr arrays, laid out like an AnnData `dataframe`
(so `anndata.io.read_elem` can read it; RegRex itself does not depend on `anndata`):
numeric and boolean columns are plain arrays, strings are variable-length UTF-8 arrays,
and categoricals and nullable columns are small `codes`/`categories` or `values`/`mask`
groups. Large columns live in arrays; attributes only hold small descriptors such as
`regrex_provenance` (for example the specificity method and thresholds).

- **Row alignment.** A table has a default `0..N-1` index and a unique, non-null `id`
  column that must equal `<species>/id` exactly. Writers check this in
  full; a verifying reader re-checks it in bounded chunks. Rows are never reordered.
- **Types.** bool, int8-64, uint8-64, float32/64, str (nulls allowed), pandas nullable
  `Int*`/`UInt*`/`boolean`, and categoricals of str/int/float/bool. Anything else
  (datetimes, mixed objects, lists, float16, ...) raises a `TypeError` naming the column;
  nothing is coerced to strings. String columns read back as `object` with `None` for
  nulls.
- **Order.** Column order and row order are part of the table and survive a round trip.

### Reading dataset tables

`SingleSpecieDataset` (and anything built on it: DataModules, orthology indexing,
specificity filtering) reads exactly one thing for `coords`/`specificity`: a **registered
native Zarr table**:

- Required tables must be present and registered in the store's inventory.
  A missing registration or missing table raises an actionable `FileNotFoundError`.
- A registered native table that no longer matches its digest raises `ValueError` (or, with
  `verify_tables=False`, loads anyway -- its cache identity then reflects the table's
  *current* content, not the stale registration).

Builders and editing scripts publish registered tables inside the dataset.

`open_dataset(...)` enforces the same boundary. It succeeds only when every species has a
registered, present native `coords` table. A registered specificity table, when present, must also
be native and present. This detects incomplete datasets before training.

With `split_config.method: orthology`, the dataset's own coords table must carry the
`split` column.

### Integrity and cache identity

The store root carries a **table inventory**: for every registered native table its kind,
store-relative location, row count, logical digest, and the tool that produced it.
Builders and scripts register a table only after writing it successfully, so the inventory
never advertises a table that does not exist. The inventory uses `version: 2` to identify
its format.

- **Digest.** A native table's digest is a SHA-256 over its *logical* content: column names, order, logical dtypes,
  values and nulls. Rechunking, recompression or moving the dataset does not change it;
  changing any value, dtype, column or row order does. Provenance attributes are
  excluded, and per-column digests are stored to name the column that changed.
- **Verification** happens once per dataset construction (or explicitly via
  `RegRexDataset.verify_tables()`), never per sample. It reads only the table's columns,
  not `seq` or `target`. `open_dataset()` and `.describe()` read attributes and array
  metadata only.
- **Cache identity.** Every native table a dataset actually reads enters its cache identity,
  never its filesystem path. Verified registered tables reuse their registered logical digest;
  with verification disabled, the table is digested from what is on disk and marked
  `verified: false`. Native identities carry `storage: "zarr"`. A relocated, unchanged
  dataset keeps its identity.
- **Partial writes and concurrency.** A rewrite is stored as a new immutable generation,
  read back and matched against its digest, and only then published by changing the inventory
  pointer. A failed write or failed inventory update leaves the previous generation registered
  and readable. Unregistered generations are ignored and may be cleaned up later. Concurrent
  writers of one inventory are not supported.

For datasets created with earlier releases, see the separate
[dataset migration instructions](migration.md).

!!! note "Target-processing additions (#411)"
    The in-flight target-processing work adds derived `target__<pipeline_id>` arrays inside
    each species group and a top-level `target_processing/` group describing how they were
    produced. These are **not** present on `dev`; `open_dataset` lists any `target__*`
    arrays it finds and ignores non-species groups.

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
bin sizes) from `conf/` and writes the store with its registered native tables.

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
