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
model as AnnData/`.h5ad`: a single dataset directory holds a Zarr *store* plus a
co-located `tables/` directory of tabular sidecars. Open it in one call with
[`open_dataset`](../../api/data.md), inspect it with `.describe()`, and load a split with
`SingleSpecieDataset.from_dataset_dir(...)`.

```console
dataset_dir/
├── data.zarr/                         # Zarr store (the dataset root)
│   ├── zarr.json                      # root attrs: regrex_dataset_schema_version
│   ├── human/                         # one group per species
│   │   ├── seq        (N, L)          # integer-encoded DNA windows
│   │   ├── target     (N, output_bins, C)   # binned signal per cell type / track
│   │   ├── id         (N,)            # window identifiers (match coords rows)
│   │   └── attrs      celltype_names, bin_size, target_length, target_mode, ...
│   └── mouse/ ...
└── tables/
    ├── human_coords.parquet           # per-window chrom/start/end + padding
    └── human_specificity.parquet      # optional per-region specificity flag
```

```mermaid
graph TD
    DIR["dataset_dir/"] --> STORE["data.zarr/<br/>store root + schema_version"]
    DIR --> TABLES["tables/"]
    STORE --> SP["human/ &nbsp; mouse/ &nbsp; ...<br/>one group per species"]
    SP --> SEQ["seq (N, L)"]
    SP --> TGT["target (N, output_bins, C)"]
    SP --> ID["id (N,)"]
    SP --> ATTR["attrs: celltype_names, bin_size, ..."]
    TABLES --> COORDS["&lt;species&gt;_coords.parquet"]
    TABLES --> SPEC["&lt;species&gt;_specificity.parquet (optional)"]
```

Reading the layout in AnnData terms:

| Component | Role | AnnData analogue |
|-----------|------|------------------|
| **store** (`data.zarr/`) | The dataset root; its attrs carry `regrex_dataset_schema_version`. | The `.h5ad` file |
| **species group** (`human/`) | One self-contained dataset per species. | One `AnnData` object |
| **`seq`** `(N, L)` | Integer-encoded DNA windows (see the [sequence encoding contract](../../index.md)). | `.obs`-indexed inputs |
| **`target`** `(N, output_bins, C)` | Binned regulatory signal per cell type / track `C`. | `.X` |
| **`attrs`** | `celltype_names`, `bin_size`, `target_length`, `target_mode`, and source-specific keys. | `.uns` |
| **`tables/*.parquet`** | Per-window coordinates/padding and optional specificity, aligned row-for-row to the arrays via `id`. | `.obs` |

The **schema version** on the store root lets a reader tell how a store was built. Stores
written before it existed report version `0` ("unspecified") and are read on a graceful
legacy path rather than rejected.

### Table inventory

The store root also carries a **table inventory**: the list of sidecars the dataset owns,
each with its dataset-relative path, row count, SHA-256 digest, kind, and the tool that
produced it. Builders register a table only after writing it successfully, so the
inventory never advertises a file that does not exist.

At load time a registered table is verified once (presence + digest):

- a **missing** registered coords table raises instead of silently falling back to
  all-valid masks;
- a **stale** table (content changed since registration) raises with instructions to
  re-run the builder;
- an **unregistered** table — any dataset built before the inventory — keeps loading on
  the legacy path with a warning.

Verification happens once per dataset construction (or explicitly via
`RegRexDataset.verify_tables()`), never per sample. Pass `verify_tables=False` to
`SingleSpecieDataset`/`ZarrDataModule` to skip it; the evaluation cache identity then
digests the sidecars as they are on disk (marked `verified: false`) instead of trusting
the registered digest, so a cache is never reused for content that changed.

Without an explicit `tables_dir`/`table_path` override, a registered table is read from
its registered location — including tables registered as external — so a stray file at
the canonical path is never substituted for the dataset's real sidecar.

Every sidecar a dataset actually reads enters its cache identity. Tables read from their
registered location with verification enabled reuse the registered digest; overridden,
unregistered, or unverified tables are digested from disk and marked `verified: false`.
Legacy datasets therefore recompute evaluation caches once, after which a rewritten
sidecar correctly invalidates them.

External tables are registered by absolute path (remote URLs verbatim), so the inventory
does not depend on the working directory the registration ran from, and `open_dataset()`
reports `has_coords`/`has_specificity` from the registered location rather than the
canonical one.

Tables written outside the dataset directory (an explicit `tables_dir` or
`specificity_filter.table_path`) are registered as **external**: they still work, but
`RegRexDataset.is_self_contained` reports `False` rather than pretending otherwise. A
legacy dataset with no inventory also reports `False`, since unregistered provenance is
unknown, not verified.

The inventory is an additive optional store attr, so schema v0/v1 datasets remain
readable unchanged; rebuild (or re-run the builder) to gain integrity checking.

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
bin sizes) from `conf/` and writes the store plus its `tables/` sidecars.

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
