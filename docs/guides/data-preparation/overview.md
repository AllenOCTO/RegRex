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

The **schema version** on the store root lets a reader tell how a store was built. Stores
written before it existed report version `0` ("unspecified") and are read on a graceful
legacy path rather than rejected. Native tables are additive and never change it.

### Native tables

Each table is a Zarr group of ordinary Zarr arrays, laid out like an AnnData `dataframe`
(so `anndata.io.read_elem` can read it; RegRex itself does not depend on `anndata`):
numeric and boolean columns are plain arrays, strings are variable-length UTF-8 arrays,
and categoricals and nullable columns are small `codes`/`categories` or `values`/`mask`
groups. Large columns live in arrays; attributes only hold small descriptors such as
`regrex_provenance` (for example the specificity method and thresholds).

- **Row alignment.** A table has a default `0..N-1` index and a unique, non-null `id`
  column that must equal `<species>/id` exactly. Writers and the migration check this in
  full; a verifying reader re-checks it in bounded chunks. Rows are never reordered.
- **Types.** bool, int8-64, uint8-64, float32/64, str (nulls allowed), pandas nullable
  `Int*`/`UInt*`/`boolean`, and categoricals of str/int/float/bool. Anything else
  (datetimes, mixed objects, lists, float16, ...) raises a `TypeError` naming the column;
  nothing is coerced to strings. String columns read back as `object` with `None` for
  nulls.
- **Order.** Column order and row order are part of the table and survive a round trip.

### Native tables are the only supported runtime format

`SingleSpecieDataset` (and anything built on it: DataModules, orthology indexing,
specificity filtering) reads exactly one thing for `coords`/`specificity`: a **registered
native Zarr table**. There is no override, no fallback, and no Parquet-reading path at
runtime:

- `split_config.tables_dir`, `split_config.splits_dir`, `specificity_filter.table_path`,
  and `specificity_filter.tables_dir` are rejected with a `ValueError` naming the
  offending key -- they are not silently ignored.
- A missing registration, a registration that points at a Parquet sidecar instead of a
  native table, or an unregistered native/Parquet table found on disk, all raise the same
  actionable `FileNotFoundError`: run `scripts/migrate_dataset_tables.py`, or rebuild the
  dataset.
- A registered native table that no longer matches its digest raises `ValueError` (or, with
  `verify_tables=False`, loads anyway -- its cache identity then reflects the table's
  *current* content, not the stale registration).

Reading Parquet at all -- including a dataset's existing sidecars -- is ingestion/migration
tooling (`scripts/migrate_dataset_tables.py`), never a runtime storage format this package
reads from. A dataset built or edited with current tooling always has a registered native
table, so this is not a hypothetical restriction.

`open_dataset(...)`/`.describe()` remain read-only inspection and are unaffected: they
still report whether a dataset has a native table, an unmigrated Parquet sidecar, or
neither, precisely so you can tell *why* loading it with `SingleSpecieDataset` would fail:

| `coords=` / `specificity=` | Meaning |
|----------------------------|---------|
| `yes[native]` | Native table registered in the store; loadable, integrity-checked. |
| `yes[registered-parquet]` | Parquet sidecar registered by an old builder; **not** loadable -- migrate it. |
| `yes[unregistered-parquet]` | Legacy sidecar with no integrity record; **not** loadable -- migrate it. |
| `no` | Not present. |

With `split_config.method: orthology`, the dataset's own coords table must carry the
`split` column.

### Integrity and cache identity

The store root carries a **table inventory**: for every registered table its kind,
storage (`zarr` or `parquet`), location, row count, digest, and the tool that produced it.
Builders and scripts register a table only after writing it successfully, so the inventory
never advertises a table that does not exist. An inventory that references a native table
is stamped `version: 2`, so a reader that only knows Parquet sidecars fails loudly
instead of missing the tables; Parquet-only inventories stay at `version: 1`.

- **Digest.** A Parquet table's digest is the SHA-256 of the file bytes. A native table's
  digest is a SHA-256 over its *logical* content: column names, order, logical dtypes,
  values and nulls. Rechunking, recompression or moving the dataset does not change it;
  changing any value, dtype, column or row order does. Provenance attributes are
  excluded, and per-column digests are stored to name the column that changed. The two
  digests are unrelated and never compared.
- **Verification** happens once per dataset construction (or explicitly via
  `RegRexDataset.verify_tables()`), never per sample. It reads only the table's columns,
  not `seq` or `target`. `open_dataset()` and `.describe()` read attributes and array
  metadata only.
- **Cache identity.** Every table a dataset actually reads enters its cache identity,
  never its filesystem path. Verified registered tables reuse their registered digest;
  overridden, unregistered, or unverified tables are digested from what is on disk and
  marked `verified: false`. Native identities carry `storage: "zarr"`. A relocated,
  unchanged dataset keeps its identity.
- **Partial writes and concurrency.** Zarr has no transactions. A native table is written,
  read back and matched against its digest *before* it is registered, so an interrupted
  writer leaves either an unregistered group (ignored) or, when overwriting a registered
  table, a stale digest (readers raise). Rewriting a table while another process reads it,
  or registering tables from several processes into one store at once, is not supported.
- **External tables** (inspection only). A Parquet sidecar registered from outside the
  dataset directory is recorded as **external** by absolute path (remote URLs verbatim):
  `open_dataset(...).describe()` reports it and `is_self_contained` is `False`. Native
  tables cannot be external -- they always live inside the store -- so this applies only to
  legacy Parquet registrations, never to what `SingleSpecieDataset` actually loads.

### Migrating a legacy dataset

Migration is an explicit command. It adds native tables and registers them; it never runs
on open, never deletes or rewrites the Parquet files, never touches `seq`/`target`/`id`,
and never restamps the schema version.

```bash
# read and validate every sidecar, write nothing
python scripts/migrate_dataset_tables.py --dataset /path/to/dataset_dir --dry-run
# write <species>/tables/<kind> and register it
python scripts/migrate_dataset_tables.py --dataset /path/to/dataset_dir
```

Each table is validated first (ids unique and equal to `<species>/id`, supported types),
written, read back and compared to the source for exact equality, and only then
registered. A stale registered sidecar is refused. Tables that are already native are
skipped, so an interrupted run can be repeated; kinds with no sidecar are reported as
`no-source`. Pass `--tables-dir` for unregistered sidecars outside `dataset_dir/tables`.

After migration:

- readers use the native table, and rows, masks and targets selected by every split and
  specificity filter are identical to before;
- the registration records the source path and byte digest (`migrated_from`), so rolling
  back is `register_table(...)` on the original file;
- cache identities change **once** (`storage: "zarr"` and a logical digest), so evaluation
  caches recompute; they are never matched against the old Parquet digest;
- the Parquet files are now unused but kept. Delete them yourself once you no longer need
  older RegRex versions: releases without native-table support ignore the native tables,
  and would read missing coords as all-valid masks unless the sidecars are still there.

New builder output (`build_from_cfg`, `convert_species`, `scripts/compute_specificity.py`,
`scripts/assign_orthology_splits.py`) is always native; there is no `tables_dir` parameter
to opt into writing a Parquet sidecar instead.

A minimal synthetic example: build a legacy (Parquet-registered) dataset, confirm
`SingleSpecieDataset` refuses to load it, migrate it from the command line, and check the
selection is unchanged afterward.

```python
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from regrex.data.dataset import open_dataset, stamp_schema_version
from regrex.data.table_inventory import register_table
from regrex.data.zarr_dataset import SingleSpecieDataset

n, length = 8, 24
ids = [f"w{i}" for i in range(n)]
Path("dataset_dir/tables").mkdir(parents=True)
root = zarr.open_group("dataset_dir/data.zarr", mode="w")
stamp_schema_version(root)
human = root.create_group("human")
human.create_array("seq", data=np.zeros((n, length), dtype=np.uint8))
human.create_array("target", data=np.ones((n, 4, 3), dtype=np.float32))
human.create_array("id", data=np.array(ids, dtype="U8"))

# a legacy dataset: registered Parquet sidecars (this is what migration is for)
coords = pd.DataFrame({"chrom": ["chr1"] * 4 + ["chr2"] * 4, "start": range(n), "end": range(1, n + 1), "id": ids})
spec = pd.DataFrame({"id": ids, "specificity": np.linspace(0, 1, n, dtype="float32"), "is_specific": [True, False] * 4})
for kind, table in {"coords": coords, "specificity": spec}.items():
    path = f"dataset_dir/tables/human_{kind}.parquet"
    table.to_parquet(path, index=False)
    register_table("dataset_dir/data.zarr", "human", kind, path, produced_by="example")

print(open_dataset("dataset_dir"))          # coords=yes[registered-parquet] specificity=yes[registered-parquet]

split = {
    "method": "chromosome",
    "train_chroms": ["chr1"],
    "val_chroms": ["chr2"],
    "test_chroms": [],
    "specificity_filter": {"enabled": True},
}
try:
    SingleSpecieDataset("dataset_dir", split="train", species="human", split_config=split)
except FileNotFoundError as exc:
    print(exc)  # ... registered as a Parquet sidecar, not a native Zarr table; run `... migrate_dataset_tables.py`

subprocess.run([sys.executable, "scripts/migrate_dataset_tables.py", "--dataset", "dataset_dir"], check=True)

after = SingleSpecieDataset("dataset_dir", split="train", species="human", split_config=split)
assert list(after.indices) == [0, 2]
print(open_dataset("dataset_dir"))          # coords=yes[native] specificity=yes[native]
```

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
