# Datasets

!!! tip "TL;DR"
    A RegRex dataset is **one Zarr store**. Per species it holds the sequence and target arrays plus
    two **annotations**, stored with Xarray: `regions` (one row per window) and `tracks` (one row per
    output track). Open it with `open_dataset()`, read annotations with `resolve(...).read()`, and
    change them only through `set_variables()` or the preparation scripts, never by hand.

## Layout

```console
data.zarr/                            root attrs: regrex_dataset_schema_version, regrex_annotations
└── human/                            one group per species
    ├── seq      (N, L)               integer-encoded DNA windows
    ├── target   (N, output_bins, C)  binned signal per output track
    ├── id       (N,)                 window identifiers
    └── annotations/
        ├── regions/<generation>      one row per window: id, chromosome, start, end, split, ...
        └── tracks/<generation>       one row per track: track_id, description, ...
```

| Component | What it holds | Aligned with |
|-----------|---------------|--------------|
| `seq` | Integer-encoded windows (`A=0, C=1, G=2, T=3, N=4`, padding `-1`). | row *i* |
| `target` | Binned signal, `(N, output_bins, C)`. Derived views may sit next to it as `target__<name>`. | row *i*, track *j* |
| `id` | Stable window identifiers. | row *i* |
| `regions` | Coordinates (`chromosome`, `start`, `end`, required), split schemes (`split`, `fold_0`, ...), specificity (`specificity_score`, `is_specific`) and any other per-window facts. | `id`, row for row |
| `tracks` | `track_id` (the ordered track names used as `celltype_names`) and per-track metadata such as `description`. | `target`'s last axis |

The root attr `regrex_annotations` is the **inventory**: for every species and axis it names the
authoritative generation, its row count and its content digest.

## Principles

- **One store, everything aligned.** Row *i* of `seq`, `target`, `id` and `regions` describes the
  same window; row *j* of `tracks` describes `target[:, :, j]`. Nothing lives in side files.
- **Annotations describe; arrays hold signal.** Facts about windows or tracks are annotation
  variables. Large numeric data stays in Zarr arrays that loaders read chunk by chunk.
- **Explicit schema.** Variables are 1-D integer, float, boolean or string. Only optional float
  variables may be missing (`NaN`). Integers, booleans and strings always carry a value, so
  absence is stated explicitly (for example the split value `unassigned`).
- **Verified, not trusted.** Opening a dataset for training checks presence, row count, content
  digest and alignment once, not per sample. Content changed outside RegRex fails that check.
- **Additive by default.** New information is added as new variables; existing variables are
  replaced only on request (`overwrite=True` / `--overwrite`).
- **Failure-safe replacement.** A change writes a new generation, verifies it, then switches the
  inventory to it and deletes the superseded one. A failure leaves the previous annotation in use.
- **Content identity, not location.** Caches key on annotation digests, never paths, so a moved or
  copied dataset keeps its identity.

## Explore a dataset

### Survey the store

`open_dataset()` reads metadata only (no annotation values, no targets), so it is cheap on large
or remote stores. It accepts the store or a directory containing exactly one `*.zarr` store.

```python
from regrex.data import open_dataset

ds = open_dataset("gs://bucket/my_dataset/data.zarr")
print(ds.describe())
```

```console
RegRexDataset(schema_version=2)
  store:  gs://bucket/my_dataset/data.zarr
  registered annotations: 2
  species (1):
    [regions] human  rows=6  sha256=7c5e0258a0b7  human/annotations/regions/4188...
    [tracks] human  rows=3  sha256=eb26ae031bbc  human/annotations/tracks/7eea...
    human  N=6  bins=4  C=3  targets=['target']  region_vars=['chromosome', 'end', 'split', 'start']  n_tracks=3
```

Per-species facts are also available as fields:

```python
human = ds.species[0]
human.n_samples, human.output_bins, human.n_celltypes  # (6, 4, 3)
human.region_variables                                 # ('chromosome', 'end', 'split', 'start')
human.target_arrays                                    # ('target',)
```

### Check integrity

```python
[status.state for status in ds.verify_annotations()]  # ['ok', 'ok']
```

Each status is `ok`, `missing` (registered generation absent) or `invalid` (wrong row count,
misaligned, malformed or changed since registration), with a readable `detail`.

### Read annotations

```python
from regrex.data.dataset_store import resolve

regions = resolve(store, "human", "regions").read()     # pandas.DataFrame, id column first
regions["split"].value_counts()                         # train 3, val 1, test 1, unassigned 1

tracks = resolve(store, "human", "tracks").dataset()    # xarray.Dataset, dim "track"
list(tracks["track"].values)                            # ['astro_atac', 'astro_h3k27ac', 'micro_atac']
```

`read(columns=[...])` returns selected variables only. `resolve(..., verify=True)` (the default)
applies the full verification contract and raises `InvalidAnnotationError` or
`MissingAnnotationError`; `verify=False` checks presence only.

### Look at arrays without loading them

Arrays are ordinary Zarr arrays. Slice them instead of materialising whole targets:

```python
import zarr

root = zarr.open_group(store, mode="r")
target = root["human/target"]
target.shape, target.chunks            # (N, output_bins, C) and its chunking
window = target[42]                    # one window, (output_bins, C)
astro = target[:1000, :, 0]            # first 1,000 windows of track 0
```

Pair a selection with the annotations to stay in step, for example
`regions.index[regions["chromosome"] == "chr8"]` gives the row indices for one chromosome.

## Use a dataset for training

`SingleSpecieDataset` and `ZarrDataModule` select rows through `split_config`:

```python
from regrex.data.zarr_dataset import SingleSpecieDataset

train = SingleSpecieDataset.from_dataset_dir(
    store,
    species="human",
    split="train",
    split_config={"method": "annotation", "column": "fold_0"},
)
train.celltype_names       # from the tracks annotation
train[0].keys()            # seq, target, content_mask, index, reverse_complemented, shift
```

```yaml
# conf/data/<name>.yaml
_target_: regrex.data.lightning_datamodule.ZarrDataModule
zarr_root: ???
mode: single-species
species: human
verify_annotations: true
split_config:
  method: annotation       # or: chromosome, with train_chroms / val_chroms / test_chroms
  column: fold_0           # default: split
  specificity_filter:
    enabled: true          # keep only rows with is_specific == True
    apply_to: [train]
```

Split values are `train`, `val`, `test` or `unassigned`; any other value is an error, so a typo
cannot silently drop rows.

## Change annotations

Use the preparation scripts for standard steps. Each writes through the same failure-safe path:

| Step | Command | Writes |
|------|---------|--------|
| Orthology-aware splits | `scripts/assign_orthology_splits.py --column fold_0` | a split variable on each species' `regions` |
| Specificity | `scripts/compute_specificity.py` | `specificity_score`, `is_specific` |
| Tiny copy for tests | `scripts/create_tiny_dataset.py` | a subsetted store with both annotations |

For bespoke variables, call `set_variables`:

```python
import numpy as np
from regrex.data.dataset_store import set_variables

set_variables(
    store,
    "human",
    "regions",
    {"fold_0": np.array(["val", "train", "train", "test", "train", "unassigned"], dtype=object)},
    produced_by="notebook: manual fold assignment",
    variable_attrs={"fold_0": {"method": "manual", "seed": 0}},
)
```

Other variables, their attrs and the annotation's provenance are kept. Passing `overwrite=True`
replaces an existing variable together with its attrs.

## Good practices

- **Survey before loading.** Start with `open_dataset().describe()`; it never reads values.
- **Slice arrays.** Index `target`/`seq` by rows and tracks instead of reading them whole,
  especially on cloud storage.
- **Keep verification on.** Use `verify_annotations: false` only for quick local iteration; the
  resulting cache identities are marked unverified and do not match verified runs.
- **Add split schemes, don't rewrite them.** Store each scheme as its own variable (`split`,
  `fold_0`, `fold_1`, ...) and pick one in config. When comparing models across folds, keep the
  test regions identical in every scheme.
- **Exclude with `unassigned`, not by deleting rows.** Rows stay aligned with the arrays; the split
  simply skips them.
- **Record provenance.** Give every write a meaningful `produced_by` and describe the method and
  parameters in `variable_attrs`.
- **Prepare, then train.** Change annotations in a preparation step before training, from one
  process, while no job reads the dataset.
- **Never edit stores by hand.** Writing into annotation groups or the inventory directly breaks
  the digest, and the next verified open fails. Use `set_variables` or rebuild.
- **Move stores freely.** Copying or relocating a store keeps its content identity, so caches
  still match.

## Reference

| Function | Purpose |
|----------|---------|
| `regrex.data.open_dataset(path)` | Metadata-only survey: species, shapes, annotation variables. |
| `RegRexDataset.describe()` / `.verify_annotations()` | Summary / full integrity check of every annotation. |
| `regrex.data.dataset_store.resolve(store, species, axis)` | Registered annotation; `.read()` → DataFrame, `.dataset()` → Xarray. |
| `regrex.data.dataset_store.set_variables(...)` | Add or replace annotation variables safely. |
| `regrex.data.dataset_store.publish_frame(...)` | Write a whole annotation (used by builders). |
| `regrex.data.dataset_store.read_inventory(root)` | Registered generations, row counts and digests. |

| Error | Meaning |
|-------|---------|
| `UnsupportedDatasetError` | The store is not schema version 2; see [conversion](data-preparation/conversion.md). |
| `MissingAnnotationError` | An annotation is not registered, or its registered generation is absent. |
| `InvalidAnnotationError` | Schema violation, misalignment, or content changed since registration. |

See the [Data API](../api/data.md) for full signatures and
[Data Preparation](data-preparation/overview.md) for building datasets.
