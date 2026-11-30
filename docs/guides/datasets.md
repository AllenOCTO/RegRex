# Datasets

!!! tip "TL;DR"
    A RegRex dataset is **one Zarr store**. Per species it holds `seq`, `target` and `id` arrays and,
    optionally, two described **annotations** stored with Xarray: `sequences` (one row per window) and
    `tracks` (one row per output track). Open it with `open_dataset()`, read annotations with
    `resolve(...).read()`, and change them with `add_split()`/`add_annotation_variable()` or the preparation
    scripts, never by hand.

## Layout

Native RegRex datasets use **Zarr format 3** and **RegRex dataset schema 2**.
These are separate version numbers; schema 2 does not mean Zarr format 2.
Format-2 stores are rejected before dataset access or annotation writes. Rebuild them
into fresh format-3 stores from the original inputs; annotation conversion does not
upgrade the physical Zarr format.

```console
data.zarr/                            root attrs: regrex_dataset_schema_version, regrex_annotations
└── human/                            one group per species
    ├── seq      (N, L)               integer-encoded DNA windows
    ├── target   (N, output_bins, C)  binned signal per output track
    ├── id       (N,)                 window identifiers
    └── annotations/
        ├── sequences/<generation>    one row per window: id, chromosome, start, end, split, ...
        └── tracks/<generation>       one row per track: track_id, description, ...
```

| Component | What it holds | Aligned with |
|-----------|---------------|--------------|
| `seq` | Integer-encoded windows (`A=0, C=1, G=2, T=3, N=4`, padding `-1`). | row *i* |
| `target` | Binned signal, `(N, output_bins, C)`. Named target arrays, supplied or pipeline-derived, may sit next to it as `target__<name>`. | row *i*, track *j* |
| `id` | Stable window identifiers. | row *i* |
| `sequences` (optional) | Coordinates (`chromosome`, `start`, `end`; all or none), split schemes (`split`, `fold_0`, ...), specificity (`specificity_score`, `is_specific`) and any other per-window facts. | `id`, row for row |
| `tracks` (required for loading) | `track_id` (the ordered track names used as `celltype_names`) and per-track metadata such as `description`. | `target`'s last axis |

### Descriptions and roles

Every annotation and every variable carries a one-line `description`; writes without one fail.
A variable may also declare a `role` that RegRex checks and uses:

| Role | Variables | Checked | Used by |
|------|-----------|---------|---------|
| `coordinate` | `chromosome` (str), `start`, `end` (int, 0-based half-open) | kinds, all-or-none | `method: chromosome`, orthology, inference windows |
| `split` | any name, e.g. `split`, `fold_0` | values are `train`, `val`, `test` or `unassigned` | `method: annotation` + `column` |

The root attr `regrex_annotations` is the **inventory**: for every species and axis it names the
authoritative generation, its row count and its content digest.

## Principles

- **One store, everything aligned.** Row *i* of `seq`, `target`, `id` and `sequences` describes the
  same window; row *j* of `tracks` describes `target[:, :, j]`. Nothing lives in side files.
- **Tracks label every target axis.** A loader requires the registered `tracks` annotation; it
  never invents names such as `track_0`. Publish it with
  `publish_frame(..., axis="tracks", frame=pd.DataFrame({"track_id": [...] }), ...)` before
  loading. The `sequences` annotation is optional; features that need per-window metadata (a
  split, specificity filtering, orthology) say so when used.
- **Self-describing.** Every annotation and variable says what it holds; roles tell RegRex which
  variables are coordinates or split schemes.
- **Annotations describe; arrays hold signal.** Facts about windows or tracks are annotation
  variables. Large numeric data stays in Zarr arrays that loaders read chunk by chunk.
- **Explicit schema.** Variables are 1-D integer, float, boolean or string. Only optional float
  variables may be missing (`NaN`). Integers, booleans and strings always carry a value, so
  absence is stated explicitly (for example the split value `unassigned`).
- **Verified, not trusted.** Opening a dataset for training checks presence, row count, content
  digest and alignment once, not per sample. Sequence annotations also carry a generated
  `seq_sha256` for every stored row; verification recomputes it from `seq`. Content changed
  outside RegRex fails that check.
- **Coordinate-aware sequence duplicates.** Row IDs are always unique. Stored DNA defaults to
  `duplicate_sequence_policy: auto`: identical rows are allowed only at distinct
  `(chromosome, start, end)` tuples, because short windows at different genomic loci can
  legitimately have the same sequence. Coordinate-free (for example MPRA) duplicates and
  duplicate rows at the same locus fail by default. Set the persisted policy to `allow` for
  intentional duplicates or `reject` for strict uniqueness, including genomic datasets.
- **Additive by default.** New information is added as new variables; existing variables are
  replaced only on request (`overwrite=True` / `--overwrite`). Replacing the tracks annotation
  keeps its `track_id` order, because `target` channels do not move with the labels;
  `relabel_tracks=True` is only for a `target` rewritten to the new order.
- **Failure-safe replacement.** A change writes a new generation, verifies it, then switches the
  inventory to it and deletes the superseded one. A failure leaves the previous annotation in use.
- **Content identity, not location.** Caches key on annotation digests, never paths, so a moved or
  copied dataset keeps its identity. Digests include variable roles because they affect splitting;
  descriptions and provenance do not affect identity.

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
    [sequences] human  rows=6  sha256=7c5e0258a0b7  human/annotations/sequences/4188...
    [tracks] human  rows=3  sha256=eb26ae031bbc  human/annotations/tracks/7eea...
    human  N=6  bins=4  C=3  targets=['target']  sequence_vars=['chromosome', 'end', 'split', 'start']  n_tracks_anno=3  split_options=['chromosome', 'split']
```

Per-species facts are also available as fields:

```python
human = ds.species[0]
human.n_samples, human.output_bins, human.n_tracks_data  # (6, 4, 3)
human.sequence_variables                                 # ('chromosome', 'end', 'split', 'start')
human.split_variables                                    # ('split',)
human.split_options                                      # ('chromosome', 'split'): empty means not trainable yet
human.target_arrays                                      # ('target',)
```

### Check integrity

```python
[status.state for status in ds.verify_annotations()]  # ['ok', 'ok']
```

Each status is `ok`, `missing` (registered generation absent) or `invalid` (wrong row count,
misaligned, malformed or changed since registration), with a readable `detail`.

### Read annotations

```python
from regrex.data.storage.annotation_storage import resolve

sequences = resolve(store, "human", "sequences").read() # pandas.DataFrame, id column first
sequences["split"].value_counts()                       # train 3, val 1, test 1, unassigned 1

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
`sequences.index[sequences["chromosome"] == "chr8"]` gives the row indices for one chromosome.

## Use a dataset for training

`SingleSpecieDataset` and `ZarrDataModule` select rows through `split_config`:

```python
from regrex.data.loading.zarr_dataset import SingleSpecieDataset

train = SingleSpecieDataset.from_dataset_dir(
    store,
    species="human",
    split="train",
    split_config={"method": "annotation", "column": "fold_0"},
)
train.celltype_names       # from the tracks annotation
train[0].keys()            # seq, target, content_mask, index, reverse_complemented, shift
```

To train on selected tracks without copying the store, pass a `Data` view to `Training`:

```python
from regrex import Data

view = Data(store).select(species="human").split("fold_0")
view = view.select(tracks=["DNase_K562", "ATAC_K562"])  # IDs from view.tracks["track_id"]
# Pass data=view to Training; its model/head has two outputs in this order.
# For a direct loader, pass selection=view.config["selection"] to ZarrDataModule.
```

The exported `selection` repeats the source `zarr_root` and `species`, and records stored
track/sequence positions. It works in training YAML too. Target reads slice the track axis
inside Zarr; labels and per-track soft-clip parameters stay aligned with the requested order.
Unknown IDs, repeated positions, empty selections, out-of-range positions and mismatched
sources/species fail rather than select all tracks. In a multi-species loader, the selection
applies only to its named species; other species retain their tracks and the track union uses
these effective labels. `Data` axis selections themselves require a single-species view.

Sequence selection intersects the split in **view order**, then the specificity filter removes
non-specific rows without reordering. For example, selected stored rows `[3, 1, 0]` in a split
containing `[0, 1, 3]` are served as `[3, 1, 0]`; if row 1 is not specific, the filtered order
is `[3, 0]`. Training fails if no selected training rows remain. Empty validation/test
intersections are skipped (subject to the multi-species bundle rules below).

Reverse-complement augmentation requires both members of every selected strand pair.
Pairs are remapped to the selected track order; select the missing partner or disable RC
if initialization reports an incomplete pair. Derived `target__*` arrays with materialization
records are checked against the full source track order before the same selection is applied.

`content_mask` marks biological bases `True` and chromosome-end fill `False`. It is built from
the padding geometry published in the sequence annotation (`left_pad`/`right_pad` for the central
model-input window, `wide_left_pad`/`wide_right_pad` for the whole stored row including any
`shift_pad` flank), never from nucleotide values, and the cropper applies the same crop or shift
to `seq` and `content_mask`. A store built with `shift_pad > 0` must carry
`wide_left_pad`/`wide_right_pad`; without them the dataset raises rather than treat flank fill
as sequence. Rebuild such stores, or publish the two variables with
`regrex.data.storage.annotation_access.set_annotation_variables`.

For binned central-window targets, `reverse_complement` requires equal left/right target
margins within the model input. For example, 16 input bins cropped to 7 target bins have
margins of 4 and 5 bins: flipping the stored labels cannot supply the extra bin needed
after reversing the input. Dataset initialization rejects this geometry when RC is enabled.
Disable `reverse_complement` (or set `p: 0`), or rebuild with a symmetric target span.
This restriction does not apply to BED-region scalar targets.

When the model predicts fewer bins than the store contains, training crops targets and
their explicit masks using both spans' origins on the input grid. For 16 input bins,
7 stored bins and 4 output bins, it selects stored indices `[2, 6)` (input bins `[6, 10)`),
not a second independent centre crop of the stored target.

```python
```

```yaml
# conf/data/<name>.yaml
zarr_root: ???
mode: single-species
species: human
```

```yaml
# @package data
# conf/datamodule/<name>.yaml
_target_: regrex.data.loading.lightning_datamodule.ZarrDataModule
seed: ${seed}
verify_annotations: true
split_config:
  method: annotation       # or: chromosome, with train_chroms / val_chroms / test_chroms
  column: fold_0           # default: split
  specificity_filter:
    enabled: true          # keep only rows with is_specific == True
    apply_to: [train]
```

Select both groups with `data=<name> datamodule=<name>` and set `data.zarr_root`
to the store path. Loading arguments compose into the same `data` node as the
dataset identity.

Absent val/test assignments produce empty datasets, which the DataModule skips. Missing training
rows still fail explicitly. Specificity filtering preserves an already-empty split, but fails if
it removes every row from a nonempty split. Multi-species datasets use balanced bundles: an evaluation split may
be empty for every species, but mixing empty and nonempty species fails explicitly rather than
silently dropping the nonempty species' rows.

`column` must name a variable with role `split`. `method: chromosome` needs the coordinate
variables. Without a usable split, the dataset fails at construction with a message saying what to
add.

## Change annotations

To save a specificity filter for training, score all rows and tracks of one stored species:

```python
from regrex import Data

data = Data(store).select(species="human")
scores, metadata = data.compute_specificity(persist=True)
```

This writes `specificity_score` and `is_specific` to `sequences`. To inspect scores for a
selection without changing the store, call `selection.compute_specificity(persist=False)`.

| Other preparation steps | Command | Writes |
|------|---------|--------|
| Orthology-aware splits | `scripts/assign_orthology_splits.py --column fold_0` | a split variable on each species' `sequences` |
| Tiny copy for tests | `scripts/create_tiny_dataset.py` | a subsetted store with both annotations |

For your own variables, use the one-call helpers. Extra keyword arguments are stored as attrs:

```python
from regrex.data.storage.annotation_access import add_split, add_annotation_variable

add_split(store, "human", "fold_0", folds, description="Random split, seed 0.", seed=0)
add_annotation_variable(store, "human", "sequences", "gc", gc, description="GC fraction of the sequence.")
```

On a dataset with only `seq`, `target` and `id`, the first call also creates the sequences
annotation; describe it with `annotation_description="Synthetic MPRA library, 230 bp."`.

To write a whole annotation at once, pass the table and one description per column. A plain string
is a description; `split_info(...)` or `VariableInfo(...)` adds a role or attrs:

```python
from regrex.data.storage.annotations import split_info
from regrex.data.storage.annotation_access import publish_frame

publish_frame(
    store,
    "human",
    "sequences",
    frame,  # id, chromosome, start, end, split, gc
    description="Basal ganglia ATAC peaks, hg38, 131 kb windows.",
    variables={"split": split_info("Chromosome holdout: chr8/chr10 val, chr9/chr18 test."), "gc": "GC fraction."},
    produced_by="notebook: peak selection",
    duplicate_sequence_policy="auto",  # default; see coordinate-aware duplicate handling above
)
```

`set_annotation_variables(store, species, axis, {name: AnnotationVariable(values, description, role=...)})` writes
several variables in one publication. Other variables, their attrs and the provenance are kept;
`overwrite=True` replaces an existing variable together with its metadata.

## Good practices

- **Survey before loading.** Start with `open_dataset().describe()`; it never reads values.
- **Check it can train.** `species.split_options` lists the usable splits; add one with `add_split`
  if it is empty.
- **Slice arrays.** Index `target`/`seq` by rows and tracks instead of reading them whole,
  especially on cloud storage.
- **Keep verification on.** Use `verify_annotations: false` only for quick local iteration; the
  resulting cache identities are marked unverified and do not match verified runs.
- **Add split schemes, don't rewrite them.** Store each scheme as its own variable (`split`,
  `fold_0`, `fold_1`, ...) and pick one in config. When comparing models across folds, keep the
  test sequences identical in every scheme.
- **Exclude with `unassigned`, not by deleting rows.** Rows stay aligned with the arrays; the split
  simply skips them.
- **Describe for a newcomer.** A description should make sense to someone who never saw the
  notebook that wrote it: what the values are, how they were made, key parameters.
- **Mark split schemes.** Use `add_split` (or `split_info`) so the scheme is checked and selectable.
- **Record provenance.** Give every write a meaningful `produced_by` and keep method parameters as
  attrs.
- **Prepare, then train.** Change annotations in a preparation step before training, from one
  process, while no job reads the dataset.
- **Never edit stores by hand.** Writing into annotation groups or the inventory directly breaks
  the digest, and the next verified open fails. Use the write helpers or rebuild.
- **Move stores freely.** Copying or relocating a store keeps its content identity, so caches
  still match.

## Reference

| Function | Purpose |
|----------|---------|
| `regrex.data.open_dataset(path)` | Metadata-only survey: species, shapes, annotation variables. |
| `RegRexDataset.describe()` / `.verify_annotations()` | Summary / full integrity check of every annotation. |
| `regrex.data.storage.annotation_storage.resolve(store, species, axis)` | Registered annotation; `.read()` → DataFrame, `.dataset()` → Xarray. |
| `regrex.data.storage.annotation_access.add_split(...)` / `add_annotation_variable(...)` | Add one described variable (creating sequences if needed). |
| `regrex.data.storage.annotation_access.set_annotation_variables(...)` | Add or replace several variables in one publication. |
| `regrex.data.storage.annotation_access.set_annotation_variables_many(...)` | The same for several species or axes, all or none. |
| `regrex.data.storage.annotation_access.publish_frame(...)` | Write a whole annotation (used by builders). |
| `regrex.data.storage.dataset_store.read_inventory(root)` | Registered generations, row counts and digests. |

| Error | Meaning |
|-------|---------|
| `UnsupportedDatasetError` | The store is not schema version 2; see [conversion](data-preparation/conversion.md). |
| `MissingAnnotationError` | An annotation is not registered, or its registered generation is absent. |
| `InvalidAnnotationError` | Schema violation, misalignment, or content changed since registration. |

See the [Data API](../api/data.md) for full signatures and
[Data Preparation](data-preparation/overview.md) for building datasets.
