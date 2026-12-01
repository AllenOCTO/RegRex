# Supervised Sequence Tables

!!! tip "TL;DR"
    ```python
    report = datamodule.to_store("constructs.zarr", preparation="configured",
                                 id_column="construct_id", duplicate_sequence_policy="allow")
    data = regrex.Data(report.store_path).split(report.split_column)
    ```

Save a table of extracted sequences with their measured targets as a persistent dataset
store, then open it with `regrex.Data`. Training and finetuning take a stored dataset, so you
prepare the table once and reuse the store. Two entry points run one shared operation:

| Entry point | When |
| --- | --- |
| `SequenceRegressionDataModule.to_store` / `SequenceClassificationDataModule.to_store` | You already describe the table through a datamodule; the sequence column, input length, targets, species, splitter and seed come from it. |
| `regrex.data.preparation.table_export.prepare_table_store` | The same operation with flat arguments and no Lightning. The lentiMPRA recipe (`regrex.data.preparation.mpra_preparation.prepare_mpra_store`) wraps it with the assay's defaults. |

Both take an explicit **preparation policy**:

| `preparation` | Stores | Fails on |
| --- | --- | --- |
| `"strict"` (default) | The table exactly as written: source order, sequences as supplied, supplied split values. | Any row that would need cleaning, dropping, cropping or padding: another length or case, whitespace, a blank target, a label with surrounding whitespace, a split value that is not exactly `train`/`val`/`test`. |
| `"configured"` | What the datamodule's `setup()` serves for the same arguments, in this order: whitespace removed from sequences and target cells trimmed; blank rows dropped; the class order resolved over all remaining rows; the splitter run, with tolerant split matching; rows in no split excluded; then the retained rows' sequences validated and centre cropped/padded to `input_length` with `N` fill and their continuous targets parsed. | Malformed sequences or non-numeric targets on retained rows, unknown labels anywhere, infeasible folds. An invalid sequence or regression value on an excluded row is never examined. |

The executed walkthrough is the tutorial
[Saving a sequence table as a dataset store](../../generated/tutorials/supervised_table_export.ipynb).
A store holds a dataset in a defined row order; batching, shuffling, `drop_last` and
augmentation belong to the training loader and never change what is saved.

## Input table

One row per sequence, comma- or tab-separated (`.tsv`/`.tab` default to tabs; pass
`delimiter=` otherwise), with a header row. Every cell is read as text, so leading zeros,
literal `NA`/`None` and quoted multi-line fields survive. The table is fingerprinted
(SHA-256) from exactly the bytes that are parsed.

| Column | Strict | Configured |
| --- | --- | --- |
| Sequence | Uppercase `ACGTN`, every row exactly `sequence_length` bp. | `ACGTN` in either case; whitespace is removed; each row is centre cropped or padded to `sequence_length`. |
| Target(s) | Continuous: finite numbers, negative and zero included. Categorical: a label from the class order, with no surrounding whitespace. | The same after trimming; a row with a blank sequence or target is dropped and counted. |
| Split (optional) | Exactly `train`, `val` or `test` per row, read by a `ColumnSplitter` (strict or tolerant; the splitter is never replaced). | Matched ignoring case and surrounding whitespace; a row with an unknown value is left out of the store and counted. |
| ID (optional) | Unique, non-blank IDs named with `id_column`. Without one, IDs are generated as `<first 12 hex digits of the table's SHA-256>-<0-based source row>`; after filtering they still name the original row. | Same. |
| Annotations (optional) | Further columns to keep, declared with `AnnotationColumn(kind, description)`; `chromosome`/`start`/`end` are stored as coordinates. | Same, read from the retained rows. |

Other columns are ignored. Invalid input fails before anything is written, naming the row,
its file line and the column, for example
`row 2 (line 4) column 'mean_value' = '' is not a finite float32 target`. A NUL byte in any
field and a repeated header name fail too: the CSV parser would otherwise silently truncate
the field or rename the column.

## What is stored

- **Rows and order.** Retained rows keep their table order; `source_row` records each row's
  0-based position in the source table, so IDs, annotations and diagnostics stay aligned
  after rows are dropped.
- **Sequences and geometry.** `seq` holds the final sequence. Under `configured`, a short
  sequence is centre padded with `N` and a long one centre cropped (the extra fill position
  of an odd difference is on the right). The geometry counts `left_pad`/`right_pad` (and the
  stored-window pair) record the fill, so the loader's `content_mask` is `True` only at
  biological positions: a padded `N` and an ambiguous base are stored alike and told apart
  by the mask, and an appended promoter or barcode is content. Under `strict` every count is
  zero. The target-invalidity counts are zero in both policies: the scalar target is one bin
  over the whole row.
- **Targets.** Continuous columns keep your column order and become the tracks, so
  `target[:, 0, i]` is column `i`. A supplied class order is kept exactly, including a
  non-alphabetical one; `CategoricalTarget(column)` without an order resolves the sorted
  labels of the retained rows and records that choice.
- **Splits.** A supplied split column is stored under its own name with role `split`. Under
  `strict` its values are the literal ones. Under `configured` the resolved
  `train`/`val`/`test` is stored and, when any retained value was normalized, the original
  text is kept in `<column>_source`, so a normalized value is never presented as the
  original. A requested annotation may not take the split column's name, `<column>_source`,
  `id`, `source_row` or a geometry name under either policy, and neither may the split column
  or `split_name` itself; the export fails before writing. A generating strategy (`KFoldSplitter`, `RandomSplitter`) runs on the retained
  rows from the `seed` you pass, stratified by class for a categorical target, and its type,
  parameters and seed are recorded. Every stored row is in exactly one split.
- **Coordinates.** `chromosome`/`start`/`end` annotations keep their source values. Under
  `configured` their description says they locate the source sequence before the crop/pad;
  the stored window is never rewritten into genomic coordinates.
- **Duplicates.** You declare the policy for the final stored sequences, cropping included:
  `"reject"`, `"allow"` (duplicates stay distinct observations; sequences shared between
  splits are logged and counted) or `"auto"` (allowed only at distinct complete coordinates).

## Store layout

The store follows the [dataset layout](../datasets.md), with one species group:

| Node | Shape / contents |
| --- | --- |
| `seq` | `int8` canonical indices `(N, sequence_length)` |
| `target` | `float32` `(N, 1, C)`; `C` continuous columns, or one-hot over `C` classes; kind (and `class_order`) declared through target metadata |
| `id` | `(N,)` IDs in row order |
| `tracks` annotation | `track_id` = target column names, or the class order |
| `sequences` annotation | `id`, the split column (role `split`), `<split>_source` when values were normalized, `source_row`, requested annotations, and every loader geometry count (`left_pad`, `right_pad`, the stored-window pair, `tgt_n_left_invalid`, `tgt_n_right_invalid`) |

Every batch from the stored loader has `seq` `(B, sequence_length)`, `target` `(B, 1, C)`, a
geometric `content_mask` `(B, sequence_length)` and an all-valid `target_mask` `(B, 1)`.

The sequences annotation's `regrex_provenance` attribute records the source name, SHA-256,
size and delimiter; the declared columns; the row counts (source, retained, dropped per
reason); the sequence policy with its cleaning and crop/pad counts; the target, split, ID and
duplicate policies; and a `recipe` block for the MPRA recipe. It documents what this operation
did to the table. It does not keep the table, and it does not replay edits made to the table
before export. It holds no timestamps or absolute paths, so preparing the same table twice
gives equal annotation digests.

## Output path

The output path must not exist; an existing store or directory is never overwritten. The
store is written into a hidden sibling directory and renamed into place only after every
write succeeds, so a failed run leaves nothing behind. To rebuild, delete the old store
first. Export reads the table from disk each time, whether or not `setup()` has run, prepares
it once and leaves the datamodule unchanged; a table changed between calls gives a different
store, and an unchanged table gives the rows `setup()` serves. A stored dataset is a training
input, not a memory policy: loaders may still read it into RAM.

## Export from a datamodule

An already prepared peak table, stored exactly:

```python
import regrex
from regrex.data.loading.sequence_regression import SequenceRegressionDataModule
from regrex.data.preparation.splitters import ColumnSplitter

dm = SequenceRegressionDataModule(
    table_path="peaks.tsv",
    sequence_column="dna",
    target_columns=["atac_liver", "atac_brain"],   # this order becomes the tracks
    input_length=2114,
    splitter=ColumnSplitter("partition"),
    species="Homo_sapiens",
    seed=42,
    batch_size=32,
)
report = dm.to_store("peaks.zarr", preparation="strict", id_column="peak_id", duplicate_sequence_policy="auto")
data = regrex.Data(report.store_path).split(report.split_column)
```

A construct table the datamodule cleans and centre pads to 281 bp (`drop_last` and
`batch_size` play no part):

```python
dm = SequenceRegressionDataModule(
    table_path="constructs.tsv",
    sequence_column="dna",
    target_columns=["activity"],
    input_length=281,
    splitter=ColumnSplitter("partition"),
    species="Homo_sapiens",
    seed=42,
    batch_size=32,
    drop_last=True,
)
report = dm.to_store(
    "clean-constructs.zarr", preparation="configured", id_column="construct_id", duplicate_sequence_policy="allow"
)
report.dropped_rows, report.padded_rows, report.cropped_rows
```

The report (`TablePreparation`) gives the store path, split column and counts, the row counts
per reason, and the padded/cropped counts.

### Change the table first

Ordinary table edits happen before export, with pandas; the edited file is the declared
source. Read with `dtype=str` so text fields keep leading zeros. The appended sequence is
biological content; crop/pad applies to the modified sequence, so declare an `input_length`
no shorter than the longest modified row (or filter longer rows first), otherwise the
appended bases are what the centre crop removes. Targets stay the labels you supplied.

```python
import pandas as pd

frame = pd.read_csv("constructs.tsv", sep="\t", dtype=str, keep_default_na=False)
frame = frame.loc[frame["quality"].eq("pass")].copy()
frame["dna"] = frame["dna"] + "ACGTACGT"          # a synthetic promoter, for illustration
frame.to_csv("selected-modified-constructs.tsv", sep="\t", index=False)

dm = SequenceRegressionDataModule(
    table_path="selected-modified-constructs.tsv",
    sequence_column="dna",
    target_columns=["activity"],
    input_length=281,
    splitter=ColumnSplitter("partition"),
    seed=42,
)
report = dm.to_store(
    "modified-constructs.zarr", preparation="configured", id_column="construct_id", duplicate_sequence_policy="allow"
)
```

### Classification

```python
from regrex.data.loading.sequence_classification import SequenceClassificationDataModule
from regrex.data.preparation.splitters import KFoldSplitter

dm = SequenceClassificationDataModule(
    table_path="enhancers.tsv",
    sequence_column="dna",
    label_column="activity_class",
    class_names=["low", "mid", "high"],             # kept in this order; None resolves sorted labels
    input_length=2114,
    splitter=KFoldSplitter(n_splits=5, fold=2),     # stratified by class, from seed
    seed=42,
)
report = dm.to_store("enhancers.zarr", preparation="configured", id_column="enhancer_id", duplicate_sequence_policy="reject")
```

Open the store with `regrex.Data("enhancers.zarr").split("split")`; `target_metadata`
reports `kind="categorical"` with the class order, and the tracks are the classes.

## Standalone preparation

`prepare_table_store` takes the same settings as flat arguments. `sequence_length` is the
required exact length under `strict` and the crop/pad length under `configured`.

```python
from regrex.data.preparation.splitters import ColumnSplitter
from regrex.data.preparation.table_export import prepare_table_store
from regrex.data.preparation.table_preparation import AnnotationColumn, ContinuousTargets

report = prepare_table_store(
    "constructs.tsv",
    "standalone-clean.zarr",
    species="Homo_sapiens",
    sequence_column="dna",
    sequence_length=281,
    target=ContinuousTargets(["activity"]),
    splitter=ColumnSplitter("partition"),
    seed=42,
    preparation="configured",
    id_column="construct_id",
    duplicate_sequence_policy="allow",
    annotations={"chromosome": AnnotationColumn(), "start": AnnotationColumn("int"), "end": AnnotationColumn("int")},
)
```

### MPRA constructs

```bash
# 1. Download one cell type and assemble the 281 bp constructs (CRE + promoter + barcode), once.
uv run python scripts/mpra/prepare_lentimpra.py --cell-type HepG2 --out data/lentimpra/HepG2_train.csv

# 2. Write the table to a new store.
uv run python scripts/mpra/prepare_lentimpra_store.py \
    --table data/lentimpra/HepG2_train.csv --out data/lentimpra/HepG2.zarr
```

The first command downloads `datasets/original/HepG2.tsv` from
[autosome-ru/human_legnet](https://github.com/autosome-ru/human_legnet) at a pinned commit and
checks its SHA-256 and size before parsing it. A cached copy in `--data-dir` is checked the same
way on every run; a mismatch stops the command instead of using the file. Next to the CSV it
writes `HepG2_train.provenance.json`: the source repository, commit, path, license (the
repository's MIT license) and checksum, and the CSV's checksum, row count and split sizes. The
measurements are from Agarwal et al. ([Nature 2025](https://doi.org/10.1038/s41586-024-08430-9));
cite them when using the data.

The HepG2, K562 and WTC11 tables and stores prepared this way, keeping one orientation per
element, are published as the
[lentiMPRA tutorial bundle](https://regrex-data.s3.amazonaws.com/tutorial/mpra/lentimpra/v1/README.md).
Its README records each step, the upstream checksums and the credit;
`scripts/mpra/prepare_lentimpra_tutorial_data.py` rebuilds it.

```python
import regrex

data = regrex.Data("data/lentimpra/HepG2.zarr").split("split")
data.input_length    # 281
data.tracks          # one track: track_id "mean_value"
data.config          # replayable data config for this split view
```

The recipe (`regrex.data.preparation.mpra_preparation.prepare_mpra_store`) adds only the assay's
policies and keeps `preparation="strict"` as its default: constructs must be exactly 281 bp,
so a table that already holds the promoter and barcode is never extended again; with a
`fold` column, every row's split must agree with the fold mapping (`--test-fold 10`,
`--val-fold 1`, any other fold is `train`), and the fold is stored as an integer annotation;
duplicates use `"allow"`. Pass `preparation="configured"` to centre crop/pad constructs of
other lengths instead.

## Persist a filtered view of an existing store

`Data.to_zarr` writes the selected rows and tracks of a single-species view to a new store,
in the view's order, with their IDs, annotations, split values, geometry counts, declared
target metadata and duplicate policy. The stored `seq` rows are copied whole together with
their `shift_pad` attribute, so a store with a shifting flank keeps the same model-input
window; the target array's bin-geometry attrs travel too, and a track-aligned name list is
narrowed with the selection. Nothing is prepared, split or renumbered again, padding is never
reclassified, and the source store is only read. The returned `Data` opens the new store and
keeps the view's split choice.

```python
import regrex

data = regrex.Data("clean-constructs.zarr").split("partition")
subset = data.isel(sequences=[0, 2, 5])
saved = subset.to_zarr("selected-constructs.zarr")

reopened = regrex.Data("selected-constructs.zarr")
```

The destination must not exist and a failed write leaves nothing behind, as for table export.
The new annotations' provenance names the source store, species and annotation digests, the
selection counts, and carries the source annotations' own provenance. Unsupported selections
fail before anything is written: a multi-species view (select one species first), a species
with derived `target__*` arrays (their materialization records describe the whole source
array), an undeclared `target` kind, and a categorical `target` with narrowed or reordered
tracks (its `class_order` describes every one-hot column). Values are read into memory for
the selection before writing.

## In-memory table datamodules

The Hydra presets `conf/data/lentimpra.yaml` and `conf/data/sequence_classification.yaml`
build in-memory datasets straight from the CSV for the CLI. Their `setup()` runs the
same `configured` preparation that `to_store(preparation="configured")` stores and serves the
prepared arrays directly (each split's dataset is a materialized subset of them, in the splitter's order),
so the datasets served and the store written agree row for row. The public `Training` API
takes persisted Data, so prepare a store for it as above.

The modules are layered so that preparation never touches a store: `table_source` reads,
`target_conversion` converts targets, `table_preparation` prepares, and `table_export` maps
the prepared result into the stored schema and publishes it. `prepare_table` reads the source
frame exactly once and returns a self-contained `PreparedTable`: encoded sequences, content
geometry, targets, split membership, resolved IDs and parsed annotations, plus the source's
frame-free identity (path, SHA-256, size, row count). `setup()` and export both consume that
result; `export_prepared_table` never reads the source again, so editing or deleting the table
after preparation cannot change what is stored. Preparation refuses a frame that was modified
after reading; write a modified table to a file and read it again.
