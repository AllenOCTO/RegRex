# Supervised Sequence Tables

Prepare a table of already extracted sequences with their measured targets into a
persistent dataset store, then open it with `regrex.Data`. Training and finetuning take a
stored dataset, so you prepare the table once and reuse the store. One shared operation,
`regrex.data.table_preparation.prepare_table_store`, serves three kinds of table:

| Table | Target recipe | Example below |
| --- | --- | --- |
| lentiMPRA constructs with one scalar activity | `ContinuousTargets(["mean_value"])`, wrapped by the MPRA recipe | [MPRA](#mpra-constructs) |
| Prepared peak sequences with several continuous signals | `ContinuousTargets([...])` in your column order | [Peaks](#peak-sequences-with-several-signals) |
| Sequences with one categorical label | `CategoricalTarget(column, class_order)` | [Labels](#categorical-labels) |

## Input table

One row per sequence, comma- or tab-separated (`.tsv`/`.tab` default to tabs; pass
`delimiter=` otherwise), with a header row. Every cell is read as text, so leading zeros,
literal `NA`/`None` and quoted multi-line fields survive. The table is fingerprinted
(SHA-256) from exactly the bytes that are parsed.

| Column | Contents |
| --- | --- |
| Sequence | Uppercase `ACGTN`, every row exactly `sequence_length` bp. Nothing is trimmed, case-folded, cropped or padded. |
| Target(s) | Continuous: finite numbers, negative and zero included. Categorical: a label from the class order. |
| Split (optional) | `train`, `val` or `test` per row, used with `ColumnSplitter(column, strict=True)`. |
| ID (optional) | Unique, non-blank IDs named with `id_column`. Without one, IDs are generated as `<first 12 hex digits of the table's SHA-256>-<0-based row>` and recorded as generated, never as assay IDs. |
| Annotations (optional) | Further columns to keep, declared with `AnnotationColumn(kind, description)`; `chromosome`/`start`/`end` are stored as coordinates. |

Other columns are ignored. Invalid input fails before anything is written, naming the row,
its file line and the column, for example
`row 2 (line 4) column 'mean_value' = '' is not a finite float32 target`. A NUL byte in any
field and a repeated header name fail too: the CSV parser would otherwise silently truncate
the field or rename the column.

## What is kept as supplied

- **Sequences and order.** Rows keep their table order; `source_row` records each row's
  0-based position.
- **Targets.** Continuous columns keep your column order and become the tracks, so
  `target[:, 0, i]` is column `i`. A supplied class order is kept exactly, including a
  non-alphabetical one; `CategoricalTarget(column)` without an order resolves the sorted
  labels and records that choice.
- **Splits.** A supplied split column is stored under its own name with its literal values.
  `unassigned` or unknown values fail; nothing is dropped or reassigned. A generating
  strategy (`KFoldSplitter`, `RandomSplitter`) runs only when you pass it, from the `seed`
  you pass, stratified by class for a categorical target, and its type, parameters and seed
  are recorded. Every row is assigned exactly once.
- **Duplicates.** You declare the policy: `"reject"`, `"allow"` (duplicates stay distinct
  observations; sequences shared between splits are logged and counted) or `"auto"`
  (allowed only at distinct complete coordinates).

## Store layout

The store follows the [dataset layout](../datasets.md), with one species group and the
geometry of intact sequences:

| Node | Shape / contents |
| --- | --- |
| `seq` | `int8` canonical indices `(N, sequence_length)` |
| `target` | `float32` `(N, 1, C)`; `C` continuous columns, or one-hot over `C` classes; kind (and `class_order`) declared through target metadata |
| `id` | `(N,)` IDs in row order |
| `tracks` annotation | `track_id` = target column names, or the class order |
| `sequences` annotation | `id`, the split column (role `split`), `source_row`, requested annotations, and every loader geometry count (`left_pad`, `right_pad`, `tgt_n_left_invalid`, `tgt_n_right_invalid`, plus stored-window padding where the loader defines it) set to zero |

Prepared sequences are stored intact, so every geometry count is zero and the loader gets explicit masks: every batch
has an all-`True` `content_mask` `(B, sequence_length)` and `target_mask` `(B, 1)`, with
`seq` `(B, sequence_length)` and `target` `(B, 1, C)`.

The sequences annotation's `regrex_provenance` attribute records the source name, SHA-256,
size and delimiter, the declared columns, and the sequence, target, split, ID and duplicate
policies (plus a `recipe` block for the MPRA recipe). It holds no timestamps or absolute
paths, so preparing the same table twice gives equal annotation digests.

## Output path

The output path must not exist; an existing store or directory is never overwritten. The
store is written into a hidden sibling directory and renamed into place only after every
write succeeds, so a failed run leaves nothing behind. To rebuild, delete the old store
first. A stored dataset is a training input, not a memory policy: loaders may still read it
into RAM.

## MPRA constructs

```bash
# 1. Download one cell type and assemble the 281 bp constructs (CRE + promoter + barcode), once.
uv run python scripts/mpra/prepare_lentimpra.py --cell-type HepG2 --out data/lentimpra/HepG2_train.csv

# 2. Write the table to a new store.
uv run python scripts/mpra/prepare_lentimpra_store.py \
    --table data/lentimpra/HepG2_train.csv --out data/lentimpra/HepG2.zarr
```

```python
import regrex

data = regrex.Data("data/lentimpra/HepG2.zarr").split("split")
data.input_length    # 281
data.tracks          # one track: track_id "mean_value"
data.config          # replayable data config for this split view
```

The recipe (`regrex.data.mpra_preparation.prepare_mpra_store`) adds only the assay's
policies: constructs must be exactly 281 bp, so a table that already holds the promoter and
barcode is never extended again; with a `fold` column, every row's split must agree with
the fold mapping (`--test-fold 10`, `--val-fold 1`, any other fold is `train`), and the fold
is stored as an integer annotation; duplicates use `"allow"`.

## Peak sequences with several signals

```python
from regrex.data.splitters import ColumnSplitter
from regrex.data.table_preparation import AnnotationColumn, ContinuousTargets, prepare_table_store

prepare_table_store(
    "peaks.tsv",
    "peaks.zarr",
    species="Homo_sapiens",
    sequence_column="dna",
    sequence_length=2114,
    target=ContinuousTargets(["atac_liver", "atac_brain"]),   # this order becomes the tracks
    splitter=ColumnSplitter("partition", strict=True),
    duplicate_sequence_policy="auto",
    id_column="peak_id",
    annotations={"chromosome": AnnotationColumn(), "start": AnnotationColumn("int"), "end": AnnotationColumn("int")},
)
```

## Categorical labels

```python
from regrex.data.splitters import KFoldSplitter
from regrex.data.table_preparation import CategoricalTarget, prepare_table_store

prepare_table_store(
    "enhancers.csv",
    "enhancers.zarr",
    species="Homo_sapiens",
    sequence_column="enhancer",
    sequence_length=2114,
    target=CategoricalTarget("strength", ["high", "low", "mid"]),  # kept in this order
    splitter=KFoldSplitter(n_splits=5, fold=0),                     # stratified by class
    duplicate_sequence_policy="reject",
    seed=42,
)
```

Open the store with `regrex.Data("enhancers.zarr").split("split")`; `target_metadata`
reports `kind="categorical"` with the class order, and the tracks are the classes.

## In-memory table datamodules

The Hydra presets `conf/data/lentimpra.yaml` and `conf/data/sequence_classification.yaml`
still build in-memory datasets straight from the CSV for the CLI. They read the table
through the same lossless reader and share the target conversion, so they now also reject
NUL bytes and repeated header names. Their own normalization is unchanged and explicit:
unselected columns are dropped, whitespace is removed from sequences, target cells are
trimmed, rows with a blank sequence or target are dropped, sequences are centre
cropped/padded to `input_length`, and `ColumnSplitter` (without `strict`) matches split
values ignoring case and whitespace and drops unknown values with a warning. The public
`Training` API takes persisted Data, so prepare a store for it as above.
