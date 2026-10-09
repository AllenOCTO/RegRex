# MPRA Constructs

Write a prepared lentiMPRA table to a persistent dataset store, then open it with
`regrex.Data`. Training and finetuning take a stored dataset, so you prepare the table
once and reuse the store.

```bash
# 1. Download one cell type and build the 281 bp construct table.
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

## Input table

One row per construct, comma-separated, with a header row:

| Column | Default name | Contents |
| --- | --- | --- |
| Sequence | `seq` | Full construct, uppercase `ACGTN`, exactly `--construct-length` bp (281) |
| Activity | `mean_value` | One finite scalar per construct; negative values are valid |
| Split | `split` | `train`, `val` or `test` |
| Fold | `fold` | Source cross-validation fold (integer); pass `--no-fold` if absent |
| ID | none | Optional unique construct IDs, named with `--id-column` |

Other columns are ignored. The Python entry point is
`regrex.data.mpra_preparation.prepare_mpra_store`, with the same options.

## What is kept as supplied

- **Constructs.** Sequences are stored exactly as given. Nothing is appended, cropped,
  padded or case-folded. The table from `prepare_lentimpra.py` already holds
  CRE + promoter + barcode, so a sequence of any other length (for example a construct
  that received the promoter and barcode twice) is rejected.
- **Order.** Rows keep their table order. The `source_row` variable holds each
  construct's 0-based row in the table.
- **Splits.** The split column is used as written. With a fold column, every row must
  match the declared mapping (`--test-fold 10`, `--val-fold 1`, any other fold is
  `train`); a mismatch fails instead of being reassigned.
- **IDs.** With `--id-column`, IDs must be unique and non-empty. Without it, IDs are
  generated as `<first 12 hex digits of the table's SHA-256>-<0-based row>`, and
  provenance records them as generated rather than as assay IDs.
- **Duplicates.** Rows with the same sequence stay distinct observations. Sequences that
  occur in more than one split are logged as a warning and counted in provenance; their
  splits are not changed.

Errors name the row, its file line and the column, for example
`row 2 (line 4) column 'split' = 'valid' is not one of ['train', 'val', 'test']`.
Missing, non-numeric or non-finite activities, malformed sequences and invalid splits all
fail this way. Values that overflow `float32` count as non-finite.

## Store layout

The store follows the [dataset layout](../datasets.md), with one species group
(`--species`, default `Homo_sapiens`) and no genomic coordinates:

| Node | Shape / contents |
| --- | --- |
| `seq` | `int8` canonical indices `(N, 281)` |
| `target` | `float32` `(N, 1, 1)`, declared `continuous` |
| `id` | `(N,)` construct IDs in row order |
| `tracks` annotation | one track, `track_id` = the activity column name |
| `sequences` annotation | `id`, the split column (role `split`), the fold column, `source_row`, and zero `left_pad`/`right_pad`/`tgt_n_left_invalid`/`tgt_n_right_invalid` |

The zero padding and target-invalidity counts give the loader explicit masks: every
batch has an all-`True` `content_mask` `(B, 281)` and an all-`True` `target_mask`
`(B, 1)`, with `seq` `(B, 281)` and `target` `(B, 1, 1)`.

The sequences annotation's `regrex_provenance` attribute records the source file name,
SHA-256 and size, the declared columns, and the construct, split, ID and duplicate
policies. It holds no timestamps or absolute paths, so preparing the same table twice
gives stores with equal annotation digests and arrays.

## Output path

`--out` must name a path that does not exist yet; an existing store or directory is
never overwritten. The store is written into a hidden sibling directory and renamed to
`--out` only after every write succeeds, so a failed run leaves nothing at `--out`.
To rebuild, delete the old store yourself first.

A stored dataset is a training input, not a memory policy: loaders may still read it
into RAM.
