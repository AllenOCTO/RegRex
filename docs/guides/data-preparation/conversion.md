# Converting datasets with Parquet annotations

This page is temporary: it covers `scripts/convert_parquet_annotations.py`, which converts a
dataset's Parquet coords/specificity sidecars into the `sequences`/`tracks` Xarray annotations
described in [Datasets](../datasets.md#layout). It
will be removed once every dataset has been converted.

## When you need this

Before the `sequences`/`tracks` annotations existed, a RegRex dataset kept its per-window metadata
as Parquet sidecars next to the Zarr store:

```console
<dataset_dir>/
    data.zarr/                      attrs: regrex_table_inventory (legacy, optional)
    tables/
        <species>_coords.parquet        chrom, start, end, id, ... [, split, fold, ...]
        <species>_specificity.parquet   id, specificity, method, is_specific  (optional)
```

New datasets built by `zarr_build.py`, `tfr_to_zarr.py` or `convert_published_tfrecords.py`
already publish `sequences`/`tracks` annotations directly and never need this script.

This script converts **Parquet sources only**. Stores with the development `annotations/regions`
layout are not supported, by RegRex or by this script: opening one raises
`UnsupportedDatasetError`. Rebuild such a dataset into a fresh store from its original inputs.

The existing arrays must already live in a **Zarr format-3** store. This converter upgrades
RegRex metadata to **dataset schema 2**, not Zarr format 2 to 3. Format-2 stores are rejected
without modification, including in `--dry-run` mode; rebuild them into fresh format-3 stores.

## Converting a dataset

```bash
# Validate every source table without writing anything
uv run python scripts/convert_parquet_annotations.py --store /path/to/data.zarr --dry-run

# Convert all species with seq+target
uv run python scripts/convert_parquet_annotations.py --store /path/to/data.zarr

# Resume selected species in an already-partially-converted schema-2 store,
# or use Parquet sidecars outside <dataset_dir>/tables
uv run python scripts/convert_parquet_annotations.py --store gs://bucket/ds/data.zarr \
    --species human --tables-dir /path/to/tables
```

The first upgrade from an unset/schema-1 store must convert every species containing `seq` and
`target` together. On that first run, omit `--species` (or explicitly name every eligible
species); selecting only a subset fails before any mutation. This prevents the root schema from
claiming schema 2 while an unselected species still depends on legacy metadata. Once a failed
publication has stamped schema 2, `--species` remains available to resume selected species.

For each requested species the script:

- reads `<species>_coords.parquet` (renaming `chrom` -> `chromosome` if present) and verifies
  its `id` column matches `<species>/id` exactly;
- merges `<species>_specificity.parquet` (if present) into `specificity_score`/`is_specific` by
  `id`;
- builds the `tracks` annotation from the `celltype_names` (+ `descriptions`) attrs already on
  `target`/the species group; when both locations contain track names, their ordered string values
  must agree exactly;
- describes every column: known columns get standard descriptions; `split`/`fold*` columns whose
  values are split names get role `split`; raw fold labels (e.g. `fold3`, `valid`) are kept with a
  plain description; any other column gets a generic description and a logged warning, so review
  and improve those descriptions after converting;
- publishes both as the `sequences`/`tracks` annotations, recording
  `provenance={"converted_from": {"path": ..., "sha256": ...}}`;
- sets the root schema version to 2 and removes the superseded `regrex_table_inventory` root
  attr and the now-duplicated `celltype_names`/`n_celltypes`/`descriptions` attrs.

The Parquet files, and the `seq`/`target`/`id` arrays, are never modified or deleted. A species
that already carries registered `sequences`/`tracks` annotations is verified and skipped, not
silently re-converted. Re-running after a failure partway through is safe.

All requested species pass schema, metadata-serialization and store-alignment checks before any mutation, including
cleanup of already-converted species. Preflight uses the same alignment checks as publication:
sequence annotations match `id` and the row counts of `seq`/`target`; track counts match `target`.
Both dry runs and real conversion reject a later species' mismatch without changing earlier ones.
Publication still rechecks alignment; an I/O failure during publication can leave a partial
conversion that the next run resumes.

## After conversion

Runtime readers (`SingleSpecieDataset`, `ZarrDataModule`, orthology indexing, specificity
filtering) read only the registered `sequences`/`tracks` annotations; they never fall back to the
Parquet sidecars. For annotation-based splitting, the `sequences` annotation must contain a
split scheme with role `split`; check `open_dataset(store).species[0].split_options`.
