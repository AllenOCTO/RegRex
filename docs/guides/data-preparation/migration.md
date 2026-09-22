# Migrating datasets from earlier releases

This page is only for existing datasets with Parquet metadata sidecars. New datasets
use the [native Zarr layout](overview.md#output-format) directly.

## Convert metadata

Migration adds native tables and registers them. It never runs automatically on open,
deletes or rewrites source Parquets, modifies `seq`/`target`/`id`, or restamps the dataset
schema version.

```bash
# Validate source tables without writing
python scripts/migrate_dataset_tables.py --dataset /path/to/dataset_dir --dry-run
# Write and register native tables
python scripts/migrate_dataset_tables.py --dataset /path/to/dataset_dir
```

Each source table must have unique IDs aligned exactly with `<species>/id` and supported
column types. The written table is read back and compared to the source before registration.
A stale registered source is refused. Registered native tables are verified and skipped;
table kinds without a source are reported as `no-source`. Use `--tables-dir` for
unregistered sidecars outside `dataset_dir/tables`.

## Update configuration

Runtime readers require registered native tables. Remove `split_config.tables_dir`,
`split_config.splits_dir`, `specificity_filter.table_path`, and
`specificity_filter.tables_dir`; these keys are rejected rather than ignored.
For orthology splitting, the native coords table must contain the intended `split` column.
An external split assignment must be incorporated explicitly, not merely removed from
configuration.

## After conversion

- Row order and table values are preserved; sequence and target arrays are unchanged.
- Registration records the source path and byte digest in `migrated_from`.
- Table cache identities use logical native-table digests, so evaluation caches recompute.
- Source Parquets remain available for rollback with older releases. The current runtime
  does not read them; older releases cannot consume the native tables.

Use current builders for new datasets. Migration is standalone tooling, not a second
runtime storage interface.
