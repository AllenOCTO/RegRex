# Data API

!!! tip "TL;DR"
  Use `from regrex import Data` for dataset workflows and
  `from regrex.data import SequenceData, GenomicData` for sequence containers.
  These public imports are stable; deep imports use the owning packages below.

| Package | Responsibility |
| --- | --- |
| `regrex.data.inputs` | Sequence containers and providers |
| `regrex.data.storage` | Dataset schemas, persistence, annotations, stored sequence inputs and validation |
| `regrex.data.loading` | Training datasets, datamodules and augmentations |
| `regrex.data.preparation` | Table/genomic construction, conversion and splitting |
| `regrex.data.targets` | Target encoding, geometry, transformations and numerical scoring |

Package initializers only expose exports. Internal integrations should import the
owning module directly. Dataset layouts and validation guarantees are unchanged.

## Migrating deep imports

Public imports from `regrex.data` and `regrex` remain stable. Prefer public exports
in user-facing configs, for example `_target_: regrex.data.RandomSequenceProvider`;
Hydra resolves this to the same class as the internal owner. Internal package code
imports owning modules directly rather than going through the public facade.

For deep imports, replace `regrex.data.<module>` using the table below, retaining
the symbol suffix. Update custom scripts, configs and monkeypatch targets too.
No dataset schema migration is required, and removed deep modules have no shims.

| Modules previously under `regrex.data` | Current owning prefix |
| --- | --- |
| `base`, `sequence_data`, `genomic_data`, `variant_data`, `labeled_sequence_data`, `regression_sequence_data`, `sequences`, `synthetic` | `regrex.data.inputs.` |
| `dataset`, `dataset_store`, `annotations`, `annotation_access`, `data_view`, `memory_store`, `sequence_inputs`, `store_assembly`, `store_export`, `target_storage`, `validation`, `validation_session` | `regrex.data.storage.` |
| `zarr_dataset`, `lightning_datamodule`, `sequence_table`, `sequence_classification`, `sequence_regression`, `augmentations` | `regrex.data.loading.` |
| `table_source`, `table_preparation`, `table_export`, `mpra_preparation`, `splitters`, `orthology`, `bigwig_signal`, `bigwig_backend`, `zarr_build`, `tfr_to_zarr`, `target_conversion` | `regrex.data.preparation.` |
| `target_geometry`, `target_processing`, `target_transforms` | `regrex.data.targets.` |

In particular, `regrex.data.sequence_inputs` becomes
`regrex.data.storage.sequence_inputs`. Helpers with split responsibilities have
more specific destinations:

| Previous helper | Current owner |
| --- | --- |
| `regrex.data.target_conversion.one_hot_targets` | `regrex.data.targets.encoding.one_hot_targets` |
| `regrex.data.specificity.compute_specificity` | `regrex.data.storage.specificity.compute_specificity` |
| Numerical functions and `score_specificity` in `regrex.data.specificity` | `regrex.data.targets.specificity` |

The construction entry point is now `python -m regrex.data.preparation.zarr_build`.
The `borzoi_targets/` and `enformer_targets/` resources remain under `regrex/data/`,
with `regrex.data` as their resource lookup anchor.

Within `regrex.data.storage`, responsibilities that `dataset_store` used to implement
have dedicated owners. `dataset_store` keeps store opening, schema/layout checks,
species lookup and inventory records; it does not re-export the moved implementations,
so update deep imports and monkeypatch targets:

| Symbols previously in `regrex.data.storage.dataset_store` | Current owner |
| --- | --- |
| `Rows`, `validate_species_arrays`, `stored_shift_pad`, `model_input_length`, `read_seq`, `is_target_array_name`, `target_array_names`, `target_array`, `read_target`, `validate_sequence_input`, `validate_target_inputs`, `write_species_arrays` | `regrex.data.storage.store_arrays` |
| `SEQUENCE_HASH_VARIABLE`, `DUPLICATE_SEQUENCE_POLICY_ATTR`, `DuplicateSequencePolicy`, `SEQUENCE_HASH_BATCH_BYTES`, `check_sequence_integrity` and the private hashing and duplicate-policy helpers | `regrex.data.storage.sequence_integrity` |
| `ANNOTATION_CHUNK_ROWS`, `AnnotationStatus`, `AnnotationRef`, `annotation_label`, `check_store_alignment`, `check_entry`, `require_present`, `variable_names`, `resolve`, `publish`, `publish_many` and the private annotation readers and writers | `regrex.data.storage.annotation_storage` |

`ValidationSession` and `ValidationReport` stay in `validation_session`, `annotations`
remains the schema layer and `annotation_access` the convenience API. Stored datasets
need no migration: hash serialization, duplicate diagnostics, read bounds, verification
opt-outs, certificate invalidation and publication ordering are unchanged, and
publication still stages and verifies candidates before switching the inventory and
cleaning up superseded generations.

## Sequence containers

The container classes provide a uniform, read-only interface for feeding
encoded DNA into models during inference, interpretation, and generation.
See the [Sequence Containers guide](../guides/sequence-containers.md) for
usage patterns.

### Base interface

::: regrex.data.inputs.base
    options:
      show_source: true
      members_order: source

### SequenceData

::: regrex.data.inputs.sequence_data
    options:
      show_source: true
      members_order: source

### GenomicData

::: regrex.data.inputs.genomic_data
    options:
      show_source: true
      members_order: source

## DataModule

::: regrex.data.loading.lightning_datamodule
    options:
      show_source: true
      members_order: source

## Dataset format

::: regrex.data.storage.dataset
    options:
      show_source: true
      members_order: source

## Annotations

::: regrex.data.storage.annotations
    options:
      show_source: true
      members_order: source

## Dataset store

Store opening, format/schema/layout checks, species lookup and inventory records
live here. Import array operations, integrity checks and annotation persistence
from their owners below rather than from this module.

::: regrex.data.storage.dataset_store
    options:
      show_source: true
      members_order: source

## Core arrays

::: regrex.data.storage.store_arrays
    options:
      show_source: true
      members_order: source

## Sequence integrity

::: regrex.data.storage.sequence_integrity
    options:
      show_source: true
      members_order: source

## Annotation storage

Annotation persistence consumes core-array and integrity helpers; those lower-level
modules do not import annotation persistence. Publication follows **stage → verify →
switch inventory → clean up**. A staging or verification failure leaves the prior
generation authoritative. Metadata-only checks remain distinct from value scans.

::: regrex.data.storage.annotation_storage
    options:
      show_source: true
      members_order: source

## Annotation write operations

::: regrex.data.storage.annotation_access
    options:
      show_source: true
      members_order: source

## Stored sequence inputs

`Data.sequence_inputs()` and training loaders share stored-window padding validation
through this storage module; attribution does not interpret storage metadata itself.

::: regrex.data.storage.sequence_inputs
    options:
      show_source: true
      members_order: source

## Zarr dataset

::: regrex.data.loading.zarr_dataset
    options:
      show_source: true
      members_order: source

## Zarr build

::: regrex.data.preparation.zarr_build
    options:
      show_source: true
      members_order: source

## Table preparation

::: regrex.data.preparation.table_source
    options:
      show_source: true
      members_order: source

::: regrex.data.preparation.target_conversion
    options:
      show_source: true
      members_order: source

::: regrex.data.preparation.table_preparation
    options:
      show_source: true
      members_order: source

::: regrex.data.preparation.table_export
    options:
      show_source: true
      members_order: source

::: regrex.data.storage.store_assembly
    options:
      show_source: true
      members_order: source

::: regrex.data.storage.store_export
    options:
      show_source: true
      members_order: source

::: regrex.data.preparation.mpra_preparation
    options:
      show_source: true
      members_order: source

## Sequence providers

::: regrex.data.inputs.sequences.SequenceProvider
    options:
      show_source: true

::: regrex.data.inputs.sequences.RandomSequenceProvider
    options:
      show_source: true

::: regrex.data.inputs.sequences.FileSequenceProvider
    options:
      show_source: true

::: regrex.data.inputs.sequences.YamlSequenceProvider
    options:
      show_source: true

::: regrex.data.inputs.sequences.GenomicRegionProvider
    options:
      show_source: true

## Orthology

::: regrex.data.preparation.orthology
    options:
      show_source: true
      members_order: source

## Target encoding and numerical specificity

::: regrex.data.targets.encoding
    options:
      show_source: true

::: regrex.data.targets.specificity
    options:
      show_source: true

## Stored-data specificity

::: regrex.data.storage.specificity
    options:
      show_source: true

## Validation reuse

::: regrex.data.storage.validation_session
    options:
      show_source: true
