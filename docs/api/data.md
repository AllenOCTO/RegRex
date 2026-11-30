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

## Public and deep imports

Public imports from `regrex.data` and `regrex` are stable and resolve to the owning
implementations. Prefer them in user-facing configs and examples, for example
`_target_: regrex.data.RandomSequenceProvider`; Hydra resolves this to the same class
as the internal owner. Package code imports owning modules directly rather than going
through the public facade.

The construction entry point is `python -m regrex.data.preparation.zarr_build`. The
`borzoi_targets/` and `enformer_targets/` resources live under `regrex/data/`, with
`regrex.data` as their resource lookup anchor.

## Sequence containers

The container classes provide a uniform, read-only interface for feeding
encoded DNA into models during inference, interpretation, and generation.
See the [Sequence Containers guide](../guides/sequence-containers.md) for
usage patterns.

### Base interface

<!-- autosummary:
regrex.data.inputs.base.*
-->

### SequenceData

<!-- autosummary:
regrex.data.inputs.sequence_data.*
-->

### GenomicData

<!-- autosummary:
regrex.data.inputs.genomic_data.*
-->

## DataModule

<!-- autosummary:
regrex.data.loading.lightning_datamodule.*
-->

## Dataset format

<!-- autosummary:
regrex.data.storage.dataset.*
-->

## Annotations

<!-- autosummary:
regrex.data.storage.annotations.AnnotationAxis
regrex.data.storage.annotations.AnnotationVariable
regrex.data.storage.annotations.VariableInfo
regrex.data.storage.annotations.AnnotationDigest
regrex.data.storage.annotations.MissingAnnotationError
regrex.data.storage.annotations.InvalidAnnotationError
-->

## Dataset store

Store opening, format/schema/layout checks, species lookup and inventory records
live here. Import array operations, integrity checks and annotation persistence
from their owners below rather than from this module.

<!-- autosummary:
regrex.data.storage.dataset_store.open_store
regrex.data.storage.dataset_store.store_path_of
regrex.data.storage.dataset_store.read_inventory
regrex.data.storage.dataset_store.AnnotationEntry
regrex.data.storage.dataset_store.AnnotationInventory
regrex.data.storage.dataset_store.UnsupportedDatasetError
-->

## Sequence integrity

<!-- autosummary:
regrex.data.storage.sequence_integrity.*
-->

## Annotation storage

Annotation persistence consumes core-array and integrity helpers; those lower-level
modules do not import annotation persistence. Publication follows **stage → verify →
switch inventory → clean up**. A staging or verification failure leaves the prior
generation authoritative. Metadata-only checks remain distinct from value scans.

<!-- autosummary:
regrex.data.storage.annotation_storage.publish
regrex.data.storage.annotation_storage.publish_many
regrex.data.storage.annotation_storage.resolve
regrex.data.storage.annotation_storage.AnnotationRef
regrex.data.storage.annotation_storage.AnnotationStatus
-->

## Annotation write operations

<!-- autosummary:
regrex.data.storage.annotation_access.*
-->

## Stored sequence inputs

`Data.sequence_inputs()` and training loaders share stored-window padding validation
through this storage module; attribution does not interpret storage metadata itself.

## Zarr dataset

<!-- autosummary:
regrex.data.loading.zarr_dataset.*
-->

## Table preparation

<!-- autosummary:
regrex.data.preparation.target_conversion.*
regrex.data.preparation.table_preparation.prepare_table
regrex.data.preparation.table_preparation.TableSpecification
regrex.data.preparation.table_preparation.ContinuousTargets
regrex.data.preparation.table_preparation.CategoricalTarget
regrex.data.preparation.table_preparation.AnnotationColumn
regrex.data.preparation.table_preparation.PreparedTable
regrex.data.preparation.table_preparation.PreparedAnnotation
regrex.data.preparation.table_export.export_table
regrex.data.preparation.table_export.export_prepared_table
regrex.data.preparation.table_export.prepare_table_store
regrex.data.preparation.mpra_preparation.prepare_mpra_store
-->

## Sequence providers

<!-- autosummary:
regrex.data.inputs.sequences.SequenceProvider
regrex.data.inputs.sequences.RandomSequenceProvider
regrex.data.inputs.sequences.FileSequenceProvider
regrex.data.inputs.sequences.YamlSequenceProvider
regrex.data.inputs.sequences.GenomicRegionProvider
-->

## Orthology

<!-- autosummary:
regrex.data.preparation.orthology.*
-->

## Target encoding and numerical specificity

<!-- autosummary:
regrex.data.targets.encoding.*
regrex.data.targets.specificity.*
-->

## Stored-data specificity

<!-- autosummary:
regrex.data.storage.specificity.*
-->

## Validation reuse

<!-- autosummary:
regrex.data.storage.validation_session.*
-->
