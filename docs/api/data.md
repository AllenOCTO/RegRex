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
