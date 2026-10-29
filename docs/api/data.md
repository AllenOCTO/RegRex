# Data API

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

::: regrex.data.storage.dataset_store
    options:
      show_source: true
      members_order: source

## Annotation write operations

::: regrex.data.storage.annotation_access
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
