# Data API

## Sequence containers

The container classes provide a uniform, read-only interface for feeding
encoded DNA into models during inference, interpretation, and generation.
See the [Sequence Containers guide](../guides/sequence-containers.md) for
usage patterns.

### Base interface

::: regrex.data.base
    options:
      show_source: true
      members_order: source

### SequenceData

::: regrex.data.sequence_data
    options:
      show_source: true
      members_order: source

### GenomicData

::: regrex.data.genomic_data
    options:
      show_source: true
      members_order: source

## DataModule

::: regrex.data.lightning_datamodule
    options:
      show_source: true
      members_order: source

## Dataset format

::: regrex.data.dataset
    options:
      show_source: true
      members_order: source

## Annotations

::: regrex.data.annotations
    options:
      show_source: true
      members_order: source

## Dataset store

::: regrex.data.dataset_store
    options:
      show_source: true
      members_order: source

## Annotation write operations

::: regrex.data.annotation_access
    options:
      show_source: true
      members_order: source

## Zarr dataset

::: regrex.data.zarr_dataset
    options:
      show_source: true
      members_order: source

## Zarr build

::: regrex.data.zarr_build
    options:
      show_source: true
      members_order: source

## Table preparation

::: regrex.data.table_source
    options:
      show_source: true
      members_order: source

::: regrex.data.target_conversion
    options:
      show_source: true
      members_order: source

::: regrex.data.table_preparation
    options:
      show_source: true
      members_order: source

::: regrex.data.table_export
    options:
      show_source: true
      members_order: source

::: regrex.data.store_assembly
    options:
      show_source: true
      members_order: source

::: regrex.data.store_export
    options:
      show_source: true
      members_order: source

::: regrex.data.mpra_preparation
    options:
      show_source: true
      members_order: source

## Sequence providers

::: regrex.data.sequences.SequenceProvider
    options:
      show_source: true

::: regrex.data.sequences.RandomSequenceProvider
    options:
      show_source: true

::: regrex.data.sequences.FileSequenceProvider
    options:
      show_source: true

::: regrex.data.sequences.YamlSequenceProvider
    options:
      show_source: true

::: regrex.data.sequences.GenomicRegionProvider
    options:
      show_source: true

## Orthology

::: regrex.data.orthology
    options:
      show_source: true
      members_order: source
