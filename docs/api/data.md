# Data API

## Sequence containers

The container classes provide a uniform, read-only interface for feeding
encoded DNA into models during inference, interpretation, and generation.
See the [Sequence Containers guide](../guides/sequence-containers.md) for
usage patterns.

### Base interface

::: enhancerdesigner.data.base
    options:
      show_source: true
      members_order: source

### SequenceData

::: enhancerdesigner.data.sequence_data
    options:
      show_source: true
      members_order: source

### GenomicData

::: enhancerdesigner.data.genomic_data
    options:
      show_source: true
      members_order: source

## DataModule

::: enhancerdesigner.data.lightning_datamodule
    options:
      show_source: true
      members_order: source

## Zarr dataset

::: enhancerdesigner.data.zarr_dataset
    options:
      show_source: true
      members_order: source

## Zarr build

::: enhancerdesigner.data.zarr_build
    options:
      show_source: true
      members_order: source

## Sequence providers

::: enhancerdesigner.data.sequences.SequenceProvider
    options:
      show_source: true

::: enhancerdesigner.data.sequences.RandomSequenceProvider
    options:
      show_source: true

::: enhancerdesigner.data.sequences.FileSequenceProvider
    options:
      show_source: true

::: enhancerdesigner.data.sequences.YamlSequenceProvider
    options:
      show_source: true

::: enhancerdesigner.data.sequences.GenomicRegionProvider
    options:
      show_source: true

## Orthology

::: enhancerdesigner.data.orthology
    options:
      show_source: true
      members_order: source
