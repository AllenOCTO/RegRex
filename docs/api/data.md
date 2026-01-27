# Data Module

Data loading, preprocessing, and dataset management for Enformer training.

## Overview

The `data` module provides tools for:

- Loading genomic data from Zarr datasets
- Creating PyTorch Lightning DataModules
- Building ML-ready datasets from raw genomic files
- Managing single and multi-species training data
- Providing sequences for generation

## DataModule

::: enhancerdesigner.data.lightning_datamodule.EnformerDataModule
    options:
      show_root_heading: true
      heading_level: 3

## Dataset Classes

### Single-Species Dataset

::: enhancerdesigner.data.zarr_dataset.SingleSpecieDataset
    options:
      show_root_heading: true
      heading_level: 4

### Multi-Species Dataset

::: enhancerdesigner.data.zarr_dataset.MultiSpecieRandomDataset
    options:
      show_root_heading: true
      heading_level: 4

## Sequence Providers

Sequence providers for generation workflows.

### Random Sequences

::: enhancerdesigner.data.generate_inputs.RandomSequenceProvider
    options:
      show_root_heading: true
      heading_level: 4

### File-Based Sequences

::: enhancerdesigner.data.generate_inputs.FileSequenceProvider
    options:
      show_root_heading: true
      heading_level: 4

### Genomic Regions

::: enhancerdesigner.data.generate_inputs.GenomicRegionProvider
    options:
      show_root_heading: true
      heading_level: 4

### YAML Sequences

::: enhancerdesigner.data.generate_inputs.YamlSequenceProvider
    options:
      show_root_heading: true
      heading_level: 4

## Collate Functions

::: enhancerdesigner.data.zarr_dataset.collate_multispecies_random
    options:
      show_root_heading: true
      heading_level: 3

## See Also

- [Data Preparation Guide](../guides/data-preparation/overview.md): How to prepare your data
- [Training Example](../examples/02-training.md): Using datasets for training
