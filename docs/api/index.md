# API Reference

Complete API documentation for Enhancer Designer.

## Overview

The API is organized into five main modules:

- **[Data](data.md)**: Data loading, preprocessing, and dataset management
- **[Models](models.md)**: Model architectures and wrappers (Enformer)
- **[Training](training.md)**: Training infrastructure, callbacks, and metrics
- **[Generating](generating.md)**: Sequence generation with LEDIDI
- **[Utils](utils.md)**: Utility functions and helpers

## Quick Navigation

### Common Classes

**Data Loading:**

- [`EnformerDataModule`](data.md#enhancerdesigner.data.lightning_datamodule.EnformerDataModule): PyTorch Lightning DataModule
- [`SingleSpecieDataset`](data.md#enhancerdesigner.data.zarr_dataset.SingleSpecieDataset): Single-species dataset
- [`MultiSpecieRandomDataset`](data.md#enhancerdesigner.data.zarr_dataset.MultiSpecieRandomDataset): Multi-species dataset

**Models:**

- [`EnformerWrapper`](models.md#enhancerdesigner.models.enformer.EnformerWrapper): Enformer model wrapper
- [`EnformerLightningModule`](models.md#enhancerdesigner.models.lightning_enformer.EnformerLightningModule): PyTorch Lightning training module

**Generation:**

- [`LedidiGenerator`](generating.md#enhancerdesigner.generating.generator.LedidiGenerator): LEDIDI sequence generator
- [`RandomSequenceProvider`](generating.md#enhancerdesigner.data.generate_inputs.RandomSequenceProvider): Random sequence provider

**Utilities:**

- [`one_hot_encode`](utils.md#enhancerdesigner.utils.sequence_encoding.one_hot_encode): Encode DNA sequences
- [`one_hot_decode`](utils.md#enhancerdesigner.utils.sequence_encoding.one_hot_decode): Decode one-hot tensors

### Common Functions

**Pretrained Models:**

- [`load_pretrained_enformer`](models.md#enhancerdesigner.models.enformer.load_pretrained_enformer): Load pretrained Enformer from HuggingFace

**Data Loading:**

- [`create_dataloader`](data.md#enhancerdesigner.data.zarr_dataset.create_dataloader): Create PyTorch DataLoader

## Module Structure

```
enhancerdesigner/
├── data/              # Data loading and preprocessing
│   ├── lightning_datamodule.py
│   ├── zarr_dataset.py
│   ├── zarr_build.py
│   └── generate_inputs.py
│
├── models/            # Model architectures
│   ├── enformer.py
│   └── lightning_enformer.py
│
├── training/          # Training infrastructure
│   ├── callbacks/
│   ├── schedulers/
│   ├── metrics.py
│   └── batch_utils.py
│
├── generating/        # Sequence generation
│   └── generator.py
│
└── utils/             # Utilities
    ├── sequence_encoding.py
    ├── logger.py
    └── versioning.py
```

## Usage Examples

### Loading Data

```python
from enhancerdesigner.data.lightning_datamodule import EnformerDataModule

datamodule = EnformerDataModule(
    zarr_root="path/to/dataset.zarr",
    mode="single-species",
    species="Homo_sapiens",
    batch_size=4,
)
```

### Creating a Model

```python
from enhancerdesigner.models.enformer import load_pretrained_enformer

model = load_pretrained_enformer(
    model_name="EleutherAI/enformer-official-rough"
)
```

### Generating Sequences

```python
from enhancerdesigner.generating.generator import LedidiGenerator
from enhancerdesigner.data.generate_inputs import RandomSequenceProvider

provider = RandomSequenceProvider(length=2048, num_sequences=5)
generator = LedidiGenerator(model=model, sequence_provider=provider)
results = generator.generate()
```

## See Also

- [Quick Start Guide](../getting-started/quick-start.md): Get started in 5 minutes
- [Examples](../examples/01-inference.md): Complete runnable workflows
- [User Guides](../guides/data-preparation/overview.md): Detailed how-to guides
