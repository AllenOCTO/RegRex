# Core Concepts

This guide explains the architecture and key concepts of Enhancer Designer.

## Overview

Enhancer Designer is built around three main workflows:

```mermaid
graph TD
    A[Genomic Data<br/>FASTA, BED, BigWig] -->|Data Prep| B[Zarr Dataset]
    B -->|Training| C[Enformer Model]
    C -->|Inference| D[Predictions]
    C -->|Oracle| E[LEDIDI Generator]
    E -->|Optimization| F[Enhanced Sequences]
    F -->|Lab Testing| G[Validation Data]
    G -->|Feedback Loop| B
```

1. **Data Preparation**: Convert raw genomic data into ML-ready Zarr datasets
2. **Training**: Train or fine-tune Enformer models on your data
3. **Generation**: Optimize sequences using LEDIDI with trained models as oracles

---

## Architecture

### Module Organization

```
enhancerdesigner/
├── data/              # Data loading and preprocessing
│   ├── lightning_datamodule.py    # PyTorch Lightning DataModule
│   ├── zarr_dataset.py            # Dataset classes
│   ├── zarr_build.py              # Zarr dataset construction
│   └── generate_inputs.py         # Sequence providers for generation
│
├── models/            # Model architectures
│   ├── enformer.py                # Enformer wrapper (single/multi-species)
│   └── lightning_enformer.py      # PyTorch Lightning module
│
├── training/          # Training infrastructure
│   ├── callbacks/                 # Custom callbacks
│   ├── schedulers/                # Learning rate schedulers
│   ├── metrics.py                 # Evaluation metrics
│   └── batch_utils.py             # Batch processing utilities
│
├── generating/        # Sequence generation
│   └── generator.py               # LEDIDI generator implementation
│
└── utils/             # Utilities
    ├── sequence_encoding.py       # DNA encoding/decoding
    ├── logger.py                  # Logging configuration
    └── versioning.py              # Version management
```

### Key Design Principles

1. **Lightning-First**: Built on PyTorch Lightning for scalability and best practices
2. **Hydra Configuration**: All settings managed through composable YAML configs
3. **Modular Architecture**: Components can be used independently or together
4. **Type Safety**: Comprehensive type hints throughout the codebase
5. **Reproducibility**: Seeded random states and deterministic training

---

## Core Components

### 1. Data Module

The data module handles all aspects of data loading and preprocessing.

**Key Classes:**

- `EnformerDataModule`: PyTorch Lightning DataModule for single/multi-species data
- `SingleSpecieDataset`: Dataset for single-species training
- `MultiSpecieRandomDataset`: Dataset for multi-species joint training
- `zarr_build.py`: Tools for building Zarr datasets from raw data

**Data Flow:**

```mermaid
graph LR
    A[FASTA<br/>Genome] --> D[Zarr<br/>Dataset]
    B[BED<br/>Regions] --> D
    C[BigWig<br/>Signals] --> D
    D --> E[DataLoader]
    E --> F[Model]
```

**Supported Formats:**

- **Zarr**: Chunked, compressed array storage (primary format)
- **FASTA**: Reference genomes
- **BED**: Genomic regions
- **BigWig**: Signal tracks (ChIP-seq, ATAC-seq, etc.)

**Training Modes:**

1. **Single-Species**: Train on one species (e.g., human only)

   ```python
   datamodule = EnformerDataModule(
       mode="single-species",
       species="Homo_sapiens",
       ...
   )
   ```

2. **Multi-Species**: Joint training across species

   ```python
   datamodule = EnformerDataModule(
       mode="multi-species",
       species=["Homo_sapiens", "Macaca_mulatta", "Callithrix_jacchus"],
       ...
   )
   ```

See [Data Preparation Guide](../guides/data-preparation/overview.md) for details.

---

### 2. Model Architecture

Enhancer Designer uses **Enformer** as its primary model architecture.

**Enformer Overview:**

- **Architecture**: Transformer-based sequence model
- **Input**: 196,608 bp DNA sequence (one-hot encoded)
- **Output**: 896 bins × N tracks (predictions across genomic region)
- **Bin size**: 128 bp per bin
- **Receptive field**: ~200kb

**Model Configuration:**

```python
from enhancerdesigner.models.enformer import EnformerWrapper

model = EnformerWrapper(
    dim=1536,              # Model dimension
    depth=11,              # Transformer layers
    heads=8,               # Attention heads
    target_length=896,     # Output bins
    attn_dim_key=64,      # Attention key dimension
    dropout_rate=0.4,      # Dropout rate
    use_checkpointing=False  # Gradient checkpointing
)
```

**Pretrained Models:**

Enhancer Designer can load pretrained Enformer models from HuggingFace:

```python
from enhancerdesigner.models.enformer import load_pretrained_enformer

model = load_pretrained_enformer(
    model_name="EleutherAI/enformer-official-rough",
    target_length=896
)
```

**Single vs. Multi-Species:**

- **Single-Species**: One output head for one species
  - Output shape: `[batch, 896, num_tracks]`

- **Multi-Species**: Multiple output heads, one per species
  - Output shape: `Dict[species -> [batch, 896, num_tracks]]`

See [Model Guide](../guides/training/pretrained.md) for details.

---

### 3. Training System

Training is managed by PyTorch Lightning with Hydra configuration.

**Key Components:**

1. **LightningModule** (`EnformerLightningModule`):
   - Defines forward pass, training/validation steps
   - Handles optimizer and scheduler configuration
   - Computes metrics (Pearson correlation, loss)

2. **DataModule** (`EnformerDataModule`):
   - Creates train/val/test dataloaders
   - Manages dataset splits
   - Handles data preprocessing

3. **Callbacks**:
   - `ModelCheckpoint`: Save best models
   - `CorrelationHeatmap`: Visualize predictions vs. targets
   - `VisualizeTracks`: Plot genomic signal tracks
   - `LRFinder`: Find optimal learning rate

4. **Schedulers**:
   - `LinearWarmupLinearDecay`: Linear warmup + linear decay
   - `LinearWarmupCosine`: Linear warmup + cosine annealing

**Training Loop:**

```mermaid
graph TD
    A[Load Data] --> B[Forward Pass]
    B --> C[Compute Loss]
    C --> D[Backward Pass]
    D --> E[Update Weights]
    E --> F{Epoch End?}
    F -->|No| A
    F -->|Yes| G[Validation]
    G --> H[Log Metrics]
    H --> I[Save Checkpoint]
    I --> J{Training Done?}
    J -->|No| A
    J -->|Yes| K[Finish]
```

**Supported Loss Functions:**

- `PoissonNLLLoss`: For count data (ChIP-seq, ATAC-seq)
- `MSELoss`: For continuous data
- `L1Loss`: For sparse data

See [Training Guide](../guides/training/basics.md) for details.

---

### 4. Generation System

Sequence generation uses **LEDIDI** (Likelihood-free Evolutionary Design with Informative Priors).

**LEDIDI Algorithm:**

```mermaid
graph LR
    A[Initialize<br/>Sequences] --> B[Encode to<br/>One-Hot]
    B --> C[Oracle<br/>Prediction]
    C --> D[Compute<br/>Loss]
    D --> E[Gradient<br/>Update]
    E --> F{Converged?}
    F -->|No| B
    F -->|Yes| G[Decode<br/>Sequences]
```

**Objective Function:**

$$
\mathcal{L} = \mathcal{L}_{\text{output}} + \lambda \mathcal{L}_{\text{input}}
$$

Where:

- $\mathcal{L}_{\text{output}}$: Maximize predicted activity
- $\mathcal{L}_{\text{input}}$: Regularize sequence (favor realistic sequences)
- $\lambda$: Input loss weight (default: 0.01)

**Sequence Providers:**

Sequences can be initialized from multiple sources:

1. **Random**: Generate random DNA sequences

   ```python
   RandomSequenceProvider(length=2048, num_sequences=10)
   ```

2. **File**: Load sequences from FASTA

   ```python
   FileSequenceProvider(fasta_path="sequences.fa")
   ```

3. **Genomic Regions**: Extract from reference genome

   ```python
   GenomicRegionProvider(bed_file="regions.bed", fasta="hg38.fa")
   ```

4. **YAML**: Pre-defined sequences in config

   ```python
   YamlSequenceProvider(sequences=["ATCG...", "GCTA..."])
   ```

**Generator Configuration:**

```python
from enhancerdesigner.generating.generator import LedidiGenerator

generator = LedidiGenerator(
    model=oracle_model,
    sequence_provider=provider,
    target_improvement=4.0,  # 4x improvement target
    ledidi_params={
        "max_iter": 1000,           # Max iterations
        "early_stopping_iter": 100, # Early stopping patience
        "lr": 0.1,                  # Learning rate
        "l": 0.01,                  # Input loss weight
        "batch_size": 2,            # Batch size
    }
)

results = generator.generate()
```

See [Generation Guide](../guides/generation/ledidi-basics.md) for details.

---

## Configuration Management

Enhancer Designer uses [Hydra](https://hydra.cc/) for hierarchical configuration.

### Configuration Structure

```
conf/
├── config_train.yaml        # Main training config
├── config_generate.yaml     # Main generation config
├── data/                    # Data configurations
│   ├── single_species.yaml
│   ├── single_species_toy.yaml
│   └── multi_species.yaml
├── model/                   # Model configurations
│   ├── enformer.yaml
│   └── enformer_pretrained.yaml
├── optimizer/               # Optimizer configurations
│   ├── adam.yaml
│   └── adamw.yaml
├── scheduler/               # Scheduler configurations
│   ├── linear_warmup_linear_decay.yaml
│   └── linear_warmup_cosine.yaml
├── loss/                    # Loss function configurations
│   ├── poisson.yaml
│   └── mse.yaml
├── trainer/                 # Trainer configurations
│   └── default.yaml
└── generator/               # Generator configurations
    └── ledidi.yaml
```

### Composing Configurations

Hydra allows you to compose configurations from multiple files:

```yaml
# config_train.yaml
defaults:
  - data: single_species
  - model: enformer
  - optimizer: adamw
  - scheduler: warmup
  - loss: poisson
  - trainer: default
  - _self_

seed: 2137
learning_rate: 0.0003
```

### Command-Line Overrides

Override any parameter from the command line:

```bash
# Override top-level parameters
uv run python enhancerdesigner/train.py learning_rate=1e-4 seed=42

# Override nested parameters
uv run python enhancerdesigner/train.py data.batch_size=8 model.depth=12

# Switch config groups
uv run python enhancerdesigner/train.py data=multi_species model=enformer_pretrained
```

See [Configuration Reference](../reference/configuration.md) for all options.

---

## Data Formats

### Zarr Dataset Structure

Enhancer Designer uses Zarr for efficient storage of genomic data:

```
dataset.zarr/
├── sequence/              # DNA sequences (one-hot encoded)
│   ├── chr1/
│   ├── chr2/
│   └── ...
├── target/                # Signal tracks
│   ├── celltype1/
│   ├── celltype2/
│   └── ...
├── metadata/              # Dataset metadata
│   ├── chromosome_sizes
│   ├── celltype_names
│   └── bin_size
└── indices/               # Train/val/test splits
    ├── train.txt
    ├── val.txt
    └── test.txt
```

**Benefits of Zarr:**

- **Chunked storage**: Efficient random access
- **Compression**: Reduced disk usage
- **Cloud-ready**: Works with S3, GCS
- **Parallel I/O**: Fast multi-worker loading

### Sequence Encoding

DNA sequences are encoded as one-hot tensors:

```python
from enhancerdesigner.utils.sequence_encoding import one_hot_encode, one_hot_decode

# Encode: "ATCG" -> [[1,0,0,0], [0,0,0,1], [0,1,0,0], [0,0,1,0]]
encoded = one_hot_encode("ATCG")  # Shape: [4, 4]

# Decode: one-hot -> "ATCG"
decoded = one_hot_decode(encoded)  # "ATCG"
```

**Encoding scheme:**

- A = [1, 0, 0, 0]
- C = [0, 1, 0, 0]
- G = [0, 0, 1, 0]
- T = [0, 0, 0, 1]
- N = [0, 0, 0, 0] (ambiguous)

---

## Experiment Tracking

Enhancer Designer integrates with [Weights & Biases](https://wandb.ai/) for experiment tracking.

**Features:**

- Automatic logging of metrics (loss, correlation, learning rate)
- Hyperparameter tracking
- Model checkpoint versioning
- Prediction visualizations
- Artifact management

**Configuration:**

```yaml
# conf/logger/wandb.yaml
logger:
  _target_: lightning.pytorch.loggers.WandbLogger
  project: enhancer-designer
  name: ${name}
  save_dir: ${hydra:runtime.output_dir}
  log_model: true
```

**Usage:**

```bash
# Set API key (first time only)
export WANDB_API_KEY=your_key_here

# Run with logging
uv run python enhancerdesigner/train.py logger=wandb
```

---

## Next Steps

Now that you understand the core concepts:

- **Run Examples**: Try the [15-minute workflows](../examples/01-inference.md)
- **Prepare Data**: Follow the [data preparation guide](../guides/data-preparation/overview.md)
- **Train Models**: Learn [training techniques](../guides/training/basics.md)
- **Generate Sequences**: Master [LEDIDI optimization](../guides/generation/ledidi-basics.md)
- **API Reference**: Dive into the [API documentation](../api/index.md)
