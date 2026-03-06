# Enhancer Designer

!!! note "Design cell-type specific enhancer sequences using deep learning."

  Enhancer Designer is a comprehensive framework for training genomic sequence models and generating optimized DNA enhancer sequences through lab-in-the-loop design. Built on PyTorch Lightning and Enformer, it enables researchers to train models on single or multi-species data and optimize sequences using the LEDIDI algorithm.

## Key Features

<div class="feature-grid" markdown>

<div class="feature-card" markdown>

### Deep Learning for Genomics

Train powerful Enformer models on genomic data with support for single-species and multi-species training. Fine-tune pretrained models or train from scratch with flexible configuration.

</div>

<div class="feature-card" markdown>

### Sequence Optimization

Generate optimized DNA sequences using LEDIDI (Likelihood-free Evolutionary Design with Informative Priors). Maximize predicted enhancer activity for specific cell types and tissues.

</div>

<div class="feature-card" markdown>

### Production-Ready Workflows

Built on PyTorch Lightning with Hydra configuration, W&B logging, and Beaker deployment support. Scale from laptop to cluster with minimal code changes.

</div>

</div>

## Quick Start

Get started with Enhancer Designer in minutes:

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install Enhancer Designer
uv pip install enhancerdesigner
```

Run your first workflow:

=== "Inference"

    ```python
    from enhancerdesigner.models.enformer import load_pretrained_enformer
    from enhancerdesigner.utils.sequence_encoding import one_hot_encode

    # Load pretrained model
    model = load_pretrained_enformer()

    # Encode sequence and predict
    sequence = "ATCG" * 49152  # 196,608 bp
    x = one_hot_encode(sequence)
    predictions = model(x)
    ```

=== "Training"

    ```bash
    # Train on toy dataset (chromosomes 20-22)
    uv run python enhancerdesigner/train.py \
        data=single_species_toy \
        trainer.max_epochs=5 \
        name=my_first_model
    ```

=== "Generation"

    ```bash
    # Generate optimized sequences
    uv run python enhancerdesigner/generate.py \
        generator=ledidi \
        generator.target_improvement=4.0
    ```

See the [Quick Start Guide](getting-started/quick-start.md) for detailed walkthroughs.

## Example Workflows

Learn by doing with our complete, runnable examples:

- **[Inference](examples/01-inference.md)**: Load pretrained models and make predictions (15 minutes)
- **[Training](examples/02-training.md)**: Fine-tune Enformer on custom data (15 minutes)
- **[Generation](examples/03-generation.md)**: Run LEDIDI optimization end-to-end (15 minutes)

Each example includes complete working code that you can copy and run immediately.

## What You Can Do

**Data Preparation**
: Convert genomic data (FASTA, BED, BigWig) into ML-ready Zarr datasets for efficient training

**Model Training**
: Train Enformer models on single or multiple species with automatic data loading and checkpointing

**Fine-Tuning**
: Load pretrained models from HuggingFace and fine-tune on your custom datasets

**Sequence Generation**
: Optimize DNA sequences using LEDIDI to maximize predicted enhancer activity

**Experiment Tracking**
: Integrate with W&B for automatic logging of metrics, predictions, and model artifacts

**Distributed Training**
: Scale to multi-GPU and multi-node setups with PyTorch Lightning DDP

## Package Overview

```mermaid
flowchart TB
    subgraph RawData["Raw Genomic Data"]
        direction LR
        FASTA["🧬 FASTA\nGenome"]
        BED["📍 BED\nRegions"]
        BigWig["📈 BigWig\nSignals"]
    end

    subgraph DataPrep["enhancerdesigner.data"]
        Zarr["Zarr Dataset\nzarr_build.py"]
        DataModule["EnformerDataModule\nlightning_datamodule.py"]
    end

    subgraph ModelTraining["enhancerdesigner.models + training"]
        direction LR
        subgraph mdls["models"]
            Enformer["Enformer"]
            DilatedCNN["DilatedCNN"]
        end
        subgraph tr["training"]
            Trainer["Lightning Trainer\n+ Hydra Config"]
            WandB["W&B\nLogger"]
            Callbacks["Callbacks\n(Metrics, Checkpoints)"]
        end
    end

    Checkpoint(["💾 Checkpoint"])

    subgraph Generation["enhancerdesigner.generating"]
        direction LR
        SeedSeqs["Seed Sequences\n(Random / FASTA / Genomic)"]
        LEDIDI["LEDIDI\nOptimizer"]
    end

    DesignedSeqs(["🔬 Optimized\nEnhancers"])

    FASTA & BED & BigWig --> Zarr
    Zarr --> DataModule
    DataModule --> Trainer
    Enformer & DilatedCNN --> Trainer
    Trainer --> WandB
    Trainer --> Callbacks --> Checkpoint
    Checkpoint -->|"Oracle Model"| LEDIDI
    SeedSeqs --> LEDIDI
    LEDIDI --> DesignedSeqs
```

### Module Structure

| Module | Responsibility |
|--------|---------------|
| `enhancerdesigner.data` | Build Zarr datasets from FASTA/BED/BigWig; DataModule for Lightning |
| `enhancerdesigner.models` | Enformer and DilatedCNN architectures; Lightning wrapper |
| `enhancerdesigner.training` | Metrics, callbacks (checkpointing, visualizations), LR schedulers |
| `enhancerdesigner.generating` | LEDIDI sequence optimizer; sequence provider utilities |
| `enhancerdesigner.utils` | Sequence encoding, logging, track visualization, versioning |

See [Core Concepts](getting-started/core-concepts.md) for a detailed architecture walkthrough.

## Next Steps

<div class="grid cards" markdown>

- :material-download: **[Installation](getting-started/installation.md)**
  Install Enhancer Designer and set up your environment

- :material-rocket-launch: **[Quick Start](getting-started/quick-start.md)**
  Run your first model in 5 minutes

- :material-lightbulb: **[Examples](examples/01-inference.md)**
  Complete workflows you can run immediately

- :material-book-open-variant: **[API Reference](api/index.md)**
  Comprehensive API documentation

</div>

## Citation

If you use Enhancer Designer in your research, please cite:

```bibtex
@software{enhancer_designer,
  title = {Enhancer Designer: Framework for designing cell-type specific enhancers},
  author = {Allen Institute},
  year = {2025},
  url = {https://github.com/AllenOCTO/enhancer-designer}
}
```

## License

Enhancer Designer is released under the MIT License. See the [LICENSE](https://github.com/AllenOCTO/enhancer-designer/blob/main/LICENSE) file for details.
