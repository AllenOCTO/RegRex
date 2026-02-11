# Quick Start

Get started with Enhancer Designer in 5 minutes. This guide provides three simple examples you can run immediately.

!!! info "Prerequisites"
    Make sure you've [installed Enhancer Designer](installation.md) before proceeding.

## 1. Load Pretrained Model for Inference

Load a pretrained Enformer model from HuggingFace and make predictions on DNA sequences.

```python
import torch
from enhancerdesigner.models.enformer import load_pretrained_enformer
from enhancerdesigner.utils.sequence_encoding import one_hot_encode

# Load pretrained model (downloads from HuggingFace on first run)
model = load_pretrained_enformer(
    model_name="EleutherAI/enformer-official-rough",
    target_length=896
)
model.eval()

# Create a random DNA sequence (196,608 bp = 1536 * 128)
sequence = "ATCG" * 49152

# Encode to one-hot tensor: [1, 196608, 4]
x = one_hot_encode(sequence, expand_dims=True)

# Make predictions
with torch.no_grad():
    predictions = model(x)  # Shape: [1, 896, 5313]

print(f"Input shape: {x.shape}")
print(f"Output shape: {predictions.shape}")
print(f"Predictions: 896 bins × 5313 tracks (human + mouse)")
```

**Expected output:**

```console
Input shape: torch.Size([1, 196608, 4])
Output shape: torch.Size([1, 896, 5313])
Predictions: 896 bins × 5313 tracks (human + mouse)
```

!!! tip "Next Steps"
    See the [Inference Example](../examples/01-inference.md) for a complete 15-minute tutorial.

---

## 2. Train Your First Model

Train an Enformer model on a toy dataset using chromosomes 20-22. This example runs in under 5 minutes on a GPU.

```bash
# Train on toy dataset (3 chromosomes)
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    trainer.max_epochs=3 \
    trainer.accelerator=gpu \
    trainer.devices=1 \
    scheduler=linear_warmup_linear_decay \
    name=my_first_model
```

**What happens:**

1. Loads toy dataset from `data.zarr_root` (configure in `conf/data/single_species_toy.yaml`)
2. Trains for 3 epochs with linear warmup + linear decay
3. Logs metrics to W&B (if configured)
4. Saves checkpoints to `outputs/my_first_model/`

**Configuration options:**

```bash
# Use CPU instead of GPU
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    trainer.accelerator=cpu

# Change batch size
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    data.batch_size=4

# Use multi-species data
uv run python enhancerdesigner/train.py \
    data=multi_species \
    trainer.max_epochs=3
```

!!! tip "Next Steps"
    See the [Training Example](../examples/02-training.md) for a complete 15-minute tutorial.

---

## 3. Generate Optimized Sequences

Use LEDIDI to generate DNA sequences optimized for high enhancer activity.

```bash
# Generate sequences with LEDIDI
uv run python enhancerdesigner/generate.py \
    generator=ledidi \
    generator.target_improvement=2.0 \
    generator.ledidi_params.max_iter=100 \
    name=my_first_generation
```

**What happens:**

1. Loads oracle model (pretrained Enformer or your trained model)
2. Initializes sequences from configured provider (random, file, or genomic regions)
3. Runs LEDIDI optimization for up to 100 iterations
4. Saves optimized sequences to `outputs/my_first_generation/`

**Create a quick generation script:**

```python
# save as generate_example.py
import torch
from enhancerdesigner.generating.generator import LedidiGenerator
from enhancerdesigner.data.generate_inputs import RandomSequenceProvider
from enhancerdesigner.models.enformer import load_pretrained_enformer

# Load oracle model
oracle = load_pretrained_enformer()
oracle.eval()

# Create sequence provider (generates random starting sequences)
sequence_provider = RandomSequenceProvider(
    length=2048,  # Sequence length
    num_sequences=5,  # Generate 5 sequences
    random_state=42
)

# Create generator
generator = LedidiGenerator(
    model=oracle,
    sequence_provider=sequence_provider,
    target_improvement=2.0,  # 2x improvement target
    ledidi_params={
        "max_iter": 100,
        "early_stopping_iter": 20,
        "lr": 0.1,
        "l": 0.01,  # Input regularization weight
    }
)

# Run optimization
results = generator.generate()
print(f"Generated {len(results)} optimized sequences")
```

Run it:

```bash
uv run python generate_example.py
```

!!! tip "Next Steps"
    See the [Generation Example](../examples/03-generation.md) for a complete 15-minute tutorial.

---

## Understanding the Workflow

Enhancer Designer workflows follow this pattern:

```mermaid
graph LR
    A[Raw Data] -->|Data Prep| B[Zarr Dataset]
    B -->|Training| C[Trained Model]
    C -->|Generation| D[Optimized Sequences]
    D -->|Validation| E[Experimental Testing]
    E -->|Feedback| B
```

1. **Data Preparation**: Convert FASTA, BED, BigWig → Zarr dataset
2. **Training**: Train/fine-tune Enformer on your data
3. **Generation**: Optimize sequences with LEDIDI
4. **Validation**: Test sequences in the lab
5. **Iteration**: Incorporate results back into training

---

## Configuration System

Enhancer Designer uses [Hydra](https://hydra.cc/) for configuration management. All settings are in YAML files under `conf/`:

```console
conf/
├── config_train.yaml        # Main training config
├── config_generate.yaml     # Main generation config
├── data/                    # Dataset configs
│   ├── single_species_toy.yaml
│   └── multi_species.yaml
├── model/                   # Model configs
│   ├── enformer.yaml
│   └── enformer_pretrained.yaml
└── generator/               # Generator configs
    └── ledidi.yaml
```

**Override from command line:**

```bash
# Override any parameter
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    data.batch_size=8 \
    learning_rate=1e-4 \
    trainer.max_epochs=10 \
    model.depth=12 \
    optimizer.lr=0.001
```

**Use different config groups:**

```bash
# Use different data config
uv run python enhancerdesigner/train.py data=multi_species

# Use different model config
uv run python enhancerdesigner/train.py model=enformer_pretrained

# Use different scheduler
uv run python enhancerdesigner/train.py scheduler=linear_warmup_cosine
```

See the [Configuration Reference](../reference/configuration.md) for all available options.

---

## Common Tasks

### View Training Progress

If you've configured W&B:

```bash
# View in browser
wandb login  # First time only
# Then visit: https://wandb.ai/your-username/enhancer-designer
```

Without W&B, check outputs directory:

```bash
ls outputs/my_first_model/
# checkpoints/  logs/  config.yaml
```

### Load a Checkpoint

```python
import torch
from enhancerdesigner.models.lightning_enformer import EnformerLightningModule

# Load from checkpoint
model = EnformerLightningModule.load_from_checkpoint(
    "outputs/my_first_model/checkpoints/epoch=2-step=100.ckpt"
)
model.eval()

# Make predictions
with torch.no_grad():
    predictions = model(x)
```

### Test Data Loading

```python
from enhancerdesigner.data.lightning_datamodule import EnformerDataModule

# Create datamodule
datamodule = EnformerDataModule(
    zarr_root="path/to/dataset.zarr",
    mode="single-species",
    species="Homo_sapiens",
    split_config={
        "method": "chromosome",
        "train_chroms": ["chr1", "chr2"],
        "val_chroms": ["chr3"],
        "test_chroms": ["chr4"],
    },
    batch_size=4,
    num_workers=4,
)

# Setup and get a batch
datamodule.setup("train")
train_loader = datamodule.train_dataloader()
batch = next(iter(train_loader))

print(f"Sequence shape: {batch['seq'].shape}")
print(f"Target shape: {batch['target'].shape}")
```

---

## Next Steps

Choose your path:

<div class="grid cards" markdown>

- :material-book-open-page-variant: **Dive Deeper**

    Learn about the architecture and components

    → [Core Concepts](core-concepts.md)

- :material-code-braces: **Run Examples**

    Complete 15-minute workflows with working code

    → [Examples](../examples/01-inference.md)

- :material-database: **Prepare Data**

    Convert your genomic data to ML-ready format

    → [Data Preparation](../guides/data-preparation/overview.md)

- :material-school: **Learn Training**

    Master single and multi-species training

    → [Training Guides](../guides/training/basics.md)

</div>

---

## Get Help

- **Questions?** Check the [Troubleshooting Guide](../reference/troubleshooting.md)
- **Issues?** Open a [GitHub Issue](https://github.com/AllenOCTO/enhancer-designer/issues)
- **API Docs?** See the [API Reference](../api/index.md)
