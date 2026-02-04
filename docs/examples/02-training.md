# Example 2: Training Your First Model

**Time to complete: 15 minutes**

Learn how to train an Enformer model on genomic data using the toy dataset.

## What You'll Learn

- Configure training with Hydra
- Train on a small dataset (chromosomes 20-22)
- Monitor training with W&B (optional)
- Save and load checkpoints
- Evaluate model performance

## Prerequisites

- Enhancer Designer installed (see [Installation](../getting-started/installation.md))
- GPU recommended (training on CPU is very slow)
- 16GB+ RAM (32GB+ recommended)
- Toy dataset (we'll use the built-in configuration)

!!! tip "Using Your Own Data"
    This example uses a toy dataset. To use your own data, see the [Data Preparation Guide](../guides/data-preparation/single-species.md).

---

## Quick Start: 5-Minute Training Run

The fastest way to train your first model:

```bash
# Train for 3 epochs on toy dataset
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    trainer.max_epochs=3 \
    trainer.limit_train_batches=10 \
    trainer.limit_val_batches=5 \
    name=my_first_model
```

This command:

- Uses `single_species_toy` data config (chromosomes 20-22)
- Trains for 3 epochs
- Limits to 10 training batches per epoch (for speed)
- Limits to 5 validation batches
- Names the run "my_first_model"
- Saves outputs to `outputs/my_first_model/`

**Expected output:**
```
Epoch 0: 100%|██████| 10/10 [00:45<00:00,  4.51s/it, loss=2.345, v_num=0]
Validation: 100%|██████| 5/5 [00:12<00:00,  2.40s/it]
Epoch 1: 100%|██████| 10/10 [00:42<00:00,  4.20s/it, loss=2.123, v_num=0]
...
```

---

## Step 1: Understand the Configuration

The `single_species_toy` configuration is defined in `conf/data/single_species_toy.yaml`:

```yaml
# This is an example - adjust paths to your actual data
_target_: enhancerdesigner.data.lightning_datamodule.EnformerDataModule
zarr_root: /path/to/your/dataset.zarr  # Update this!
mode: single-species
species: Homo_sapiens
split_config:
  method: chromosome
  train_chroms: [chr20]    # Small chromosome for quick testing
  val_chroms: [chr21]      # Validation chromosome
  test_chroms: [chr22]     # Test chromosome
batch_size: 12
num_workers: 16
seed: ${seed}
```

!!! warning "Dataset Path"
    You need to update `zarr_root` in the config file to point to your actual Zarr dataset, or override it on the command line:
    ```bash
    uv run python enhancerdesigner/train.py \
        data=single_species_toy \
        data.zarr_root=/path/to/your/dataset.zarr
    ```

---

## Step 2: Full Training Run

Train for more epochs without batch limits:

```bash
# Full training run (15-30 minutes depending on dataset size)
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    data.zarr_root=/path/to/your/dataset.zarr \
    trainer.max_epochs=5 \
    trainer.accelerator=gpu \
    trainer.devices=1 \
    scheduler=linear_warmup_linear_decay \
    learning_rate=3e-4 \
    name=enformer_toy_5epochs
```

### Training Hyperparameters

```bash
# Customize hyperparameters
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    data.zarr_root=/path/to/your/dataset.zarr \
    data.batch_size=8 \           # Batch size (reduce if OOM)
    learning_rate=1e-4 \          # Learning rate
    trainer.max_epochs=10 \       # Number of epochs
    scheduler=linear_warmup_cosine \  # LR scheduler
    optimizer=adamw \              # Optimizer
    model.use_checkpointing=true  # Enable gradient checkpointing (saves memory)
```

---

## Step 3: Monitor Training with W&B

Set up Weights & Biases logging:

```bash
# First time: login to W&B
wandb login

# Or set API key
export WANDB_API_KEY=your_key_here

# Train with W&B logging
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    data.zarr_root=/path/to/your/dataset.zarr \
    logger=wandb \
    logger.project=enhancer-designer \
    logger.name=my_experiment \
    name=wandb_test
```

W&B will log:

- Training loss per batch
- Validation loss per epoch
- Pearson correlation metrics
- Learning rate schedule
- Model checkpoints
- System metrics (GPU usage, etc.)

View your training at: `https://wandb.ai/your-username/enhancer-designer`

---

## Step 4: Training with Different Configurations

### Fine-Tune Pretrained Model

```bash
# Start from pretrained Enformer weights
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    data.zarr_root=/path/to/your/dataset.zarr \
    model=enformer_pretrained \
    learning_rate=1e-5 \  # Lower LR for fine-tuning
    name=finetuned_enformer
```

### Multi-Species Training

```bash
# Train on multiple species jointly
uv run python enhancerdesigner/train.py \
    data=multi_species \
    data.zarr_root=/path/to/multi_species_dataset.zarr \
    data.split_config.splits_dir=/path/to/splits/ \
    trainer.max_epochs=5 \
    name=multi_species_model
```

### Distributed Training (Multi-GPU)

```bash
# Train on 4 GPUs with DDP
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    data.zarr_root=/path/to/your/dataset.zarr \
    trainer.accelerator=gpu \
    trainer.devices=4 \
    trainer.strategy=ddp \
    data.batch_size=4 \  # Per-GPU batch size
    name=distributed_training
```

---

## Step 5: Check Training Outputs

After training, check the outputs directory:

```bash
ls outputs/my_first_model/

# Output structure:
# outputs/my_first_model/
# ├── checkpoints/
# │   ├── epoch=0-step=100.ckpt
# │   ├── epoch=1-step=200.ckpt
# │   └── last.ckpt
# ├── .hydra/
# │   └── config.yaml         # Full config used
# └── train.log               # Training logs
```

---

## Step 6: Load and Evaluate Checkpoint

Create `evaluate_model.py`:

```python
import torch
from enhancerdesigner.models.lightning_enformer import EnformerLightningModule
from enhancerdesigner.data.lightning_datamodule import EnformerDataModule

# Load checkpoint
checkpoint_path = "outputs/my_first_model/checkpoints/last.ckpt"
model = EnformerLightningModule.load_from_checkpoint(checkpoint_path)
model.eval()

print(f"Loaded model from {checkpoint_path}")

# Create datamodule for testing
datamodule = EnformerDataModule(
    zarr_root="/path/to/your/dataset.zarr",
    mode="single-species",
    species="Homo_sapiens",
    split_config={
        "method": "chromosome",
        "train_chroms": ["chr20"],
        "val_chroms": ["chr21"],
        "test_chroms": ["chr22"],
    },
    batch_size=4,
    num_workers=4,
)

# Setup test data
datamodule.setup("test")
test_loader = datamodule.test_dataloader()

# Evaluate on test set
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

total_loss = 0
num_batches = 0

print("Evaluating on test set...")
with torch.no_grad():
    for batch in test_loader:
        # Move batch to device
        seq = batch["seq"].to(device)
        target = batch["target"].to(device)
        mask = batch["mask"].to(device)

        # Forward pass
        predictions = model(seq)

        # Compute loss (example: MSE)
        loss = torch.nn.functional.mse_loss(
            predictions[mask],
            target[mask]
        )

        total_loss += loss.item()
        num_batches += 1

        if num_batches % 10 == 0:
            print(f"  Batch {num_batches}, Loss: {loss.item():.4f}")

avg_loss = total_loss / num_batches
print(f"\nAverage test loss: {avg_loss:.4f}")
```

Run evaluation:

```bash
uv run python evaluate_model.py
```

---

## Step 7: Make Predictions with Trained Model

Create `predict_with_trained.py`:

```python
import torch
from enhancerdesigner.models.lightning_enformer import EnformerLightningModule
from enhancerdesigner.utils.sequence_encoding import one_hot_encode
import numpy as np

# Load your trained model
checkpoint_path = "outputs/my_first_model/checkpoints/last.ckpt"
model = EnformerLightningModule.load_from_checkpoint(checkpoint_path)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Create test sequence
sequence_length = 196_608
test_sequence = "".join(np.random.choice(["A", "C", "G", "T"], sequence_length))

# Encode and predict
encoded = one_hot_encode(test_sequence, expand_dims=True).to(device)

with torch.no_grad():
    predictions = model(encoded)

print(f"Predictions shape: {predictions.shape}")
print(f"Mean prediction: {predictions.mean().item():.4f}")

# Get predictions for specific cell types
# (Assuming you know which tracks correspond to which cell types)
center_bin = 896 // 2
center_predictions = predictions[0, center_bin, :]

top5_values, top5_indices = center_predictions.topk(5)
print("\nTop 5 most active cell types at center:")
for i, (idx, val) in enumerate(zip(top5_indices, top5_values), 1):
    print(f"  {i}. Cell type {idx.item()}: {val.item():.4f}")
```

Run predictions:

```bash
uv run python predict_with_trained.py
```

---

## Understanding Training Output

### Console Output

```
Epoch 0:  50%|█████     | 5/10 [00:30<00:30,  6.00s/it, loss=2.456, v_num=0]
```

- **Epoch 0**: Current epoch
- **50%**: Progress through epoch
- **5/10**: Batch 5 of 10
- **loss=2.456**: Current training loss
- **v_num=0**: Version number (for logging)

### Checkpoints

Enhancer Designer saves checkpoints automatically:

- **last.ckpt**: Latest checkpoint (end of training)
- **epoch=N-step=M.ckpt**: Checkpoint at specific epoch/step

Checkpoints contain:

- Model weights
- Optimizer state
- Scheduler state
- Training configuration
- Current epoch/step

### Metrics

Common metrics logged:

- **train_loss**: Training loss (per batch)
- **val_loss**: Validation loss (per epoch)
- **pearson_correlation**: Pearson r between predictions and targets
- **learning_rate**: Current learning rate

---

## Common Training Patterns

### Resume from Checkpoint

```bash
# Resume training from checkpoint
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    data.zarr_root=/path/to/your/dataset.zarr \
    trainer.max_epochs=10 \
    ckpt_path=outputs/my_first_model/checkpoints/last.ckpt \
    name=resumed_training
```

### Learning Rate Finder

```bash
# Find optimal learning rate
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    data.zarr_root=/path/to/your/dataset.zarr \
    trainer.auto_lr_find=true \
    name=lr_finder
```

### Gradient Accumulation

```bash
# Simulate larger batch size with gradient accumulation
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    data.zarr_root=/path/to/your/dataset.zarr \
    data.batch_size=4 \
    trainer.accumulate_grad_batches=4 \  # Effective batch size = 4 * 4 = 16
    name=grad_accumulation
```

---

## Troubleshooting

### CUDA Out of Memory

```bash
# Solution 1: Reduce batch size
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    data.batch_size=2

# Solution 2: Enable gradient checkpointing
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    model.use_checkpointing=true

# Solution 3: Use CPU (slow!)
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    trainer.accelerator=cpu
```

### Dataset Not Found

```bash
# Override zarr_root path
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    data.zarr_root=/correct/path/to/dataset.zarr
```

### Slow Training

```bash
# Increase num_workers for faster data loading
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    data.num_workers=32

# Enable mixed precision training (faster on modern GPUs)
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    trainer.precision=16-mixed
```

---

## Next Steps

- **Data Preparation**: [Prepare your own dataset](../guides/data-preparation/single-species.md)
- **Training Guides**: [Advanced training techniques](../guides/training/basics.md)
- **Multi-Species**: [Train across multiple species](../guides/training/multi-species.md)
- **Generation**: [Use your trained model for sequence generation](03-generation.md)

---

## Summary

You've learned to:

- Train Enformer models with Hydra configuration
- Monitor training with W&B
- Save and load checkpoints
- Evaluate models on test data
- Make predictions with trained models

For production training, see the [Training Guides](../guides/training/basics.md) for best practices, hyperparameter tuning, and advanced techniques.
