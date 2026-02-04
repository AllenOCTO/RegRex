# Models Module

Model architectures and wrappers for Enformer.

## Overview

The `models` module provides:

- Enformer model implementation
- Single and multi-species support
- PyTorch Lightning training integration
- Pretrained model loading from HuggingFace
- Head adapters for fine-tuning

## Enformer Model

### EnformerWrapper

::: enhancerdesigner.models.enformer.EnformerWrapper
    options:
      show_root_heading: true
      heading_level: 3

## Lightning Module

### EnformerLightningModule

::: enhancerdesigner.models.lightning_enformer.EnformerLightningModule
    options:
      show_root_heading: true
      heading_level: 3

## Usage Examples

### Load Pretrained Model

```python
from enhancerdesigner.models.enformer import load_pretrained_enformer

# Load pretrained Enformer (human + mouse)
model = load_pretrained_enformer(
    model_name="EleutherAI/enformer-official-rough",
    target_length=896,
)
model.eval()

# Make predictions
import torch
from enhancerdesigner.utils.sequence_encoding import one_hot_encode

sequence = "ATCG" * 49152  # 196,608 bp
x = one_hot_encode(sequence, expand_dims=True)

with torch.no_grad():
    predictions = model(x)  # [1, 896, 5313]
```

### Create Custom Model

```python
from enhancerdesigner.models.enformer import EnformerWrapper

# Create Enformer from scratch
model = EnformerWrapper(
    dim=1536,
    depth=11,
    heads=8,
    target_length=896,
    num_tracks=100,  # Your custom number of tracks
    mode="single-species",
)
```

### Fine-Tune with Lightning

```python
from enhancerdesigner.models.lightning_enformer import EnformerLightningModule
from omegaconf import OmegaConf

# Create Lightning module
model = EnformerLightningModule(
    mode="single-species",
    species="Homo_sapiens",
    target_names=["track1", "track2", "track3"],
    model_config={
        "dim": 1536,
        "depth": 11,
        "heads": 8,
    },
    optimizer_config=OmegaConf.create({
        "_target_": "torch.optim.AdamW",
        "lr": 3e-4,
    }),
    scheduler_config={
        "_target_": "torch.optim.lr_scheduler.CosineAnnealingLR",
        "T_max": 100,
    },
    loss_fn_config={
        "_target_": "torch.nn.PoissonNLLLoss",
        "log_input": False,
    },
    learning_rate=3e-4,
)
```

## Model Configuration

### Single-Species Config

```yaml
# conf/model/enformer.yaml
target_length: 896
dim: 1536
depth: 11
heads: 8
attn_dim_key: 64
dropout_rate: 0.4
attn_dropout: 0.05
use_checkpointing: false
```

### Pretrained Config

```yaml
# conf/model/enformer_pretrained.yaml
target_length: 896
model_name: EleutherAI/enformer-official-rough
freeze_trunk: false  # Set true to freeze base model
use_checkpointing: false
```

## See Also

- [Inference Example](../examples/01-inference.md): Using pretrained models
- [Training Example](../examples/02-training.md): Training custom models
- [Training Guides](../guides/training/pretrained.md): Fine-tuning pretrained models
