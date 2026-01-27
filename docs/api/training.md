# Training Module

Training infrastructure, callbacks, schedulers, and metrics.

## Overview

The `training` module provides:

- Custom PyTorch Lightning callbacks for visualization
- Learning rate schedulers with warmup
- Training metrics (Pearson correlation)
- Batch processing utilities

## Components

### Callbacks

Custom Lightning callbacks for training:

- **CorrelationHeatmapCallback**: Visualize correlation between predictions and targets
- **VisualizeTracksCallback**: Plot genomic signal tracks
- **LearningRateFinderWithPlot**: Find optimal learning rate

### Schedulers

Learning rate schedulers:

- **LinearWarmupLinearDecayScheduler**: Linear warmup + linear decay
- **LinearWarmupCosineAnnealingLR**: Linear warmup + cosine annealing

### Metrics

Training metrics:

- Pearson correlation between predictions and targets
- Per-track correlation metrics

## Usage Examples

### Using Callbacks

```python
from enhancerdesigner.training.callbacks.correlation_heatmap import CorrelationHeatmapCallback
from enhancerdesigner.training.callbacks.visualize_tracks import VisualizeTracksCallback
import lightning as L

# Create callbacks
correlation_cb = CorrelationHeatmapCallback(
    log_every_n_epochs=1,
    num_samples=10,
)

visualize_cb = VisualizeTracksCallback(
    log_every_n_epochs=5,
    num_samples=3,
)

# Add to trainer
trainer = L.Trainer(
    callbacks=[correlation_cb, visualize_cb],
    max_epochs=10,
)
```

### Using Custom Schedulers

```python
from enhancerdesigner.training.schedulers.linear_warmup_linear_decay import (
    LinearWarmupLinearDecayScheduler
)

# In your Lightning module
def configure_optimizers(self):
    optimizer = torch.optim.AdamW(self.parameters(), lr=3e-4)

    scheduler = LinearWarmupLinearDecayScheduler(
        optimizer,
        warmup_steps=1000,
        total_steps=10000,
    )

    return {
        "optimizer": optimizer,
        "lr_scheduler": {
            "scheduler": scheduler,
            "interval": "step",
        },
    }
```

### Computing Metrics

```python
from enhancerdesigner.training.metrics import pearson_correlation
import torch

# Predictions and targets
predictions = torch.randn(32, 896, 100)  # [batch, bins, tracks]
targets = torch.randn(32, 896, 100)

# Compute Pearson correlation
correlation = pearson_correlation(predictions, targets, dim=1)
# Returns: [batch, tracks] correlation per track

mean_corr = correlation.mean()
print(f"Mean Pearson correlation: {mean_corr:.4f}")
```

## Configuration Examples

### Callback Configuration

```yaml
# conf/callbacks/correlation_heatmap.yaml
correlation_heatmap:
  _target_: enhancerdesigner.training.callbacks.correlation_heatmap.CorrelationHeatmapCallback
  log_every_n_epochs: 1
  num_samples: 10
```

### Scheduler Configuration

```yaml
# conf/scheduler/linear_warmup_linear_decay.yaml
_target_: enhancerdesigner.training.schedulers.linear_warmup_linear_decay.LinearWarmupLinearDecayScheduler
warmup_steps: 1000
total_steps: ${trainer.max_steps}
```

## See Also

- [Training Example](../examples/02-training.md): Complete training workflow
- [Training Guides](../guides/training/basics.md): Training best practices
