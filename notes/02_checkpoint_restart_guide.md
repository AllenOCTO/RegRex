# Rerun from checkpoint - not up to date

TODO: change this now that we moved to lightning


## Overview

Older checkpoints may be missing fields required by the current training code. This guide shows how to upgrade them.

## Required fields

Modern checkpoints need these fields:

- `global_step`: Total training steps completed
- `best_val_loss`: Best validation loss achieved
- `best_epoch`: Epoch with best validation loss
- `epochs_without_improvement`: Counter for early stopping
- `wandb_run_id`: Weights & Biases run identifier

## Upgrade script

```python
from pathlib import Path
import torch

# Load old checkpoint
checkpoint_path = Path("path/to/checkpoint_epoch10.pt")
checkpoint = torch.load(checkpoint_path, map_location="cpu")

# Add missing fields with appropriate values
checkpoint.update({
    "global_step": steps_per_epoch * checkpoint.get("epoch", 0),
    "best_val_loss": -6.312568,  # From training logs
    "best_epoch": 10,
    "epochs_without_improvement": 0,
    "wandb_run_id": "your_wandb_id",  # From W&B dashboard
})

# Save upgraded checkpoint
save_path = checkpoint_path.parent / f"{checkpoint_path.stem}_upgraded.pt"
torch.save(checkpoint, save_path)
```

<details>
<summary>Code to upgrade checkpoints</summary>

```python
from pathlib import Path

import torch

checkpoint_path = Path(
    "/data/kasia/sequence_models/train/enformer/hydraruns/multispecie/human_macaque_marmoset/2025-10-19/18-45-24/checkpoints/checkpoint_epoch10.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
)

# print all keys in the checkpoint
print("Checkpoint keys:")
for key in checkpoint.keys():
    print(f" - {key}")

print(f"Checkpoint from epoch {checkpoint.get('epoch', 0)}.")

new_fields = ["global_step", "best_val_loss", "best_epoch", "epochs_without_improvement", "wandb_run_id"]
missing_fields = [field for field in new_fields if field not in checkpoint]

global_step = 13 * checkpoint.get("epoch", 0)
best_val_loss = -6.312568
best_epoch = 10
epochs_without_improvement = 0
wandb_run_id = "njqflono"

# update missing fields
checkpoint.update(
    {
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "epochs_without_improvement": epochs_without_improvement,
        "wandb_run_id": wandb_run_id,
    }
)

save_path = checkpoint_path.parent / (str(checkpoint_path.stem) + "_upgraded.pt")

torch.save(checkpoint, save_path)
```

```python
from pathlib import Path

import torch

checkpoint_path = Path(
    "/data/kasia/sequence_models/train/enformer/hydraruns/multispecie/2025-10-19/14-11-31/checkpoints/checkpoint_epoch8.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
)

# print all keys in the checkpoint
print("Checkpoint keys:")
for key in checkpoint.keys():
    print(f" - {key}")

print(f"Checkpoint from epoch {checkpoint.get('epoch', 0)}.")

new_fields = ["global_step", "best_val_loss", "best_epoch", "epochs_without_improvement", "wandb_run_id"]
missing_fields = [field for field in new_fields if field not in checkpoint]

global_step = 892 * checkpoint.get("epoch", 0)
best_val_loss = -21.707788
best_epoch = 3
epochs_without_improvement = 5
wandb_run_id = "lq2i3ry4"

# update missing fields
checkpoint.update(
    {
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "epochs_without_improvement": epochs_without_improvement,
        "wandb_run_id": wandb_run_id,
    }
)

save_path = checkpoint_path.parent / (str(checkpoint_path.stem) + "_upgraded.pt")

torch.save(checkpoint, save_path)
```

</details>

## Getting Values

- **steps_per_epoch**: Check training logs or calculate from dataset size / batch size
- **best_val_loss**: Find in training logs or W&B
- **best_epoch**: Epoch with lowest validation loss
- **wandb_run_id**: From W&B URL: `wandb.ai/.../runs/<run_id>`

## Resuming training

After upgrading, resume with Hydra config override:

```bash
# Simple resume
python enhancerdesigner/train.py \
  experiment=multi \
  train.resume_from_checkpoint=checkpoints/checkpoint_epoch10_upgraded.pt
```

Or add to your config file:

```yaml
# conf/train/base.yaml
train:
  resume_from_checkpoint: "checkpoints/checkpoint_epoch10_upgraded.pt"
```

### Multispecie

I rerun multispecie training from an upgraded checkpoint like this:

```bash
uv run torchrun --nproc_per_node=6 enhancerdesigner/train.py \
  experiment=multi \
  experiment.name=multispecie \
  data.zarr_root=/work/basal_ganglia_overlap/dataset.zarr \
  data.index_dir=/work/basal_ganglia_overlap/index/ \
  trainer.max_epochs=100 \
  data.batch_size=4 \
  data.num_workers=24 \
  train.use_amp=true \
  train.early_stopping.patience=10 \
  train.early_stopping.min_delta=0.0001 \
  wandb.project=seq2f_enformer \
  train.resume_from_checkpoint=/output/hydraruns/multispecie/2025-10-19/14-11-31/checkpoints/checkpoint_epoch8_upgraded.pt
```

**Note**: Adjusting `min_delta` (from default 0.001 to 0.0001) makes early stopping more lenient, allowing training to continue even with smaller improvements in validation loss.

I wanted the model to train for longer. 