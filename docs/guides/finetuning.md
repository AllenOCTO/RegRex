# Finetuning

!!! tip "TL;DR"
    ```bash
    uv run python enhancerdesigner/finetune.py data=your_data trainer.max_epochs=10 name=finetuned
    ```

!!! warning "Status"
    The finetuning module works but is being refactored. The current implementation only supports Enformer finetuning via `EnformerFinetuningModule`. The API may change.

## How finetuning works

`enhancerdesigner/finetune.py` loads a pretrained Enformer from HuggingFace, replaces the output head with a new one matching your dataset's output tracks, and trains with most layers frozen.

Unlike `train.py` (which uses `BaseLightningModule`), finetuning uses `EnformerFinetuningModule` which:

1. Loads the pretrained Enformer via `EnformerWrapper.from_pretrained()`
2. Wraps it with `HeadAdapterWrapper` for new output heads
3. Freezes all but the last N transformer layers
4. Trains the unfrozen layers + new head

## Basic usage

```bash
uv run python enhancerdesigner/finetune.py \
    data=your_data_config \
    trainer.max_epochs=10 \
    name=finetuned_enformer
```

## Key parameters

Configured in `conf/model/enformer_finetune.yaml`:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.pretrained_model_name` | HuggingFace model ID | `EleutherAI/enformer-official-rough` |
| `model.freeze_n_layers` | Freeze all but last N transformer layers | `2` |
| `model.use_checkpointing` | Gradient checkpointing (saves memory) | `true` |
| `model.post_transformer_embed` | Use embeddings after transformer (before pointwise) | `false` |
| `learning_rate` | Learning rate (lower than training from scratch) | `1e-4` |

## Example: custom settings

```bash
uv run python enhancerdesigner/finetune.py \
    data=your_data_config \
    model.pretrained_model_name=EleutherAI/enformer-official-rough \
    model.freeze_n_layers=4 \
    learning_rate=5e-5 \
    trainer.max_epochs=15 \
    trainer.devices=2 \
    name=custom_finetune
```

## Differences from training

| Aspect | `train.py` | `finetune.py` |
|--------|-----------|--------------|
| Lightning module | `BaseLightningModule` | `EnformerFinetuningModule` |
| Config | `conf/config_train.yaml` | `conf/config_finetune.yaml` |
| Model init | From scratch via factory | Pretrained from HuggingFace |
| Default LR | `1e-4` | `1e-4` |
| Supports DilatedCNN | Yes | No (Enformer only) |
| Layer freezing | No | Yes (`freeze_n_layers`) |

## Outputs

Same as training: checkpoints, resolved config, and W&B logs in `hydraruns/<name>/<species>/<timestamp>/`.
