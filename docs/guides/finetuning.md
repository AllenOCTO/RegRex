# Finetuning

!!! tip "TL;DR"
    ```bash
    # Enformer
    uv run python enhancerdesigner/train.py --config-name config_finetune \
        data.zarr_root=/path/to/data.zarr name=finetuned_enformer
    # Borzoi
    uv run python enhancerdesigner/train.py --config-name config_finetune_borzoi \
        data.zarr_root=/path/to/data.zarr name=finetuned_borzoi
    # AlphaGenome
    uv run python enhancerdesigner/train.py --config-name config_finetune_alphagenome \
        data.zarr_root=/path/to/data.zarr data.split_config.tables_dir=/path/to/tables name=finetuned_alphagenome
    ```

## How finetuning works

`enhancerdesigner/train.py` (with a finetune config) loads a pretrained model from HuggingFace, replaces the output head with a new one sized to match your dataset's output tracks, and trains with most layers frozen.

The three-step process configured in each `config_finetune_*.yaml`:

1. **Load** — download or load pretrained weights
2. **Adapt** — replace the output head with a new randomly-initialized one
3. **Freeze** — freeze all parameters except the new head (or a configurable subset)

## Supported models

| Model | Config | Pretrained source | Input length |
|-------|--------|-------------------|-------------|
| Enformer | `config_finetune` | `EleutherAI/enformer-official-rough` (HuggingFace) | 196,608 bp |
| Borzoi | `config_finetune_borzoi` | `johahi/borzoi-replicate-0` (HuggingFace) | 524,288 bp |
| AlphaGenome | `config_finetune_alphagenome` | `gtca/alphagenome_pytorch` (HuggingFace) | 1,048,576 bp |

## Enformer finetuning

```bash
uv run python enhancerdesigner/train.py --config-name config_finetune \
    data=single_species \
    data.zarr_root=/path/to/data.zarr \
    trainer.max_epochs=10 \
    name=finetuned_enformer
```

Key `finetuning` options in `conf/config_finetune.yaml`:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `finetuning.pretrained_model.model_name` | HuggingFace model ID | `EleutherAI/enformer-official-rough` |
| `finetuning.adapter.post_transformer_embed` | Use pre-pointwise embeddings | `false` |
| `finetuning.freezing.unfreeze_groups` | Parameter groups to keep trainable | `[head]` |

## Borzoi finetuning

```bash
uv run python enhancerdesigner/train.py --config-name config_finetune_borzoi \
    data.zarr_root=/path/to/data.zarr \
    data.split_config.tables_dir=/path/to/borzoi_tables \
    trainer.max_epochs=10 \
    name=finetuned_borzoi
```

## AlphaGenome finetuning

AlphaGenome uses 1 Mbp input windows and is pretrained on multiple assay modalities (ATAC, DNase, RNA-seq, CAGE, etc.). The default config replaces the ATAC head.

```bash
uv run python enhancerdesigner/train.py --config-name config_finetune_alphagenome \
    data.zarr_root=/path/to/alphagenome_data.zarr \
    data.split_config.tables_dir=/path/to/alphagenome_tables \
    trainer.max_epochs=10 \
    name=finetuned_alphagenome
```

Key `finetuning` options in `conf/config_finetune_alphagenome.yaml`:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `finetuning.pretrained_model.filename` | Safetensors file to load | `model_all_folds.safetensors` |
| `finetuning.pretrained_model.primary_modality` | Assay modality for head init | `atac` |
| `finetuning.pretrained_model.primary_resolution` | Output resolution (1 or 128 bp) | `128` |
| `finetuning.adapter.modality` | Head modality (must match above) | `atac` |
| `finetuning.freezing.unfreeze_groups` | Parameter groups to keep trainable | `[head]` |

To finetune with a different modality (e.g. RNA-seq):

```bash
uv run python enhancerdesigner/train.py --config-name config_finetune_alphagenome \
    finetuning.pretrained_model.primary_modality=rna_seq \
    finetuning.adapter.modality=rna_seq \
    data.zarr_root=/path/to/data.zarr \
    data.split_config.tables_dir=/path/to/tables \
    name=finetuned_alphagenome_rnaseq
```

To partially unfreeze (embedders + head, transformer stays frozen):

```bash
uv run python enhancerdesigner/train.py --config-name config_finetune_alphagenome \
    'finetuning.freezing.unfreeze_groups=[embedders,head]' \
    data.zarr_root=/path/to/data.zarr \
    data.split_config.tables_dir=/path/to/tables \
    name=finetuned_alphagenome_partial
```

## Switching between `unfreeze_groups` and `freeze_groups`

The default configs use `unfreeze_groups` (freeze everything except listed groups). To use `freeze_groups` instead (keep everything trainable except listed groups), you must remove the existing key with `~` and add the new one with `+`:

```bash
# Freeze only the conv_tower; everything else (transformer + head) stays trainable
uv run python enhancerdesigner/train.py --config-name config_finetune \
    '~finetuning.freezing.unfreeze_groups' \
    '+finetuning.freezing.freeze_groups=[conv_tower]' \
    data=single_species data.zarr_root=/path/to/data.zarr \
    name=enformer_freeze_conv
```

This is necessary because Hydra's struct mode does not allow adding undeclared keys without `+`, and having both `freeze_groups` and `unfreeze_groups` present raises an error. Available groups per model:

| Model | Groups |
|-------|--------|
| Enformer | `backbone`, `conv_tower`, `transformer`, `head` |
| Borzoi | `backbone`, `conv_tower`, `transformer`, `head` |
| AlphaGenome | `backbone`, `encoder`, `transformer`, `embedders`, `head` |
| DilatedCNN | `backbone`, `conv_blocks`, `head` |

Alternatively, edit the YAML config directly to use `freeze_groups` without any CLI gymnastics.

## Differences from training from scratch

| Aspect | `config_train` | `config_finetune_*` |
|--------|---------------|---------------------|
| Model init | Random weights | Pretrained from HuggingFace |
| Default LR | `1e-4` | `1e-4` |
| Layer freezing | No | Yes (configurable) |
| DilatedCNN support | Yes | Yes |

## Outputs

Checkpoints, resolved config, and W&B logs in `hydraruns/<name>/<timestamp>/`.
