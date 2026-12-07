# Finetuning

!!! tip "TL;DR"
    ```bash
    # Enformer
    uv run regrex-train --config-name config_finetune \
        data.zarr_root=/path/to/data.zarr name=finetuned_enformer
    # Borzoi
    uv run regrex-train --config-name config_finetune_borzoi \
        data.zarr_root=/path/to/data.zarr name=finetuned_borzoi
    # AlphaGenome
    uv run regrex-train --config-name config_finetune_alphagenome \
        data.zarr_root=/path/to/data.zarr name=finetuned_alphagenome
    ```

## How finetuning works

<div class="regrex-guide-intro" markdown="1">

<div markdown="1">

`regrex/train.py` (with a finetune config) loads a pretrained model from HuggingFace, replaces the output head with a new one sized to match your dataset's output tracks, and trains with most layers frozen.

</div>

<figure class="regrex-pose" markdown="1">

![Professor Rex carefully adjusts a knob on a small model instrument](../assets/rex-tune-matched.png){ width="1254" height="1254" loading="lazy" }

<figcaption>Adapt pretrained weights to your task.</figcaption>
</figure>

</div>

The three-step process configured in each `config_finetune_*.yaml`:

1. **Load** — download or load pretrained weights
2. **Adapt** — replace the output head with a new randomly-initialized one
3. **Freeze** — freeze all parameters except the new head (or a configurable subset)

Each fine-tuning configuration selects a [prediction task](training.md#prediction-task)
for its loss, metrics and diagnostic callbacks. The `task` selector is independent
of the `finetuning` and `two_stage` settings.

Named pretrained weights live in `conf/checkpoint/` and output heads in `conf/head/`.
Each configuration places its selections at `finetuning.pretrained_model` and
`finetuning.adapter`. Individual keys under those nodes can still be overridden. To
swap a whole block, override its selection, for example
`checkpoint@finetuning.pretrained_model=<name>` or `head@finetuning.adapter=<name>`.
The weights and head you choose must match the data's input length.

## Supported models

| Model | Config | Pretrained source | Input length |
|-------|--------|-------------------|-------------|
| Enformer | `config_finetune` | `EleutherAI/enformer-official-rough` (HuggingFace) | 196,608 bp |
| Borzoi | `config_finetune_borzoi` | `johahi/borzoi-replicate-0` (HuggingFace) | 524,288 bp |
| AlphaGenome | `config_finetune_alphagenome` | `gtca/alphagenome_pytorch` (HuggingFace) | 1,048,576 bp |
| AlphaGenome (MPRA) | `config_finetune_alphagenome_mpra` | `alphagenome_all_folds` checkpoint (`gtca/alphagenome_pytorch`) | 281 bp reporter construct |
| DilatedCNN (scalar regression) | `config_finetune_dilated_cnn` | Your HuggingFace repo (`finetuning.pretrained_model.model_name`) | Matches the checkpoint, 2,114 bp by default |
| DilatedCNN (classification) | `config_finetune_classification_dilated_cnn` | `BG-human-dilatedCNN` (zoo alias) | Matches the checkpoint, 2,114 bp by default |

## Enformer finetuning

```bash
uv run regrex-train --config-name config_finetune \
    data=single_species datamodule=profile \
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
uv run regrex-train --config-name config_finetune_borzoi \
    data.zarr_root=/path/to/data.zarr \
    trainer.max_epochs=10 \
    name=finetuned_borzoi
```

This config selects `task=profile_regression_multinomial`, with
`loss=poisson_multinomial` (`total_weight=0.2`), to match
Borzoi's published training objective — a Poisson term on the per-track total plus a
multinomial term on the per-bin profile shape (see the [Loss](training.md#loss) section
in the training guide). Override with `loss=poisson` for a per-element Poisson NLL.

## AlphaGenome finetuning

AlphaGenome uses 1 Mbp input windows and is pretrained on multiple assay modalities (ATAC, DNase, RNA-seq, CAGE, etc.). The default config replaces the ATAC head.

```bash
uv run regrex-train --config-name config_finetune_alphagenome \
    data.zarr_root=/path/to/alphagenome_data.zarr \
    trainer.max_epochs=10 \
    name=finetuned_alphagenome
```

Key `finetuning` options in `conf/config_finetune_alphagenome.yaml`:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `finetuning.pretrained_model.filename` | Safetensors file to load | `model_all_folds.safetensors` |
| `finetuning.pretrained_model.organism_index` | Organism the trunk runs as: `0` human, `1` mouse | `0` |
| `finetuning.pretrained_model.primary_modality` | Assay modality for head init | `atac` |
| `finetuning.pretrained_model.primary_resolution` | Output resolution (1 or 128 bp) | `128` |
| `finetuning.pretrained_model.prediction_space` | Wrapper output space; see [training](training.md#alphagenome) | `experimental` |
| `finetuning.adapter.modality` | Head modality (must match above) | `atac` |
| `finetuning.freezing.unfreeze_groups` | Parameter groups to keep trainable | `[head]` |

To finetune on mouse data, select the mouse organism. AlphaGenome was trained on mm10, so
build the Zarr from the mm10 FASTA; `data.species` names the species stored in your Zarr:

```bash
uv run regrex-train --config-name config_finetune_alphagenome \
    finetuning.pretrained_model.organism_index=1 \
    data.species=mouse \
    data.zarr_root=/path/to/mouse_data.zarr \
    name=finetuned_alphagenome_mouse
```

The log line `AlphaGenomeWrapper loaded: ... organism_index=1` confirms the selection.

If the run stops with CUDA out of memory, set `data.batch_size=1` (the config default is 2).

To finetune with a different modality (e.g. RNA-seq):

```bash
uv run regrex-train --config-name config_finetune_alphagenome \
    finetuning.pretrained_model.primary_modality=rna_seq \
    finetuning.adapter.modality=rna_seq \
    data.zarr_root=/path/to/data.zarr \
    name=finetuned_alphagenome_rnaseq
```

To partially unfreeze (embedders + head, transformer stays frozen):

```bash
uv run regrex-train --config-name config_finetune_alphagenome \
    'finetuning.freezing.unfreeze_groups=[embedders,head]' \
    data.zarr_root=/path/to/data.zarr \
    name=finetuned_alphagenome_partial
```

## Custom heads

By default the adapter replaces the pretrained head with a single linear layer sized to your tracks (a linear probe). To install a richer head — e.g. a deeper MLP for a new regression or classification task — pass a `head_factory(in_features, num_tracks) -> nn.Module`. The factory builds the head directly; `in_features` is inferred from the pretrained head so it slots in cleanly, and the `(B, output_bins, num_tracks)` output contract is unchanged.

A head block (`finetuning.adapter`) can name an importable factory as `head_factory: {_target_: my_module.mlp_head, _partial_: true}`; the shared head builder instantiates it and passes it to the adapter named in the block's `_target_`.

For a runnable, fully synthetic walkthrough (linear probe vs. custom MLP head, freezing vs. full finetune, and a short training loop) see `tutorials/dilated_cnn/dilated_cnn_finetuning.py`:

```bash
uv sync --extra notebooks
uv run regrex-tutorials --output-dir tutorials/notebooks
uv run jupyter lab tutorials/notebooks/03_dilated_cnn/02_dilated_cnn_finetuning.ipynb
```

## Switching between `unfreeze_groups` and `freeze_groups`

The default configs use `unfreeze_groups` (freeze everything except listed groups). To use `freeze_groups` instead (keep everything trainable except listed groups), you must remove the existing key with `~` and add the new one with `+`:

```bash
# Freeze only the conv_tower; everything else (transformer + head) stays trainable
uv run regrex-train --config-name config_finetune \
    '~finetuning.freezing.unfreeze_groups' \
    '+finetuning.freezing.freeze_groups=[conv_tower]' \
    data=single_species datamodule=profile data.zarr_root=/path/to/data.zarr \
    name=enformer_freeze_conv
```

This is necessary because Hydra's struct mode does not allow adding undeclared keys without `+`, and having both `freeze_groups` and `unfreeze_groups` present raises an error. Available groups per model:

| Model | Groups |
|-------|--------|
| Enformer | `backbone`, `conv_tower`, `transformer`, `head` |
| Borzoi | `backbone`, `conv_tower`, `transformer`, `head` |
| AlphaGenome | `backbone`, `encoder`, `transformer`, `embedders`, `head` |
| DilatedCNN | `backbone`, `conv_blocks`, `head` |

Alternatively, in a YAML config that selects `training: finetune`, set `freeze_groups` and disable the
setup's default with `unfreeze_groups: null`.

## Frozen modules run in eval mode

Freezing sets train and eval modes as well as `requires_grad`. A module whose parameters
are all frozen stays in eval mode: BatchNorm keeps its running statistics and Dropout is
off, as at inference. Trainable modules train normally. Parameterless modules, such as
Dropout or activations, follow their parent; under a partially frozen parent they stay in
eval, because they cannot be attributed to the trainable part. Lightning warns that it
"found N module(s) in eval mode at the start of training"; for a frozen backbone that is
intended. When two-stage finetuning unfreezes a group, that group returns to train mode.
See `regrex.training.freezing.set_train_modes`.

AlphaGenome's `RMSBatchNorm` layers always normalize with their stored `running_var` and
never update it, so even a full AlphaGenome finetune changes parameters only, not
normalization statistics.

## Differences from training from scratch

| Aspect | `config_train` | `config_finetune_*` |
|--------|---------------|---------------------|
| Model init | Random weights | Pretrained from HuggingFace |
| Default LR | `1e-4` | `1e-4` |
| Layer freezing | No | Yes (configurable) |
| DilatedCNN support | Yes | Yes |

## Outputs

Checkpoints, resolved config, and W&B logs in `hydraruns/<name>/`.
