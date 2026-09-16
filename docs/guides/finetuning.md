# Finetuning

!!! tip "TL;DR"
    ```bash
    # Enformer
    uv run python regrex/train.py --config-name config_finetune \
        data.zarr_root=/path/to/data.zarr name=finetuned_enformer
    # Borzoi
    uv run python regrex/train.py --config-name config_finetune_borzoi \
        data.zarr_root=/path/to/data.zarr name=finetuned_borzoi
    # AlphaGenome
    uv run python regrex/train.py --config-name config_finetune_alphagenome \
        data.zarr_root=/path/to/data.zarr data.split_config.tables_dir=/path/to/tables name=finetuned_alphagenome
    ```

## How finetuning works

`regrex/train.py` (with a finetune config) loads a pretrained model from HuggingFace, replaces the output head with a new one sized to match your dataset's output tracks, and trains with most layers frozen.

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
uv run python regrex/train.py --config-name config_finetune \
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
| `finetune_policy@finetuning.policy` | Fine-tuning policy group (`head_only`, `full`, `custom`) | `head_only` |

## Borzoi finetuning

```bash
uv run python regrex/train.py --config-name config_finetune_borzoi \
    data.zarr_root=/path/to/data.zarr \
    data.split_config.tables_dir=/path/to/borzoi_tables \
    trainer.max_epochs=10 \
    name=finetuned_borzoi
```

This config defaults to `loss=poisson_multinomial` (`total_weight=0.2`) to match
Borzoi's published training objective — a Poisson term on the per-track total plus a
multinomial term on the per-bin profile shape (see the [Loss](training.md#loss) section
in the training guide). Override with `loss=poisson` for a per-element Poisson NLL.

The same run, previewed and launched from Python via
`regrex.experiments.training.TrainingExperiment` (a facade over the same
`run_training`/`regrex/train.py` implementation — no separate config system, no separate
training loop):

```python
from regrex.experiments.training import TrainingExperiment

experiment = TrainingExperiment.finetune(
    preset="borzoi",
    data="single_species_tables",
    policy="head_only",  # conf/finetune_policy/head_only.yaml
    name="finetuned_borzoi",
    overrides={"trainer.max_epochs": 10},
)
preview = experiment.preview()
print(preview.experiment_id, preview.resolved_choices, preview.estimated_work)
# result = experiment.run()  # fits once the preview looks right; a TrainingResult
```

`preset` selects the base `conf/config_finetune_borzoi.yaml`; `data`/`policy`/`loss`/
`optimizer` select the corresponding config group; `head`/`adapter` (mutually exclusive)
merge overrides onto `finetuning.adapter`. Any argument left as `None` keeps that config's
composed default. Precedence, from lowest to highest, is facade keyword arguments
(including `head`/`adapter`) → `overrides` → `extra_overrides`. For example,
`adapter={"num_tracks": 7}` with `overrides={"finetuning.adapter.num_tracks": 11}` uses
11 as the configured count; adding `extra_overrides=["++finetuning.adapter.num_tracks=13"]`
sets it to 13 instead. This does not change the dataset: the configured count must match
the number of dataset target names at model construction or the run raises `ValueError`.
Normally omit `num_tracks` and let the adapter infer it from the data.

Run provenance retains the full configuration, including worker counts, logger settings,
checkpoint paths, and available Hydra metadata. Operational settings are excluded only
from the experiment ID. Unset values and unused Hydra sweep templates remain explicit
in provenance rather than being fabricated or silently dropped.

## AlphaGenome finetuning

AlphaGenome uses 1 Mbp input windows and is pretrained on multiple assay modalities (ATAC, DNase, RNA-seq, CAGE, etc.). The default config replaces the ATAC head.

```bash
uv run python regrex/train.py --config-name config_finetune_alphagenome \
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
| `finetuning.pretrained_model.prediction_space` | Wrapper output space; see [training](training.md#alphagenome) | `experimental` |
| `finetuning.adapter.modality` | Head modality (must match above) | `atac` |
| `finetune_policy@finetuning.policy` | Fine-tuning policy group (`head_only`, `full`, `custom`) | `head_only` |

To finetune with a different modality (e.g. RNA-seq):

```bash
uv run python regrex/train.py --config-name config_finetune_alphagenome \
    finetuning.pretrained_model.primary_modality=rna_seq \
    finetuning.adapter.modality=rna_seq \
    data.zarr_root=/path/to/data.zarr \
    data.split_config.tables_dir=/path/to/tables \
    name=finetuned_alphagenome_rnaseq
```

To partially unfreeze (embedders + head, transformer stays frozen):

```bash
uv run python regrex/train.py --config-name config_finetune_alphagenome \
    finetune_policy@finetuning.policy=custom \
    'finetuning.policy.trainable_groups=[embedders,head]' \
    data.zarr_root=/path/to/data.zarr \
    data.split_config.tables_dir=/path/to/tables \
    name=finetuned_alphagenome_partial
```

## Custom heads

By default the adapter replaces the pretrained head with a single linear layer sized to your tracks (a linear probe). To install a richer head — e.g. a deeper MLP for a new regression or classification task — pass a `head_factory(in_features, num_tracks) -> nn.Module`. The factory builds the head directly; `in_features` is inferred from the pretrained head so it slots in cleanly, and the `(B, output_bins, num_tracks)` output contract is unchanged.

The same argument flows through the model-agnostic entry point `get_adapter_for_model(...)`, so it is reachable from a Hydra `finetuning.adapter` config (`_partial_: true`) without any model-specific code.

For a runnable, fully synthetic walkthrough (linear probe vs. custom MLP head, freezing vs. full finetune, and a short training loop) see `tutorials/dilated_cnn_finetuning.py`:

```bash
uv sync --group notebooks
uv run jupytext --to notebook tutorials/dilated_cnn_finetuning.py
```

## Fine-tuning policy

Choose an initial policy: `head_only`, `full`, or `custom`. Configure `learning_rate` and
`trainer.max_epochs` for the run, or for Stage 1 when two-stage fine-tuning is enabled.
Policies are restored from checkpoint configuration, including changes made between stages.

### Optional two-stage fine-tuning

The CLI and `TrainingExperiment` use the same shared runner for both stages.
Two-stage runs require a config-built model so it can be reconstructed from the best
checkpoint; injected live models are supported only for single-stage training.

With `two_stage.enabled=true`, training reloads the best Stage-1 checkpoint, adds
`two_stage.unfreeze_groups` to the active policy, and fits with a fresh optimizer and
scheduler at `two_stage.second_stage_lr` for up to `two_stage.second_stage_epochs`.
This is a separate fit, not an optimizer-state resume. Existing trainable groups,
custom freezing structures, and `adapt_batchnorm` are preserved. Newly unfrozen groups
also enter `train()` mode; remaining frozen groups retain their policy-defined modes.

Stage 2 gets fresh callbacks and writes checkpoints under `stage2/` within the configured
checkpoint directory. Stage 1 must produce a best checkpoint; otherwise Stage 2 fails
explicitly. Enabled requests without a fine-tuning config, learning rate, or epoch budget
are rejected before initialization. Learning rate and epoch budget must be positive.
Only load trusted checkpoints.

The AlphaGenome MPRA preset enables this recipe by default: a `head_only` probe with
up to 100 epochs, followed by encoder unfreezing for up to 50 epochs, both at `3e-4`.
Use `two_stage.enabled=false` for a single-stage run. Other presets remain single-stage
unless explicitly enabled, for example:

```bash
uv run python regrex/train.py --config-name config_finetune_dilated_cnn \
    +two_stage.enabled=true \
    +two_stage.second_stage_lr=1e-5 \
    +two_stage.second_stage_epochs=10 \
    '+two_stage.unfreeze_groups=[backbone]'
```

Use group names from the model's `freezing_structure`; the default is `[encoder]`.
Programmatic callers can use `with_additional_trainable_groups()` and
`set_finetune_policy()` before creating a new optimizer. The latter updates the live
policy and checkpoint configuration so Stage-2 reloads do not restore Stage-1 freezing.

### Policy semantics

A fine-tuning policy controls **both** which parameters receive gradients and which
modules run in `train()` vs `eval()`. Freezing `requires_grad` alone is not enough:
Lightning puts the whole model in `train()` at every epoch, so a "frozen" backbone would
keep adapting its BatchNorm running statistics and applying Dropout noise. The policy is
re-asserted at every train-mode transition (fit start, epoch start, after validation).

Policies live in the `finetune_policy` config group and are composed into
`finetuning.policy`:

| Policy | Semantics |
|--------|-----------|
| `head_only` (default) | Head group(s) trainable and in `train()`; every other module frozen and in `eval()`. Fails loudly if no trainable head group can be identified. |
| `full` | Whole model trainable and in `train()`. |
| `custom` | Set `trainable_groups` (everything else frozen), `frozen_groups` (everything else trainable), or both when a narrower trainable group must override a broader frozen group. Module modes are derived from trainability. |

`adapt_batchnorm: false` (the default) holds frozen BatchNorm running statistics fixed.
Set it to `true` to let frozen normalization layers keep adapting to the fine-tuning data.

```bash
# Freeze only the conv_tower; everything else (transformer + head) stays trainable
uv run python regrex/train.py --config-name config_finetune \
    finetune_policy@finetuning.policy=custom \
    '~finetuning.policy.trainable_groups' \
    '+finetuning.policy.frozen_groups=[conv_tower]' \
    data=single_species data.zarr_root=/path/to/data.zarr \
    name=enformer_freeze_conv

# Full finetune with BatchNorm adaptation
uv run python regrex/train.py --config-name config_finetune_dilated_cnn \
    finetune_policy@finetuning.policy=full \
    finetuning.policy.adapt_batchnorm=true \
    name=dilated_cnn_full
```

Available groups per model:

| Model | Groups |
|-------|--------|
| Enformer | `backbone`, `conv_tower`, `transformer`, `head` |
| Borzoi | `backbone`, `conv_tower`, `transformer`, `head` |
| AlphaGenome | `backbone`, `encoder`, `transformer`, `embedders`, `head` |
| DilatedCNN | `backbone`, `conv_blocks`, `head` |

Each run logs one summary line describing the active policy, the frozen/trainable groups,
the module-mode behaviour, BatchNorm adaptation, and the trainable parameter share.

### Legacy override migration

Standalone configurations and checkpoints containing only the older inline
`finetuning.freezing` block (`freeze_groups` / `unfreeze_groups`) remain supported through
the deprecated policy conversion. They must not also configure `finetuning.policy`.

**Bundled-preset overrides require migration.** Every fine-tuning preset now composes a
nonempty `finetuning.policy` and no longer declares `finetuning.freezing`. An old CLI
override such as `finetuning.freezing.unfreeze_groups=[head]` therefore fails Hydra
composition. Adding it with `+` still conflicts with the preset's policy and is rejected;
neither block silently takes precedence.

Prefer replacing the old override with the custom policy syntax:

```bash
uv run python regrex/train.py --config-name config_finetune_borzoi \
    finetune_policy@finetuning.policy=custom \
    'finetuning.policy.trainable_groups=[head,transformer]' \
    data.zarr_root=/path/to/data.zarr name=borzoi_partial
```

For a temporary legacy migration path, explicitly remove the composed policy group before
adding the deprecated block:

```bash
uv run python regrex/train.py --config-name config_finetune_borzoi \
    '~finetune_policy@finetuning.policy' \
    '+finetuning.freezing.unfreeze_groups=[head,transformer]' \
    data.zarr_root=/path/to/data.zarr name=borzoi_legacy
```

Legacy conversion does not reproduce the old module-mode behavior: frozen BatchNorm and
Dropout now stay in evaluation mode unless BatchNorm adaptation is explicitly enabled.

## Differences from training from scratch

| Aspect | `config_train` | `config_finetune_*` |
|--------|---------------|---------------------|
| Model init | Random weights | Pretrained from HuggingFace |
| Default LR | `1e-4` | `1e-4` |
| Layer freezing | No | Yes (via `finetune_policy`) |
| DilatedCNN support | Yes | Yes |

## Outputs

Checkpoints, resolved config, and W&B logs in `hydraruns/<name>/<timestamp>/`.
