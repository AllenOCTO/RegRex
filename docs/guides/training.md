# Training

!!! tip "TL;DR"
    ```bash
    uv run python regrex/train.py data=single_species_toy datamodule=toy trainer.max_epochs=5 name=test
    ```

## How training works

`regrex/train.py` uses Hydra to assemble a training pipeline:

1. Instantiates a data module (zarr dataset + dataloaders)
2. Builds a model via `BaseLightningModule` (wraps any `BaseModel` architecture)
3. Sets up callbacks (checkpointing, early stopping, LR monitoring, visualizations)
4. Trains with PyTorch Lightning

All parameters come from `conf/config_train.yaml` and its referenced config groups.

## Basic training

### Enformer (default)

```bash
uv run python regrex/train.py \
    data=single_species_toy datamodule=toy \
    trainer.max_epochs=5 \
    name=enformer_test
```

### DilatedCNN

```bash
uv run python regrex/train.py \
    model=dilated_cnn \
    task=peak_regression_poisson \
    data=single_species_toy datamodule=toy \
    trainer.max_epochs=5 \
    scheduler=linear_warmup_linear_decay \
    name=dilated_cnn_test
```

### CREsted-style DilatedCNN

Use the CREsted model preset with Adam so its explicit convolution kernel L2
regularization is not duplicated by optimizer weight decay:

```bash
uv run python regrex/train.py \
        model=crested \
        task=peak_regression_poisson \
        optimizer=adam \
        data=single_species_toy datamodule=toy \
        trainer.max_epochs=5 \
        name=crested_test
```

For a reusable training config, compose the same options from `config_train`:

```yaml
defaults:
    - config_train
    - override model: crested
    - override task: peak_regression_poisson
    - override optimizer: adam
    - _self_
```

### Borzoi

```bash
uv run python regrex/train.py \
    model=borzoi \
    data=single_species datamodule=profile \
    trainer.max_epochs=5 \
    name=borzoi_test
```

### AlphaGenome

```bash
uv run python regrex/train.py \
    model=alphagenome \
    data=single_species datamodule=profile_small_batch \
    data.zarr_root=/path/to/alphagenome_data.zarr \
    trainer.max_epochs=5 \
    name=alphagenome_test
```

The dataset's `sequences` annotation must be registered in the Zarr store's annotation inventory.

AlphaGenome exposes one prediction-space setting for both integer and one-hot
inputs:

| `model.prediction_space` | Upstream flag | Use |
|--------------------------|---------------|-----|
| `experimental` (default) | `return_scaled_predictions=False` | Raw BigWig targets, standard RegRex Poisson training, inference, design, and interpretation |
| `model` | `return_scaled_predictions=True` | Custom losses that also scale targets with the AlphaGenome head's target-scaling transform |

The default is `experimental` because RegRex stores binned BigWig measurements
without AlphaGenome's target transform and compares predictions directly with
those targets. Request the alternate space with
`model.prediction_space=model`; predictions and targets must always use the
same space.

!!! warning "Compatibility for existing AlphaGenome results"
    Standard `forward()` training and inference already used experimental space
    and do not need rerunning. Before this fix, `forward_onehot()` instead used
    model space. Re-score persisted AlphaGenome design, gradient attribution,
    variant/evaluation, or interpretation results produced through
    `forward_onehot()`. Standard training runs and scalar MPRA adapter runs are
    unaffected.

    `prediction_space` is not stored in Lightning checkpoints — it comes from
    the Hydra config at load time. If you trained with
    `model.prediction_space=model`, set it explicitly when reloading the
    checkpoint (e.g. `model=alphagenome_from_checkpoint
    model.prediction_space=model`); otherwise the default `experimental` will
    be used silently.

## Key configuration options

### Model

| Override | Description |
|----------|-------------|
| `model=enformer` | Enformer architecture (196,608 bp input, 896 output bins) |
| `model=dilated_cnn` | Dilated CNN (2,114 bp input, GAP pooling, 1 output bin) |
| `model=borzoi` | Borzoi architecture (524,288 bp input, 6,144 output bins) |
| `model=alphagenome` | AlphaGenome architecture (1,048,576 bp input, 8,192 output bins) |

### Data and loading

For Zarr training, `conf/data/` selects dataset identity (`zarr_root`, `species`,
`mode`). `conf/datamodule/` selects the `ZarrDataModule` target, batch/worker and
memory settings, sampling, splits, augmentation, and the `${seed}` reference.
Loading presets use `# @package data`: both groups compose into the same
`data.*` node. Select the dataset and loading preset together; key overrides
such as `data.batch_size=4` and `data.zarr_root=/path/to/dataset.zarr` apply there.

| Override | Description |
|----------|-------------|
| `data=single_species datamodule=profile` | Human dataset, chromosome splits, batch size 12 |
| `data=single_species datamodule=scalar` | Human dataset, chromosome splits, batch size 1024 |
| `data=single_species datamodule=profile_small_batch` | Human dataset, chromosome splits, batch size 8 |
| `data=single_species_specific datamodule=scalar_specific` | Mouse specificity-filtered chromosome splits, no augmentation |
| `data=single_species_toy datamodule=toy` | Profile toy store, chr20/21/22 splits |
| `data=single_species_toy_scalar_output datamodule=toy` | Scalar toy store, chr20/21/22 splits |
| `data=multi_species_toy datamodule=multi_species_toy` | Primate dataset, annotation splits |
| `data=basenji_barnyard_131k datamodule=published` | Basenji2 windows, annotation splits and shift augmentation |
| `data=enformer_barnyard datamodule=published` | Enformer windows, annotation splits and shift augmentation |
| `data=borzoi_paper datamodule=published` | Borzoi windows, annotation splits and shift augmentation |
| `data.batch_size=N` | Override batch size |

Set the mandatory `data.zarr_root` for datasets without a bundled store.
Complete table-data presets (`lentimpra`, `sequence_classification`) supply
their own datamodule settings and use no loading group. Their dedicated
fine-tuning configs select them directly; with `config_train`, use
`data=lentimpra '~datamodule'` to omit its default loading group.

### Training setup

The `training` group selects the optimizer, scheduler, trainer, training
callbacks, learning rate and matmul precision. Fine-tuning setups also set
`finetuning.freezing`, and the MPRA setup sets `two_stage`.

| Setup | Optimizer | Scheduler | Learning rate | Precision | Stages | Used by |
|-------|-----------|-----------|---------------|-----------|--------|---------|
| `default` | `adamw` | `warmup` | `1e-4` | `highest` | one | `config_train` |
| `finetune` | `adam` | `warmup` | `1e-4` | `medium` | one, head only (`unfreeze_groups: [head]`) | `config_finetune*` |
| `mpra_probe_then_unfreeze` | `adam` (`weight_decay: 1e-6`) | `constant_lr` | `3e-4` | `medium` | probe, then unfreeze `encoder` | `config_finetune_alphagenome_mpra` |

`mpra_probe_then_unfreeze` also sets `trainer.accumulate_grad_batches: 4`,
`save_top_k: 1`, `save_last: false` and early-stopping patience 5. It omits
learning-rate monitoring.

Select a setup in a config's defaults list, for example `- training: finetune`.
The entry comes before `task` so training callbacks precede task diagnostics.
Building-block and value overrides still apply, for example `optimizer=adamw`,
`scheduler=constant_lr`, `learning_rate=5e-5` or
`finetuning.freezing.unfreeze_groups=[embedders,head]`.

#### Configuration precedence

Hydra merges settings in defaults-list order; later values win. The training
setups and task presets use `# @package _global_`, so they can contribute values
to the same root keys. For example, a custom task setting `learning_rate: 5e-5`
overrides the earlier `training: finetune` value of `1e-4`.

Extracting the training setups changed this precedence: previously, learning
rate, matmul precision and most freezing settings lived in the caller's final
`_self_` and overrode competing values from earlier groups. They now come from
the training setup, so later groups can override them. Built-in callers retain
their values, but custom YAML configurations with competing settings may change.

To make an experiment's choice explicit, set the value in a wrapper config
after including the caller, with `_self_` last:

```yaml
defaults:
  - config_finetune
  - _self_

learning_rate: 1e-4
```

Explicit CLI value overrides such as `learning_rate=1e-4` take precedence over
the composed YAML settings.

### Training parameters

| Override | Description | Default |
|----------|-------------|---------|
| `trainer.max_epochs=N` | Number of epochs | config-dependent |
| `trainer.devices=N` | Number of GPUs | auto |
| `trainer.accelerator=cpu` | Force CPU | auto |
| `learning_rate=1e-4` | Learning rate | `1e-4` |
| `seed=42` | Random seed | `2137` |

### Scheduler

| Override | Description |
|----------|-------------|
| `scheduler=warmup` | Linear warmup + constant (default) |
| `scheduler=linear_warmup_linear_decay` | Linear warmup + linear decay |
| `scheduler=linear_warmup_cosine_annealing` | Linear warmup + cosine decay |

### Prediction task

The `task` group selects a loss, an ordered metric set and diagnostic callbacks.
These compose into the top-level `loss`, `metrics` and `callbacks` nodes;
`task.name` and `task.target_array` describe the prediction task.

| Task | Loss | Metrics |
|------|------|---------|
| `profile_regression` | `poisson` | `profile_regression` |
| `profile_regression_multinomial` | `poisson_multinomial` | `profile_regression` |
| `peak_regression` | `cosinemselogloss` | `scalar_regression` |
| `peak_regression_poisson` | `poisson` | `scalar_regression` |
| `mpra_regression` | `mse` | `scalar_regression` |
| `sequence_classification` | `cross_entropy` | `classification_multiclass` |

Select a recipe with `task=peak_regression_poisson`, for example for scalar
DilatedCNN output. Building-block overrides such as `loss=mse`,
`loss.reduction=sum` and `metrics=scalar_regression` apply independently.
Profile and peak tasks select `callbacks.correlation_heatmap` and
`callbacks.visualize_tracks`; MPRA and classification tasks select neither.
Callback key overrides such as `callbacks.visualize_tracks=null` disable a
callback. Checkpointing, early stopping and learning-rate monitoring come from
the [training setup](#training-setup). Each task also declares which data and
models it fits; see [Writing task requirements](#writing-task-requirements).

### Loss

| Override | Description |
|----------|-------------|
| `loss=poisson` | Per-element Poisson NLL (default). Matches Enformer's training objective. |
| `loss=poisson_multinomial` | Borzoi's Poisson-multinomial: a Poisson term on the per-track total plus a multinomial term on the per-bin profile shape. |

`poisson` treats every `(bin, track)` element as an independent Poisson regression.
Enformer trains exactly this way, so `loss=poisson` reproduces its objective.

`poisson_multinomial` (Borzoi) splits the profile into **magnitude** (Poisson on the
per-track sum over bins) and **shape** (a multinomial over the bin/position axis),
combined as `multinomial + total_weight * poisson_total`. At `total_weight=1` the two
formulations are algebraically identical to `poisson`; Borzoi trains at `total_weight=0.2`
(the default here), which up-weights the shape term and sharpens the predicted profile
along the genome. Use it to reproduce Borzoi-style training or whenever profile shape
along the bin axis matters. It does **not** supervise cross-cell-type specificity — the
multinomial is over positions, not tracks.

## Writing task requirements

A task's `requires` block says which data and models it fits. Python discovery uses
it: `TrainingTask.list(model=..., data=...)` keeps only the tasks whose requirements
all pass. Command-line training does not read it.

!!! tip "TL;DR"
    Declare all three sections. An empty section (`{}`) accepts anything.

    ```yaml
    requires:
      data: {target_kind: [continuous], output_bins: 1}
      model: {output: scalar}
      augment: {reverse_complement: {stranded: false}}
    ```

### A custom task

Put the task in your own config directory, here `my_configs/task/lab/peak_mse.yaml`:

```yaml
# @package _global_
defaults:
  - /loss: mse
  - /metrics: scalar_regression
  - _self_

task:
  name: peak_mse
  target_array: target
  requires:
    data:
      target_kind: [continuous]   # the kind declared for targets["target"]
      output_bins: 1              # one scalar per sequence and track
    model:
      output: scalar
    augment:
      reverse_complement:
        stranded: false           # reverse complement only on unstranded tracks
```

Declare it and list the tasks that fit a model:

```python
import regrex as rr
import regrex.experiments as rexp

task = rexp.TrainingTask("lab/peak_mse", config_dirs=["my_configs"])
task.requires
# {'data': {'target_kind': ['continuous'], 'output_bins': 1},
#  'model': {'output': 'scalar'},
#  'augment': {'reverse_complement': {'stranded': False}}}

rexp.TrainingTask.list(model=rr.Model("dilated_cnn"), config_dirs=["my_configs"])
# [TrainingTask('peak_mse'), TrainingTask('mpra_regression'), TrainingTask('peak_regression'),
#  TrainingTask('peak_regression_poisson'), TrainingTask('sequence_classification')]
```

The default DilatedCNN predicts one scalar per track, so the profile tasks drop out.
The log says why:

```text
TrainingTask('profile_regression'): excluded
  FAIL requires.model.output: the task needs a profile model, got scalar; choose a profile model
```

??? example "Filter by Data instead"

    ```python
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    data = rr.Data.from_arrays(
        rng.integers(0, 4, size=(4, 32)),               # (N, L) integer sequences
        rng.random((4, 1, 2)).astype("float32"),        # (N, output_bins, C) targets
        tracks=pd.DataFrame({"track_id": ["liver", "heart"], "strand": [".", "."]}),
        sequences=pd.DataFrame({"id": ["s0", "s1", "s2", "s3"]}),
        species="human",
        target_metadata={"target": {"kind": "continuous"}},
        track_roles={"strand": "strand"},
    )
    rexp.TrainingTask.list(data=data, config_dirs=["my_configs"])
    # [TrainingTask('peak_mse'), TrainingTask('mpra_regression'), TrainingTask('peak_regression'),
    #  TrainingTask('peak_regression_poisson')]
    ```

    Profile tasks fail `output_bins` (one bin, at least two needed) and
    `sequence_classification` fails `target_kind`. Data rules run for every selected species.

### Requirement keys

| Section | Key | Form | Passes when |
|---|---|---|---|
| `data` | `target_kind` | list of `counts`, `continuous`, `binary`, `categorical` | the kind declared for `targets[task.target_array]` is listed |
| `data` | `output_bins` | `1`, or `{min: 2}` | the target array has exactly, or at least, that many bins |
| `data` | `num_tracks` | `{min: 2}` | at least that many tracks are selected |
| `data` | `class_axis` | `tracks`, with `target_kind: [categorical]` | `class_order` equals the selected track IDs, in order |
| `model` | `output` | `scalar` or `profile` | the model's output geometry matches |
| `augment` | `reverse_complement` | `false`, `{stranded: false}` or `{stranded: [false, true]}` | `false` forbids it; a mapping allows it for the listed strandedness |

`augment` rules apply when a run selects augmentations; `list` does not check them.

!!! warning "Omitted is not the same as absent"
    A key left out of a section accepts any value: `model: {}` fits every model.
    A task with no `requires` at all is different. Its compatibility is unknown, so
    filtered lists exclude it:

    ```text
    TrainingTask('draft'): excluded
      UNKNOWN (undeclared) requires: the task declares no requirements, so its compatibility is unknown, not unconstrained; ...
    ```

!!! failure "Mistakes fail when the task is declared"
    The grammar is closed, so a typo is never ignored. Passing `requires=` replaces the
    preset's block:

    ```python
    rexp.TrainingTask(
        "lab/peak_mse",
        config_dirs=["my_configs"],
        requires={"data": {"target_knd": ["continuous"]}, "model": {}, "augment": {}},
    )
    # ValueError: task config 'lab/peak_mse': task.requires.data has unknown keys ['target_knd'];
    # valid keys are ['target_kind', 'output_bins', 'num_tracks', 'class_axis'].
    ```

    A missing section, `output_bins: 0`, or `class_axis` without
    `target_kind: [categorical]` fails the same way.

### Reading the outcome

| Outcome | Meaning | In a filtered list |
|---|---|---|
| `PASS` | the metadata satisfies the rule | kept when every rule passes |
| `FAIL` | a known mismatch | excluded |
| `UNKNOWN` | a fact is undeclared, such as a target kind never published, or known only after loading a checkpoint | excluded |

!!! note "What requirements do not check"
    Requirements read metadata only. Value checks, such as finite non-negative targets
    for Poisson losses or one-hot classification targets, run during training. Whether
    the model's tracks and bins match the data is checked when the two are bound. A
    listed task fits; it does not prove a run will succeed. The bundled tasks'
    requirements are in the [Python API contracts](../api/python-contracts.md#task-requirements).

## Multi-species training

Multi-species mode trains a shared encoder with species-specific output heads.
Create your own data config following the [multi-species data preparation guide](data-preparation/multi-species.md) and pass it via `hydra.searchpath`:

```bash
uv run python regrex/train.py \
    hydra.searchpath=[file:///path/to/my/configs] \
    data=my_multi_species \
    trainer.max_epochs=20 \
    name=multi_species_run
```

## Resume from checkpoint

```bash
uv run python regrex/train.py \
    data=single_species datamodule=profile \
    resume_from_checkpoint=/path/to/checkpoint.ckpt \
    name=resumed_run
```

### Stable checkpoints and auto-resume

Checkpoints are saved to a **stable directory** derived from config:

```text
hydraruns/<name>/<species>/checkpoints/
```

The experiment name determines the run directory — same name always maps to the
same directory, enabling seamless resume across restarts.

Checkpoints are stored at `hydraruns/<name>/checkpoints/` (resolved via
`${hydra:runtime.output_dir}/checkpoints` in the `ModelCheckpoint` callback).

`last.ckpt` is always kept (via `save_last: true` on the `ModelCheckpoint`
callback).  On the next launch, if `resume_from_checkpoint` is not explicitly
set, the training script automatically detects `last.ckpt` and resumes from it.
Optimizer and LR-scheduler state are included in Lightning checkpoints by
default, so learning rate schedules continue from where they left off.

### W&B run continuity

When training starts, the W&B run ID is written to
`hydraruns/<name>/wandb_run_id.txt`.  On resume, the same file is read and
the existing W&B run is continued (`resume="allow"`), keeping metrics and
logs in a single run across restarts.

## Multi-GPU training

Lightning automatically uses all available GPUs. To control GPU count:

```bash
uv run python regrex/train.py \
    data=single_species datamodule=profile \
    trainer.devices=2 \
    name=multi_gpu_run
```

## Outputs

One directory per experiment, fully managed by Hydra:

- `hydraruns/<name>/` — experiment directory (stable across restarts)
  - `checkpoints/` — checkpoint directory
    - `last.ckpt` — most recent checkpoint (used for auto-resume)
    - `<epoch>-<val_loss>.ckpt` — top-k epoch checkpoints
  - `wandb_run_id.txt` — persisted W&B run ID for continuity
  - `.hydra/` — Hydra config snapshot

## Callbacks

Default callbacks (the [training setup](#training-setup) and the
[prediction task](#prediction-task) select them):

| Callback | Purpose |
|----------|---------|
| `lr_monitor` | Logs learning rate to W&B |
| `checkpoint` | Saves best and last checkpoints |
| `early_stopping` | Stops training when validation loss plateaus |
| `correlation_heatmap` | Logs per-track correlation heatmaps |
| `visualize_tracks` | Plots predicted vs actual tracks |

Disable a callback by setting it to null:

```bash
uv run python regrex/train.py callbacks.early_stopping=null
```

## W&B logging

Metrics are logged with double-underscore grouping:

- `train__loss`, `val__loss`, `test__loss`
- `val__corr`, `test__corr` (mean Pearson correlation)
- `val__corr__<track_name>` (per-track correlation)

To disable W&B:

```bash
uv run python regrex/train.py logger=null
```
