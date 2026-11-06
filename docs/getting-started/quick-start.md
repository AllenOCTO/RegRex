# Quick start

!!! tip "TL;DR"
    Everything runs via Hydra CLI. Configs live in `conf/`. Override any parameter on the command line.

!!! warning "Beta status"
    The project is in active development and may introduce breaking changes between versions.
    Pin a commit or release for long-running analyses.

<div class="regrex-guide-intro" markdown="1">

<div markdown="1">

Choose a [real-data tutorial](../index.md#try-it-yourself) and follow its data
and compute prerequisites. [Set up W&B](installation.md#experiment-tracking-with-wb),
then use this configuration reference to adapt the workflow to your own run.

</div>

<figure class="regrex-pose" markdown="1">

![Professor Rex holds a pointer and opens his other hand in a welcoming gesture](../assets/rex-guide-matched.png){ width="1254" height="1254" loading="lazy" }

<figcaption>Choose a tutorial, then configure your run.</figcaption>
</figure>

</div>

## Configuration system

RegRex uses [Hydra](https://hydra.cc/) for configuration. Each entry point has a default config:

| Entry point | Default config | Purpose |
|-------------|---------------|---------|
| `regrex/train.py` | `conf/config_train.yaml` | Train from scratch |
| `regrex/train.py --config-name config_finetune` | `conf/config_finetune.yaml` | Finetune pretrained models |
| `regrex/inference.py` | `conf/config_inference.yaml` | Extract embeddings |
| `regrex/interpret.py` | `conf/config_interpret.yaml` | Run contributions and other interpretation methods |
| `regrex/generate.py` | `conf/config_generate.yaml` | Generate sequences |

Override any parameter on the command line:

```bash
uv run python regrex/train.py \
    data=demo/single_species datamodule=demo/default \
    trainer.max_epochs=5 \
    learning_rate=1e-4 \
    name=my_experiment
```

### Config groups

Switch entire config sections using group overrides:

```bash
# Switch model architecture
uv run python regrex/train.py model=dilated_cnn

# Switch dataset
uv run python regrex/train.py data=demo/single_species datamodule=demo/default

# Switch scheduler
uv run python regrex/train.py scheduler=linear_warmup_linear_decay
```

Available configs are in subdirectories of `conf/` (e.g., `conf/model/`, `conf/data/`, `conf/scheduler/`).

### Using your own config directory

The `conf/` directory in this repo contains only example and generic configs.
For your experiments, maintain your own config directory and point Hydra to it:

```bash
uv run python regrex/train.py \
    hydra.searchpath=[file:///path/to/my/configs] \
    data=my_dataset \
    model=my_model \
    name=my_experiment
```

This allows you to version-control experiment configs separately from the codebase.

### Run directories

Output directory pattern depends on the entry point:

- `train.py` (incl. `--config-name config_finetune`): `hydraruns/<name>/`
- `inference.py`, `interpret.py` and `generate.py`: `hydraruns/<name>/<date>/<time>/`

## Available models

| Model | Config | Input length | Output |
|-------|--------|-------------|--------|
| Enformer | `model=enformer` | 196,608 bp | 896 bins × N tracks |
| DilatedCNN | `model=dilated_cnn` | 2,114 bp | 1 bin × N tracks |
| Pretrained Enformer | `model=enformer_pretrained` | 196,608 bp | 896 bins × 5,313 tracks |
| Borzoi | `model=borzoi` | 524,288 bp | 6,144 bins × N tracks |
| Pretrained Borzoi | `model=borzoi_pretrained` | 524,288 bp | 6,144 bins × 7,611 (human) / 2,608 (mouse) tracks |
| AlphaGenome | `model=alphagenome` | 1,048,576 bp | 8,192 bins × 5,930 (human) / 1,128 (mouse) tracks |

## First runs by task

### 1) Training

```bash
uv run python regrex/train.py \
    data=demo/single_species datamodule=demo/default \
    trainer.max_epochs=5 \
    name=quick_train
```

### 2) Inference

```bash
uv run python regrex/inference.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    data.sequence_column=sequence \
    method=embeddings \
    name=quick_inference
```

### 3) Generation (single model)

```bash
uv run python regrex/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.method_params.output_loss=poisson \
    name=quick_generation
```

### 4) Generation (multi-model)

Multi-model generation uses multiple oracle models simultaneously.
An included example uses two DilatedCNN models from HuggingFace Hub:

```bash
uv run python regrex/generate.py \
    generator=ledidi_multi_model_example \
    loss@generator.method_params.input_loss=l1 \
    loss@generator.method_params.output_loss=poisson \
    name=quick_multi_model_generation
```

See the [generation guide](../guides/generation.md#multi-model) for how to create your own multi-model configs.

## Next steps

- [Training guide](../guides/training.md) — full training walkthrough
- [Inference guide](../guides/inference.md) — load models and make predictions
- [Generation guide](../guides/generation.md) — design sequences with Ledidi
- [Adding a model](../contributing/development.md#adding-a-new-model) — implement and register a new architecture
