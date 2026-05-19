# Quick start

!!! tip "TL;DR"
    Everything runs via Hydra CLI. Configs live in `conf/`. Override any parameter on the command line.

!!! warning "Beta status"
    The project is in active development and may introduce breaking changes between versions.
    Pin a commit or release for long-running analyses.

## Configuration system

Enhancer Designer uses [Hydra](https://hydra.cc/) for configuration. Each entry point has a default config:

| Entry point | Default config | Purpose |
|-------------|---------------|---------|
| `enhancerdesigner/train.py` | `conf/config_train.yaml` | Train from scratch |
| `enhancerdesigner/finetune.py` | `conf/config_finetune.yaml` | Finetune pretrained models |
| `enhancerdesigner/inference.py` | `conf/config_inference.yaml` | Run embeddings/contributions on tabular sequences |
| `enhancerdesigner/generate.py` | `conf/config_generate.yaml` | Generate sequences |

Override any parameter on the command line:

```bash
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    trainer.max_epochs=5 \
    learning_rate=1e-4 \
    name=my_experiment
```

### Config groups

Switch entire config sections using group overrides:

```bash
# Switch model architecture
uv run python enhancerdesigner/train.py model=dilated_cnn

# Switch dataset
uv run python enhancerdesigner/train.py data=multi_species

# Switch scheduler
uv run python enhancerdesigner/train.py scheduler=linear_warmup_linear_decay
```

Available configs are in subdirectories of `conf/` (e.g., `conf/model/`, `conf/data/`, `conf/scheduler/`).

### Run directories

Output directory pattern depends on the entry point:

- `train.py` and `finetune.py`: `hydraruns/<name>/<species>/<timestamp>/`
- `inference.py` and `generate.py`: `hydraruns/<name>/<date>/<time>/`

## Available models

| Model | Config | Input length | Output |
|-------|--------|-------------|--------|
| Enformer | `model=enformer` | 196,608 bp | 896 bins × N tracks |
| DilatedCNN | `model=dilated_cnn` | 2,114 bp | 1 bin × N tracks |
| Pretrained Enformer | `model=enformer_pretrained` | 196,608 bp | 896 bins × 5,313 tracks |
| Borzoi | `model=borzoi` | 524,288 bp | 16,384 bins × N tracks |
| Pretrained Borzoi | `model=borzoi_pretrained` | 524,288 bp | 16,384 bins × 7,611 (human) / 2,609 (mouse) tracks |
| AlphaGenome | `model=alphagenome` | 1,048,576 bp | 8,192 bins × 5,930 (human) / 1,128 (mouse) tracks |

## First runs by task

### 1) Training

```bash
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    trainer.max_epochs=5 \
    name=quick_train
```

### 2) Inference

```bash
uv run python enhancerdesigner/inference.py \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    data.sequence_column=sequence \
    tasks=[embeddings] \
    name=quick_inference
```

### 3) Generation (single model)

```bash
uv run python enhancerdesigner/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson \
    name=quick_generation
```

### 4) Generation (multi-model)

```bash
uv run python enhancerdesigner/generate.py \
    generator=ledidi_brain_multi-model \
    data=generate/fasta \
    data.file_path=/path/to/sequence.fa \
    name=quick_multi_model_generation
```

In multi-model generation, model definitions are embedded under `generator.models`, so the top-level `model=...` override is not used.

## Next steps

- [Training guide](../guides/training.md) — full training walkthrough
- [Inference guide](../guides/inference.md) — load models and make predictions
- [Generation guide](../guides/generation.md) — design sequences with Ledidi
- [Adding a model](../contributing/development.md#adding-a-new-model) — implement and register a new architecture
