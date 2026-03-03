# Quick start

!!! tldr
    Everything runs via Hydra CLI. Configs live in `conf/`. Override any parameter on the command line.

## Configuration system

Enhancer Designer uses [Hydra](https://hydra.cc/) for configuration. Each entry point has a default config:

| Entry point | Default config | Purpose |
|-------------|---------------|---------|
| `enhancerdesigner/train.py` | `conf/config_train.yaml` | Train from scratch |
| `enhancerdesigner/finetune.py` | `conf/config_finetune.yaml` | Finetune pretrained models |
| `enhancerdesigner/generate.py` | `conf/config_generate.yaml` | Generate sequences |

Override any parameter on the command line:

```bash
uv run python enhancerdesigner/train.py \
    data=single_species_toy \
    trainer.max_epochs=5 \
    learning_rate=3e-4 \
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

All outputs are saved under `hydraruns/<name>/<species>/<timestamp>/`, including checkpoints, logs, and the resolved config.

## Available models

| Model | Config | Input length | Output |
|-------|--------|-------------|--------|
| Enformer | `model=enformer` | 196,608 bp | 896 bins × N tracks |
| DilatedCNN | `model=dilated_cnn` | 2,114 bp | 1 bin × N tracks |
| Pretrained Enformer | `model=enformer_pretrained` | 196,608 bp | 896 bins × 5,313 tracks |

## Next steps

- [Training guide](../guides/training.md) — full training walkthrough
- [Inference guide](../guides/inference.md) — load models and make predictions
- [Generation guide](../guides/generation.md) — design sequences with Ledidi
