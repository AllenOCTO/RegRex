# Quick start

!!! tip "TL;DR"
    Start with the [Python API](#python-api-from-dna-to-a-plot): list models, load a real
    sequence, and plot pretrained predictions. Use the [configuration system](#configuration-system)
    below when you are ready to run reproducible CLI workflows.

!!! warning "Beta status"
    The project is in active development and may introduce breaking changes between versions.
    Pin a commit or release for long-running analyses.

<div class="regrex-guide-intro" markdown="1">

<div markdown="1">

[Install RegRex](installation.md), then try the Python example below or choose a
[real-data tutorial](../index.md#try-regrex). Prediction needs no training run
or W&B login; [set up W&B](installation.md#experiment-tracking-with-wb) when you train.

</div>

<figure class="regrex-pose" markdown="1">

![Professor Rex holds a pointer and opens his other hand in a welcoming gesture](../assets/rex-guide-matched.png){ width="1254" height="1254" loading="lazy" }

<figcaption>Discover a model, make a prediction, then explore.</figcaption>
</figure>

</div>

## Python API: from DNA to a plot

### List available pretrained models

```python
--8<-- "tutorials/start_here/api_quick_start.py:discovery"
```

This returns a dictionary of **checkpoint names and descriptions**, without downloading
weights. For example, `enformer-pretrained` selects public pretrained Enformer weights.
Some listed models require access to private weights. Architecture configurations for
training from scratch are listed [below](#available-models).

### Load two real sequences

**Try it yourself!** This example predicts CAGE activity around two human promoters,
**HBE1** and **ACTB**, for **K562** and **HepG2**. It uses a CUDA GPU when one is available and the CPU otherwise, downloads
pretrained weights on first use, and caches a checksum-verified hg38 sequence file under 1 MB.
The [input bundle](https://regrex-data.s3.amazonaws.com/tutorial/attribution/v2/README.md)
records sources and licences. No training or W&B setup is required.

```python
--8<-- "tutorials/start_here/api_quick_start.py:inputs"
```

### Predict and plot

With the imports and input above, this is the path from checkpoint to figure:

```python
--8<-- "tutorials/start_here/api_quick_start.py:prediction"
```

`load_model` returns an evaluation-mode model. `SequenceData` handles DNA encoding
and device placement; `inference_mode` avoids storing gradients. Select Enformer's
`human` head, then its K562 and HepG2 CAGE tracks by their FANTOM5 library identifiers
`CNhs11250` and `CNhs12328` (tracks 4828 and 5109). The [runnable notebook](../generated/tutorials/api_quick_start.ipynb)
checks those identities, the output shape and the expected cell-type pattern at each promoter.

![Two stacked tracks showing pretrained Enformer CAGE predictions for K562 and HepG2 across the HBE1 window, with a shared vertical scale](../assets/quick-start-hbe1.png)

*HBE1: predictions from the example above, not experimental measurements. Each output bin
spans 128 bp; the 896 bins cover the central 114,688 bp of the input, so the TSS is at
the centre. The x-axis is a bin index, not a genomic coordinate. The low HepG2 row is the
expected result: HBE1 encodes embryonic ε-globin, which K562 transcribes and HepG2 does
not. This window overlaps Enformer's training regions.*

![Two stacked tracks showing pretrained Enformer CAGE predictions for K562 and HepG2 across the ACTB window, both peaking at the centre](../assets/quick-start-actb.png)

*ACTB: the same two tracks for a housekeeping promoter. β-actin is expressed in both cell
lines and the model predicts a strong peak at the TSS in each. This window overlaps
Enformer's validation regions. Together, the two figures demonstrate the API, not
held-out performance.*

To explain individual bases or switch to the **ALB** promoter, continue to the
[promoter-attribution tutorial](../generated/tutorials/gradient_attribution.ipynb).
See the [model-loading reference](../api/models.md#discover-and-load-pretrained-models)
for checkpoint options and the [plotting reference](../api/plotting.md) for other figures.

## Configuration system

RegRex uses [Hydra](https://hydra.cc/) for configuration. Each entry point has a default config:

| Entry point | Default config | Purpose |
|-------------|---------------|---------|
| `regrex-train` | `conf/config_train.yaml` | Train from scratch |
| `regrex-train --config-name config_finetune` | `conf/config_finetune.yaml` | Finetune pretrained models |
| `regrex-inference` | `conf/config_inference.yaml` | Extract embeddings |
| `regrex-interpret` | `conf/config_interpret.yaml` | Run contributions and other interpretation methods |
| `regrex-generate` | `conf/config_generate.yaml` | Generate sequences |
| `regrex-evaluate` | `conf/config_evaluate.yaml` | Benchmark models from an evaluation manifest |
| `regrex-variant-effects` | `conf/config_variant_effects.yaml` | Score variant effects |

Override any parameter on the command line:

```bash
uv run regrex-train \
    data=demo/single_species datamodule=demo/default \
    trainer.max_epochs=5 \
    learning_rate=1e-4 \
    name=my_experiment
```

### Config groups

Switch entire config sections using group overrides. The lines below are override
fragments, not standalone commands: append them to a complete command such as the
one above, which already sets `name`, `data`, and `datamodule`. A later override of
the same group replaces the earlier one.

```text
# Switch model architecture. DilatedCNN predicts one output bin, so it also needs the
# scalar task and a scalar dataset (the bundled scalar toy store; see the training guide).
model=dilated_cnn task=peak_regression_poisson data=demo/single_species_scalar_output

# Switch dataset
data=demo/single_species datamodule=demo/default

# Switch scheduler
scheduler=linear_warmup_linear_decay
```

The scalar toy store ships with the repository; see
[DilatedCNN training](../guides/training.md#dilatedcnn).
Available configs are in subdirectories of `conf/` (e.g., `conf/model/`, `conf/data/`, `conf/scheduler/`).

### Using your own config directory

The `conf/` directory in this repo contains only example and generic configs.
For your experiments, maintain your own config directory and point Hydra to it:

```bash
uv run regrex-train \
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
| Pretrained Borzoi | `model=borzoi_pretrained` | 524,288 bp | 6,144 bins × 7,611 (human) tracks; replicate 0 has no trained mouse head |
| AlphaGenome | `model=alphagenome` | 1,048,576 bp | 8,192 bins × the tracks of one organism and one modality (`organism_index: 0`, human; `primary_modality: atac` by default), not all 5,930 human tracks at once |

!!! info "Model names cheat sheet"
    The same model appears under three naming forms. Use the form that matches where you type it:

    | Where | Form | Examples |
    |-------|------|----------|
    | `load_model()` / `Model.from_checkpoint()` | Zoo alias | `enformer-pretrained`, `borzoi-pretrained`, `alphagenome-pretrained`, `BG-human-dilatedCNN` |
    | Hydra `model=` | Model preset | `enformer_pretrained`, `borzoi_pretrained`, `alphagenome`, `dilated_cnn` |
    | Hydra `checkpoint@finetuning.pretrained_model=` (finetuning configs) | Checkpoint descriptor | `enformer_official`, `borzoi_replicate_0`, `alphagenome_all_folds` |

## First runs by task

### 1) Training

```bash
uv run regrex-train \
    data=demo/single_species datamodule=demo/default \
    trainer.max_epochs=5 \
    name=quick_train
```

### 2) Inference

```bash
uv run regrex-inference \
    model=enformer_pretrained \
    data.file_path=/path/to/sequences.tsv \
    data.sequence_column=sequence \
    method=embeddings \
    name=quick_inference
```

### 3) Generation (single model)

```bash
uv run regrex-generate \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.method_params.output_loss=poisson \
    name=quick_generation
```

### 4) Generation (multi-model)

Multi-model generation uses multiple oracle models simultaneously.
An included example uses two DilatedCNN models from HuggingFace Hub:

```bash
uv run regrex-generate \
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
