# Sequence generation

!!! tip "TL;DR"
    ```bash
    uv run python enhancerdesigner/generate.py \
        generator=ledidi_example \
        model=enformer_pretrained \
        loss@generator.ledidi_params.output_loss=poisson \
        name=my_design
    ```

## How generation works

Generation uses [Ledidi](https://github.com/jmschrei/ledidi) to optimize DNA sequences.

The workflow:

1. A **sequence provider** generates an initial sequence (random, from file, or from a genomic region)
2. The sequence is padded to the model's input length (e.g., 196,608 bp for Enformer)
3. Ledidi iteratively modifies the design region to push the model's predictions toward target values
4. Optimized sequences and history are saved

```console
Sequence Provider → Padding → Oracle (Model) → Ledidi Optimization → Designed Sequences
```

## Basic usage

Design a 256 bp sequence that maximizes DNASE in HepG2 and minimizes it in HCT116:

```bash
uv run python enhancerdesigner/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson \
    name=hepg2_high_hct116_low
```

## Single-model vs multi-model generation

### Single-model (default)

Use top-level `model=...` and any generator config without embedded `models`.

```bash
uv run python enhancerdesigner/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson \
    name=single_model_generation
```

### Multi-model

Create a generator config that defines `generator.models` with multiple model entries.
In this mode, top-level `model=...` is ignored. Use `hydra.searchpath` to load your custom configs:

```bash
uv run python enhancerdesigner/generate.py \
    hydra.searchpath=[file:///path/to/my/configs] \
    generator=my_multi_model_generator \
    data=generate/fasta \
    data.file_path=/path/to/sequence.fa \
    loss@generator.ledidi_params.output_loss=mse \
    name=multi_model_generation
```

A multi-model generator config must define a `models` list and a matching `target_configs` list:

```yaml
# my_multi_model_generator.yaml
_target_: enhancerdesigner.generating.generator.LedidiGenerator
models:
  - _target_: enhancerdesigner.models.enformer.EnformerWrapper.from_pretrained
    model_name: EleutherAI/enformer-official-rough
    targets_dir: null
    input_length: 196608
    bin_size: 128
    output_bins: 896
  - _target_: enhancerdesigner.models.borzoi.BorzoiWrapper.from_pretrained
    model_name: johahi/borzoi-replicate-0
    targets_dir: null
    input_length: 524288
    bin_size: 32
    output_bins: 16384
target_configs:
  - track_targets:
      "DNASE_HepG2__ENCFF577SOF": 4.0
    sparsity_mode: "ignore"
    fuzzy_match: false
    species: "human"
    reduce: "mean"
    padding_mode: "random"
  - track_targets:
      "DNASE_HepG2__ENCFF577SOF": 4.0
    sparsity_mode: "ignore"
    fuzzy_match: false
    species: "human"
    reduce: "mean"
    padding_mode: "random"
ledidi_params:
  input_loss: ???
  output_loss: ???
  # ... (same structure as ledidi_example.yaml)
```

For single-model configs, see `conf/generator/ledidi_example.yaml`.

## Target tracks

The example config (`conf/generator/ledidi_example.yaml`) targets two DNASE tracks. You can design for any of Enformer's 5,313 human output tracks:

```bash
uv run python enhancerdesigner/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson \
    "++generator.target_configs.track_targets={DNASE\:K562__ENCFF413AHU: 4.0, DNASE\:GM12878__ENCFF915DFR: 0.0}" \
    name=k562_high_gm12878_low
```

Target values are the desired model predictions for each track. Tracks not listed are ignored (`sparsity_mode: ignore`).

## Key parameters

### Ledidi optimization

| Parameter | Description | Default |
|-----------|-------------|---------|
| `generator.ledidi_params.max_iter` | Max optimization steps | `2000` |
| `generator.ledidi_params.lr` | Learning rate | `0.1` |
| `generator.ledidi_params.n_samples` | Sequences sampled per repeat | `10` |
| `generator.ledidi_params.batch_size` | Batch size | `4` |
| `generator.ledidi_params.early_stopping_iter` | Stop if no improvement for N steps | `500` |
| `generator.ledidi_params.min_improvement` | Minimum loss improvement threshold | `1e-4` |

### Target configuration

| Parameter | Description | Default |
|-----------|-------------|---------|
| `generator.target_configs.track_targets` | Dict of track name → target value | *(config-dependent)* |
| `generator.target_configs.reduce` | How to reduce across output bins | `mean` |
| `generator.target_configs.padding_mode` | Padding for short sequences | `random` |
| `generator.target_configs.sparsity_mode` | How to handle unlisted tracks | `ignore` |

## Sequence providers

Control the starting sequence with the `data` config group:

| Config | Description |
|--------|-------------|
| `data=generate/random` | Random DNA sequence (default) |
| `data=generate/fasta` | Load from a FASTA file |
| `data=generate/region`| Extract from reference genome + BED coordinates |

Sequence providers are defined in `enhancerdesigner.data.sequences`. See the [Data API reference](../api/data.md) for details.

### Sequence from a fasta file

```bash
uv run python enhancerdesigner/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    data=generate/fasta \
    data.file_path=/path/to/sequence.fa \
    loss@generator.ledidi_params.output_loss=poisson \
    "++generator.target_configs.track_targets={DNASE\:K562__ENCFF413AHU: 4.0, DNASE\:GM12878__ENCFF915DFR: 0.0}" \
    name=k562_high_gm12878_low
```

## Using a custom model

### From a training checkpoint

```bash
uv run python enhancerdesigner/generate.py \
    generator=ledidi_example \
    model=enformer_from_checkpoint \
    model.checkpoint_path=/path/to/checkpoint.ckpt \
    loss@generator.ledidi_params.output_loss=poisson \
    name=custom_model_generation
```

### Pretrained Enformer (default)

```bash
uv run python enhancerdesigner/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson \
    name=pretrained_generation
```

## Outputs

Results are saved to `hydraruns/<name>/generated_sequences/`:

- Designed sequences (FASTA format)
- Optimization history (loss curves, sequence stats)
- W&B logs (if logger is configured)

### Parsing results

Use `parse_design_fasta` to load designed sequences into a DataFrame for analysis:

```python
from enhancerdesigner.utils.generation_output_utils import parse_design_fasta

df = parse_design_fasta("hydraruns/my_design/generated_sequences/sequences.fasta")
df[["design_id", "edits", "designed_sequence"]].head()
```

Each row is one designed sequence. Optimized predictions are flattened into `opt_<track>` columns by default:

```python
# Per-track optimized predictions
df[["design_id", "opt_DNASE:K562__ENCFF413AHU", "opt_DNASE:GM12878__ENCFF915DFR"]]

# Expand all oracle predictions into pred_0, pred_1, … columns
df_full = parse_design_fasta(
    "hydraruns/my_design/generated_sequences/sequences.fasta",
    expand_all_predictions=True,
)
```

See the `parse_design_fasta` [API reference](../api/utils.md) for all options.

## Architecture details

The generation pipeline uses these components:

- **`LedidiGenerator`** — orchestrates the workflow: sequence provider → oracle → Ledidi → results
- **`DesignOracle`** — wraps any `BaseModel` and delegates to `model.predict_on_design()` for padding + inference
- **`LedidiWithCallback`** — extends Ledidi with callback support and configurable early stopping
- **`LoggingWrapper`** — optional wrapper for real-time W&B logging during optimization

All are defined in `enhancerdesigner.generating.generator`.
