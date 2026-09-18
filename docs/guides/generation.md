# Sequence generation

!!! tip "TL;DR"
    ```bash
    uv run python regrex/generate.py \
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
uv run python regrex/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson \
    name=hepg2_high_hct116_low
```

## Python experiments

Use `GenerationExperiment.from_inputs()` with an already-loaded oracle model and a
sequence provider. No model loading, sequence sampling, device moves, or output creation
happens until `run()`:

```python
from regrex.data.sequences import RandomSequenceProvider
from regrex.experiments.generation import GenerationExperiment

provider = RandomSequenceProvider(length=256, random_state=42)
experiment = GenerationExperiment.from_inputs(
    model=model,
    sequence_provider=provider,
    target_configs={"tracks": [0], "signals": [2.0], "species": "human"},
    ledidi_params={"max_iter": 100, "batch_size": 4},
    output="runs/my_design",
)
preview = experiment.preview()
result = experiment.run()
designed = result["designed_sequences"]
```

For multiple oracles, pass `models=[model_a, model_b]` instead of `model`. A single
target mapping is shared across models; a list must contain one mapping per model.
Settings remain editable through `experiment.config`. This constructor uses Ledidi's
defaults for omitted optimizer settings and does not enable W&B logging. Use
`from_config()` for the bundled Hydra presets and configured logging.

An explicit `device` overrides `ledidi_params.device`; when both are omitted, the first
model's current device is recorded and used for all oracles at run time. `device="auto"`
selects CUDA when available, otherwise CPU. The `seed` argument is recorded in provenance;
live providers retain their own random-state settings.

Sequence artifacts are written under `output/generated_sequences`, with `provenance.json`
in `output`. `GenerationResult` preserves the raw generator result plus config, identity,
and artifact metadata. The result type and shared `run_generation` function now live in
`regrex.experiments.generation`; the former `regrex.generating.results` and
`regrex.generating.runner` modules have been removed.

Live models and providers are not embedded in saved YAML, and `preview()` flags them as
non-serializable. Reinject them when reloading:

```python
from omegaconf import OmegaConf

experiment.save_config("runs/my_design.yaml")
reloaded = GenerationExperiment(
    OmegaConf.load("runs/my_design.yaml"),
    model=model,
    sequence_provider=provider,
)
```

## Single-model vs multi-model generation

### Single-model (default)

Use top-level `model=...` and any generator config without embedded `models`.

```bash
uv run python regrex/generate.py \
    generator=ledidi_example \
    model=enformer_pretrained \
    loss@generator.ledidi_params.output_loss=poisson \
    name=single_model_generation
```

### Multi-model

Multi-model generation uses multiple oracle models simultaneously. An included example
uses two DilatedCNN models (human and macaque Basal Ganglia) from HuggingFace Hub:

```bash
uv run python regrex/generate.py \
    generator=ledidi_multi_model_example \
    loss@generator.ledidi_params.input_loss=l1 \
    loss@generator.ledidi_params.output_loss=poisson \
    name=multi_model_generation
```

In this mode, top-level `model=...` is ignored — models are defined in the generator config
under `models:`. See `conf/generator/ledidi_multi_model_example.yaml` for the full structure.

To create your own multi-model config, define a `models` list and a matching `target_configs` list
(one entry per model). Models can be loaded from HuggingFace Hub via `load_model`, or instantiated
directly from architecture-specific classes. For custom configs, use `hydra.searchpath`:

```bash
uv run python regrex/generate.py \
    hydra.searchpath=[file:///path/to/my/configs] \
    generator=my_multi_model_generator \
    loss@generator.ledidi_params.output_loss=mse \
    name=custom_multi_model
```

For single-model configs, see `conf/generator/ledidi_example.yaml`.

## Target tracks

The example config (`conf/generator/ledidi_example.yaml`) targets two DNASE tracks. You can design for any of Enformer's 5,313 human output tracks:

```bash
uv run python regrex/generate.py \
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
| `generator.ledidi_params.trajectory_interval` | Capture sampled pre-update states every N steps; iteration 1 is always included | `null` (off) |
| `generator.hard_edit_budget_fraction` | Strict cumulative edit cap relative to the natural input sequence | `null` (unbound) |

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

Sequence providers are defined in `regrex.data.sequences`. See the [Data API reference](../api/data.md) for details.

### Sequence from a fasta file

```bash
uv run python regrex/generate.py \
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
uv run python regrex/generate.py \
    generator=ledidi_example \
    model=enformer_from_checkpoint \
    model.checkpoint_path=/path/to/checkpoint.ckpt \
    loss@generator.ledidi_params.output_loss=poisson \
    name=custom_model_generation
```

### Pretrained Enformer (default)

```bash
uv run python regrex/generate.py \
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

## Normalized output/edit balance

Composite objectives already produce dimensionless output losses. To balance
those against edit pressure without a running or path-dependent scale, enable:

```bash
generation_objective@generator.generation_objective=composite_specificity \
loss_balance@generator.loss_balance=normalized \
generator.loss_balance.output_weight=0.9 \
generator.loss_balance.edit_budget_fraction=0.1
```

The total loss is `output_weight * output_loss + (1 - output_weight) *
(edit_fraction / edit_budget_fraction)`. For example, 5% edits use 0.5 of a
10% edit budget. The budget is a normalization scale, not a hard constraint;
a separate edit cap is required to guarantee a maximum. Fractions use the full
design length; positions frozen by `input_mask` remain in the denominator.
Scales are fixed for the stage, and trajectory capture remains off unless explicitly
enabled.
Normalized mode uses a differentiable summed-L1 edit-count proxy; the
configured `input_loss` remains reserved for canonical mode. Omitting
`loss_balance` preserves Ledidi's configured `input_loss`, `output_loss`, and
`l` equation exactly.

Set `generator.hard_edit_budget_fraction=0.1` to guarantee that returned
candidates change at most 10% of positions. The integer allowance is
`floor(fraction * sequence_length)`. This hard filter is independent of the
soft `loss_balance.edit_budget_fraction`; generation raises a clear error when
none of the sampled candidates satisfy the cap.

## Manual multi-stage design

A later stage can start from a previous result while retaining the natural
sequence as the persistent edit and budget reference. Keep `data` pointed at
the original sequence A and supply the stage-1 result B through the optional
initialization provider:

```bash
uv run python regrex/generate.py \
    data=generate/fasta \
    data.file_path=/path/to/original_A.fa \
    data@generator.initialization_sequence_provider=generate/fasta \
    generator.initialization_sequence_provider.file_path=/runs/stage1/generated_sequences/designed_sequence_rank1.txt \
    generator.initialization_sequence_provider.file_format=txt \
    generation_objective@generator.generation_objective=composite_specificity \
    generator.generation_objective.components.0.weight=0.2 \
    generator.generation_objective.components.2.weight=1.0 \
    loss_balance@generator.loss_balance=normalized \
    generator.loss_balance.edit_budget_fraction=0.1 \
    generator.hard_edit_budget_fraction=0.1
```

The objective baseline and its frozen scales are prepared from B. Ledidi also
initializes from B, while differentiable edit pressure, trajectory edit counts,
final ranking, and the hard cap remain cumulative from A. Change objective
components or weights between runs to implement stages such as “increase on
signal, then quiet off signal.” This is deliberate manual chaining rather than
a built-in stage scheduler.

Set `generator.ledidi_params.trajectory_interval=N` to also write compressed
`optimization_trajectory*.npz` archives. Each captured pre-update state includes
all sampled sequence indices, nucleotide probabilities, Ledidi weights, edit
counts, input/output/total losses, and named component losses when the configured
output loss exposes `component_per_sequence_losses()`. Trajectory capture requires
losses that can be decomposed per sampled sequence: the output loss must either
expose `per_sequence_loss()` and declare whether its scalar `forward` uses
`reduction: mean` or `sum`, or use `reduction: mean`/`sum` directly; the input
loss must likewise use `reduction: mean`/`sum`.
Iteration 1 is retained, then iterations divisible by
`N`; `null` keeps trajectory capture off.

### Parsing results

Use `parse_design_fasta` to load designed sequences into a DataFrame for analysis:

```python
from regrex.utils.generation_output_utils import parse_design_fasta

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

All are defined in `regrex.generating.generator`.
