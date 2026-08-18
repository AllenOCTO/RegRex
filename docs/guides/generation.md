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

## Model-derived and multi-target objectives

Use `target_names` when the model should define the starting scale instead of
supplying raw target values. This mode requires a generation-specific objective.
Use `sparsity_mode: ignore` when only selected tracks participate:

```yaml
target_configs:
  target_names:
    - target_A
    - target_B
  sparsity_mode: ignore
  fuzzy_match: false
  species: mouse
  reduce: mean
```

Available objective presets are:

| Preset | Behavior |
|---|---|
| `maximize_mean` | Maximize mean log-signal gain across selected targets |
| `maximize_smoothmax` | Emphasize the target with the weakest gain |
| `maximize_cvar` | Emphasize the worst configured fraction of targets |
| `relative_cvar` | Derive goals from baseline predictions and emphasize the worst targets |
| `fixed_threshold_mean` | Use configured target values with scale-normalized one-sided loss |

Select a preset at the same package used by the generator output loss:

```bash
uv run python -m regrex.generate \
    generator=my_generator \
    generation_objective@generator.ledidi_params.output_loss=maximize_cvar
```

`maximize` objectives require no target values. `relative` objectives derive each
goal from the original sequence prediction using `relative_change`; for example,
`1.0` requests an increase equal to that target's baseline scale.

### Weighted target specificity

The `composite_specificity` preset exposes three independently weighted,
dimensionless components:

- `all_targets_on_weight`: penalizes the weakest selected target until every
  selected target reaches its baseline-relative activation goal.
- `target_strength_weight`: continues maximizing mean selected-target log-signal.
- `off_targets_off_weight`: penalizes unselected tracks above an allowed fraction
  of their original log-signal.

Use `sparsity_mode: zero` so the oracle exposes all model outputs. The configured
`target_names` identify the on-target group; the remaining outputs form the
off-target group. The zero placeholder values are not used as raw targets.

```yaml
target_configs:
  target_names:
    - target_A
    - target_B
  sparsity_mode: zero

ledidi_params:
  output_loss:
    _target_: regrex.generating.objectives.CompositeTargetObjective
    all_targets_on_weight: 2.0
    target_strength_weight: 1.0
    off_targets_off_weight: 0.5
    on_relative_change: 1.0
    off_target_max_fraction: 0.1
```

The weights are directly sweepable through Hydra. At the original sequence, the
two threshold components are approximately one when their goals are unmet, while
the strength gain is zero. `candidate_scores.tsv` includes each unweighted
component so a run can be rescored and its trade-offs inspected.

### Absolute bound and separation objective

Use `absolute_bounds` when the scientific requirements are absolute signal
thresholds rather than baseline-relative changes. Selected lower bounds use the
existing `track_targets` mapping, and `sparsity_mode: zero` exposes every model
track so all nonselected outputs can receive upper bounds.

```yaml
target_configs:
  track_targets:
    target_A: 10.0
    target_B: 8.0
  sparsity_mode: zero

ledidi_params:
  output_loss:
    _target_: regrex.generating.objectives.AbsoluteBoundsObjective
    off_target_bounds_path: /path/to/off_target_bounds.yaml
    on_target_bounds_weight: 1.0
    off_target_bounds_weight: 1.0
    min_gap_weight: 0.5
    required_gap: 2.0
    on_target_aggregation: smoothmax
    off_target_aggregation: cvar
    temperature: 0.1
    gap_temperature: 0.1
    tail_fraction: 0.25
```

Upper-bound artifacts are plain, reviewable files keyed by exact model track
name. YAML and JSON use a direct mapping:

```yaml
track_C: 1.5
track_D: 0.75
```

TSV uses `track_name` and `upper_bound` columns:

```text
track_name upper_bound
track_C 1.5
track_D 0.75
```

Every nonselected oracle output must be present. Missing tracks, unknown names,
duplicate TSV rows, and non-finite values fail before optimization. Bound losses
are one-sided absolute hinges: signal above a selected lower bound receives no
continuing reward, and signal below an off-target upper bound receives no
penalty. Mean, CVaR, max, and smooth-max reductions are independently
configurable for the two groups, and a zero component weight removes that term
from the optimization loss.

When `required_gap` is configured, the optional third component enforces
`min(selected predictions) - max(off-target predictions) >= required_gap`.
Optimization uses differentiable smooth min/max values; candidate reports store
the exact hard minimum gap. `candidate_scores.tsv` also stores all oracle
predictions, typed lower/upper bounds, per-track hinge violations, edit metrics,
and unweighted component losses. This objective is distinct from
`TargetObjective(normalization="target_gap")` and evaluation-time `min_gap`
plots; neither is a generation separation loss.

Select the preset with an explicit artifact path:

```bash
uv run python -m regrex.generate \
    generator=my_generator \
    generation_objective@generator.ledidi_params.output_loss=absolute_bounds \
    generator.ledidi_params.output_loss.off_target_bounds_path=/path/to/off_target_bounds.tsv
```

### Fractional edit budgets

Edit penalties can use absolute counts, fractions of design length, or only the
fraction exceeding a configured budget:

```yaml
ledidi_params:
  edit_penalty_mode: budget_fraction
  edit_budget_fraction: 0.05
  l: 10.0
```

The fractional budget makes experiments comparable across design lengths.
`budget_fraction` leaves edits below the budget unpenalized; `fraction` penalizes
the complete edit fraction; `count` preserves the historical behavior.

### Fixed output/edit loss scales

By default, LeDidi retains its historical scalar objective exactly:

$$
L_{total} = L_{output} + l L_{edit}.
$$

Use the opt-in `fixed_scales` block when output and edit terms should have
declared, portable scalar units:

$$
L_{total}
= w_{output}\frac{L_{output}}{s_{output}}
+ w_{edit}\frac{L_{edit}}{s_{edit}}.
$$

```yaml
ledidi_params:
  l: 0
  edit_penalty_mode: budget_fraction
  edit_budget_fraction: 0.05
  loss_balance:
  mode: fixed_scales
  output_scale: 0.005
  edit_scale: 0.01
  output_weight: 0.5
  edit_weight: 0.5
  edit_units: budget_fraction_excess
```

The scales are positive finite constants and never change during optimization.
`output_scale` is expressed in raw objective-loss units. `edit_scale` must use
the units selected by `edit_penalty_mode`: `count`, `fraction`, or
`budget_fraction_excess`. The weights operate on those normalized scalar terms,
so `0.5/0.5` gives equal coefficients to the two normalized components. It does
not guarantee equal gradient norms because the components can have different
local sensitivities to the sequence logits.

The bundled Hydra preset defaults to count units:

```bash
uv run python -m regrex.generate \
  loss_balance@generator.ledidi_params.loss_balance=fixed_scales
```

For fraction or budget-fraction modes, override the mode and matching readable
unit label together:

```bash
uv run python -m regrex.generate \
  loss_balance@generator.ledidi_params.loss_balance=fixed_scales \
  generator.ledidi_params.edit_penalty_mode=fraction \
  generator.ledidi_params.loss_balance.edit_units=fraction \
  generator.ledidi_params.loss_balance.edit_scale=0.05
```

Training, early stopping, optimizer checkpoint selection, trajectory sample
selection, and final candidate ranking all use the same equation. Adaptive
objectives retain their feasibility-aware selection loss, normalized with the
same output scale. Existing `input_loss`, `output_loss`, `total_loss`,
`edit_penalty`, and `total_score` fields retain their meanings. Additive history,
trajectory, W&B, and candidate-report fields are `raw_output_loss`,
`raw_edit_loss`, `output_scale`, `edit_scale`, `normalized_output_loss`,
`normalized_edit_loss`, `weighted_output_contribution`,
`weighted_edit_contribution`, and `final_total_loss`.

Hydra can sweep the experiment surface directly:

```bash
uv run python -m regrex.generate --multirun \
    generator=my_generator \
    'generation_objective@generator.ledidi_params.output_loss=maximize_mean,maximize_smoothmax,maximize_cvar' \
    'generator.ledidi_params.edit_budget_fraction=0.01,0.025,0.05'
```

### Optimization trajectories

Set `trajectory_interval` to retain analysis-ready optimizer states without
requiring W&B:

```yaml
ledidi_params:
  trajectory_interval: 10
```

`optimization_history.tsv` stores iteration-level edit, target, total, and
composite-component losses. `optimization_trajectory.npz` stores every discrete
sequence sampled at each captured step and its losses and edit count, plus the
best sampled sequence, the learned `(4, L)` weight matrix, and the deterministic
`(4, L)` nucleotide probability matrix implied by those weights. These arrays
are sufficient for sequence/diversity heatmaps and retrospective model-embedding
trajectories.

Ledidi draws fresh Gumbel noise for every sequence sample. Individual random
noise draws are intentionally not stored; the saved probability and weight
matrices describe the learned sampling distribution and are more comparable
across steps. Smaller intervals provide finer trajectories but increase output
size. These files stay in the local generated-output directory and are not
automatically uploaded to W&B.

## Key parameters

### Ledidi optimization

| Parameter | Description | Default |
|-----------|-------------|---------|
| `generator.ledidi_params.max_iter` | Max optimization steps | `100` |
| `generator.ledidi_params.lr` | Learning rate | `0.1` |
| `generator.ledidi_params.n_samples` | Sequences sampled per repeat | `10` |
| `generator.ledidi_params.batch_size` | Batch size | `4` |
| `generator.ledidi_params.early_stopping_iter` | Stop if no improvement for N steps | `10` |
| `generator.ledidi_params.min_improvement` | Minimum loss improvement threshold | `1e-4` |
| `generator.ledidi_params.edit_penalty_mode` | Count, fraction, or fractional-budget penalty | `count` |
| `generator.ledidi_params.edit_budget_fraction` | Maximum changed fraction in budget mode | `null` |
| `generator.ledidi_params.l` | Edit-penalty weight | `0` |
| `generator.ledidi_params.loss_balance` | Optional fixed output/edit scales and weights | `null` |
| `generator.ledidi_params.trajectory_interval` | Save analysis-ready optimizer state every N steps | `null` |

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
- Optimization history (`optimization_history.tsv`)
- Optional sequence, nucleotide-probability, and learned-weight trajectory (`optimization_trajectory.npz`)
- Ranked candidate scores and per-target attainment (`candidate_scores.tsv`)
- W&B logs (if logger is configured)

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
