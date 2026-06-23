# Evaluation

The evaluation harness provides a config-driven entry point for benchmarking
trained models using the **same metrics computed during training**, ensuring
zero divergence between training and evaluation numbers.

## Quick Start

```bash
uv run python enhancerdesigner/evaluate.py
```

This runs the default `conf/eval/example.yaml` manifest on the toy dataset.

## Configuration

### Entry point config

The top-level config is `conf/config_evaluate.yaml`:

```yaml
defaults:
  - eval: example        # which manifest to use
  - data: single_species_toy
  - _self_

seed: 42
device: cpu
output_dir: eval_output
cache_dir: cache/eval
use_cache: true

wandb:
  enabled: false
  project: enhancer-designer-eval
```

### Evaluation manifest

A manifest (`conf/eval/*.yaml`) declares **what to evaluate** — a `manifest`
mapping holding optional shared fields plus an `entries` list, each entry
specifying a `model` (checkpoint path), dataset, splits, and metrics:

```yaml
manifest:
  entries:
    - name: my_model                    # optional label (defaults to `model`)
      model: /path/to/checkpoint.ckpt
      dataset: single_species           # references conf/data/single_species.yaml
      splits: [test]
      metrics:
        - pearson_per_target
        - spearman_per_target
        - mae
        - mse
        - cosine
        - r2
```

**Required fields:** `model`, `dataset`. (`name` is optional, defaulting to `model`.)

**Optional fields:**

| Field | Default | Description |
|-------|---------|-------------|
| `splits` | `[test]` | Which data splits to evaluate |
| `metrics` | `[pearson_per_target, mae, mse, cosine]` | Metrics to compute |
| `eval_species` | `null` | Species to evaluate (multi-species datasets) |
| `model_species` | `null` | Head to route predictions (multi-species models) |

## Available Metrics

### Training-compatible (torchmetrics)

These use the exact same classes as training, ensuring identical computation:

| Key | Class | View | Per-target |
|-----|-------|------|-----------|
| `pearson_per_target` | `PearsonCorrPerSequencePerTarget` | per_bin_masked | Yes |
| `pearson_across_batch` | `PearsonCorrAcrossBatchPerTarget` | per_bin_masked | Yes |
| `mae` | `MaskedMeanAbsoluteError` | per_bin_masked | No |
| `mse` | `MaskedMeanSquaredError` | per_bin_masked | No |
| `cosine` | `MaskedCosineSimilarity` | per_bin_masked | No |
| `ccc` | `ConcordanceCorrelationCoefficient` | per_bin_masked | Yes |
| `zero_penalty` | `ZeroPenaltyMetric` | per_bin_masked | No |

### Extended metrics (NumPy)

Computed on bin-collapsed `(N, C)` arrays:

| Key | Description | Per-target |
|-----|-------------|-----------|
| `spearman_per_target` | Spearman rank correlation per target | Yes |
| `r2` | Coefficient of determination per target | Yes |
| `log_mse` | MSE in log1p space per target | Yes |
| `pearson_per_locus` | Per-sample Pearson across targets | No |
| `pearson_qn_centered` | Quantile-normalized Pearson per target | Yes |

## Outputs

The evaluator produces:

- **`summary.parquet`** — Tidy table with columns: `model`, `dataset`, `split`,
  `metric`, `mean`, `median`, `std`, `n_tracks`
- **`summary.csv`** — Same data in CSV format
- **W&B logging** (opt-in) — Metrics logged as `eval__{metric}__{model}__{split}`

## Prediction Caching

Predictions are cached to `cache/eval/<entry_name>__<split>.npz`. On subsequent
runs with `use_cache: true`, cached predictions are loaded directly without
re-running inference. Delete the cache directory to force re-computation.

## Architecture

The evaluation harness is structured as:

- **`manifest.py`** — Config parsing (`EvaluationManifest`, `EvalEntry`, `ValidatedEnhancerEntry`)
- **`metrics_registry.py`** — Unified metric interface (`METRIC_REGISTRY`)
- **`predictor.py`** — Model inference with caching (`predict_and_cache`)
- **`evaluator.py`** — Orchestration (`run_evaluation`)
- **`reporter.py`** — Output writing (`write_summary`, `log_to_wandb`)

### Design invariants

1. **Identical batch processing** — Uses `process_single_batch` /
   `process_multi_batch` from training, ensuring the same center-cropping
   and mask construction.
2. **No sample dropping** — Forces `shuffle=False, drop_last=False` on all
   evaluation dataloaders.
3. **Explicit input views** — Each metric declares whether it operates on
   `per_bin_masked` `(B, L, C)` or `collapsed_scalar` `(N, C)` data.

## Examples

### Evaluate multiple models

```yaml
# conf/eval/comparison.yaml
manifest:
  entries:
    - name: enformer_human
      model: checkpoints/enformer_human.ckpt
      dataset: single_species
      splits: [test, val]
      metrics: [pearson_per_target, spearman_per_target, mae, r2]

    - name: dcnn_human
      model: checkpoints/dcnn_human.ckpt
      dataset: single_species_scalar
      splits: [test]
      metrics: [pearson_across_batch, ccc, zero_penalty]
```

```bash
uv run python enhancerdesigner/evaluate.py eval=comparison device=cuda:0
```

### Override from command line

```bash
# Use different device and disable caching
uv run python enhancerdesigner/evaluate.py eval=comparison device=cuda:1 use_cache=false
```
