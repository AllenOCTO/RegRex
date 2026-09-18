# Evaluation

The evaluation harness provides a config-driven entry point for benchmarking
trained models using the **same metrics computed during training**, ensuring
zero divergence between training and evaluation numbers.

## Quick Start

```bash
uv run python regrex/evaluate.py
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
  project: regrex-eval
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
| `eval_species` | `null` | Dataset species to evaluate; matching model heads are selected |
| `model_species` | `null` | Reserved for future cross-species routing; currently unused |
| `inverse_transform` | `null` | Report metrics in raw coverage space (see below) |

### Multi-species entries

Each `eval_species` value produces a separate cache, prediction bundle, and
result row with its ordered `target_names`, preventing semantically different
heads from being pooled. Requested species must exist in both the dataset and
per-species model vocabulary; a flat vocabulary can serve only one species.

### Reporting in coverage space

Models trained on squashed targets (Borzoi, or any dataset built with a `target_transform`)
predict in that compressed space, so metrics computed on them describe compressed units. Set
`inverse_transform` to score in raw coverage instead:

```yaml
- model: /path/to/borzoi.ckpt
  dataset: borzoi_paper
  eval_species: [human]
  inverse_transform: auto          # invert using the params recorded on the dataset
```

`auto` reads the per-track parameters stored on the zarr `target` array and raises if the
dataset has none — targets that are already raw coverage need no `inverse_transform`. For data
without those attrs, pass an explicit spec instead (same shape as the `target_transform` build
config, see [Target space](data-preparation/published-tfrecords.md#target-space)):

```yaml
  inverse_transform:
    name: borzoi_squashed_scale
    params: {sum_stat: mean, clip_soft: 32, scale: 2.0, clip: 128}
```

Two things to expect:

- The inverse is applied **after** the prediction cache, so cached predictions stay in native
  model space and the same cache serves both reporting spaces.
- Correlations change. The transform is non-linear, so Pearson in coverage space is not the
  Pearson you saw in squashed space — and coverage-space numbers are usually worse, because the
  compression that made large values comparable is gone.

Each species is inverted independently in its own bundle, so `inverse_transform` composes with
multi-species entries without extra configuration.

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
| `r2` | Coefficient of determination per target | Yes |
| `log_mse` | MSE in log1p space per target | Yes |
| `pearson_per_locus` | Per-sample Pearson across targets | No |
| `pearson_qn_centered` | Quantile-normalized Pearson per target | Yes |

### Classification (torchmetrics)

For classification heads that emit logits `[B, 1, C]` against one-hot (multiclass)
or multi-hot (multilabel) targets. `num_classes` is inferred from the head width, so
no per-model configuration is needed. Macro metrics are `nanmean` over classes that
have both positives and negatives in the data; a single-class column yields `NaN`
(mirroring the validated-enhancer AUROC) rather than a misleading `0`.

| Key | Class | Task |
|-----|-------|------|
| `multiclass_auroc` | `MulticlassAUROCMetric` | multiclass |
| `multiclass_auprc` | `MulticlassAveragePrecisionMetric` | multiclass |
| `multiclass_f1` | `MulticlassF1Metric` | multiclass |
| `multiclass_mcc` | `MulticlassMCCMetric` | multiclass |
| `multiclass_balanced_accuracy` | `MulticlassBalancedAccuracyMetric` | multiclass |
| `multilabel_auroc` | `MultilabelAUROCMetric` | multilabel |
| `multilabel_auprc` | `MultilabelAveragePrecisionMetric` | multilabel |
| `multilabel_f1` | `MultilabelF1Metric` | multilabel |

The same classes are used in training/validation via the `classification_multiclass`
and `classification_multilabel` presets under `conf/metrics/`.

## Outputs

The evaluator produces:

- **`summary.parquet`** — Tidy table with columns: `model`, `dataset`, `split`,
  `species`, `metric`, `mean`, `median`, `std`, `n_tracks`, `target_names`, `reporting_space`
  (`species` is empty and `target_names` holds the model's flat vocabulary for single-head
  entries; `reporting_space` is `model` unless the entry set `inverse_transform`, in which case
  it is `coverage` — values from the two spaces are not comparable, so filter on it before
  comparing rows)
- **`summary.csv`** — Same data in CSV format, with `target_names` joined by `;`
- **W&B logging** (opt-in) — Metrics logged as `eval__{metric}__{model}__{split}`, suffixed with
  `__{species}` for multi-species entries and `__{reporting_space}` when set

## Prediction Caching

Predictions are cached to `cache/eval/<entry_name>__<split>.npz`, or
`cache/eval/<entry_name>__<split>__<species>.npz` for multi-species entries —
one file per head. On subsequent runs with `use_cache: true`, cached
predictions are loaded directly without re-running inference. A cache is reused
only when the model, data, code, split, species, and ordered target vocabulary
all match; otherwise that head is re-predicted. Delete the cache directory to
force re-computation.

### Programmatic prediction access

``predict_and_cache()`` returns an ordered dictionary. Single-head runs retain
split keys such as ``bundles["test"]``; multi-head runs use exact keys such as
``bundles[("test", "human")]``. Iterate over ``values()`` to process every bundle.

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

### `BenchmarkExperiment` facade

`regrex.experiments.benchmark.BenchmarkExperiment` is a thin, config-driven facade
over `run_evaluation()` — it adds no evaluation algorithm or second prediction cache.
`regrex/evaluate.py`'s `@hydra.main` body is itself a thin adapter that builds one and
calls `.run()`:

```python
from regrex.experiments.benchmark import BenchmarkExperiment

# From conf/config_evaluate.yaml + conf/eval/*.yaml, like the CLI:
experiment = BenchmarkExperiment.from_config(overrides={"eval": "example"})

# Or from an already-built EvaluationManifest (e.g. assembled in a notebook):
experiment = BenchmarkExperiment.from_manifest(manifest)

experiment.preview()       # models/datasets/entry counts + serializability — no model/data load
experiment.experiment_id   # deterministic id over the manifest's parsed entries
experiment.save_config("resolved_config.yaml")
results = experiment.run()  # same EvaluationResults as run_evaluation(); writes provenance.json
```

For a parsed manifest and explicit run settings, use `from_inputs()` without Hydra
composition or configuration files:

```python
experiment = BenchmarkExperiment.from_inputs(
  manifest=manifest,
  output="runs/benchmark",
  cache_dir="cache/eval",
  use_cache=True,
  device="cpu",
  metric_batch_size=64,
  seed=42,
)
results = experiment.run()
```

Construction does not load models or datasets, or create output/cache directories.
Models and datasets named by the manifest are resolved only during `run()` through the
existing evaluator. `device="auto"` selects CUDA when available at construction time,
otherwise CPU; explicit devices such as `"cuda:1"` are retained. `metric_batch_size`
must be a positive integer and controls Stage 1 metric updates, not model batch sizes.

`preview()` never loads a checkpoint or instantiates a dataset — it only inspects the
already-parsed manifest entries. Passing an already-built `EvaluationManifest` (via
`from_inputs`, `from_manifest`, or the constructor's `manifest=` argument) is treated as a live/injected
input and reported under `preview().non_serializable`, since it cannot be reconstructed
from `config.eval` alone for a headless rerun.

The live manifest is not embedded in the settings saved by `from_inputs()`; reinject it
after reloading:

```python
from omegaconf import OmegaConf

experiment.save_config("runs/benchmark.yaml")
reloaded = BenchmarkExperiment(OmegaConf.load("runs/benchmark.yaml"), manifest=manifest)
```

All factories support identity, preview, and execution without an active Hydra runtime.
In `provenance.json`, `config.eval` retains the original configured manifest when present, while
`config.evaluated_manifest.entries` records a canonical snapshot of the parsed entries
actually passed to evaluation, including models, datasets, splits, and metrics. The
snapshot is captured before evaluation starts, including for injected manifests.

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
uv run python regrex/evaluate.py eval=comparison device=cuda:0
```

### Override from command line

```bash
# Use different device and disable caching
uv run python regrex/evaluate.py eval=comparison device=cuda:1 use_cache=false
```
