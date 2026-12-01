# Evaluation

The evaluation harness provides a config-driven entry point for benchmarking
trained models using the **same metrics computed during training**, ensuring
zero divergence between training and evaluation numbers.

<div class="regrex-guide-intro" markdown="1">

<div markdown="1">

For a fair comparison, evaluate models on the same held-out examples and align
the species, target tracks, and metrics. Keep measured activity distinct from
model predictions when interpreting the results.

</div>

<figure class="regrex-pose" markdown="1">

![Professor Rex holds both palms open, giving two results equal attention](../assets/rex-compare-matched.png){ width="1254" height="1254" loading="lazy" }

<figcaption>Compare on common ground.</figcaption>
</figure>

</div>

## Quick Start

```bash
EVAL_CHECKPOINT=/path/to/best.ckpt uv run python regrex/evaluate.py
```

This runs the default `conf/eval/example.yaml` manifest on the toy dataset
(`data=demo/single_species`). The manifest evaluates the model named by the
`EVAL_CHECKPOINT` environment variable, which defaults to
`./checkpoints/toy_model.ckpt`; that file is not shipped, so set the variable first.
It accepts a local `.ckpt` path, such as `hydraruns/<name>/checkpoints/last.ckpt` from a
[training run](training.md) on the toy dataset, or a zoo name or HuggingFace repo ID
whose input length and tracks match the dataset.

## Configuration

### Entry point config

The top-level config is `conf/config_evaluate.yaml`:

```yaml
defaults:
  - eval: example        # which manifest to use
  - data: demo/single_species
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
specifying a `model` (checkpoint path), dataset, splits, and metrics. `model`
is resolved like [`load_model`](huggingface-hub.md#from-a-local-checkpoint-or-s3):
write local checkpoints as `./path.ckpt` or an absolute path, because a relative
spelling such as `checkpoints/model.ckpt` is looked up on the Hugging Face Hub first.

```yaml
manifest:
  entries:
    - name: my_model                    # optional label (defaults to `model`)
      model: /path/to/checkpoint.ckpt
      dataset: single_species           # references conf/data/single_species.yaml
      datamodule: profile               # references conf/datamodule/profile.yaml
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

Dataset-only Zarr configs also require an explicit `datamodule` selector.
Dataset identity and loading settings compose into one resolved data config;
the full config, including seed, splits and augmentation, contributes to cache
identity. Composition is isolated from an enclosing Hydra application's state.
Complete table-data configs (`lentimpra`, `sequence_classification`) need no
loading selector.

**Optional fields:**

| Field | Default | Description |
|-------|---------|-------------|
| `datamodule` | `null` | Loading preset; required for dataset-only configs, omitted for complete data configs |
| `splits` | `[test]` | Which data splits to evaluate |
| `metrics` | `[pearson_per_target, mae, mse, cosine]` | Metrics to compute |
| `eval_species` | `null` | Dataset species to evaluate; matching model heads are selected |
| `eval_tracks` | `null` | Ordered model target names to score; `null` uses all targets |
| `model_species` | `null` | Reserved for future cross-species routing; currently unused |
| `inverse_transform` | `null` | Report metrics in raw coverage space (see below) |
| `data_overrides` | `{}` | Entry-specific settings merged into the composed data config, e.g. `zarr_root`, `target_array`, `batch_size`, or `split_config` |
| `accessibility` | `null` | Opt-in peak accessibility correlation report (`true` or an options mapping; see below) |

`data_overrides` are merged into the composed `data` node **before** its
interpolations resolve, so a derived setting such as `${data.batch_size}` sees
the overridden value and `${seed}` still refers to the run seed. Use them to
point a shipped data config at another store or target array without adding a
config file; the resolved configuration participates in prediction-cache identity.

Before any prediction or cache reuse, every Stage 1 entry is checked split by
split and head by head: the dataset's `celltype_names` must equal the model's
`target_names` in the same order. Same-width reorderings, renamed tracks and
datasets without a track vocabulary are rejected with an explicit error; tracks
are never aligned by position. Evaluate a checkpoint on its original measured
target matrix, or prepare a store whose tracks follow the checkpoint's order.

## Model-specific peak accessibility correlations

This opt-in Stage 1 report compares **predicted and measured accessibility at the
same held-out peaks**, not enhancer labels or a cross-model target intersection.
It reuses the normal model loader, datamodule, split/head routing, prediction cache,
and optional inverse target transform. A separate evaluation mode or a CREsted
dependency is unnecessary. Existing entries produce no extra plots unless enabled.

### Design and compatibility

The problem is comparing cell-type correlation structure and per-track prediction
accuracy without building a second inference pipeline. The approach is an optional
report on existing `PredBundle` objects: configuration/parsing stays in the manifest,
inference and track-identity checks stay in the predictor, numerical reporting is in
`accessibility.py`, and rendering goes through the shared `regrex.plotting` helpers
(`plot_heatmap`, `plot_measured_predicted` with hexagonal density, `export_figure`),
so the figures follow the project style. SciPy computes paired correlations;
the existing registry's Spearman helper is not reused because it converts undefined
constant-track correlations to zero, unlike this report's explicit `NaN` contract.

Alternatives considered were a new evaluation entry type and a standalone CREsted
wrapper. Both duplicate data/inference/reporting responsibilities unnecessarily.
No training, `BaseModel`, sequence encoding, checkpoint weights or cache schema is
changed. New parameters have defaults; older manifests retain their existing
behavior. Invalid plot options are rejected before inference, and the extra summary
rows have distinct metric/space labels. The ordered-vocabulary check is not specific
to this report: it guards every Stage 1 entry (see the manifest section above).

The implementation stays within the existing Stage 1 interface; any future
cross-cutting dataset adapter or new evaluation mode should be proposed separately
through the repository's issue/draft-PR design workflow.

### Configuration example

`conf/eval/example_accessibility.yaml` is a complete, shipped manifest: the demo
data config and loading preset plus an `accessibility` block. Run it on the demo
store with your checkpoint, or point the same entry at another store through
`data_overrides` (keep that store's tracks in the checkpoint's order):

```bash
uv run python regrex/evaluate.py eval=example_accessibility \
    eval.manifest.entries.0.model=/path/to/checkpoint.ckpt \
    '+eval.manifest.entries.0.data_overrides={zarr_root: /path/to/dataset.zarr, num_workers: 0}'
```

The same entry written out in a manifest of your own:

```yaml
manifest:
  entries:
    - name: my_peak_model
      model: /path/to/checkpoint.ckpt
      dataset: demo/single_species        # any conf/data config
      datamodule: demo/default            # loading preset for dataset-only configs
      data_overrides:
        zarr_root: /path/to/original_training_targets.zarr
        split_config:
          method: chromosome
          train_chroms: auto
          val_chroms: [chr8, chr20]
          test_chroms: [chr1, chr3, chr6]  # use THIS model's original held-out split
      splits: [test]
      metrics: [pearson_per_target, mae, mse]
      accessibility:
        correlation_method: pearson      # or spearman
        log_transform: true             # log1p applied to both arrays
        vmin: 0                         # set -1 to display negative correlations
        vmax: 1
        density_indication: true
        identity_line: true
        square: true
        scatter_per_track: false        # true: additional multi-page PDF
        max_scatter_points: 50000        # rendering only, NOT metric subsampling
        # tracks: [cell_type_A, cell_type_B]  # optional ordered subset
```

`tests/evaluation/test_accessibility_workflow.py` runs exactly this manifest
through `regrex.evaluate` on a synthetic store with a tiny trained DilatedCNN
checkpoint, checking the written numbers against the store and the checkpoint
directly, cache miss and hit, report on/off parity and the transform settings.

### What the plots mean

- **One split-triangle heatmap per entry × dataset × split × head**: both axes
  use the same ordered cell types. The **upper triangle** is measured-versus-measured
  cell-type correlation across peaks; the **lower triangle** is
  predicted-versus-predicted correlation across those same peaks. The **diagonal**
  is measured-versus-predicted correlation for each cell type, rather than trivial
  self-correlations of one. A model can reproduce inter-cell-type structure but
  still have poor per-cell-type accuracy; inspect the diagonal and scatter too.
- **Pooled measured-vs-predicted scatter**: optional hexagonal density counts,
  a `y = x` line named in the legend, and equal x/y scales. The title carries the
  median **per-track** Pearson over all retained peaks, not a pooled correlation;
  the in-axes annotation only counts the plotted pairs. The title repeats that count
  against the total only when sampling actually dropped values. `scatter_per_track: true` writes one additional
  PDF page per cell type, titled with that track's full-data Pearson and Spearman.
- **Quantitative exports**: both full correlation matrices, the combined matrix,
  and a per-track table (`pearson`, `spearman`, `mae`, `mse`, `n_peaks`). Statistics
  use all retained peaks, even when only a seeded sample is plotted.

For scalar peak models `(N, 1, C)`, each row is one peak. For multi-bin output,
the report uses a masked **mean over bins** `(N, C)`, not per-bin correlation.
All selected tracks must have valid, finite measured and predicted values for a
peak to be retained; excluded counts are written to metadata. Constant tracks
yield `NaN` correlations (grey in the heatmap), never fabricated zero/one values.
The masked bin mean is the same reduction the predictor uses for its scalar
metrics; this report keeps the support counts to drop peaks without any valid bin
and applies its own complete-case and finite filtering on top.

`log_transform: true` means `log1p` of bin-averaged values **after** any configured
`inverse_transform`; it does not reconstruct raw counts or change training-target
normalization. Negative values are rejected rather than silently clipped. Disable
it for signed/log-transformed targets. Values clipped by `vmin`/`vmax` remain intact
in the CSV exports. Ordinary Stage 1 metrics remain in their original reporting
space; extra summary rows `accessibility_pearson` and `accessibility_spearman` use
`reporting_space: log1p(model)` (or `log1p(coverage)`) when appropriate.

Set `max_scatter_points: null` to include **all** paired values without sampling.
Full-data density scatter bins every pair rather than drawing individual markers.
Run with `accessibility.log_transform` false and true for native and log1p reports;
report identities keep the artifacts separate for the same paired predictions.

Other options are `cmap: viridis` (heatmap; density bins use the shared sequential palette),
`scatter_gridsize: 60`, `heatmap_size: 12`, `label_fontsize: 5`,
`title_fontsize: 10`, `scatter_size: [7, 6]` (inches), `scatter_fontsize: 9`,
`scatter_point_size: 3`, `scatter_alpha: 0.3`, `scatter_padding: 0.03`, and
`dpi: 200`. These settings and the sampling seed are recorded in report metadata.
Plot dimensions must be finite and positive; grid sizes, point caps and DPI are
positive integers. Invalid options are logged and rejected before inference.
Hundreds of labels are best inspected in the PDF or by selecting `tracks`.
Use the datamodule's existing specificity filter
via `data_overrides.split_config` if you need a cell-type-specific peak subset
analogous to CREsted's `adata_specific`; this report does not redefine that subset.

### Real checkpoints

The shipped example is the complete generic workflow; it makes no claim about any
particular trained model. A scientific run needs the checkpoint's own measured
target store and held-out split. Record the checkpoint, target vocabulary,
dataset/split and transform provenance with the resulting figures, and keep
private paths in that experiment record rather than in a shipped preset.

### Accessibility artifacts

Under `output_dir/accessibility/<entry-label>__<identity-hash>/`:

- `correlation_heatmap.png` and `correlation_heatmap.pdf`
- `scatter.png` and optional `scatter_per_track.pdf`
- `measured_correlations.csv`, `predicted_correlations.csv`, `combined_correlations.csv`
- `per_track_metrics.csv`
- `metadata.json`: entry, model, dataset, split/head, target order, retained/dropped
  counts, seed, reporting space, plotting options, triangle convention and a hash
  of resolved data settings. The complete run configuration is also saved by Hydra.

The directory hash distinguishes model references, data settings, split, head,
reporting space and plot options, avoiding same-basename and multi-head collisions.
Changing only plot options reuses compatible prediction caches, not stale plots.

`datamodule` can be a shared `manifest` field or an entry-specific selection.
An entry with `datamodule: null` opts out of a shared selector, for example for
a complete table-data config. The preparation helper exposes the same selector:
omit its `datamodule` argument to inherit the shared value, or pass
`datamodule=None` to disable that selection.

```python
from regrex.evaluation.prepare_manifest import build_stage1_entry

entry = build_stage1_entry(
    dataset="demo/single_species",
    datamodule="demo/default",
    model="/path/to/checkpoint.ckpt",
)
```

### Select a target panel

Set `eval_tracks` to the ordered names of the related targets to compare:

```yaml
- model: /path/to/checkpoint.ckpt
  dataset: demo/single_species
  datamodule: demo/default
  eval_tracks: [celltype_A, celltype_B]
  metrics: [pearson_specificity]
```

Use names from the model's `target_names`. The list must be non-empty and unique,
and each name must appear exactly once in every selected species' vocabulary.
Selection applies to all Stage 1 metrics and accessibility reports, before any
inverse transform; `accessibility.tracks`, if set, must be within this panel.
The dataset must still match the model's full target vocabulary and order.
Prediction caches retain the full model outputs, so changing panels reuses them.
Multiclass metrics require all classes; use a separate entry if the specificity
panel excludes any of them.

`eval_tracks` can also be shared across entries. Set an entry's `eval_tracks: null`
to score all tracks instead. With `build_stage1_entry`, omit `eval_tracks` to inherit
the shared panel, or pass `eval_tracks=None` to disable it.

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
  datamodule: published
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
| `spearman_per_target` | Spearman rank correlation across sequences per target | Yes |
| `r2` | Coefficient of determination per target | Yes |
| `log_mse` | MSE in log1p space per target | Yes |
| `pearson_per_locus` | Per-sample Pearson across targets | No |
| `pearson_normal_scores` | Pearson of per-target rank-based normal scores across sequences | Yes |
| `pearson_specificity` | Borzoi-style log, quantile-normalized, sequence-centered Pearson per target | Yes |
| `pearson_proportion` | Pearson of each target's share of total activity across sequences | Yes |

Use `pearson_normal_scores` to evaluate sequence ranking within each target,
without requiring calibrated activity magnitudes. It does **not** measure
cell-type specificity: shared sequence strength can produce high scores even
when predictions are identical across targets.

Use `pearson_specificity` to evaluate differential activity across related
cell types or conditions. Following the [Borzoi gene-level evaluation
implementation](https://github.com/calico/borzoi/blob/f10f8c799639dd2cfc0c1eb09499bfc47ab9cf8a/src/scripts/borzoi_test_genes.py#L376-L424),
predictions and measurements are processed independently:

1. Apply `log2(x + 1)` to the collapsed activities.
2. Quantile-normalize the target columns to a shared empirical distribution:
   average sorted values across columns, then map each column's ranks to those
   values (averaging reference values for tied ranks).
3. Subtract each sequence's mean across targets.
4. Compute Pearson across sequences for each target.

The order is **log before quantile normalization**, not the reverse; normalization
matches empirical column distributions, rather than mapping ranks to a normal distribution.
Inputs must be finite, non-negative activities with at least two sequences and
two comparable targets. Select related tracks before evaluation: changing the
target panel with `eval_tracks` changes the normalization and residuals. Use coverage
reporting space when predictions require an inverse transform; signed or already
logged activities are not suitable inputs. Constant or numerically indistinguishable
residual columns (including target-identical predictions) receive zero with a warning
because Pearson is undefined there.
These correlations measure residual association, not absolute activity calibration.

Use `pearson_proportion` to evaluate relative activity allocation across cell
types, retaining each cell type's identity. Independently for predictions and
measurements, compute `share[n, c] = activity[n, c] / sum(activity[n, :])`,
then correlate matching share columns across sequences. The metric function
returns one score per target, in input-column order `(C,)`. The Stage 1 manifest
summary reports the mean, median, and standard deviation across those scores.
It lists `target_names` but does not report the individual scores.
Unlike `pearson_specificity`, it applies no log transform, quantile normalization,
or across-target centering. Unlike `pearson_normal_scores`, it uses activity
shares rather than within-target ranks. Multiplying all cell types of a sequence
by any positive factor leaves its shares unchanged; prediction and measurement
factors may differ. This is neither `max / sum` nor a target-to-other-targets ratio.

Proportion requires matching finite, non-negative `(N, C)` activity arrays with
at least two sequences and two targets. For each sequence, the denominator is
the total activity of the tracks selected by `eval_tracks`. By default, this
includes every track in the evaluated head. For a mixed-assay head, use
`eval_tracks` to select cell types measured in comparable units and exclude
unrelated tracks. Changing the panel can change the shares and the resulting
correlations. Use linear-scale coverage values; apply
`inverse_transform` only if the model predicts in a transformed space.
Already-raw values are valid with `reporting_space=model`. A sequence with a zero total
in **either predictions or measurements** is excluded from **both** arrays for
all targets, with a warning reporting the excluded count. Fewer than two
remaining sequences raises `ValueError`. If either share column is constant
within float64 roundoff relative to its own peak, the metric returns zero for
that target with a warning: there is no measurable variation to correlate.
The metric is opt-in; default metrics are unchanged.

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

## Examples

### Evaluate multiple models

```yaml
# conf/eval/comparison.yaml
manifest:
  entries:
    - name: enformer_human
      model: ./checkpoints/enformer_human.ckpt
      dataset: single_species
      datamodule: profile
      splits: [test, val]
      metrics: [pearson_per_target, spearman_per_target, mae, r2]

    - name: dcnn_human
      model: ./checkpoints/dcnn_human.ckpt
      dataset: single_species
      datamodule: scalar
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
