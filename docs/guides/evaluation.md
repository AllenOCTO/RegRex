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
| `model_species` | `null` | Reserved for future cross-species routing; currently unused |
| `inverse_transform` | `null` | Report metrics in raw coverage space (see below) |
| `data_overrides` | `{}` | Entry-specific settings merged into its data preset, e.g. `zarr_root`, `target_array`, `batch_size`, or `split_config` |
| `accessibility` | `null` | Opt-in peak accessibility correlation report (`true` or an options mapping; see below) |

`dataset` also accepts a path to a standalone data-module YAML, for model-specific
datasets outside `conf/data`. These YAML files are loaded directly (not Hydra
defaults-composed); `${seed}` is available. Entry-specific data overrides are
merged **before** resolving dependent interpolations, so a derived setting such
as `${data.batch_size}` sees the overridden value. The resolved configuration
participates in prediction-cache identity.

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
`accessibility.py`, and rendering reuses `plots.py`. SciPy computes paired correlations;
the existing registry's Spearman helper is not reused because it converts undefined
constant-track correlations to zero, unlike this report's explicit `NaN` contract.

Alternatives considered were a new evaluation entry type and a standalone CREsted
wrapper. Both duplicate data/inference/reporting responsibilities unnecessarily.
No training, `BaseModel`, sequence encoding, checkpoint weights or cache schema is
changed. New parameters have defaults; older manifests retain their existing
behavior. Accessibility entries deliberately reject mismatched vocabularies and
invalid plot options. Their extra summary rows have distinct metric/space labels.

The implementation stays within the existing Stage 1 interface; any future
cross-cutting dataset adapter or new evaluation mode should be proposed separately
through the repository's issue/draft-PR design workflow.

### Configuration example

```yaml
manifest:
  entries:
    - name: my_peak_model
      model: /path/to/checkpoint.ckpt
      dataset: single_species_scalar
      data_overrides:
        zarr_root: /path/to/original_training_targets.zarr
        species: human
        batch_size: 16
        augmentations: []
        split_config:
          method: chromosome
          train_chroms: auto
          val_chroms: [chr8, chr20]
          test_chroms: [chr1, chr3, chr6]  # use THIS model's original held-out split
      splits: [test]
      metrics: [pearson_across_batch, mae, mse]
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

### What the plots mean

- **One split-triangle heatmap per entry × dataset × split × head**: both axes
  use the same ordered cell types. The **upper triangle** is measured-versus-measured
  cell-type correlation across peaks; the **lower triangle** is
  predicted-versus-predicted correlation across those same peaks. The **diagonal**
  is measured-versus-predicted correlation for each cell type, rather than trivial
  self-correlations of one. A model can reproduce inter-cell-type structure but
  still have poor per-cell-type accuracy; inspect the diagonal and scatter too.
- **Pooled measured-vs-predicted scatter**: optional hexagonal density counts,
  identity line, and equal x/y scales. The annotation is the median **per-track**
  Pearson, not pooled correlation. `scatter_per_track: true` writes one additional
  PDF page per cell type, annotated with full-data Pearson and Spearman.
- **Quantitative exports**: both full correlation matrices, the combined matrix,
  and a per-track table (`pearson`, `spearman`, `mae`, `mse`, `n_peaks`). Statistics
  use all retained peaks, even when only a seeded sample is plotted.

For scalar peak models `(N, 1, C)`, each row is one peak. For multi-bin output,
the report uses a masked **mean over bins** `(N, C)`, not per-bin correlation.
All selected tracks must have valid, finite measured and predicted values for a
peak to be retained; excluded counts are written to metadata. Constant tracks
yield `NaN` correlations (grey in the heatmap), never fabricated zero/one values.
The strict dataset/model vocabulary-and-order check runs **before inference or
cache reuse**. It does not silently match tracks by position or rename cell types.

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

Other options are `cmap: viridis` (heatmap and density scatter),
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

### Whole-brain checkpoint presets

For the available notebook run `CRESted_Adam_explicit_L2`, use
`eval=whole_brain_human_crested_cpm`. Its epoch-99 `last.ckpt` records the existing
`whole_brain_human_DCNN_CPM_250hw.zarr` dataset with 386 exactly matching ordered
tracks. Both inputs are read in place. The current notebook's filtered variant
has 368 tracks and is not the saved checkpoint's training target matrix.
The preset evaluates **172,666 validation peaks on chr8/chr18**, with no test
split. Report these as validation diagnostics, not independent test performance.
`MODEL_ZOO` and `WB_HUMAN_CPM_ZARR` can relocate the inputs without copying them.

```bash
uv run python regrex/evaluate.py eval=whole_brain_human_crested_cpm \
  seed=2137 device=cuda:0 output_dir=eval_output/wb_human_crested_cpm
```

Two presets cover the four checkpoints in the WB analysis:

- `eval=whole_brain_accessibility`: human DCNN epoch 22 and human CRESted epoch 17.
  `MODEL_ZOO` defaults to `/s3_data/data/nelson/DNASeq-model/model-zoo`.
  The checkpoints record **386 tracks**, validation chromosomes `chr8, chr20`,
  and test chromosomes `chr1, chr3, chr6`. These settings, verified from those
  checkpoints rather than newer training runs, are in
  `conf/data/whole_brain_human_accessibility.yaml`.
- `eval=whole_brain_mouse_accessibility`: mouse WB AIT33 fine-tuned epoch 97
  (**414 tracks**) and WMB AIT21 epoch 90 (**338 tracks**). Their ported checkpoints
  contain no dataset/split metadata. Set `WB_AIT33_DATA_CONFIG` and
  `WB_AIT21_DATA_CONFIG` to separate data-module YAML paths (or preset names),
  preserving each model's original targets, normalization, and held-out split.
  The preset uses existing `*_pytorch_ported.ckpt` copies because the originals
  embed the retired `enhancerdesigner` namespace. Their state dictionaries and
  track names were verified identical to the originals. Both ported copies and
  both human checkpoints passed a one-sequence GPU load/forward smoke test.
  No checkpoint files were modified. For other legacy files, the existing
  `scripts/model_porting/port_legacy_targets.py` utility writes a compatible copy.

**Data availability:** the human checkpoints' original
`whole_brain_human_DCNN.zarr` store was absent on the development machine when
these presets were added. Set `WB_HUMAN_ZARR` to the restored original or a verified
equivalent. The newer CPM-filtered store is **not** a drop-in replacement: its
track vocabulary differs. An AIT33 AnnData file exists next to the mouse
checkpoints, but is not directly loadable by `ZarrDataModule`; prepare a compatible
dataset or datamodule with the original peak/track layout and scale. AIT21 needs
its own verified measured matrix. Do not substitute enhancer hit labels or raw
bigWigs on an arbitrary scale for these training targets.

Once those data bindings are available:

```bash
WB_HUMAN_ZARR=/path/to/original_human.zarr \
uv run python regrex/evaluate.py eval=whole_brain_accessibility \
    seed=2137 device=cuda:0 output_dir=eval_output/wb_human

WB_AIT33_DATA_CONFIG=/path/to/ait33_data.yaml \
WB_AIT21_DATA_CONFIG=/path/to/ait21_data.yaml \
uv run python regrex/evaluate.py eval=whole_brain_mouse_accessibility \
    device=cuda:0 output_dir=eval_output/wb_mouse
```

These runs have not been claimed as validated checkpoint benchmarks: unit tests
use synthetic paired arrays and test the plotting/integration contracts. Missing
measured datasets must be supplied before a scientific evaluation can run.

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
