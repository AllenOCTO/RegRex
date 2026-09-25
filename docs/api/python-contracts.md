# Python API contracts (P01 scaffold)

**Status: contracts only, not an executable workflow.** `Data`, `Model`, `Task`,
`TrainingExperiment`, `TrainingResult` and `StageResult` are importable from
`regrex`. Every constructor, factory, operation and property on the first four
types currently logs and raises `NotImplementedError`. They do not compose
Hydra, read data/checkpoints, build models, train, export YAML or create directories.
Only the two result value records are implemented. The existing CLI/runtime is
unchanged; this page describes the approved target behavior for later milestones.

Existing root module exports (`evaluation`, `generating`, `hub`, `models`,
`training`, `utils`) remain available, but now import on access. Importing the
contracts alone does not load model/data dependencies. Accessing a runtime module
still propagates missing-dependency errors.

## Data, model and task

```text
Data(path=None, *, config=None, **config_params)
Data.from_arrays(seq, targets, *, tracks, sequences) -> Data
Model(config, *, data=None, checkpoint=None, head=None, **config_params)
Model.from_checkpoint(path) -> Model
Model.from_module(module: BaseModel) -> Model
Task(config=None, **config_params)
Task.list(*, model=None, data=None) -> list[Task]
```

Paths accept `str` or `Path`; config arguments name Hydra groups. Data paths and
config names are alternatives. Discovery includes packaged groups and external
Hydra search paths. Model config names are **never checkpoint paths**. Config
parameters select/override existing pieces, not a parallel Python registry.
Unknown parameters must eventually fail with actionable suggestions.

Data opens metadata only. `from_arrays` accepts NumPy arrays or tensors: integer
DNA `(N, L)` and targets `(N, output_bins, C)`, optionally a mapping of named target
arrays. `tracks` and `sequences` are pandas annotation tables with IDs. Sequences
need split/fold columns or real coordinates; no fake coordinates are generated.
Row IDs and DNA must each be unique within a species. Scientific target kind and
categorical class order must be declared, never guessed or normalized implicitly.

| Data surface | Target contract |
| --- | --- |
| `select(*, species=None, tracks=None, sequences=None)` | New `Data`; track/sequence IDs or boolean annotation Series |
| `load()` | New in-memory `Data`, loading only the selected subset |
| `to_zarr(path)` | New persisted/exportable `Data`, **not** mutation of the source |
| `seq(ids=None, as_str=False)` | Integer array/tensor `(B, L)`, or `list[str]` |
| `target(tracks=None, sequences=None, array="target")` | Array/tensor `(B, output_bins, C)` |
| `to_xarray()` | Lazy `xarray.Dataset`, signal dimensions `sequence`, `bin`, `track` |
| `describe()` | Metadata/capability/exportability mapping, without reading values |
| `summary(*, num_workers=0)` | Chunked per-track statistics as a pandas table; zero means no worker processes |

Properties: `config`, `species`, `tracks`, `sequences`, `targets`, `split_options`,
`input_length`, `stranded`, `has_target_mask`. Per-species access requires an
explicit species selection on multi-species data. `targets` maps array names to
`kind`, `output_bins`, `num_tracks`, `processing`, and categorical `class_order`.
Species and split options are tuples; tracks/sequences are pandas tables.
Selections/loading/persistence do not mutate the source. Non-configurable
selections are non-exportable. Training streams data without requiring `load()`;
loading never generates new splits. Target masking and normalization are deferred.

Model exposes `config`, `module`, `target_names`, `input_length`,
`input_length_fixed`, `bin_size`, `output_bins`, `output_geometry` (`scalar` or
`profile`) and `supported_heads`. Variable geometry may be filled from data;
fixed architecture/checkpoint dimensions must be checked, not overwritten.
`input_length` is the configured length even for a variable-length architecture.
Track names retain BaseModel's list or species-to-list representation.

Config-backed Model stays declarative until seeded execution; pre-execution
`.module` fails explicitly. A live `BaseModel` is **borrowed**: construction and
preview do not mutate, move, copy or adapt it. A run may train/mutate that same
instance. The experiment seed does not retroactively seed a caller's initialization.
There is no Model `build`, `fit`, `train` or generic attribute forwarding.

Task exposes `loss`, `metrics`, `target_array`, `requires`, `preview()` and
`to_yaml(path) -> Path`. `preview()` describes `config`, `requires`, `exportable`.
Named tasks and inline pieces such as `Task(loss="mse", metrics="scalar_regression")`
share Hydra configuration; config-only inline tasks export inline or as reusable
task YAML. Live loss/metric components are non-exportable. `Task.list` is the sole
discovery/filter interface: no `compatible`, `describe`, `registry` or `register`.

## Training declaration and preview

All constructor arguments are keyword-only; `task` is required:

```text
TrainingExperiment(
    *, model: Model, data: Data, task: Task | str,
    config=<omitted>, split=<omitted>, max_epochs=<omitted>,
    batch_size=<omitted>, learning_rate=<omitted>, num_workers=<omitted>,
    augment=<omitted>, seed=<omitted>, name=<omitted>, output_dir=<omitted>,
    resume="auto", overrides=(),
)
```

One private sentinel displays as `<omitted>`; it is not a public configuration
value. Omitted config effectively means `"default"`, **except** that a Model
supplying a checkpoint requires an explicit training setup. Omission preserves
config defaults; explicit `None` is a supplied null, never omission or the string
`"None"`. Whether null is valid depends on the composed field and must be checked
in the composition milestone. An omitted split resolves automatically only when
data exposes exactly one option; otherwise an actionable error lists the options.
`augment` follows the existing ordered sequence of names, mappings or live
`Augmentation` objects; `None` is explicit null. `overrides` is a sequence of Hydra
strings. Precedence is group defaults, component configs, named arguments, then
overrides, but conflicting explicit values fail rather than silently winning.

`from_yaml(path) -> TrainingExperiment`, `to_yaml(path) -> Path` and
`run() -> TrainingResult` are declared. `preview()` is a small mapping, not another
public framework, with these keys:

| Key | Meaning |
| --- | --- |
| `config` | Complete resolved config, not identity-filtered |
| `origins` | Sources of explicitly supplied values |
| `compatibility` | Checks and explanations for model/data/task/split/augmentation/callbacks |
| `components`, `exportable` | Component origin/live status and exportability; overall boolean |
| `seed`, `output_dir` | Configured integer seed and resolved `Path` |
| `stages` | Ordered stage descriptions |

Construction/preview build nothing, create no directories, do not seed or mutate
objects, and do not leak Hydra state. The runner seeds before construction and is
shared with the CLI. All writes stay under `.output_dir`: an explicit path wins,
otherwise `hydraruns/<name>`. Default name is
`<model>_<task>_<split>_<config hash>`, without timestamps. Preview/run resolve the
same root. Identity distinguishes result-affecting config and inputs from
provenance/artifacts; device topology is not casually excluded.

`resume` accepts `"auto"`, `False`, or a checkpoint `str`/`Path`. Auto starts fresh
only without an existing run, otherwise resumes a matching run from `last.ckpt`
with the same W&B identity; mismatches fail. False rejects an existing run.
Explicit resume uses exactly that checkpoint's training state: a matching root
can retain W&B identity; a new root records parent lineage with a new W&B identity,
never inheriting an unrelated destination's identity. Model checkpoint
initialization is separate from training-state resume.

Stages inherit training defaults, initialize from the previous stage's best
(default) or last checkpoint, and get fresh optimizers, schedulers and callbacks.
Unfreezing is cumulative and preserves the trained head. Frozen subtrees keep
BatchNorm statistics fixed and Dropout disabled; the runner reasserts policy
across Lightning transitions and checkpoint restoration, not arbitrary external
`.train()` calls. There is no new BatchNorm-adaptation API. This corrects legacy
gradient-only behavior, not a promise of bit-identical legacy outputs.
Checkpoints live in `checkpoints/<stage>/`; restart skips recorded completed stages
and resumes the current one. Change data/task/head by chaining experiments.

## Results, ownership and replay

`TrainingResult` and `StageResult` are frozen, keyword-only records. Both require
`metrics`, `config`, `provenance`, `artifacts`; nullable `best_checkpoint` and
`last_checkpoint` default to `None`. TrainingResult additionally requires `model`
and `stages` (stage-name to StageResult mapping).

`result.model` is a `Model` wrapping the **actual final live BaseModel** at
`.module`, not implicitly best-reloaded. Metrics are final captured trainer values
(`float` or tensor), not best-model re-evaluation or implicit test results.
Config/provenance are plain mappings: config is complete/resolved; provenance
records actual execution, including versions, devices, data digests and live
object identity. Artifacts map names to **actually written** Paths, never configured
destinations or stale discovered files. Record construction performs no I/O and
does not validate that an execution or artifact exists.

Records take shallow read-only copies of mappings, not deep immutable snapshots:
nested config values, metric tensors and the live model remain mutable.
The future runner owns capture of actual metrics/provenance/artifacts.
Live result chaining is non-exportable. Config/checkpoint/store-backed components
are exportable; unsaved array data and live components are not, and YAML export
must name the blocking component. Provenance is not a promise of replayability.
Use a saved checkpoint explicitly for exportable chaining.

## Approved target usage (not executable in P01)

These examples describe the approved interface; they currently raise
`NotImplementedError` and do not demonstrate completed training.

```python
from regrex import Data, Model, Task, TrainingExperiment

data = Data("crested.zarr").select(tracks=["hepatocyte"])
model = Model("crested", data=data, num_filters=512)
task = Task("peak_regression")
available = Task.list(model=model, data=data)
experiment = TrainingExperiment(
    model=model, data=data, task=task, split="fold_0", max_epochs=5,
    batch_size=32, learning_rate=1e-4, seed=7, name="crested_example",
)
description = experiment.preview()
yaml_path = experiment.to_yaml("configs/crested_example.yaml")
result = experiment.run()
next_run = TrainingExperiment(model=result.model, data=data, task=task)
if result.best_checkpoint is not None:
    saved_model = Model.from_checkpoint(result.best_checkpoint)
    replayable = TrainingExperiment(
        model=saved_model, data=data, task=task, config="default",
    )
```

For small MPRA/classification inputs, the approved target is
`Data.from_arrays(seq, targets, tracks=track_table, sequences=sequence_table)`.
Keep the new object returned by `.to_zarr(path)` for exportable use; the original
in-memory Data is unchanged. Tutorial migration, config/runtime implementation,
and the separate interpretation prerequisite are outside P01.
