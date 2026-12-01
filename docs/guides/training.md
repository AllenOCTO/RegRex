# Training

!!! tip "TL;DR"
    ```bash
    uv run python regrex/train.py data=demo/single_species datamodule=demo/default trainer.max_epochs=5 name=test
    ```

## How training works

`regrex/train.py` uses Hydra to assemble a training pipeline:

1. Instantiates a data module (zarr dataset + dataloaders)
2. Builds a model via `BaseLightningModule` (wraps any `BaseModel` architecture)
3. Sets up callbacks (checkpointing, early stopping, LR monitoring, visualizations)
4. Trains with PyTorch Lightning

All parameters come from `conf/config_train.yaml` and its referenced config groups.

### Worked Python example

The [Enformer training tutorial](../generated/tutorials/train_enformer.ipynb) uses
`regrex.Data`, `regrex.Model` and `regrex.experiments.Training` to train from
scratch on the full human barnyard dataset. It runs only four training batches,
reloads the best checkpoint and checks predictions on an untouched test window.
It reuses a prepared dataset by default and includes explicitly opt-in
TFRecord preparation for this recipe. A CUDA GPU with BF16 support is required.
The example teaches the API, not a converged model or a parity benchmark.
The public Python API currently supports one species per training run, so this
example is human-only even when the input store also contains mouse.
The pretrained-model section loads the public Enformer and plots measured versus
predicted profiles as a separate example of a model trained at large scale.
The advanced CLI section shows illustrative one-epoch human/mouse training
followed by a one-epoch human-only warm start. Adapt the epoch budget, learning
rate and scheduler to your experiment. Its multi-GPU examples identify the
device count, per-GPU batch size, accumulation and DDP strategy settings to change.

### Scientific metadata requirements

Omitted declarations remain unknown: neither `continuous` nor unstranded is inferred.
The API preview reports missing declarations only when the requested operation needs
them. API execution and CLI training enforce the same dataset requirements.

Both execution paths require an explicit `task.requires` declaration. For a task
with no constraints, declare `requires: {data: {}, model: {}, augment: {}}` and
disable RC. Omitting `requires` or setting it to null leaves compatibility unknown
and blocks execution.

| Operation | Required declarations |
| --- | --- |
| Training without RC (including `reverse_complement: {p: 0}`) | No strand declaration needed. |
| Training with RC | Explicit strandedness and task RC compatibility. Unstranded tracks still undergo geometry checks; stranded tracks also require valid `track_strand_pair` metadata. |
| Task with `requires.data.target_kind` | Explicit kind of the selected target array. |

Scalar `peak_regression` accepts declared `continuous` or `counts` targets, not a
kind guessed from storage dtype. Its packaged RC policy accepts only explicitly
unstranded tracks. `counts` retains the selected loss's integer/nonnegative value
checks; floating-point storage alone does not imply continuous measurements.

Checkpoint `data_metadata` provenance records current target declarations (unknown
kinds as null) and the strand annotation variable (null when absent), not assumed
defaults. Source data is unchanged. See
[repairing missing declarations](data-preparation/single-species.md#repair-missing-declarations-without-rebuilding)
to annotate an existing store, then reconstruct the Data and Training objects.

## Startup validation and opt-in benchmarking

Measure an **existing** store from the repository environment; this does not build
data or start training. Stop all writers before running it. Start with a small
existing store, then explicitly opt into a representative store. The baseline
hashes **all stored DNA rows** twice. Shared setup performs full dataset-integrity
checks once unless a current certificate already proves them.

```bash
uv run python scripts/benchmark_data_startup.py --help
uv run python scripts/benchmark_data_startup.py \
        --store /path/to/existing.zarr --species human \
        --split-column split --preview-rows 100 --repeats 3
```

The split column must already have annotation role `split` and use the stored
`train`/`val`/`test`/`unassigned` assignments. Training startup requires at least
one train row; an empty validation split is allowed. `--preview-rows` defaults
to 100 and must be between zero and the species row count. It limits only the
preview/projection scenarios, **not** the training startup integrity checks.

| Scenario (`--scenario`) | Work measured |
|-------------------------|---------------|
| `independent_train_val` | Two independent `SingleSpecieDataset` constructors, train then val, with full verification enabled and both datasets alive together; baseline without a shared session. |
| `shared_setup_train` | Fresh `ZarrDataModule` construction plus `setup("train")`, sharing one `ValidationSession` across train and val; no test dataset or data-loader iteration. |
| `positional_preview` | Fresh `Data(path).select(species=...).isel(sequences=range(k)).preview()`. No sequence values, IDs or sequence annotations are needed; a declared strand role can require verified tracks. |
| `training_data_projection` | Fresh positional selection plus split choice, preview, verified track IDs, and `training_data(...)`; exact partition counts from the selected rows of the split column. No model construction. |

Shared setup discovers the sibling certificate automatically.
Use `--validation-certificate /path/to/certificate.json` for an external one.
The benchmark never creates certificates.

All four run in table order by default. Isolate the baseline/shared comparison or
request only lightweight previews:

```bash
uv run python scripts/benchmark_data_startup.py \
        --store /path/to/existing.zarr --species human --split-column split \
        --scenario independent_train_val shared_setup_train --repeats 3
uv run python scripts/benchmark_data_startup.py \
        --store /path/to/existing.zarr --species human --split-column split \
        --preview-rows 10 --scenario positional_preview training_data_projection
```

### Reading the evidence

Each operation emits one JSON line through `logger.info` to stdout; library logs
remain on stderr. Records include elapsed `perf_counter` seconds,
`peak_traced_python_bytes` from a fresh `tracemalloc` interval, counters, and a
small result summary. **This is not RSS or overall peak memory:** tracing does
not include all native allocations or pre-existing allocations. Imports, explicit
garbage collection, patch installation and JSON logging are outside the timed
operation; instrumentation/tracing overhead is inside. Disable pre-existing
tracemalloc tracing when launching the script.

Temporary wrappers count real sequence-hash traversals and yielded hash
rows, `_read_annotation` calls and successful loads, annotation schema checks,
`annotation_digest` calls, and `check_store_alignment` calls. `alignment_id_rows` counts the already-loaded
IDs passed to the sequence alignment check, not an extra read or an estimate from
array shape. Projection counters record returned rows and values, not physical
I/O: Zarr may decode full chunks. Call counters include failed attempts; hash-row,
annotation-load and projection-row counters count successful returns only.
Hash rows count successfully yielded batches, including batches completed before
a later read failure; batch count and peak batch rows are recorded separately. On
failure, the script logs a partial record and exits nonzero; patches are restored.
`file_fingerprint_calls` and `file_fingerprint_seconds` separately measure the
filesystem walks used to establish version identity, including failed attempts.
These walks inspect file metadata, not DNA contents, but remain O(number of
filesystem objects). Certified startup is not constant-time or I/O-free.

Metadata counters expose the cost of metadata consistency checks alongside the saved scans:
`root_metadata_opens` counts successful `zarr.open_group` calls returning a root,
`layout_species_visits` counts root children yielded by `Group.group_keys`,
`array_metadata_visits` counts array entries yielded by `Group.arrays`, and
`annotation_presence_checks` counts registered-generation presence checks.
These are logical operations, **not** physical requests, bytes transferred, or a
complete accounting of metadata I/O. In particular, a remote backend may perform
multiple requests for one operation. Shared setup can open more metadata handles
than standalone construction even though it hashes fewer DNA rows.

The shared scenario also records `validation_report` (`statuses`, `reused_annotations`,
`cache_hits`, `elapsed_seconds`, `completed`, `validation_source`).
`statuses` records checks executed by this process; `reused_annotations` lists
entries whose integrity was established by a certificate, run receipt or another
rank instead. Certified shared setup performs zero DNA hashes, annotation schema
checks, annotation digests, and ID-alignment reads. It still loads annotation
values needed for track names, splits and masks.
The report describes that setup, not a reusable
certificate; its elapsed interval differs from the outer benchmark interval.
Compare actual counters before interpreting timings. Repeats create fresh objects
and validation sessions but share process, OS and filesystem caches. Run scenarios
in separate invocations or reverse their order to investigate order effects;
neither provides a guaranteed cold-cache measurement. There are no CI timing
thresholds or recorded performance claims here.

### Dataset certificates and run-scoped validation

Call `regrex.data.storage.validation.finalize_dataset(store_path)` after preparation,
with no readers or other writers. It verifies every species' sequence hashes,
duplicate policy, annotation schemas, digests and alignment, then atomically
publishes `<store>.validation.json` beside the store. It also records a version
marker in the store. A failed finalization does not publish a new certificate.
Target values are not scanned or certified beyond the existing structural checks.

For a read-only store, pass `read_only=True` and an explicit external
`certificate_path`. This leaves store files unchanged. Pass that path as the
`ZarrDataModule.validation_certificate` option when training; its default is
`None`, which discovers the sibling certificate.

| Report source | Dataset integrity evidence |
|---------------|------------------------|
| `fresh` | The process performed full integrity checks during this setup. |
| `certificate` | A current local certificate supplied DNA and annotation integrity; those checks were not repeated. |
| `run` | An unchanged local store reused a successful check from this training invocation. |
| `distributed` | Rank 0 supplied the evidence after all ranks agreed on dataset state and scope. |

Standalone `setup("train")` calls start fresh sessions. Lightning `fit` starts a
new run and may reuse its receipt for the following held-out `test`; a subsequent
independent `fit` checks afresh. API/CLI training explicitly manages one run
across both finetuning stages. Custom multi-fit workflows can pair
`begin_validation_run()` and `end_validation_run()` in a `try`/`finally`.
Receipts remain in memory, never in a global cache.
Pre-launch model metadata discovery also reuses a matching certificate. Without
one, it verifies track annotations only; DNA verification stays in distributed setup.
With `verify_annotations=False`, metadata discovery skips certificate lookup and
track digest/alignment checks, matching setup's opt-out. Annotation schema and
model geometry requirements still apply when loading the metadata.

Distributed setup uses a Gloo control group after Lightning initializes the
process group. With matching filesystem fingerprints, rank 0 performs full integrity
checks once or accepts a current certificate; other ranks reuse that evidence.
Without fingerprints, every rank performs full checks on its own store and reports
`fresh` validation; matching metadata alone cannot establish identical DNA.
All ranks still load required
annotation values and check run-specific requirements, including requested splits,
target selection, geometry and augmentations. Read errors and setup failures are
exchanged before datasets become available. `validation_timeout` defaults to
300 seconds and must be positive and finite; increase it for a fresh scan that
takes longer. It bounds collective waits, not a stalled filesystem call.

### Required-scan memory

`tqdm` reports DNA rows (updated per batch) and annotation columns, including the
current column name, during validation, publication and finalization. Bars are
hidden when stderr is not a terminal. Certificate/receipt reuse skips these
scans; distributed setup runs them only on the validating leader. Metadata,
schema/alignment checks and duplicate indexing have no bars, so scan progress
is not an overall validation percentage.

Changed or uncertified stores receive full verification. Those scans:

- Compare DNA hashes in batches; only publication materializes all computed hashes.
- Budget sequence bytes **and hash output** at 64 MiB per batch, with at least
    one complete row. Zarr may decode larger physical chunks.
- Hash numeric annotation columns in 64 MiB blocks without whole-column byte
    copies. Conversion buffers may coexist; strings are encoded individually.
- Use array-based duplicate indexes instead of per-row Python dictionaries/lists.

Duplicate checking stays entirely in RAM: there is no temporary-disk spill.
Indexes and loaded annotations grow with row count. These are **buffer budgets,
not total-memory limits or out-of-core validation**.
Batching does not affect hash and digest formats (little-endian bytes and
canonical NaNs), duplicate policies, conflict and ID ordering or mismatch
counts, so certificates do not depend on these buffer budgets.

The synthetic regression tests cover numeric buffer bounds, integer/one-hot hash
serialization, cross-batch mismatch reporting, duplicate diagnostic ordering,
and a 4 MiB auxiliary-allocation budget for 20,000 preloaded coordinate-aware rows.
That budget measures `tracemalloc` allocations during duplicate checking only;
it excludes the input annotations, DNA reads and some native allocations.
Use the existing-store startup benchmark to measure your actual workload.

### Trust boundary and limits

- Certificates cover full registered sequence and track integrity: DNA hashes,
    duplicate policy, annotation schemas/digests, row counts and stored ID
    alignment. Startup checks dataset identity and scope before reusing that proof.
    No checks are sampled. Bounded metadata guards remain when opening arrays;
    current model/configuration compatibility is not certified by a dataset certificate.
- Certificates are trusted local artifacts, **not content signatures or enforced
    immutability**. Identity includes source path, validator version, scope,
    metadata, annotation inventory, and local file names, inodes, sizes, and
    nanosecond modification/change times. This detects ordinary out-of-band writes;
    it is not protection against a malicious writer or unreliable filesystem
    metadata. Keep certificate files under the same trust boundary as the data.
- Supported writers revoke the version before mutation, including writes that
    subsequently fail. Missing, malformed or stale certificates trigger a fresh
    check. Copies and path changes require re-finalization.
- Remote stores and stores with symlinks cannot use certificates or cross-stage
    receipts: without a reliable file fingerprint they check afresh at each setup.
    In distributed setup every rank checks its own data in this case; a failure
    aborts setup on all ranks. Ranks must still agree on source path, scope and
    metadata. When fingerprints are available, differing filesystem identities
    (such as rank-local copies or different inode views) fail closed rather than
    sharing evidence.
- Concurrent writers are unsupported. Keep the store unchanged throughout
    finalization, benchmarking and training. A file fingerprint is not a snapshot.
- `ValidationSession` and `ValidationReport` live in `regrex.data.storage.validation_session`;
    the full validator is in `annotation_storage`. Intermediate metadata consistency checks
    inspect only the species being constructed; the final check covers all selected species.
- Certificates do not declare scientific meaning. Missing target kind and strand
    remain unknown. API/CLI training checks task requirements on every rank before
    exposing training datasets, even when a certificate or run receipt is reused.
    RC with positive probability requires explicit strands, compatible geometry,
    task permission, and valid channel pairing; disabled RC does not require strands.
- Positional preview is **not certified**. It defers full sequence validation to
    execution. Exact training partition counts still read the selected split-column
    values (all rows when the full view is selected); they are not inferred from
    inventory metadata. Execution requires full integrity evidence, either freshly
    verified or supplied by a matching certificate or coordinated run receipt.
- The script only reads existing stores. It never builds, publishes, converts or
    changes dataset layouts, and never starts workers or trains a model.

## Basic training

### Enformer (default)

```bash
uv run python regrex/train.py \
    data=demo/single_species datamodule=demo/default \
    trainer.max_epochs=5 \
    name=enformer_test
```

### DilatedCNN

DilatedCNN and CREsted predict one output bin per track, so the scalar
`task=peak_regression_poisson` needs a scalar dataset with one output bin. The
profile store `data=demo/single_species` does not fit; these examples use the scalar
toy store, which you build once with
`uv run python -m regrex.data.preparation.zarr_build preprocess=demo/single_species_scalar_output`.
For a worked run on real data, see
[Train a DilatedCNN on human motor-cortex data](../generated/tutorials/train_dilated_cnn_peak_regression.ipynb).

```bash
uv run python regrex/train.py \
    model=dilated_cnn \
    task=peak_regression_poisson \
    data=demo/single_species_scalar_output datamodule=demo/default \
    trainer.max_epochs=5 \
    scheduler=linear_warmup_linear_decay \
    name=dilated_cnn_test
```

### CREsted-style DilatedCNN

Selecting the CREsted model applies `1e-5 * sum(weight**2)` to the stem and
dilated convolution kernels. Optimizer selection is separate: the default
training setup uses AdamW, while `training=crested` selects Adam without weight
decay:

```bash
uv run python regrex/train.py \
        model=crested \
        task=peak_regression_poisson \
        training=crested \
        data=demo/single_species_scalar_output datamodule=demo/default \
        trainer.max_epochs=5 \
        name=crested_test
```

In Python, pass `config="crested"` to select Adam without weight decay. Kernel
L2 defaults to `1e-5` with or without that argument. Here `data` is a
`regrex.Data` selection with a split and scalar targets:

```python
from regrex import Model
from regrex.experiments import Training

training = Training(model=Model("crested"), data=data, task="peak_regression_poisson", config="crested")
```

For a reusable training config, compose the same options from `config_train`:

```yaml
defaults:
    - config_train
    - override model: crested
    - override task: peak_regression_poisson
    - override training: crested
    - _self_
```

### Borzoi

```bash
uv run python regrex/train.py \
    model=borzoi training=borzoi_reference \
    data=single_species datamodule=profile \
    trainer.max_epochs=5 \
    name=borzoi_test
```

The Borzoi model preset applies the
[published Borzoi example's](https://github.com/calico/borzoi/blob/main/examples/params.json)
L2 coefficients by default: `2e-8` for general kernels and `1e-8` for transformer
kernels. This applies to `model=borzoi` on the CLI and `Model("borzoi")` in
Python without changing the optimizer. Select `training=borzoi_reference`
or pass `config="borzoi_reference"` in Python to also use Adam at `6e-5` with
no weight decay, 20,000 optimizer steps of linear warmup, global
gradient-norm clipping at `0.15`, and the
[reference model selection](#borzoi-reference-selection).

The preset does not select the loss or augmentation. The command above uses
plain Poisson loss and reverse complementation without shifts. To approximate
the reference recipe more closely, select `loss=poisson_multinomial` (which uses
`total_weight=0.2`) and, with compatible split annotations and stored shift flanks,
`datamodule=published` (reverse complementation and shifts up to 3 bp). The preset
does not match the reference batch size; it is a starting point for comparisons,
not a reproduction of the published run.

#### Borzoi reference selection

`training=borzoi_reference` also selects and stops like the Borzoi reference
trainer (baskerville, with calico/borzoi `examples/params.json`):

- checkpointing and early stopping monitor `val__weighted_r_r2` in max mode, with
  `min_delta: 0`;
- training runs for at least 130 epochs and at most 180 epochs;
- training stops after 31 epochs without a new best;
- `trainer.sync_batchnorm=true`.

`model.weight_init=reference` initialises a new Borzoi like the reference:

- Keras `lecun_normal` for convolution, dense and head kernels;
- `he_normal` for the transformer tower, including the attention's relative-position
  biases;
- zero attention output projections, as in the TensorFlow attention layer, so each
  attention block starts as an identity residual;
- zero biases.

The default `pytorch` keeps PyTorch's and borzoi-pytorch's layer initialisation.
Pretrained and checkpoint weights are never reinitialised.

```bash
uv run python regrex/train.py \
    model=borzoi model.weight_init=reference \
    data=borzoi_paper datamodule=published data.zarr_root=/path/to/dataset.zarr \
    loss=poisson_multinomial \
    training=borzoi_reference trainer=ddp trainer.devices=8 \
    name=borzoi_reference
```

`val__weighted_r_r2` is the sum over species of `track_r + 0.25 * track_r2`:

- `track_r` is each track's Pearson r over every valid position of every
  validation sequence, averaged over tracks (NaN tracks skipped).
- `track_r2` is the coefficient of determination `1 - SSE / Syy` on the same
  pooled values. It is not r squared.

Both are computed in the stored target space. Change the weights with
`r_weight`/`r2_weight` on the `PooledTrackPearsonR2` entry in
`conf/metrics/profile_regression.yaml`.

Lightning counts patience differently from baskerville. Baskerville stops before
epoch `ei` when `ei >= train_epochs_min` and more than `patience` epochs have
passed without improvement. Lightning stops once its wait count reaches
`patience`. Baskerville's patience 30 is therefore Lightning patience 31.

Stock Lightning early stopping also latches a stop signal raised before
`min_epochs`, so training would end at epoch 130 even after a later improvement.
The preset uses `MinEpochsEarlyStopping` instead, which checks patience again at
each epoch after `min_epochs`. A NaN statistic counts as no improvement
(`check_finite: false`), as in baskerville. One deliberate difference: a NaN epoch
is never the best checkpoint. If the first epoch scores NaN, baskerville keeps it
as the best for the rest of training, because no later score compares greater
than NaN, and stops at epoch 130. Here an epoch with a NaN score gets no ranked
checkpoint (`FiniteScoreModelCheckpoint`). Until the first finite score, the run
has no best checkpoint, only `last.ckpt`. The first finite score then becomes the
best, and patience counts from there. This parity holds for validation once
per epoch (`val_check_interval: 1.0`). The paper's TensorFlow trainer was not
available, so this is baskerville's PyTorch rule.

Synchronised batch norm takes effect only under DDP. On one device, BatchNorm
layers are unchanged.

Under DDP, validation uses Lightning's padded `DistributedSampler`. A
multi-species validation epoch has `N` bundle indices, where `N` is the largest
species' row count. When `N` does not divide evenly across `W` ranks, the sampler
adds `(-N) mod W` extra indices, at most `W - 1`, by cycling from index 0 until
the padding is filled. If `N` is at least that padding, the first `(-N) mod W`
indices are scored twice. If `N` is smaller, some are scored more often: with 2
indices on 8 ranks, the sampler yields `0,1,0,1,0,1,0,1`. A repeated index repeats
the row of each species that has one at that index. The same rows repeat every
epoch, but their effect on the statistic depends on that epoch's predictions, so
the comparison between epochs, and therefore the selected checkpoint, can shift
slightly. It affects every validation metric. For the Borzoi paper split on 8 GPUs
(6,910 bundles), 2 of 6,910 human and 6,318 mouse rows are scored twice.

Precision stays at the default `trainer.precision=bf16-mixed`. Use
`trainer.precision=16-mixed` or `trainer.precision=32-true` to override it.

### Kernel L2 regularization

Explicit L2 is a training loss term, separate from optimizer weight decay. It is
disabled by default unless the selected model or training preset supplies a
coefficient. To disable CREsted's kernel penalty, set
`regularization.l2.kernels=0`. For Borzoi, also set
`regularization.l2.transformer=0`. You can set custom coefficients through
training overrides, for example:

```yaml
regularization:
  l2:
    kernels: 2e-8
    transformer: 1e-8
optimizer:
  weight_decay: 0.0
```

The same keys work in Python `Training(..., overrides=[...])` and on the CLI:
`regularization.l2.kernels=2e-8 regularization.l2.transformer=1e-8 optimizer.weight_decay=0`.
For DilatedCNN, only the `kernels` group is supported; leave `transformer` at zero.
Other models and cut points require explicit kernel declarations before enabling L2.

The shared loss sums squared kernel weights, counts the shared backbone once, and
averages only the species heads contributing to the current objective. Biases and
normalization parameters are excluded. DilatedCNN excludes its dense readout;
Borzoi also excludes separable kernels. Head adapters select their active
replacement head, and declared cut points exclude unused downstream modules.
Frozen eligible kernels remain in the penalty but receive no gradients.

Training and validation log data loss as `train__loss` / `val__loss`, and the
penalty separately as `train__regularization_loss` / `val__regularization_loss`.
The optimized loss is their sum, with the existing equal-species averaging for
multi-species objectives. Logged multi-species data loss remains weighted by
supervised count. Coefficients are saved in training configuration and checkpoint
hyperparameters; no regularization tensors are added to the model state.

### AlphaGenome

```bash
uv run python regrex/train.py \
    model=alphagenome \
    data=single_species datamodule=profile_small_batch \
    data.zarr_root=/path/to/alphagenome_data.zarr \
    trainer.max_epochs=5 \
    name=alphagenome_test
```

The dataset's `sequences` annotation must be registered in the Zarr store's annotation inventory.

AlphaGenome exposes one prediction-space setting for both integer and one-hot
inputs:

| `model.prediction_space` | Upstream flag | Use |
|--------------------------|---------------|-----|
| `experimental` (default) | `return_scaled_predictions=False` | Raw BigWig targets, standard RegRex Poisson training, inference, design, and interpretation |
| `model` | `return_scaled_predictions=True` | Custom losses that also scale targets with the AlphaGenome head's target-scaling transform |

The default is `experimental` because RegRex stores binned BigWig measurements
without AlphaGenome's target transform and compares predictions directly with
those targets. Request the alternate space with
`model.prediction_space=model`; predictions and targets must always use the
same space.

!!! warning "Compatibility for existing AlphaGenome results"
    Standard `forward()` training and inference already used experimental space
    and do not need rerunning. Before this fix, `forward_onehot()` instead used
    model space. Re-score persisted AlphaGenome design, gradient attribution,
    variant/evaluation, or interpretation results produced through
    `forward_onehot()`. Standard training runs and scalar MPRA adapter runs are
    unaffected.

    `prediction_space` is not stored in Lightning checkpoints — it comes from
    the Hydra config at load time. `model=alphagenome_from_checkpoint` has no
    `prediction_space` option, so a checkpoint reloaded through it always
    predicts in the default `experimental` space. To continue a run trained with
    `model.prediction_space=model`, keep `model=alphagenome
    model.prediction_space=model` and resume with
    `+resume_from_checkpoint=/path/to/last.ckpt`. When finetuning the pretrained
    weights with `--config-name config_finetune_alphagenome`, set
    `finetuning.pretrained_model.prediction_space=model`.

## Key configuration options

### Model

| Override | Description |
|----------|-------------|
| `model=enformer` | Enformer architecture (196,608 bp input, 896 output bins) |
| `model=dilated_cnn` | Dilated CNN (2,114 bp input, GAP pooling, 1 output bin) |
| `model=borzoi` | Borzoi architecture (524,288 bp input, 6,144 output bins) |
| `model=alphagenome` | AlphaGenome architecture (1,048,576 bp input, 8,192 output bins) |

### Data and loading

For Zarr training, `conf/data/` selects dataset identity (`zarr_root`, `species`,
`mode`). `conf/datamodule/` selects the `ZarrDataModule` target, batch/worker and
memory settings, sampling, splits, augmentation, and the `${seed}` reference.
Loading presets use `# @package data`: both groups compose into the same
`data.*` node. Select the dataset and loading preset together; key overrides
such as `data.batch_size=4` and `data.zarr_root=/path/to/dataset.zarr` apply there.

| Override | Description |
|----------|-------------|
| `data=single_species datamodule=profile` | Human dataset, chromosome splits, batch size 12 |
| `data=single_species datamodule=scalar` | Human dataset, chromosome splits, batch size 1024 |
| `data=single_species datamodule=profile_small_batch` | Human dataset, chromosome splits, batch size 8 |
| `data=single_species_specific datamodule=scalar_specific` | Mouse specificity-filtered chromosome splits, no augmentation |
| `data=demo/single_species datamodule=demo/default` | Profile toy store, chr20/21/22 splits |
| `data=demo/single_species_scalar_output datamodule=demo/default` | Scalar toy store, chr20/21/22 splits |
| `data=demo/narrow datamodule=demo/synthetic` | Synthetic scalar store (2,114 bp), chrA/B/C splits |
| `data=demo/wide datamodule=demo/synthetic` | Synthetic binned store (16,384 bp, 128 bins), chrA/B/C splits |
| `data=demo/multi_species datamodule=demo/multi_species` | Primate dataset, annotation splits |
| `data=basenji_barnyard_131k datamodule=published` | Basenji2 windows, annotation splits and shift augmentation |
| `data=enformer_barnyard datamodule=published` | Enformer windows, annotation splits and shift augmentation |
| `data=borzoi_paper datamodule=published` | Borzoi windows, annotation splits and shift augmentation |
| `data.batch_size=N` | Override batch size |

Presets under `demo/` (`data=demo/...`, `datamodule=demo/...`, `preprocess=demo/...`)
use the bundled test fixture, the synthetic stores from `scripts/create_toy_dataset.py`
or a small toy store you supply. They verify an installation or a config change rather
than train a useful model, and the nested group keeps them apart from the real example
presets, as `generator=demo/ledidi` does for generation.

Set the mandatory `data.zarr_root` for datasets without a bundled store.
Complete table-data presets (`lentimpra`, `sequence_classification`) supply
their own datamodule settings and use no loading group. Their dedicated
fine-tuning configs select them directly; with `config_train`, use
`data=lentimpra '~datamodule'` to omit its default loading group.

### Training setup

The `training` group selects the optimizer, scheduler, trainer, training
callbacks, learning rate and matmul precision. Fine-tuning setups also set
`finetuning.freezing`, and the MPRA setup sets `two_stage`.

| Setup | Optimizer | Scheduler | Learning rate | Precision | Stages | Used by |
|-------|-----------|-----------|---------------|-----------|--------|---------|
| `default` | `adamw` | `warmup` | `1e-4` | `highest` | one | `config_train` |
| `crested` | `adam` | `warmup` | `1e-4` | `highest` | one | opt-in |
| `borzoi_reference` | `adam` | `warmup` (20,000 steps) | `6e-5` | `highest` | one | opt-in |
| `finetune` | `adam` | `warmup` | `1e-4` | `medium` | one, head only (`unfreeze_groups: [head]`) | `config_finetune*` |
| `mpra_probe_then_unfreeze` | `adam` (`weight_decay: 1e-6`) | `constant_lr` | `3e-4` | `medium` | probe, then unfreeze `encoder` | `config_finetune_alphagenome_mpra` |

`mpra_probe_then_unfreeze` also sets `trainer.accumulate_grad_batches: 4`,
`save_top_k: 1`, `save_last: false` and early-stopping patience 5. It omits
learning-rate monitoring.

Select a setup in a config's defaults list, for example `- training: finetune`.
The entry comes before `task` so training callbacks precede task diagnostics.
Building-block and value overrides still apply, for example `optimizer=adamw`,
`scheduler=constant_lr`, `learning_rate=5e-5` or
`finetuning.freezing.unfreeze_groups=[embedders,head]`.

#### Configuration precedence

Hydra merges settings in defaults-list order; later values win. The training
setups and task presets use `# @package _global_`, so they can contribute values
to the same root keys. For example, a custom task setting `learning_rate: 5e-5`
overrides the earlier `training: finetune` value of `1e-4`.

Learning rate, matmul precision and most freezing settings come from the
training setup, so a later group in the defaults list overrides them. A caller's
own `_self_` values win only when `_self_` comes after that group.

To make an experiment's choice explicit, set the value in a wrapper config
after including the caller, with `_self_` last:

```yaml
defaults:
  - config_finetune
  - _self_

learning_rate: 1e-4
```

Explicit CLI value overrides such as `learning_rate=1e-4` take precedence over
the composed YAML settings.

### Training parameters

| Override | Description | Default |
|----------|-------------|---------|
| `trainer.max_epochs=N` | Number of epochs | config-dependent |
| `trainer.devices=N` | Number of GPUs | auto |
| `trainer.accelerator=cpu` | Force CPU | auto |
| `learning_rate=1e-4` | Learning rate | `1e-4` |
| `seed=42` | Random seed | `42` |

### Scheduler

| Override | Description |
|----------|-------------|
| `scheduler=warmup` | Linear warmup + constant (default) |
| `scheduler=linear_warmup_linear_decay` | Linear warmup + linear decay |
| `scheduler=linear_warmup_cosine_annealing` | Linear warmup + cosine decay |

### Prediction task

The `task` group selects a loss, an ordered metric set and diagnostic callbacks.
These compose into the top-level `loss`, `metrics` and `callbacks` nodes;
`task.name` and `task.target_array` describe the prediction task.

| Task | Loss | Metrics |
|------|------|---------|
| `profile_regression` | `poisson` | `profile_regression` |
| `profile_regression_multinomial` | `poisson_multinomial` | `profile_regression` |
| `peak_regression` | `cosinemselogloss` | `scalar_regression` |
| `peak_regression_poisson` | `poisson` | `scalar_regression` |
| `mpra_regression` | `mse` | `scalar_regression` |
| `sequence_classification` | `cross_entropy` | `classification_multiclass` |

Select a recipe with `task=peak_regression_poisson`, for example for scalar
DilatedCNN output. Building-block overrides such as `loss=mse`,
`loss.reduction=sum` and `metrics=scalar_regression` apply independently.
Profile and peak tasks select `callbacks.correlation_heatmap` and
`callbacks.visualize_tracks`; MPRA and classification tasks select neither.
Callback key overrides such as `callbacks.visualize_tracks=null` disable a
callback. Checkpointing, early stopping and learning-rate monitoring come from
the [training setup](#training-setup).

### Loss

| Override | Description |
|----------|-------------|
| `loss=poisson` | Per-element Poisson NLL (default). Matches Enformer's training objective. |
| `loss=poisson_multinomial` | Borzoi's Poisson-multinomial: a Poisson term on the per-track total plus a multinomial term on the per-bin profile shape. |

`poisson` treats every `(bin, track)` element as an independent Poisson regression.
Enformer trains exactly this way, so `loss=poisson` reproduces its objective.

`poisson_multinomial` (Borzoi) splits the profile into **magnitude** (Poisson on the
per-track sum over bins) and **shape** (a multinomial over the bin/position axis),
combined as `multinomial + total_weight * poisson_total`. At `total_weight=1` the two
formulations are algebraically identical to `poisson`; Borzoi trains at `total_weight=0.2`
(the default here), which up-weights the shape term and sharpens the predicted profile
along the genome. Use it to reproduce Borzoi-style training or whenever profile shape
along the bin axis matters. It does **not** supervise cross-cell-type specificity — the
multinomial is over positions, not tracks.

## Multi-species training

Multi-species mode trains a shared encoder with species-specific output heads.
Create your own data config following the [multi-species data preparation guide](data-preparation/multi-species.md) and pass it via `hydra.searchpath`:

```bash
uv run python regrex/train.py \
    hydra.searchpath=[file:///path/to/my/configs] \
    data=my_multi_species \
    trainer.max_epochs=20 \
    name=multi_species_run
```

## Resume from checkpoint

```bash
uv run python regrex/train.py \
    data=single_species datamodule=profile \
    +resume_from_checkpoint=/path/to/checkpoint.ckpt \
    name=resumed_run
```

### Weights-only warm starts

The CLI also accepts `+warm_start_from=<checkpoint>` for a trusted checkpoint
with a declared model architecture. Lightning strictly restores its network;
a fresh optimizer, scheduler and training step counter come from the new run.
The checkpoint supplies the architecture and complete track identities, while
`data.species` selects which species to train. Active-species track order and
input geometry must match the data. Use the existing finetuning path for adapted
models.

A warm start is rejected if a full-state resume checkpoint is selected, either
through `resume_from_checkpoint` or an existing `last.ckpt` in the run's or
configured checkpoint directory. To warm-start, clear the explicit resume path
and use fresh output and checkpoint directories; Python callers of `fit` can
instead pass `resume=False`. To resume an interrupted run with its optimizer
and step state, remove `warm_start_from`.

### Stable checkpoints and auto-resume

Checkpoints are saved to a **stable directory** derived from config:

```text
hydraruns/<name>/checkpoints/
```

The `ModelCheckpoint` callback resolves it as `${hydra:runtime.output_dir}/checkpoints`.
The experiment name determines the run directory — same name always maps to the
same directory, enabling seamless resume across restarts.

`last.ckpt` is always kept (via `save_last: true` on the `ModelCheckpoint`
callback).  On the next launch, if `resume_from_checkpoint` is not explicitly
set, the training script automatically detects `last.ckpt` and resumes from it.
Optimizer and LR-scheduler state are included in Lightning checkpoints by
default, so learning rate schedules continue from where they left off.

### W&B run continuity

When training starts, the W&B run ID is written to
`hydraruns/<name>/wandb_run_id.txt`.  On resume, the same file is read and
the existing W&B run is continued (`resume="allow"`), keeping metrics and
logs in a single run across restarts.

## Multi-GPU training

Lightning automatically uses all available GPUs. To control GPU count:

```bash
uv run python regrex/train.py \
    data=single_species datamodule=profile \
    trainer.devices=2 \
    name=multi_gpu_run
```

## Outputs

One directory per experiment, fully managed by Hydra:

- `hydraruns/<name>/` — experiment directory (stable across restarts)
  - `checkpoints/` — checkpoint directory
    - `last.ckpt` — most recent checkpoint (used for auto-resume)
    - `<epoch>-<val_loss>.ckpt` — top-k epoch checkpoints
  - `wandb_run_id.txt` — persisted W&B run ID for continuity
  - `.hydra/` — Hydra config snapshot

## Callbacks

Default callbacks (the [training setup](#training-setup) and the
[prediction task](#prediction-task) select them):

| Callback | Purpose |
|----------|---------|
| `learning_rate_monitor` | Logs learning rate to W&B |
| `model_checkpoint` | Saves best and last checkpoints |
| `early_stopping` | Stops training when validation loss plateaus |
| `correlation_heatmap` | Logs per-track correlation heatmaps |
| `visualize_tracks` | Plots predicted vs actual tracks |

Figure callbacks upload to W&B. Without a W&B logger they save PNG files to
`figures/` in the run's log directory, for example
`lightning_logs/version_0/figures/` beside `metrics.csv`.

Disable a callback by setting it to null:

```bash
uv run python regrex/train.py callbacks.early_stopping=null
```

## W&B logging

Metrics are logged with double-underscore grouping:

- `train__loss`, `val__loss`, `test__loss`
- `val__corr`, `test__corr` (mean Pearson correlation)
- `val__corr__<track_name>` (per-track correlation)
- `train__corr__<track_name>_epoch` (per-track training correlation, once per epoch)
- `val__track_r`, `val__track_r2` (profile tasks: pooled per-track r and R², track means)
- `val__weighted_r_r2` (profile tasks: Borzoi selection statistic, summed over species)

Multi-species runs suffix each per-species metric with the species name, for example
`val__track_r__human`.

Training metrics are logged per step and per epoch as `train__corr_step` and
`train__corr_epoch` (with `__<species>` in multi-species runs). Per-track training
values are logged once per epoch, as `train__corr__<track_name>_epoch`, so their cost
does not grow with the number of tracks per step. Each is the mean of the batch values
weighted by supervised rows, `sum(value * rows) / sum(rows)` over every batch on every
GPU, reduced with one all-reduce at the end of the epoch.

The aggregate keys use Lightning's epoch mean. Under DDP on the Gloo backend it
truncates the mean supervised-row count per GPU to an integer, so an aggregate can
differ slightly from the mean of its per-track values.

!!! warning "Multi-species `species_batching: single`"
    Per-species training metrics (`train__loss__<species>`, `train__<metric>__<species>`) are
    logged per epoch only, with no `_step` columns; `train__loss_step` is the loss of the one
    species trained in that step. See
    [One species per optimizer step](data-preparation/multi-species.md#one-species-per-optimizer-step).

To disable W&B, remove the logger group, or keep it and set `WANDB_MODE=disabled`:

```bash
uv run python regrex/train.py ~logger
WANDB_MODE=disabled uv run python regrex/train.py
```
