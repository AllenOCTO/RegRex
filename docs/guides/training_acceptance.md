# Training acceptance cases

!!! tip "TL;DR"
    ```bash
    # DilatedCNN, Enformer and Borzoi on CPU: under 3 GB of RAM
    uv run pytest tests/integration/test_training_acceptance_models.py -m "not heavy" --no-cov
    # AlphaGenome at full width: ~38 GB peak RAM, ~10 GB of temporary checkpoints
    uv run pytest tests/integration/test_training_acceptance_models.py -m heavy --run-heavy --no-cov
    ```

These cases show that DilatedCNN, Enformer, Borzoi and AlphaGenome train from scratch and
finetune from a checkpoint through the core `regrex/train.py` path. They are the
acceptance gates for the public Training API. Each case runs the real wrapper, real
`ZarrDataModule` batches, the configured loss and optimizer, a Lightning fit with
validation, and the `ModelCheckpoint` callback. The selected checkpoint is then reloaded
through the shared `regrex.models.load_model` and compared on the same validation batch.

The data is synthetic and the weights start random, so these runs show mechanics, not
biological performance. Enformer and Borzoi use reduced-width real wrappers.
AlphaGenome has no size options, so its cases build the full architecture.

## What each case checks

| Case | Starts from | Trainable | Checks |
|---|---|---|---|
| Scratch | Packaged factory, for example `create_enformer` | Every parameter | Finite loss and gradients; every parameter with a nonzero gradient changes; all modules train |
| Head-only finetune | Scratch checkpoint, new head for 2 new tracks | `freezing_structure["head"]` | Every parameter and buffer outside the head, including normalization statistics, still equals the checkpoint; frozen modules run in eval mode |
| Full finetune | Scratch checkpoint, same tracks, no head | Every parameter | Starts exactly from the checkpoint; the loaded model leaves eval mode; every parameter with a nonzero gradient changes; BatchNorm statistics update |

Every case also checks the following:

- Validation runs inside the fit and logs a finite `val__loss`.
- `target_names` keep the store's unsorted order.
- Target bins equal model output bins, so nothing is cropped or padded.
- The batch's `content_mask` is declared (unpadded windows), not the loader's fallback.
- Eval predictions vary across the batch, are deterministic, and the reloaded checkpoint
  reproduces them. A constant output would make that comparison vacuous.

Each test also confirms the wrapper class and factory it built, so no two families share
one implementation. Test seeding, environment and Hydra state are restored after each
run, and `HF_HUB_OFFLINE=1` makes any attempted download fail. Each family's temporary
directory is removed when its cases finish.

## Evidence matrix

CPU, fp32, one process, one epoch, batch size 4 (2 for AlphaGenome). The species is
`Homo_sapiens`. Track IDs are `track_c, track_a, track_b`, and finetuning targets are
`new_b, new_a`. The configs are in `examples/training_acceptance/conf/`.

| Family | Scratch config | Input → output | Head / loss | Size | Scratch | Head-only | Full |
|---|---|---|---|---|---|---|---|
| DilatedCNN | `acceptance_dilated_cnn` (`create_dilated_cnn`, 2 dilated layers, 8 filters) | 128 bp → 1 scalar bin | `DilatedCNNAdapter`; Poisson NLL on softplus output | <1k params | PASS | PASS | PASS |
| Enformer | `acceptance_enformer` (`create_enformer`, dim 48, depth 1) | 2048 bp → 16 bins of 128 bp, cropped to 8 | `EnformerAdapter`; Poisson NLL | 74k params | PASS | PASS | PASS |
| Borzoi | `acceptance_borzoi` (`create_borzoi`, dim 48, depth 1) | 8192 bp → 256 bins of 32 bp, cropped to 64 | `BorzoiAdapter`; Poisson-multinomial | 19M params | PASS | PASS | PASS |
| AlphaGenome | `acceptance_alphagenome` (`create_alphagenome`, full width) | 2048 bp (the minimum) → 16 ATAC bins of 128 bp, experimental space | `AlphaGenomeAdapter` (ATAC, 128 bp); Poisson NLL | ~450M params | PASS (`slow`) | PASS (`slow`) | PASS (`slow`) |

All four families ran a full core fit with validation; none of the cases is a manually
emulated step. The AlphaGenome cases are `heavy` and run only with the
[resource opt-in](#resource-opt-in-heavy-tests) below; only the nightly Beaker GPU job passes it.

Two AlphaGenome facts shape its row:

- Its `RMSBatchNorm` always normalizes with the stored `running_var` and never updates it,
  so its full finetune updates parameters only.
- From random weights, two Adam steps at the packaged learning rate of `1e-4` push the ATAC
  head's softplus into underflow. Every prediction becomes exactly 0 and later gradients
  vanish. The scratch config therefore uses `1e-6`. The packaged finetuning configs keep
  `1e-4`; whether pretrained weights avoid the underflow is part of the opt-in run below.

Not covered:

- pretrained weights;
- GPU and mixed precision on hosted runners; the nightly Beaker job runs every acceptance case
  with `trainer.accelerator=gpu trainer.precision=bf16-mixed`;
- padded windows;
- multi-species finetuning, which the core rejects explicitly;
- selecting a subset of pretrained output tracks.

## Run the examples from the command line

The same configs run through the CLI. `make_store.py` writes a synthetic store with the
geometry each config expects:

```bash
OUT=/tmp/regrex-acceptance
uv run python examples/training_acceptance/make_store.py dilated_cnn $OUT/dilated_cnn.zarr

# Scratch
uv run python regrex/train.py --config-dir examples/training_acceptance/conf \
    --config-name acceptance_dilated_cnn \
    data.zarr_root=$OUT/dilated_cnn.zarr hydra.run.dir=$OUT/scratch

# Head-only finetune from that checkpoint, with new targets
uv run python examples/training_acceptance/make_store.py dilated_cnn $OUT/new_tracks.zarr --tracks new_b new_a
uv run python regrex/train.py --config-dir examples/training_acceptance/conf \
    --config-name acceptance_dilated_cnn_finetune \
    data.zarr_root=$OUT/new_tracks.zarr hydra.run.dir=$OUT/head_only \
    "finetuning.pretrained_model.name='$(ls $OUT/scratch/checkpoints/*.ckpt)'"

# Full-model finetune: same targets, no new head, nothing frozen
uv run python regrex/train.py --config-dir examples/training_acceptance/conf \
    --config-name acceptance_dilated_cnn_finetune \
    data.zarr_root=$OUT/dilated_cnn.zarr hydra.run.dir=$OUT/full \
    "finetuning.pretrained_model.name='$(ls $OUT/scratch/checkpoints/*.ckpt)'" \
    finetuning.adapter=null "~finetuning.freezing"
```

Replace `dilated_cnn` with `enformer`, `borzoi` or `alphagenome` for the other families.
Device and precision can be overridden, for example
`trainer.accelerator=gpu trainer.precision=bf16-mixed`.

## Finetuning freezes modes as well as weights

Head-only finetuning freezes parameters through `finetuning.freezing`. Modules whose
parameters are all frozen also stay in eval mode: BatchNorm keeps its running statistics
and Dropout is off, as at inference. Trainable modules train normally. Parameterless
modules, such as Dropout or activations, follow their parent. Under a partially frozen
parent they stay in eval, because they cannot be attributed to the trainable part.
Lightning warns that it "found N module(s) in eval mode at the start of training"; for a
frozen backbone that is intended. When two-stage finetuning unfreezes a group, that
group returns to train mode. See `regrex.training.freezing.set_train_modes`.

## Resource opt-in (`heavy` tests)

A test is marked `heavy` when it builds a full-width model or downloads pretrained
weights, so it needs memory, disk or network that an ordinary laptop or hosted runner
does not have. `tests/conftest.py` holds the whole policy: heavy tests are collected
normally but skipped before any fixture runs, with a reason naming the resources, unless
pytest gets `--run-heavy`. Both hosted suites, `fast` and `all-cpu`, omit that flag, so no
hosted job constructs a full-width model or downloads weights; the nightly `gpu-heavy` Beaker
job (`.github/workflows/gpu-tests-beaker.yaml`) is the one CI run that passes it, serially
after the rest of the suite. Markers describe a test; only the flag authorizes the work.

| Command | Effect |
|---|---|
| `uv run pytest tests/` | Default: heavy tests skipped with their resource reason |
| `uv run pytest tests/ -m heavy` | Selects only heavy tests, still skipped: `-m` selects, it does not opt in |
| `uv run pytest tests/ --run-heavy -m heavy` | Runs every heavy test and nothing else |
| `uv run pytest tests/ --run-heavy` | Runs the whole suite, heavy tests included |
| `uv run pytest tests/ -m "not slow and not integration and not heavy" --no-cov` | The marker-selected `fast` suite for PR pushes; expensive acceptance parameters remain in `all-cpu` |

The heavy cases and what they need:

| Tests | Requirement |
|---|---|
| AlphaGenome `scratch` cases in `tests/integration/test_training_acceptance_models.py` and `tests/experiments/test_training_run.py` | Full-width random-weight AlphaGenome: ~38 GB peak RAM and ~10 GB of temporary checkpoints for the core cases, similar for the public-API cases; no network |
| `TestFreezingStructure` in `tests/models/test_enformer_wrapper.py` and `tests/models/test_borzoi_wrapper.py`; `TestFreezingStructureWithRealModels` in `tests/integration/test_unified_finetuning.py` | Pretrained Enformer, Borzoi and AlphaGenome weights from the Hugging Face Hub: network, a Hub token where the repository requires one, and disk for the cached weights (multi-GB for AlphaGenome) |
| `test_port_crested_deeppbmc_end_to_end` in `tests/scripts/test_model_porting_crested.py` | Downloads a CRESTED model; also needs the optional `crested` and `tensorflow` packages, otherwise it reports a skip for the missing import |

Add `-rs` to see each skipped heavy test with its reason. A new heavy test must give its
resources in the mark, for example `@pytest.mark.heavy("~38 GB RAM")`; a bare
`@pytest.mark.heavy` fails collection. Mark the expensive parameter or test, not a whole
module that also holds small cases. `tests/test_resource_policy.py` checks the skip, the
opt-in, marker composition and the workflow's arguments for each branch context.

## Opt-in pretrained launches (NOT_RUN)

These commands use the packaged finetuning configs with named checkpoints. Running them
downloads weights and needs a real store whose windows and bins match the checkpoint.
They have been composed with `--cfg job`, but not run, so they are not validation
evidence. A run adds what the CPU cases cannot show: real weights load into the
expected geometry, mixed precision on a GPU, and memory at full input length.

```bash
# Without W&B, Lightning logs to CSV; the task plotting callbacks log to W&B only, so they are off.
BOUND="~logger callbacks.visualize_tracks=null callbacks.correlation_heatmap=null \
    trainer.max_epochs=1 +trainer.limit_train_batches=8 +trainer.limit_val_batches=4"

# Enformer: EleutherAI/enformer-official-rough; 196,608 bp windows, 896 bins of 128 bp
uv run python regrex/train.py --config-name config_finetune name=acceptance_enformer_pretrained \
    data.zarr_root=<store> $BOUND
# Borzoi: johahi/borzoi-replicate-0; 524,288 bp windows, 6,144 bins of 32 bp
uv run python regrex/train.py --config-name config_finetune_borzoi data.zarr_root=<store> $BOUND
# AlphaGenome: gtca/alphagenome_pytorch (model_all_folds); ATAC at 128 bp, experimental space
uv run python regrex/train.py --config-name config_finetune_alphagenome data.zarr_root=<store> $BOUND
# DilatedCNN: AllenInstitute/BG-human-dilatedCNN; the checkpoint fixes its input length
uv run python regrex/train.py --config-name config_finetune name=acceptance_dilated_cnn_pretrained \
    checkpoint@finetuning.pretrained_model=bg_human_dilated_cnn head@finetuning.adapter=dilated_cnn \
    datamodule=scalar task=peak_regression_poisson data.zarr_root=<store> $BOUND
```

The packaged configs default to `bf16-mixed` and expect a GPU. Each command must log
the checkpoint it loaded, the data length check passing, finite `train__loss` and
`val__loss`, and a selected checkpoint that reloads with `load_model`.

## Public API acceptance specification (not executable here)

Running these cases through `regrex.experiments.Training` is the API's acceptance gate.
That runtime is not part of this page's code. Per family, the public operation must
reproduce each row above:

1. Scratch: `Training(data, Model(<family>, ...), task).run()` trains, validates and writes
   a selected checkpoint. The supplied Model ends with the selected weights, and
   reloading that checkpoint gives equal predictions.
2. Checkpoint start: a Model loaded from the scratch checkpoint with a new head trains
   only the head under `freezing={"unfreeze_groups": ["head"]}`, and the head-only checks
   above hold.
3. Full update: the same checkpoint without a head and without freezing updates every
   parameter, and normalization statistics change.
4. A second run with a fresh Model starts from its own initial weights and writes to its
   own output directory.
