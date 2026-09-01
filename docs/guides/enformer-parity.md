# Enformer training parity

This report records the two-phase Enformer training run completed on August 27,
2026. The final human-only checkpoint reached parity with published Enformer on
the held-out human test split.

## Result

The comparison used 1,937 human test sequences and all 5,313 human ENCODE
tracks. Published Enformer and the locally trained models were evaluated with
the same windows and targets.

| Model | Flat Pearson mean | Per-window Pearson mean | Genes Pearson mean | Locus Pearson mean |
| --- | ---: | ---: | ---: | ---: |
| Published Enformer | 0.6681 | 0.5278 | 0.7826 | 0.8963 |
| Phase 1 | 0.6500 | 0.5147 | 0.7604 | 0.8713 |
| Phase 2, step 30,000 | **0.6688** | 0.5275 | **0.7854** | **0.8975** |
| Phase 2 minus published | **+0.0007** | -0.0002 | **+0.0028** | **+0.0012** |

The phase-2 model slightly exceeds published Enformer on three of the four
reported means and is within 0.0002 on the fourth.

## Training scheme

Both phases used eight H200 GPUs, `bf16-mixed` precision, synchronized
BatchNorm, gradient clipping at global norm 0.2, and a physical batch of eight
sequences per GPU. There was no gradient accumulation, so BatchNorm observed a
global batch of 64 examples in every forward pass.

### Phase 1: human and mouse

Phase 1 used the published Enformer human and mouse training data with Adam at
learning rate `5e-4` and a warmup scheduler. Each optimizer update processed a
64-example human batch and a 64-example mouse batch, for 128 sequence exposures
per update. Training ran for 80,250 optimizer updates.

The resulting 10,272,000 sequence exposures are approximately 1.07 times the
paper's 9,600,000 phase-1 exposures. This is exposure-matched rather than an
exact reproduction: the paper alternated 64-example human and mouse updates,
whereas this data loader processed both species in each update.

Configuration: `conf/config_train_enformer_parity.yaml`

W&B: [phase-1 run d97rp233](https://wandb.ai/RegRex/parity_exp/runs/d97rp233)

### Phase 2: human-only fine-tuning

Phase 2 warm-started model weights from the latest persisted phase-1 checkpoint
and reset optimizer, scheduler, and step state. It then trained only on human
data for 30,000 optimizer updates at a constant learning rate of `1e-4`. At a
global batch of 64, this is 1,920,000 human sequence exposures and matches the
fine-tuning duration described for published Enformer.

Configuration: `conf/config_finetune_enformer_parity.yaml`

W&B: [phase-2 run 8v9v3qtx](https://wandb.ai/RegRex/parity_exp/runs/8v9v3qtx)

## Checkpoint provenance

Phase 2 started from phase 1's `last.ckpt`, recorded at optimizer step 79,518.
The phase-1 process reached its configured limit of 80,250 steps, but
Lightning's epoch-based `last.ckpt` was last refreshed 732 steps before the
mid-epoch stop. The warm start therefore contains 99.09% of the configured
phase-1 updates.

The parity result uses `final-step=30000.ckpt` from phase 2. A dedicated
step-based checkpoint callback preserved the exact final weights even though
the run ended between epoch boundaries. Neither phase comparison selected a
checkpoint by best validation loss.

## Required implementation changes

The following changes enabled the successful training run:

- **Physical global batch 64:** batch size 8 on each of eight GPUs, without
  gradient accumulation, allowed synchronized BatchNorm to observe the intended
  batch statistics.
- **Non-reentrant activation checkpointing:** batch size 8 did not fit without
  activation checkpointing. The upstream reentrant implementation conflicted
  with DDP, so `regrex/models/enformer.py` installs an equivalent transformer
  checkpoint path with `use_reentrant=False`.
- **Weights-only warm start:** `regrex/train.py` and
  `regrex/training/checkpoint_utils.py` load phase-1 parameters while leaving
  phase-2 optimizer, scheduler, and global-step state fresh.
- **Low shared-memory loading:** one data-loader worker per DDP rank kept queued
  multi-species payloads within the host's 5 GiB `/dev/shm` limit.
- **Aggregate metrics:** `conf/metrics/enformer_aggregate.yaml` removes
  thousands of per-track training metrics and W&B panels. Per-track analysis is
  performed once during evaluation instead.
- **Exact final checkpoint:** the phase-2 configuration saves at step 30,000,
  avoiding a stale epoch-boundary `last.ckpt`.

The retained `model_species` metadata in `regrex/models/lightning_module.py` and
checkpoint-head inference in `regrex/models/enformer.py` preserve human and
mouse heads across a human-only fine-tune. These are checkpoint-compatibility
improvements, not the source of the accuracy gain.

Basenji2 wrappers, Basenji2 configuration, sweep scripts, comparison scripts,
and generated `results/` files were not required to train Enformer. They belong
to separate implementation or evaluation work.

## Parity plots

### Phase 1 before human-only fine-tuning

The x-axis is the locally trained phase-1 model and the y-axis is published
Enformer. Phase 1 remains below the published model on aggregate test metrics,
showing that cross-species training alone did not reach human parity.

![Phase 1 compared with published Enformer](../assets/enformer-parity/phase1-comparison.png)

### Phase 2 after 30,000 human-only updates

After human-only fine-tuning, points closely follow the identity line across
CAGE, histone ChIP, TF ChIP, and DNase/ATAC tracks. The phase-2 median is equal
to or slightly above the published model in each lower-row assay panel.

![Phase 2 compared with published Enformer](../assets/enformer-parity/phase2-comparison.png)

The assay summary shows that final performance is comparable to published
Enformer across all four assay groups.

![Phase 2 performance by assay](../assets/enformer-parity/phase2-per-assay.png)

The per-track genes-correlation deltas are concentrated near zero for the
phase-2 model. Basenji2 is included as a published secondary baseline and has a
broader negative shift.

![Distribution of phase 2 per-track deltas](../assets/enformer-parity/phase2-delta-distribution.png)

## Reproduction

Supply a current-schema barnyard store containing both species, the published
`split` annotation, continuous target metadata and the strand/pair declarations
required by reverse-complement augmentation. See
[dataset preparation](data-preparation/published-tfrecords.md).
Run phase 1, followed by a weights-only warm start from its final persisted
checkpoint. Use fresh output directories to avoid automatic full-state resume:

```bash
uv run python -m regrex.train --config-name config_train_enformer_parity \
  data.zarr_root="$ZARR_ROOT"
uv run python -m regrex.train --config-name config_finetune_enformer_parity \
  data.zarr_root="$ZARR_ROOT" warm_start_from="$PHASE1_CHECKPOINT"
```

Compare the final checkpoint with published Enformer on the human test split:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/compare_enformer_parity.py \
  --zarr "$ZARR_ROOT" \
  --finetuned-model \
    hydraruns/enformer_parity_phase2_human_batch8_nonreentrant/checkpoints/final-step=30000.ckpt \
  --third-model-label enformer_parity_phase2_human \
  --save results/enformer-parity/comparison.npz \
  --plot results/enformer-parity/comparison.png \
  --summary-dir results/enformer-parity
```

Set `ZARR_ROOT` and `PHASE1_CHECKPOINT` to your store and phase-1 checkpoint
paths. Splits are read from the registered annotation in the store.

Focused regression coverage for the runtime changes is in:

- `tests/models/test_enformer_wrapper.py`
- `tests/models/test_lightning_enformer.py`
- `tests/models/test_checkpoint_loading.py`
- `tests/training/test_checkpoint_resume.py`
- `tests/training/test_enformer_parity.py`
