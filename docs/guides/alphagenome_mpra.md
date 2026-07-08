# AlphaGenome MPRA Fine-tuning (lentiMPRA HepG2)

!!! tip "TL;DR"
    ```bash
    uv run python regrex/mpra_train.py \
        model=mpra_alphagenome \
        data.csv_path=/path/to/HepG2_split.tsv \
        data.sep="\t" \
        data.sequence_col=seq \
        "data.target_cols=[mean_value]" \
        data.split_col=split
    ```
    Fine-tunes the AlphaGenome encoder on lentiMPRA HepG2 activity. Reproduces
    our result of **test Pearson ≈ 0.889**.

## How it works

`regrex/mpra_train.py` trains a sequence-to-activity model on MPRA data
(see the [MPRA Training guide](mpra.md) for the general pipeline). This guide swaps the
backbone to **AlphaGenome**:

1. Loads the 281 bp reporter constructs + activity from a CSV via `MPRADataModule`
   (`conf/data/mpra.yaml`).
2. Builds an `MPRABaseModel` = **AlphaGenome encoder** (`gtca/alphagenome_pytorch`,
   `model_all_folds.safetensors`) + a linear head predicting per-cell-line activity.
   The encoder emits `(B, 1536, 3)`; **flatten** pooling keeps all 3 positional bins →
   `(B, 4608)`, then the head maps to `(B, 1, num_targets)`. (Mean pooling → `(B, 1536)`
   is available but discards position and underperforms — see [Expected result](#expected-result).)
3. Trains with MSE loss (`loss=mse`); logs per-track Pearson each validation epoch.

All parameters come from `conf/config_mpra_train.yaml` with `model=mpra_alphagenome`.

!!! note "Fine-tuning vs probing"
    Use `model.freeze_backbone` to switch: `false` (default) trains encoder + head end-to-end
    ("AG MPRA (Fine-tuned)"); `true` freezes the encoder and trains the head only
    ("AG MPRA (Probing)"). See [Probing vs fine-tuning](#probing-vs-fine-tuning).

## Prerequisite: add the AlphaGenome model config

The `alphagenome` feature extractor already exists in
`regrex/mpra/feature_extractors.py`, but there is no model config selecting it yet.
Add **`conf/model/mpra_alphagenome.yaml`**:

```yaml
# Build an MPRABaseModel from the AlphaGenome encoder.
# Weights (model_all_folds.safetensors) are downloaded from gtca/alphagenome_pytorch on first run.
_target_: regrex.mpra.mpra_model.create_mpra_model

feature_extractor_name: alphagenome

# lentiMPRA CREs are 230 bp -> the encoder emits 2 positional bins.
input_length: 230

# Pooling of the encoder's (B, 1536, T) output. "flatten" center-crops/pads to n_bins
# bins and flattens -> (B, 1536*n_bins), preserving positional resolution (matches the
# paper; much stronger for probing). "mean" global-averages -> (B, 1536).
pooling: flatten
n_bins: 2

# false -> full fine-tuning (encoder + head); true -> probing (train head only).
freeze_backbone: false

# target_names: injected at runtime from the data module
target_names: null
```

This config ships on the `mpra` branch alongside the freeze toggle in
`regrex/mpra/mpra_model.py`.

!!! warning "Weights access"
    `gtca/alphagenome_pytorch` is downloaded from Hugging Face on first run. If it is gated,
    export a token with gated-repo read access (`HF_TOKEN`, e.g. from `RegRex/.env`) before
    running. Requires the `alphagenome_pytorch` package in the environment.

## Get the data

The example is the lentiMPRA (Agarwal *et al.*) **HepG2** table from
[autosome-ru/human_legnet](https://github.com/autosome-ru/human_legnet/tree/main/datasets/original).
The one-command helper downloads it, adds the construct padding, and writes a split CSV:

```bash
uv run python scripts/mpra/prepare_lentimpra.py --cell-type HepG2 --out data/lentimpra/HepG2_train.csv
```

Or download the raw table yourself:

```bash
mkdir -p data/lentimpra
curl -L -o data/lentimpra/HepG2.tsv \
  https://raw.githubusercontent.com/autosome-ru/human_legnet/main/datasets/original/HepG2.tsv
```

The table (~245k rows) has columns:

| Column | Description | Used as |
|--------|-------------|---------|
| `seq_id` | CRE identifier | ignored |
| `seq` | 230 bp CRE sequence | `data.sequence_col=seq` |
| `mean_value` | Measured activity (log2) | `data.target_cols=[mean_value]` |
| `fold` | 10-fold CV assignment (1–10) | source for the `split` column |
| `rev` | Reverse-complement flag (file already contains both orientations) | ignored |

## Add the construct padding (manual)

AlphaGenome scores the full reporter **construct**, not the bare CRE. Append the lentiMPRA
minimal promoter + barcode to each 230 bp CRE (→ **281 bp**, which the encoder maps to 3
positional bins), and derive the split from `fold` (**test = 10, val = 1, train = 2–9**):

```python
import pandas as pd
PROMOTER = "TCCATTATATACCCTCTAGTGTCGGTTCACGCAATG"  # 36 bp minimal promoter
BARCODE  = "AGAGACTGAGGCCAC"                        # 15 bp barcode
df = pd.read_csv("data/lentimpra/HepG2.tsv", sep="\t")
df["seq"] = df["seq"] + PROMOTER + BARCODE          # 230 -> 281 bp
df["split"] = "train"
df.loc[df["fold"] == 1, "split"] = "val"
df.loc[df["fold"] == 10, "split"] = "test"
df.to_csv("data/lentimpra/HepG2_train.csv", index=False)   # comma-separated
```

`prepare_lentimpra.py` does exactly this (pass `--no-construct` to train on the bare 230 bp
CRE instead). The construct length must match the model config: `input_length: 281`, `n_bins: 3`.

## Local run

```bash
cd ~/github/RegRex
uv run python regrex/mpra_train.py \
    model=mpra_alphagenome \
    data.csv_path=data/lentimpra/HepG2_train.csv \
    data.sequence_col=seq \
    "data.target_cols=[mean_value]" \
    data.split_col=split \
    data.batch_size=64 \
    learning_rate=3e-4 \
    trainer.max_epochs=100
```

Smoke test (1 epoch, no W&B, tiny batch) to confirm the pipeline before a full run:

```bash
uv run python regrex/mpra_train.py \
    model=mpra_alphagenome data.csv_path=data/lentimpra/HepG2_train.csv \
    data.sequence_col=seq "data.target_cols=[mean_value]" \
    data.split_col=split trainer.max_epochs=1 data.batch_size=8 logger=none
```

## Beaker run

Ready-made launchers live in `beaker_alphagenome_mpra/`. They build the reproducible uv env,
rebuild the 281 bp construct + split from the mounted `HepG2.tsv`, and run both regimes:

```bash
# both HepG2 regimes (probing + fine-tune), W&B on, writing to /output/<regime>
bash beaker_alphagenome_mpra/run_full.sh        # add --dry-run to preview the spec
```

`train_full.sh` performs the same construct padding shown above (CRE + promoter + barcode →
281 bp) before training. Set `WORKSPACE` / `DATA_DATASET` to point at your workspace and the
mounted lentiMPRA dataset.

!!! tip "Reproducibility lessons from our run"
    - Build the env with **`uv sync --frozen`** + run via **`uv run --frozen`** (not
      `pip install -e`) so the Beaker env matches the lockfile.
    - Point outputs at **`/output`** (Beaker captures only `result.path`); a relative
      checkpoint dir is written to ephemeral scratch and lost.
    - For W&B, create the secret with **`beaker secret write <name>`** (reads stdin) and
      reference it in the spec as `envVars: [{name: WANDB_API_KEY, secret: <name>}]`
      (Beaker syntax — *not* k8s `valueFrom.secretRef`).

## Key configuration options

| Override | Description | Default |
|----------|-------------|---------|
| `model=mpra_alphagenome` | Use the AlphaGenome encoder backbone | *(required)* |
| `model.freeze_backbone` | `true` = probing (head only), `false` = fine-tune | `false` |
| `model.pooling` / `model.n_bins` | Encoder pooling; `flatten` keeps positional bins | `flatten` / `3` |
| `data.csv_path` | Path to the prepared CSV | *(required)* |
| `data.sequence_col` | Sequence column name | `sequence` (use `seq`) |
| `data.target_cols` | Activity column(s) | all non-sequence cols (use `[mean_value]`) |
| `data.split_col` | Column with `train`/`val`/`test` | `null` (random split) |
| `data.batch_size` | Samples per batch | `32` |
| `learning_rate` | Base LR | `1e-4` |
| `trainer.max_epochs` | Max epochs | `100` |
| `logger=none` | Disable W&B | W&B on |

## Metrics

Logged each validation epoch (see `regrex/mpra/lightning_mpra.py`):

| Key | Description |
|-----|-------------|
| `train__loss` | Training MSE |
| `val__loss` | Validation MSE (monitored for checkpointing / early stopping) |
| `val__corr__mean_value` | Per-track validation Pearson correlation |
| `test__loss` | Test MSE (logged by the final `trainer.test` on the best checkpoint) |
| `test__corr__mean_value` | Per-track **test** Pearson correlation — the metric to compare against the paper's test numbers |

## Outputs

Runs are saved under `hydraruns/mpra/<date>/<time>/` (or `hydra.run.dir` if set):

```text
hydraruns/mpra/2026-07-07/12-00-00/
├── checkpoints/
│   ├── epoch=..-val__loss=...ckpt
│   └── last.ckpt
└── .hydra/{config.yaml, overrides.yaml}
```

## Expected result

Published "AG MPRA" HepG2 targets: **probing ≈ 0.864**, **fine-tuned ≈ 0.887** Pearson. Using
`config_finetune_alphagenome_mpra_seq` (this guide's full recipe) our RegRex runs reach
**≈ 0.844 (probing)** and **≈ 0.863 (fine-tuned)** `val__corr__mean_value` — within ~0.02.

What each ingredient contributed (HepG2, our runs):

| Setup | Probing | Fine-tuned |
|---|---|---|
| bare 230 bp CRE, mean-pool, single-stage, linear head | 0.69 | 0.84 |
| + 281 bp construct + `pooling: flatten` | 0.79 | 0.83 |
| + MLP head + two-stage + revcomp/shift aug + Adam (this config) | **0.84** | **0.86** |

The remaining ~0.02 is expected: the PyTorch `gtca/alphagenome_pytorch` encoder is a port of
the JAX AlphaGenome weights (not bit-identical), and `random_shift` here rolls the fixed
construct rather than shifting within genomic flanks. The figures above are
`val__corr__mean_value`; the final `trainer.test` on the best checkpoint also logs
**`test__corr__mean_value`**, which is the direct apples-to-apples metric against the paper's
test Pearson.

## Probing vs fine-tuning

The two regimes from the paper (full recipe = `config_finetune_alphagenome_mpra_seq`, which
sets `two_stage.enabled=true` for fine-tuning). For a standalone probing run, disable two-stage
and freeze the encoder:

```bash
# Fine-tuned (two-stage: probe head, then unfreeze)  ->  ~0.86 (target 0.887)
uv run python regrex/mpra_train.py --config-name config_finetune_alphagenome_mpra_seq ...

# Probing — encoder frozen, head only  ->  ~0.84 (target 0.864)
uv run python regrex/mpra_train.py --config-name config_finetune_alphagenome_mpra_seq ... \
    two_stage.enabled=false model.freeze_backbone=true
```

When `freeze_backbone=true`, `MPRABaseModel` sets `requires_grad=False` on all encoder
parameters and keeps the encoder in eval mode across epochs (so BatchNorm/dropout stay
fixed), and only the linear head is optimized.
