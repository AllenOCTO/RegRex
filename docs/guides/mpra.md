# MPRA Training

!!! tip "TL;DR"
    ```bash
    uv run python enhancerdesigner/mpra_train.py \
        data.csv_path=/path/to/mpra.csv
    ```

## How it works

`enhancerdesigner/mpra_train.py` trains a sequence-to-activity model on MPRA
(Massively Parallel Reporter Assay) data:

1. Loads sequences and activity measurements from a CSV / TSV file
2. Randomly splits into train / val / test sets (or reads a pre-existing split column)
3. Builds an `MPRABaseModel`: a pretrained convolutional feature extractor (Enformer or Borzoi) with a linear head predicting per-cell-line log-fold-change
4. Trains with MSE loss; logs per-track Pearson correlation each validation epoch

All parameters come from `conf/config_mpra_train.yaml`.

## Input data format

The data file must be a CSV or TSV containing:

| Column | Description |
|--------|-------------|
| `sequence` | DNA sequence string (A/C/G/T/N, any length up to ~200 bp) |
| activity columns | Numeric log-fold-change or activity values, one column per cell line |

Example (TSV):

```tsv
sequence K562_log2FC HepG2_log2FC SKNSH_log2FC
ACGTACGT... 0.61 0.23 -0.12
TGCATGCA... 1.02 0.05 0.44
```

Optional columns (ignored unless specified):

| Column | Description |
|--------|-------------|
| `K562_lfcSE`, `HepG2_lfcSE`, ... | Standard errors — reserved for future uncertainty-weighted training |
| `split` | Pre-defined split labels: `train`, `val`, `test` |

## Gosai 2024 dataset

The default config points at the Gosai *et al.* 2024 MPRA dataset
(`data/mpra/gosai_2024/41586_2024_8070_MOESM4_ESM.txt`), which contains
~798k enhancer sequences (~200 bp) tested across three cell lines:

```bash
uv run python enhancerdesigner/mpra_train.py
```

This uses:

- **Targets**: `K562_log2FC`, `HepG2_log2FC`, `SKNSH_log2FC`
- **Split**: 80 / 10 / 10 random (reproducible with `seed: 2137`)
- **Backbone**: Enformer convolutional tower (pretrained, downloaded from HuggingFace on first run)

## Using your own data

Point at any CSV/TSV that follows the format above:

```bash
uv run python enhancerdesigner/mpra_train.py \
    data.csv_path=/path/to/my_mpra.csv \
    "data.target_cols=[K562,GM12878]"
```

For a TSV with a pre-defined split column:

```bash
uv run python enhancerdesigner/mpra_train.py \
    data.csv_path=/path/to/my_mpra.tsv \
    data.sep="\t" \
    data.split_col=split \
    "data.target_cols=[activity_K562,activity_HepG2]"
```

## Key configuration options

### Data

| Override | Description | Default |
|----------|-------------|---------|
| `data.csv_path` | Path to input CSV/TSV | *(required)* |
| `data.sep` | Field separator (`","` or `"\t"`) | `","` |
| `data.sequence_col` | Name of sequence column | `sequence` |
| `data.target_cols` | List of activity column names | all non-sequence columns |
| `data.split_col` | Column with `train`/`val`/`test` labels | `null` (random split) |
| `data.val_fraction` | Fraction for validation | `0.1` |
| `data.test_fraction` | Fraction for test | `0.1` |
| `data.batch_size` | Samples per batch | `1024` |
| `data.num_workers` | DataLoader workers | `4` |

### Model

| Override | Description | Default |
|----------|-------------|---------|
| `model.feature_extractor_name` | Backbone: `enformer` or `borzoi` | `enformer` |
| `model.input_length` | Expected sequence length in bp | `200` |

### Training

| Override | Description | Default |
|----------|-------------|---------|
| `learning_rate` | Base learning rate | `1e-4` |
| `trainer.max_epochs` | Maximum epochs | `100` |
| `trainer.devices` | Number of GPUs | auto |
| `seed` | Random seed | `2137` |

## Metrics

Logged each validation epoch:

| Key | Description |
|-----|-------------|
| `train__loss` | Training MSE loss |
| `val__loss` | Validation MSE loss (monitored for early stopping / checkpointing) |
| `val__corr__{track_name}` | Pearson correlation per output track |

## Outputs

Runs are saved under `hydraruns/mpra/<date>/<time>/`:

```text
hydraruns/mpra/2026-03-27/04-50-00/
├── checkpoints/
│   ├── epoch=00-val__loss=1.23.ckpt
│   └── last.ckpt
└── .hydra/
    ├── config.yaml
    └── overrides.yaml
```

To disable W&B logging:

```bash
uv run python enhancerdesigner/mpra_train.py logger=null
```

## Resume from checkpoint

```bash
uv run python enhancerdesigner/mpra_train.py \
    resume_from_checkpoint=/path/to/checkpoint.ckpt
```
