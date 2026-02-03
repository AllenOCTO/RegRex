# Single-Species Dataset Preparation

This guide walks you through preparing a single-species zarr dataset for training sequence models.

## Prerequisites

### Required Software

- Docker installed and running
- `uv` environment synced from the repository

### Required Docker Images

Pull the necessary biocontainer images:

```bash
docker pull quay.io/biocontainers/samtools:1.22.1--h96c455f_0
docker pull quay.io/biocontainers/bedtools:2.31.1--h13024bc_3
docker pull quay.io/biocontainers/ucsc-bigwigaverageoverbed:482--h0b57e2e_0
```

## Input Data Requirements

You will need the following input files:

1. **Genome FASTA file**: Reference genome sequence (e.g., `hg38.fa`)
2. **Genomic windows (BED file)**: Regions to extract sequences and signals from
3. **Signal tracks (bigWig files)**: One file per cell type/assay

## Step-by-Step Guide

### 1. Index the FASTA File

Before processing, ensure your FASTA file is indexed:

```bash
docker run --rm -v /path/to/fasta/:/path/to/fasta \
  quay.io/biocontainers/samtools:1.22.1--h96c455f_0 \
  samtools faidx /path/to/fasta/<genome>.fa
```

This creates a `.fai` index file alongside your FASTA file.

### 2. Prepare Genomic Windows

You can either:

- Use a pre-defined set of genomic regions (e.g., consensus peak set)
- Generate sliding windows across the genome

#### Option A: Using Pre-defined Regions

If you already have a BED file with your regions of interest, ensure it has 4 columns:

```
chr1    10000   206608  chr1_10000_206608
chr1    108304  304912  chr1_108304_304912
...
```

#### Option B: Generate Sliding Windows


???+ info "Removing blacklisted regions"

  You might want to remove blacklisted regions or chromosomes before creating windows. To do that, you can use `bedtools subtract` to exclude blacklisted regions from your genome.

  ```bash
  data_dir=/path/to/data
  genome_file=${data_dir}/path/to/genome.fa.fai
  genome_regions_file=${data_dir}/path/to/genome_regions.bed
  blacklisted_file=${data_dir}/path/to/blacklist.bed
  genome_filtered_file=${data_dir}/path/to/genome_regions_filtered.bed

  cat ${genome_file} | awk -v OFS="\t" '{print $1, 0, $2}' > "${genome_regions_file}"
  docker run --rm -v "${data_dir}:${data_dir}" \
    quay.io/biocontainers/bedtools:2.31.1--h13024bc_3 \
    bedtools subtract \
      -a "${genome_regions_file}" \
      -b "${blacklisted_file}" \
    > "${genome_filtered_file}"
  ```


To create sliding windows (196,608 bp windows sliding by 98,304 bp):

=== "Sliding windows from genome"

```bash
data_dir=/path/to/data
genome_file=${data_dir}/path/to/genome.fa.fai
windows_file=${data_dir}/path/to/genome_windows.bed

docker run --rm -v "${data_dir}:${data_dir}" \
  quay.io/biocontainers/bedtools:2.31.1--h13024bc_3 \
  bedtools makewindows \
    -g "${genome_file}" \
    -w 196608 \
    -s 98304 \
  | awk '{print $0"\t"$1"_"$2"_"$3}' \
  > "${windows_file}"

num_windows=$(wc -l < "${windows_file}")
echo "Created ${num_windows} windows"
```

=== "or blacklisted filtered regions"

```bash
data_dir=/path/to/data
genome_filtered_file=${data_dir}/path/to/genome_regions_filtered.bed
windows_file=${data_dir}/path/to/genome_windows.bed

window_size=196608
step_size=65536

docker run --rm -v "${data_dir}:${data_dir}" \
  quay.io/biocontainers/bedtools:2.31.1--h13024bc_3 \
  bedtools makewindows \
    -b "${genome_filtered_file}" \
    -w "${window_size}" \
    -s "${step_size}" \
  | awk '{print $0"\t"$1"_"$2"_"$3}' \
  | awk '($3 - $2) == '"${window_size}"' ' \
  > "${windows_file}"

num_windows=$(wc -l < "${windows_file}")
echo "Created ${num_windows} windows"
```

**Parameters:**

- `-g`: Genome file (FAI format)
- `-w`: Window size in bp (196,608 bp)
- `-s`: Step size in bp (65,536 bp = ~33% overlap)

### 3. Prepare Signal Tracks

Ensure you have bigWig files for each cell type or assay. These files should contain normalized signal values (e.g., counts per million, RPKM, etc.).

**File naming convention:**

```
celltype_A.bw
celltype_B.bw
celltype_C.bw
```

### 4. Create Configuration File

Create a YAML configuration file describing your dataset. Use `conf/preprocess/toy_single_species.yaml` as a template:

```yaml
sequence_length: 196608      # Length of sequences to extract
bin_size: 128                # Bin size for aggregating signal
batch_size: 8                # Training batch size
n_workers: 4                 # Number of data loading workers
aggregation_method: mean     # How to aggregate signal within bins (mean, or other operation allowed by pyBigWig.stats type)
store_seq_onehot: false      # Whether to store one-hot encoded sequences
alignment_dir: null          # Single-species: no alignments needed
out_zarr: /path/to/output/dataset.zarr

species:
  Homo_sapiens:
    fasta: /path/to/genome.fa
    bed: /path/to/windows.bed
    chrom_mapping: null      # Optional chromosome name mapping
    bigwigs:
      celltype_A: /path/to/celltype_A.bw
      celltype_B: /path/to/celltype_B.bw
      celltype_C: /path/to/celltype_C.bw
```

**Key parameters:**

- `sequence_length`: Must match your window size
- `bin_size`: Sequences will be binned at this resolution (196608 bp ÷ 128 bp/bin = 1536 bins)
- `aggregation_method`:
  - `mean`: Average signal in each bin
  - other options allowed by [pyBigWig.stats type](https://github.com/deeptools/pyBigWig/tree/7300b0a4599e7f72085c3c27c19b375e3a2c2cc0?tab=readme-ov-file#compute-summary-information-on-a-range); be careful when choosing `sum` as it is [*not* sum, but sth closer to mean](https://github.com/deeptools/pyBigWig/blob/7300b0a4599e7f72085c3c27c19b375e3a2c2cc0/libBigWig/bwStats.c#L376-L397)

### 5. Build the Zarr Dataset

Run the preprocessing script with your configuration:

```bash
uv run python -m enhancerdesigner.data.zarr_build preprocess=single_species
```

This will:

1. Extract sequences from the FASTA file for each window
2. Aggregate signal from bigWig files into bins
3. Store everything in a zarr archive at the specified `out_zarr` path

**Expected output structure:**

```
dataset.zarr/
├── Homo_sapiens/
│   ├── seq/          # Sequences (if store_seq_onehot=true)
│   └── target/       # Signal values [n_windows, n_bins, n_celltypes]
└── tables/
    └── Homo_sapiens_coords.parquet  # Window coordinates
```

### 6. Verify the dataset

You can verify the dataset was created correctly by checking dimensions:

```python
import zarr

dataset = zarr.open('/path/to/output/dataset.zarr', mode='r')
print(f"Target shape: {dataset['Homo_sapiens']['target'].shape}")
# Expected: (n_windows, n_bins, n_celltypes)
```

## Loading data for training

Use the data module to load batches during training:

```python
from omegaconf import OmegaConf
import hydra
from enhancerdesigner.utils import setup_logger

# Setup
logger = setup_logger("data_loader")
cfg = OmegaConf.load("conf/data/single_species.yaml")
cfg.seed = 42

logger.info("Configuration:")
logger.info(OmegaConf.to_yaml(cfg))

# Instantiate data module
datamodule = hydra.utils.instantiate(cfg)
datamodule.setup(stage="train")

# Get data loaders
train_loader = datamodule.train_dataloader()
val_loader = datamodule.val_dataloader()
test_loader = datamodule.test_dataloader()

# Inspect a batch
for batch in train_loader:
    logger.info(f"Batch keys: {list(batch.keys())}")
    logger.info(f"Sequence shape: {batch['seq'].shape}")
    logger.info(f"Target shape: {batch['target'].shape}")
    break
```

**Batch structure:**

- `batch['seq']`: Sequence `[batch_size, seq_length]` (A=0, C=1, G=2, T=3, N=4)
- `batch['target']`: Target data `[batch_size, n_bins, n_celltypes]`
- `batch['index']`: Index id that can be mapped back to genomic coordinates from the parquet table

Optionally, if similarity data is included:

- `batch['similarity']`: Similarity scores `[batch_size, n_species]`
- `batch['similarity_species']`: Species corresponding to similarity scores

## Example: toy dataset

For a complete working example, see the toy dataset creation in the repository:

```bash
# Create toy genome subset
docker run --rm -v /data/:/data \
  quay.io/biocontainers/samtools:1.22.1--h96c455f_0 \
  samtools faidx /data/genomes/hg38.fa \
    chr20:10000000-12000000 \
    chr21:10000000-12000000 \
    chr22:10000000-12000000 \
  | sed "s/:10000000-12000000//g" \
  > tests/fixtures/toy_dataset/chr20-22_subset.fa

# Build toy dataset
uv run python -m enhancerdesigner.data.zarr_build preprocess=toy_single_species
```

See `tests/fixtures/toy_dataset/` for the complete example.

### Sanity Check (Optional)

First, generate window-level summaries by aggregating the bigWig signal over the windows:

```bash
mkdir -p tests/fixtures/toy_dataset/sanity_checks

for s in signal1 signal2; do
  docker run --rm -v "$PWD:$PWD" -w "$PWD" \
    quay.io/biocontainers/ucsc-bigwigaverageoverbed:482--h0b57e2e_0 \
    bigWigAverageOverBed \
      tests/fixtures/toy_dataset/genomic_data/bigwigs/${s}.bw \
      tests/fixtures/toy_dataset/genomic_data/sliding_windows.bed \
      tests/fixtures/toy_dataset/sanity_checks/${s}.tab
done
```

Then check that the created dataset matches these summaries:

```python
import pandas as pd
import zarr

# Coordinates table from the built dataset
df = pd.read_parquet("tests/fixtures/toy_dataset/tables/Homo_sapiens_coords.parquet")

# Columns in bigWigAverageOverBed output: name size covered sum mean0 mean
signal1_df = pd.read_csv(
    "tests/fixtures/toy_dataset/sanity_checks/signal1.tab",
    sep="\t",
    header=None,
)
signal2_df = pd.read_csv(
    "tests/fixtures/toy_dataset/sanity_checks/signal2.tab",
    sep="\t",
    header=None,
)

signal1_df.columns = ["id", "size", "covered", "expected_signal1", "mean0", "mean"]
signal2_df.columns = ["id", "size", "covered", "expected_signal2", "mean0", "mean"]

dataset = zarr.open("tests/fixtures/toy_dataset/dataset.zarr", mode="r")
targets = dataset["Homo_sapiens"]["target"][:].sum(axis=1)

df["signal1"] = targets[:, 0]
df["signal2"] = targets[:, 1]

df = df[["id", "signal1", "signal2"]]

# Join expected values from bigWigAverageOverBed outputs
df = df.merge(signal1_df[["id", "expected_signal1"]], on="id")
df = df.merge(signal2_df[["id", "expected_signal2"]], on="id")

# Convert sums to per-bin, if the dataset stores per-bin values aggregated over 128-bp bins
df["es1"] = df["expected_signal1"] / 128
df["es2"] = df["expected_signal2"] / 128

df["correct1"] = df["signal1"].round() == df["es1"].round()
df["correct2"] = df["signal2"].round() == df["es2"].round()

# Inspect any mismatches
df.query("not correct1 or not correct2")
```
