# Toy single-species dataset generation and sanity checks

## Prerequisites

* Docker installed and running
* synced `uv` environment of the repository

### Pulled images

```bash
docker pull quay.io/biocontainers/samtools:1.22.1--h96c455f_0
docker pull quay.io/biocontainers/bedtools:2.31.1--h13024bc_3
docker pull quay.io/biocontainers/ucsc-bigwigaverageoverbed:482--h0b57e2e_0
```

## 1. Create a subset of the human genome (chr20–22)

First, take a subset of the human genome (chr20–22) and create a FASTA file and its index:

```bash
docker run --rm -v /data/:/data \
  quay.io/biocontainers/samtools:1.22.1--h96c455f_0 \
  samtools faidx /data/datasets/sequence_models/genomes/fasta/hg38.fa \
    chr20:10000000-12000000 \
    chr21:10000000-12000000 \
    chr22:10000000-12000000 \
  | sed "s/:10000000-12000000//g" \
  > tests/fixtures/toy_dataset/genomic_data/chr20-22_subset.fa

docker run --rm -v "$(pwd):$(pwd)" \
  quay.io/biocontainers/samtools:1.22.1--h96c455f_0 \
  samtools faidx "$(pwd)"/tests/fixtures/toy_dataset/genomic_data/chr20-22_subset.fa

# Because Docker is running as root, change ownership of the created files
sudo chown "$USER":"$USER" tests/fixtures/toy_dataset/genomic_data/chr20-22_subset.fa*
```

## 2. Create synthetic bigWig files

Create synthetic bigWig files with different peak widths and densities:

```bash
uv run python3 scripts/create_synthetic_bigwigs.py \
  --fasta-index tests/fixtures/toy_dataset/genomic_data/chr20-22_subset.fa.fai \
  --output-dir tests/fixtures/toy_dataset/genomic_data/bigwigs \
  --n-bigwigs 2 \
  --mean-peak-width 500,300 \
  --peaks-per-mb 10,15
```

## 3. Create sliding windows over the subset genome

```bash
data_dir="$(pwd)"
genome_file="${data_dir}/tests/fixtures/toy_dataset/genomic_data/chr20-22_subset.fa.fai"
windows_file="${data_dir}/tests/fixtures/toy_dataset/genomic_data/sliding_windows.bed"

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


## 4. Create the YAML configuration

Create a YAML file describing the dataset configuration, the genome FASTA, and the bigWig files. For example:

```yaml
sequence_length: 196608
bin_size: 128
batch_size: 8
n_workers: 1
aggregation_method: sum
store_seq_onehot: false
alignment_dir: null  # Single-species: no alignments
out_zarr: tests/fixtures/toy_dataset/dataset.zarr

species:
  Homo_sapiens:
    fasta: tests/fixtures/toy_dataset/genomic_data/chr20-22_subset.fa
    bed: tests/fixtures/toy_dataset/genomic_data/sliding_windows.bed
    chrom_mapping: null
    bigwigs:
      celltype_A: tests/fixtures/toy_dataset/genomic_data/bigwigs/signal1.bw
      celltype_B: tests/fixtures/toy_dataset/genomic_data/bigwigs/signal2.bw
```

## 5. Build the dataset

```bash
uv run python -m enhancerdesigner.data.zarr_build preprocess=toy_single_species
```

## 6. Sanity check: window-level summaries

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
