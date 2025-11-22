
Preqrequisisites:

- Docker installed and running

Pulled images:

```bash
docker pull quay.io/biocontainers/samtools:1.22.1--h96c455f_0
docker pull quay.io/biocontainers/bedtools:2.31.1--h13024bc_3
docker pull quay.io/biocontainers/ucsc-bigwigaverageoverbed:482--h0b57e2e_0

```



First, i took a subset of the human genome (chr20-22) and created a fasta file and its index:

```bash
docker run --rm -v /data/:/data quay.io/biocontainers/samtools:1.22.1--h96c455f_0 samtools faidx /data/datasets/sequence_models/genomes/fasta/hg38.fa chr20:10000000-12000000 chr21:10000000-12000000 chr22:10000000-12000000 | sed "s/:10000000-12000000//g" > tests/fixtures/toy_dataset/genomic_data/chr20-22_subset.fa
docker run --rm -v "$(pwd):$(pwd)" quay.io/biocontainers/samtools:1.22.1--h96c455f_0 samtools faidx "$(pwd)"/tests/fixtures/toy_dataset/genomic_data/chr20-22_subset.fa 
# bc docker is running as root, change ownership of the created files
sudo chown $USER:$USER tests/fixtures/toy_dataset/genomic_data/chr20-22_subset.fa*
```

I created 3 synthetic bigwig files with different peak widths and densities using the following command:

```bash
uv run python3 scripts/create_synthetic_bigwigs.py \
    --fasta-index tests/fixtures/toy_dataset/genomic_data/chr20-22_subset.fa.fai \
    --output-dir tests/fixtures/toy_dataset/genomic_data/bigwigs \
    --n-bigwigs 2 \
    --mean-peak-width 500,300 \
    --peaks-per-mb 10,15
```

Then I created sliding windows over the subset genome:

```bash
data_dir="$(pwd)"
genome_file=${data_dir}/tests/fixtures/toy_dataset/genomic_data/chr20-22_subset.fa.fai
windows_file=${data_dir}/tests/fixtures/toy_dataset/genomic_data/sliding_windows.bed
docker run --rm -v "${data_dir}:${data_dir}" quay.io/biocontainers/bedtools:2.31.1--h13024bc_3 \
  bedtools makewindows \
   -g "${genome_file}" \
   -w 196608 \
   -s 98304 |
   awk '{print $0"\t"$1"_"$2"_"$3}' \
    >"${windows_file}"

  num_windows=$(wc -l <"${windows_file}")
  echo "Created ${num_windows} windows"
```

Then I created a yaml file listing the bigwig files and the genome fasta file:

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

And built the dataset with:

```bash
uv run python -m enhancerdesigner.data.zarr_build preprocess=toy_single_species
```

Now, I need to sanity check the data, first I will generate the summed over the windows summaries.


```bash
for s in signal1 signal2; do
docker run -v $PWD:$PWD -w $PWD \
    quay.io/biocontainers/ucsc-bigwigaverageoverbed:482--h0b57e2e_0 \
    bigWigAverageOverBed tests/fixtures/toy_dataset/genomic_data/bigwigs/${s}.bw tests/fixtures/toy_dataset/genomic_data/sliding_windows.bed tests/fixtures/toy_dataset/sanity_checks/${s}.tab
done
```

And now, I will check if the created dataset matches the summaries:

```python
import pandas as pd
import zarr
df = pd.read_parquet("tests/fixtures/toy_dataset/tables/Homo_sapiens_coords.parquet")

# columns name size covered sum mean0 mean
signal1_df = pd.read_csv("tests/fixtures/toy_dataset/sanity_checks/signal1.tab", sep="\t", header=None)
signal2_df = pd.read_csv("tests/fixtures/toy_dataset/sanity_checks/signal2.tab", sep="\t", header=None)
signal1_df.columns = ["id", "size", "covered", "expected_signal1", "mean0", "mean"]
signal2_df.columns = ["id", "size", "covered", "expected_signal2", "mean0", "mean"]

dataset = zarr.open("tests/fixtures/toy_dataset/dataset.zarr", mode="r")
# read in the Homo_sapiens target data
targets = dataset["Homo_sapiens"]["target"][:].sum(axis=1)
# add sums to df 
df["signal1"] = targets[:, 0]
df["signal2"] = targets[:, 1]

df = df[["id", "signal1", "signal2"]]

# join signal1_df[["id", "expected_signal1"]] and signal2_df[["id", "expected_signal2"]] with df
df = df.merge(signal1_df[["id", "expected_signal1"]], on="id")
df = df.merge(signal2_df[["id", "expected_signal2"]], on="id")

df
```
