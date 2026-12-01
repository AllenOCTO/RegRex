# Data Preparation Overview

Learn how to prepare your genomic data for training any RegRex model.

!!! note "Looking for inference-time data handling?"
    This page covers building **Zarr datasets used during training**. If you
    want to feed DNA strings or genomic coordinates into a *trained* model
    (inference, interpretation, generation), see the
    [Sequence Containers guide](../sequence-containers.md) instead.

## Overview

Data preparation converts raw genomic files (FASTA, BED, BigWig) into ML-ready Zarr datasets that can be efficiently loaded during training.

```mermaid
graph LR
    A[FASTA<br/>Reference Genome] --> D[Zarr Dataset]
    B[BED<br/>Genomic Regions] --> D
    C[BigWig<br/>Signal Tracks] --> D
    D --> E[Training<br/>DataLoader]
```

## Training Modes

RegRex supports two primary training modes:

### Single-Species Training

Train on data from a single species (e.g., human only).

**Use when:**

- You have data for one species
- You want faster training
- Your application targets one species

**See:** [Single-Species Data Preparation](single-species.md)

### Multi-Species Training

Train jointly across multiple species using orthologous regions.

**Use when:**

- You have data for multiple species
- You want to leverage evolutionary conservation
- You need cross-species predictions

**See:** [Multi-Species Data Preparation](multi-species.md)

## Data Requirements

### Input Files

#### 1. Reference Genome (FASTA)

```bash
# Example: Human reference genome (GRCh38/hg38)
genome.fa
# or
genome.fa.gz  # Gzipped is supported
```

**Requirements:**

- Standard FASTA format
- One file per species
- Can be gzipped
- Chromosome names must match BED/BigWig files

#### 2. Genomic Regions (BED)

```bash
# Example BED file format
chr1    1000000    1200000    region1
chr1    2000000    2200000    region2
chr2    500000     700000     region3
```

**Requirements:**

- Standard BED format (at least 3 columns: chr, start, end)
- Coordinates are 0-based, half-open
- Regions should be at least as long as model input (196,608 bp recommended)

#### 3. Signal Tracks (BigWig)

```bash
# Example: Multiple BigWig files for different cell types
tracks/
├── celltype1_chip.bw
├── celltype2_chip.bw
├── celltype3_atac.bw
└── celltype4_cage.bw
```

**Requirements:**

- BigWig format (not BedGraph)
- One file per track/cell type/assay
- Coverage across genomic regions
- Matching chromosome names

### Output Format

Builders write one self-contained Zarr store per dataset: per species `seq`, `target` and `id`
arrays plus Xarray `sequences` and `tracks` annotations. See [Datasets](../datasets.md) for the
layout, how to explore and change a dataset, and good practices. To convert a dataset with
Parquet annotations, see the [conversion instructions](conversion.md).

## Quick Comparison

| Feature | Single-Species | Multi-Species |
|---------|---------------|---------------|
| **Species** | 1 | 2+ |
| **Data Requirement** | Lower | Higher |
| **Training Speed** | Faster | Slower |
| **Model Complexity** | Simpler | More complex |
| **Cross-Species Transfer** | No | Yes |
| **Orthology Required** | No | Yes |

## Workflow

### Single-Species Workflow

1. Prepare input files (FASTA, BED, BigWigs)
2. Create Zarr dataset using data preparation scripts
3. Define chromosome splits for train/val/test
4. Configure DataModule in Hydra
5. Start training

**Time:** ~2-4 hours for typical dataset

### Multi-Species Workflow

1. Prepare input files for each species
2. Obtain orthology mappings (e.g., from Ensembl)
3. Create Zarr datasets for each species
4. Align orthologous regions
5. Create coordinated train/val/test splits
6. Configure multi-species DataModule
7. Start training

**Time:** ~4-8 hours for typical dataset

## Data Preparation Tools

Build a dataset from Python or from the command line:

- **Python:** `Data.from_bigwigs()` builds a store from a genome, regions, and bigWigs;
  see [single-species](single-species.md).
- **CLI:** the Hydra-configured `zarr_build` entry point reads a `preprocess` config
  (genome, regions, bigWigs, window and bin sizes) and writes the store with its
  registered `sequences`/`tracks` annotations. The demo preset builds the toy dataset;
  for your own data, write `conf/preprocess/<name>.yaml` and pass `preprocess=<name>`.

```bash
uv run python -m regrex.data.preparation.zarr_build preprocess=demo/single_species
```

Other inputs have their own guides: [Supervised Sequence Tables](tables.md) for
sequence-and-label tables, and [Published TFRecords](published-tfrecords.md) for the
Enformer and Borzoi training data. See the [single-species](single-species.md) and
[multi-species](multi-species.md) guides for the config fields and end-to-end steps;
use `open_dataset` (above) to load and inspect the result.

## Best Practices

### Region Selection

- **Size**: Use regions ≥ 196,608 bp for full context
- **Coverage**: Ensure BigWig coverage across regions
- **Balance**: Balance training set across chromosomes

### Data Splits

<div class="regrex-guide-intro" markdown="1">

<div markdown="1">

- **Train/Val/Test**: Use separate chromosome groups, chosen for your dataset and model.
- **Validation**: Use validation data for tuning and model selection.
- **Test**: Keep test data out of fitting and model selection; evaluate after those choices are fixed.
- **Balance**: Check the size and target coverage of each split.

</div>

<figure class="regrex-pose" markdown="1">

![Professor Rex raises a hand beside two sample boxes, with one behind a striped barrier](../../assets/rex-held-out-matched.png){ width="340" height="320" loading="lazy" }

<figcaption>Keep test data out of fitting and model selection.</figcaption>
</figure>

</div>

### Quality Control

- **Check Coverage**: Verify BigWig coverage is complete
- **Validate Regions**: Ensure BED regions are within chromosome bounds
- **Test Loading**: Run a quick dataloader test before full training

### Storage

- **Compression**: Zarr automatically compresses data
- **Chunks**: Default chunking is optimized for sequential access
- **Location**: Use fast storage (NVMe SSD) for best performance

## Troubleshooting

### Common Issues

**Chromosome name mismatch:**

FASTA uses `chr1`, but BED or bigWig files use `1`. Write a tab-separated file
without a header, with the old name and the new name on each row, and point the
species' `chrom_mapping` field in the `preprocess` config at it:

```bash
printf '1\tchr1\n2\tchr2\n' > chrom_mapping.tsv
```

```yaml
species:
  Homo_sapiens:
    chrom_mapping: /path/to/chrom_mapping.tsv
```

**BigWig coverage gaps:**

```python
# Missing values in BigWig for some regions
# Solution: Fill missing values with zeros (handled automatically)
```

**Memory issues during preparation:**

```python
# Processing large datasets
# Solution: Process chromosomes sequentially, not all at once
```

## Next Steps

Choose your data preparation guide:

- **[Single-Species Guide](single-species.md)**: Step-by-step for single-species data
- **[Multi-Species Guide](multi-species.md)**: Step-by-step for multi-species data

After data preparation:

- **[Training Guide](../training.md)**: Train your first model

## See Also

- [Data Module API](../../api/data.md): API documentation for data loading
