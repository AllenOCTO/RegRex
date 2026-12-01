# Multi-Species dataset preparation

This guide walks you through preparing a multi-species zarr dataset with orthology-aware train/validation/test splits.

!!! warning "Adapt the paths to your own files"
    This workflow currently follows an internal multi-species layout: alignments from the
    `enhancer-designer-data` pipeline and custom paths. Adapt each path to your own
    files. The config generator `scripts/generate_zarr_config.py` expects per-species
    folders named `human`, `macaque`, and `marmoset`.

## Overview

Multi-species datasets enable training models that learn conserved genomic features across related species. This requires:

1. **Genome assemblies** for each species
2. **Orthologous regions** identified via whole-genome alignments
3. **Signal tracks** (e.g., ChIP-seq, ATAC-seq) for shared cell types across species
4. **Orthology-aware data splits** to prevent information leakage

## Prerequisites

### Required Software

- Docker installed and running
- `uv` environment synced from the repository
- Completed alignment pipeline from `enhancer-designer-data` repository

### Required Docker Images

```bash
docker pull quay.io/biocontainers/samtools:1.22.1--h96c455f_0
docker pull quay.io/biocontainers/bedtools:2.31.1--h13024bc_3
```

### Upstream dependencies

Before proceeding, you must complete the alignment and orthology mapping pipeline documented in the `enhancer-designer-data` repository. This produces:

- Whole-genome alignments (MAF format)
- Orthology graph mapping homologous regions across species
- Remapped genomic windows for each species

## Step-by-step guide

Using an example of three species: human (`hg38`), macaque (`rheMac10`), and  marmoset (`calJac4`). TODO: generalize instructions for any set of species.

### 1. Index FASTA files

Ensure genome FASTA files are indexed for all species:

```bash
for species in hg38 rheMac10 calJac4; do
  if [ ! -f /data/genomes/${species}.fa.fai ]; then
    echo "Indexing ${species}.fa"
    docker run --rm -v /data/:/data \
      quay.io/biocontainers/samtools:1.22.1--h96c455f_0 \
      samtools faidx /data/genomes/${species}.fa
  fi
done
```

**Species codes:**

- `hg38`: Homo sapiens (human)
- `rheMac10`: Macaca mulatta (rhesus macaque)
- `calJac4`: Callithrix jacchus (common marmoset)

### 2. Organize signal tracks

Organize your bigWig files by species and cell type:

```console
bigwigs/
├── Homo_sapiens/
│   ├── Astrocyte.bw
│   ├── Microglia.bw
│   └── Oligodendrocyte.bw
├── Macaca_mulatta/
│   ├── Astrocyte.bw
│   ├── Microglia.bw
│   └── Oligodendrocyte.bw
└── Callithrix_jacchus/
    ├── Astrocyte.bw
    ├── Microglia.bw
    └── Oligodendrocyte.bw
```

**Important:** Cell type names must match exactly across species for proper alignment.

### 3. Generate zarr configuration

Use the provided script to automatically generate the configuration file:

```bash
cd ~/github/RegRex

# Edit scripts/generate_zarr_config.py to set your paths
uv run python scripts/generate_zarr_config.py
```

This creates `conf/preprocess/overlap.yaml` with:

- All detected species
- All detected cell types
- Proper file paths
- Cell type overlap statistics

**Example output:**

```console
2025-10-25 10:48:33 | INFO | Homo_sapiens: 60 cell types
2025-10-25 10:48:33 | INFO | Macaca_mulatta: 58 cell types
2025-10-25 10:48:33 | INFO | Callithrix_jacchus: 55 cell types
2025-10-25 10:48:33 | INFO | Total unique cell types: 61
2025-10-25 10:48:33 | INFO | All 3 species: 52 cell types
2025-10-25 10:48:33 | INFO | Homo_sapiens + Macaca_mulatta: 5 cell types
```

<details>
<summary>Example output of Zarr config generation</summary>

```console
2025-10-25 10:48:33 | host | __main__ | INFO     | Homo_sapiens: 60 cell types
2025-10-25 10:48:33 | host | __main__ | INFO     | Macaca_mulatta: 58 cell types
2025-10-25 10:48:33 | host | __main__ | INFO     | Callithrix_jacchus: 55 cell types
2025-10-25 10:48:33 | host | __main__ | INFO     |
2025-10-25 10:48:33 | host | __main__ | INFO     | ================================================================================
2025-10-25 10:48:33 | host | __main__ | INFO     | CONFIG SUMMARY
2025-10-25 10:48:33 | host | __main__ | INFO     | ================================================================================
2025-10-25 10:48:33 | host | __main__ | INFO     | Saved config to: conf/preprocess/build_dataset/overlap.yaml
2025-10-25 10:48:33 | host | __main__ | INFO     | Total species: 3
2025-10-25 10:48:33 | host | __main__ | INFO     |
2025-10-25 10:48:33 | host | __main__ | INFO     | ================================================================================
2025-10-25 10:48:33 | host | __main__ | INFO     | CELL TYPE ANALYSIS
2025-10-25 10:48:33 | host | __main__ | INFO     | ================================================================================
2025-10-25 10:48:33 | host | __main__ | INFO     | Total unique cell types: 61
2025-10-25 10:48:33 | host | __main__ | INFO     |
2025-10-25 10:48:33 | host | __main__ | INFO     | Cell type overlap patterns:
2025-10-25 10:48:33 | host | __main__ | INFO     | --------------------------------------------------------------------------------
2025-10-25 10:48:33 | host | __main__ | INFO     |   All 3 species                           :  52 cell types
2025-10-25 10:48:33 | host | __main__ | INFO     |   Homo_sapiens + Macaca_mulatta           :   5 cell types
2025-10-25 10:48:33 | host | __main__ | INFO     |   Homo_sapiens + Callithrix_jacchus       :   2 cell types
2025-10-25 10:48:33 | host | __main__ | INFO     |   Macaca_mulatta + Callithrix_jacchus     :   1 cell types
2025-10-25 10:48:33 | host | __main__ | INFO     |   Homo_sapiens                            :   1 cell types
2025-10-25 10:48:33 | host | __main__ | INFO     |
2025-10-25 10:48:33 | host | __main__ | INFO     | Conserved cell types (n=52):
2025-10-25 10:48:33 | host | __main__ | INFO     | --------------------------------------------------------------------------------
2025-10-25 10:48:33 | host | __main__ | INFO     |   • AMY-SLEA-BNST_GABA
2025-10-25 10:48:33 | host | __main__ | INFO     |   • Astrocyte
2025-10-25 10:48:33 | host | __main__ | INFO     |   • BAM
2025-10-25 10:48:33 | host | __main__ | INFO     |   • BF_SKOR1_Glut
2025-10-25 10:48:33 | host | __main__ | INFO     |   • COP
2025-10-25 10:48:33 | host | __main__ | INFO     |   • Endo
2025-10-25 10:48:33 | host | __main__ | INFO     |   • Ependymal
2025-10-25 10:48:33 | host | __main__ | INFO     |   • GPe-NDB-SI_LHX6-LHX8-GBX1_GABA
2025-10-25 10:48:33 | host | __main__ | INFO     |   • GPe_MEIS2-SOX6_GABA
2025-10-25 10:48:33 | host | __main__ | INFO     |   • GPe_SOX6-CTXND1_GABA
2025-10-25 10:48:33 | host | __main__ | INFO     |   ... and 42 more
2025-10-25 10:48:33 | host | __main__ | INFO     |
2025-10-25 10:48:33 | host | __main__ | INFO     | Species-specific cell types:
2025-10-25 10:48:33 | host | __main__ | INFO     | --------------------------------------------------------------------------------
2025-10-25 10:48:33 | host | __main__ | INFO     |   Homo_sapiens        :   1 unique cell types
2025-10-25 10:48:33 | host | __main__ | INFO     |     • B_cells
2025-10-25 10:48:33 | host | __main__ | INFO     |   Macaca_mulatta      :   0 unique cell types
2025-10-25 10:48:33 | host | __main__ | INFO     |   Callithrix_jacchus  :   0 unique cell types
2025-10-25 10:48:33 | host | __main__ | INFO     | ================================================================================
```

</details>

### 4. Review and edit configuration

Manually review the generated configuration and remove any low-quality samples:

```yaml
sequence_length: 196608
bin_size: 128
batch_size: 8
n_workers: 4
aggregation_method: sum
store_seq_onehot: false
alignment_dir: /data/alignments/3species_196kb_overlap/results
out_zarr: /scratch1/basal_ganglia_overlap/dataset.zarr

species:
  Homo_sapiens:
    fasta: /data/genomes/hg38.fa
    bed: /data/alignments/3species_196kb_overlap/results/windows/Homo_sapiens_windows.bed
    chrom_mapping: null
    target_metadata:
      target: {kind: continuous}
    track_strands: {Astrocyte: ".", Microglia: "."}
    bigwigs:
      Astrocyte: /data/bigwigs/Homo_sapiens/Astrocyte.bw
      Microglia: /data/bigwigs/Homo_sapiens/Microglia.bw
      # ... more cell types

  Macaca_mulatta:
    fasta: /data/genomes/rheMac10.fa
    bed: /data/alignments/3species_196kb_overlap/results/windows/Macaca_mulatta_windows.bed
    chrom_mapping: null
    target_metadata:
      target: {kind: continuous}
    track_strands: {Astrocyte: ".", Microglia: "."}
    bigwigs:
      Astrocyte: /data/bigwigs/Macaca_mulatta/Astrocyte.bw
      Microglia: /data/bigwigs/Macaca_mulatta/Microglia.bw
      # ... more cell types

  Callithrix_jacchus:
    fasta: /data/genomes/calJac4.fa
    bed: /data/alignments/3species_196kb_overlap/results/windows/Callithrix_jacchus_windows.bed
    chrom_mapping: null
    target_metadata:
      target: {kind: continuous}
    track_strands: {Astrocyte: ".", Microglia: "."}
    bigwigs:
      Astrocyte: /data/bigwigs/Callithrix_jacchus/Astrocyte.bw
      Microglia: /data/bigwigs/Callithrix_jacchus/Microglia.bw
      # ... more cell types
```

**Key differences from single-species:**

These declarations describe this continuous, unstranded ATAC example, not generic
builder defaults. When adding tracks, extend `track_strands` to cover every ID.
Missing declarations remain unknown; see the
[repair workflow](single-species.md#repair-missing-declarations-without-rebuilding).

- `alignment_dir`: Points to orthology graph and window mappings
- Multiple species blocks with consistent cell type names
- BED files contain orthologous windows (not sliding windows)

### 5. Build zarr dataset

Run the preprocessing script:

```bash
uv run python -m regrex.data.preparation.zarr_build preprocess=overlap
```

This creates:

```console
dataset.zarr/
├── Homo_sapiens/
│   ├── seq/          # Optional: sequences
│   ├── similarity/   # Similarity matrices or related data
│   ├── target/       # Signal [n_windows, n_bins, n_celltypes]
│   └── annotations/
│       ├── sequences/  # Window coordinates (sequence annotation)
│       └── tracks/   # Track identity (tracks annotation)
├── Macaca_mulatta/
│   ├── seq/
│   ├── similarity/
│   ├── target/
│   └── annotations/sequences/, annotations/tracks/
└── Callithrix_jacchus/
    ├── seq/
    ├── similarity/
    ├── target/
    └── annotations/sequences/, annotations/tracks/
```

See [Datasets](../datasets.md#layout) for the
annotation layout. Split assignment (`scripts/assign_orthology_splits.py`) adds a split scheme
(role `split`) to each species' `sequences` annotation.

### 6. Create orthology-aware data splits

**Critical:** Standard random splits would cause data leakage between train/validation/test sets due to orthologous and overlapping windows.

Create splits that respect orthology relationships:

```bash
uv run python scripts/assign_orthology_splits.py \
  --zarr-root /scratch1/basal_ganglia_overlap/dataset.zarr \
  --orthology-graph /data/datasets/sequence_models/alignments/3species_196kb_overlap/results/orthology_graph_remapped.pkl \
  --species Homo_sapiens Macaca_mulatta Callithrix_jacchus \
  --ratios 0.8 0.1 0.1 \
  --overlap-threshold-percent 30.0 \
  --seed 42
```

**Parameters:**

- `--zarr-root`: Path to zarr dataset
- `--orthology-graph`: Orthology graph from alignment pipeline
- `--species`: Species to include (must match zarr dataset)
- `--ratios`: Train/validation/test split proportions
- `--overlap-threshold-percent`: Minimum overlap to consider windows as overlapping (30% recommended)
- `--seed`: Random seed for reproducibility
- `--column`: Name of the split scheme to write (default `split`); use e.g. `fold_0` to add another
  scheme next to existing ones
- `--description`: One-line description of the scheme (default: method and key parameters)
- `--overwrite`: Replace an existing scheme of the same name

Every species is checked before anything is written, so all species end up on the same scheme.
Select it for training with `split_config: {method: annotation, column: <name>}`.

<details>
<summary>Orthology graph details</summary>

The following is historical output from the recorded run, not an import or CLI
example. Its logger names reflect the package layout at that time.

```console
2025-11-21 19:52:17 | host | __main__ | INFO     | ================================================================================
2025-11-21 19:52:17 | host | __main__ | INFO     | ASSIGNING ORTHOLOGY-AWARE SPLITS
2025-11-21 19:52:17 | host | __main__ | INFO     | ================================================================================
2025-11-21 19:52:17 | host | __main__ | INFO     | Zarr root: /scratch1/basal_ganglia_overlap/dataset.zarr
2025-11-21 19:52:17 | host | __main__ | INFO     | Orthology graph: /data/datasets/sequence_models/alignments/3species_196kb_overlap/results/orthology_graph_remapped.pkl
2025-11-21 19:52:17 | host | __main__ | INFO     | Species: Homo_sapiens, Macaca_mulatta, Callithrix_jacchus
2025-11-21 19:52:17 | host | __main__ | INFO     | Split ratios: [0.8, 0.1, 0.1]
2025-11-21 19:52:17 | host | __main__ | INFO     | Seed: 42
2025-11-21 19:52:17 | host | __main__ | INFO     | Output dir: /scratch1/basal_ganglia_overlap/split
2025-11-21 19:52:17 | host | __main__ | INFO     | Loading orthology graph...
2025-11-21 19:52:17 | host | __main__ | INFO     | Loaded graph: 82,122 nodes, 87,174 edges
2025-11-21 19:52:17 | host | __main__ | INFO     | Building orthology index...
2025-11-21 19:52:17 | host | regrex.data.orthology | INFO     | Building orthology index for 3 species
2025-11-21 19:52:17 | host | regrex.data.orthology | INFO     |   Homo_sapiens: 31426 windows
2025-11-21 19:52:17 | host | regrex.data.orthology | INFO     |   Macaca_mulatta: 29739 windows
2025-11-21 19:52:17 | host | regrex.data.orthology | INFO     |   Callithrix_jacchus: 28643 windows
2025-11-21 19:52:17 | host | regrex.data.orthology | INFO     |
2025-11-21 19:52:17 | host | regrex.data.orthology | INFO     | Adding within-species overlap edges (threshold ≥30.0%)...
2025-11-21 19:52:19 | host | regrex.data.orthology | INFO     |   Homo_sapiens: added 31,402 overlap edges
2025-11-21 19:52:21 | host | regrex.data.orthology | INFO     |   Macaca_mulatta: added 29,119 overlap edges
2025-11-21 19:52:23 | host | regrex.data.orthology | INFO     |   Callithrix_jacchus: added 28,618 overlap edges
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     | Orthology mapping statistics:
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Homo_sapiens: 31426/31426 (100.0%) mapped, 0 unmapped
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Macaca_mulatta: 29173/29739 (98.1%) mapped, 566 unmapped
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Callithrix_jacchus: 28643/28643 (100.0%) mapped, 0 unmapped
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     | Found 37 orthology groups
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Size range: 2.0-83218.0
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Median size: 2.0
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     | Component composition:
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Macaca_mulatta: 31 groups
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Callithrix_jacchus, Homo_sapiens, Macaca_mulatta: 4 groups
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Callithrix_jacchus: 2 groups
2025-11-21 19:52:25 | host | __main__ | INFO     | Creating component-based splits...
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     | Creating splits with ratios (0.8, 0.1, 0.1), seed=42
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     | Found 37 components (min_size=1)
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     | Total sequences: 89233
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     | Component size distribution: min=2, max=83218, median=2.0
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     | Split into 1 train, 1 val, 35 test components
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     | Sequence counts: train=83218 (93.3%), val=4062 (4.6%), test=1953 (2.2%)
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     | train:
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Homo_sapiens: 29473 sequences
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Macaca_mulatta: 27095 sequences
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Callithrix_jacchus: 26634 sequences
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     | val:
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Homo_sapiens: 1356 sequences
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Macaca_mulatta: 1354 sequences
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Callithrix_jacchus: 1352 sequences
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     | test:
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Homo_sapiens: 597 sequences
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Macaca_mulatta: 724 sequences
2025-11-21 19:52:25 | host | regrex.data.orthology | INFO     |   Callithrix_jacchus: 628 sequences
2025-11-21 19:52:25 | host | __main__ | INFO     | Adding split assignments to the sequence annotation (column='split')...
2025-11-21 19:52:25 | host | __main__ | INFO     | [Homo_sapiens] Updated the sequence annotation with split assignments ('split')
2025-11-21 19:52:25 | host | __main__ | INFO     |   train: 29,473
2025-11-21 19:52:25 | host | __main__ | INFO     |   val:   1,356
2025-11-21 19:52:25 | host | __main__ | INFO     |   test:  597
2025-11-21 19:52:26 | host | __main__ | INFO     | [Macaca_mulatta] Updated the sequence annotation with split assignments ('split')
2025-11-21 19:52:26 | host | __main__ | WARNING  | [Macaca_mulatta] 566/29739 windows not in orthology graph (excluded from splits)
2025-11-21 19:52:26 | host | __main__ | INFO     |   train: 27,095
2025-11-21 19:52:26 | host | __main__ | INFO     |   val:   1,354
2025-11-21 19:52:26 | host | __main__ | INFO     |   test:  724
2025-11-21 19:52:26 | host | __main__ | INFO     | [Callithrix_jacchus] Updated the sequence annotation with split assignments ('split')
2025-11-21 19:52:26 | host | __main__ | WARNING  | [Callithrix_jacchus] 29/28643 windows not in orthology graph (excluded from splits)
2025-11-21 19:52:26 | host | __main__ | INFO     |   train: 26,634
2025-11-21 19:52:26 | host | __main__ | INFO     |   val:   1,352
2025-11-21 19:52:26 | host | __main__ | INFO     |   test:  628
2025-11-21 19:52:26 | host | __main__ | INFO     | ================================================================================
2025-11-21 19:52:26 | host | __main__ | INFO     | SUMMARY
2025-11-21 19:52:26 | host | __main__ | INFO     | ================================================================================
2025-11-21 19:52:26 | host | __main__ | INFO     | Updated sequence annotations:
2025-11-21 19:52:26 | host | __main__ | INFO     |   Homo_sapiens: dataset table
2025-11-21 19:52:26 | host | __main__ | INFO     |   Macaca_mulatta: dataset table
2025-11-21 19:52:26 | host | __main__ | INFO     |   Callithrix_jacchus: dataset table
2025-11-21 19:52:26 | host | __main__ | INFO     | Total sequences:
2025-11-21 19:52:26 | host | __main__ | INFO     |   train: 83,202
2025-11-21 19:52:26 | host | __main__ | INFO     |   val: 4,062
2025-11-21 19:52:26 | host | __main__ | INFO     |   test: 1,949
2025-11-21 19:52:26 | host | __main__ | INFO     | ================================================================================
```

</details>

**Important notes:**

- Some windows may not be in the orthology graph (e.g., 566 macaque windows unmapped)
- These unmapped windows are excluded from splits
- Each species' own `sequences` annotation gains a `split` variable indicating train/val/test
  assignment; nothing is written outside the dataset store

### 7. Configure the `datamodule`

Create a data module configuration file (e.g., in your own config directory):

```yaml
_target_: regrex.data.loading.lightning_datamodule.ZarrDataModule
zarr_root: "/scratch1/basal_ganglia_overlap/dataset.zarr"
mode: multi-species
species:
  - Homo_sapiens
  - Macaca_mulatta
  - Callithrix_jacchus
split_config:
  method: annotation
batch_size: 2
num_workers: 16
pin_memory: true
drop_last: true
samples_per_specie: null
seed: ${seed}
```

**Key parameters:**

- `mode: multi-species`: Enables multi-species data loading
- `split_config.method: annotation`: Read the `split` variable already written into each
  species' own `sequences` annotation by `scripts/assign_orthology_splits.py` (default column
  name `split`; override with `split_config.column`)
- `samples_per_specie`: Training rows drawn per species each epoch (null = the smallest species'
  row count). Larger species contribute a new random subset each epoch, drawn from `seed` and the
  epoch number; validation and test always use every row of every species.
- `species_batching`: `paired` (default) or `single`; see below.

#### One species per optimizer step

`species_batching: paired` (the default) bundles every species into each step and averages their
losses. `species_batching: single` follows Baskerville's `MultiSampler`: each optimizer step trains
on a batch of one species, with that species' loss alone. Each epoch uses every training row of
every species at most once: no row repeats, and only short tails are left out (below).

```bash
uv run python regrex/train.py ... ++data.species_batching=single trainer=ddp
```

!!! warning "Per-species training metrics are logged per epoch only in `single` mode"
    With `species_batching: single`, per-species training values such as
    `train__loss__human` and `train__mae__mouse` are logged once per epoch, with no `_step`
    columns. The per-step training loss is `train__loss_step`: the loss of the one species
    trained in that step. The epoch log line `Epoch N: ... single-species steps per rank
    {...}; rows left out {...}` gives the steps and the left-out rows per species.

    Why: Lightning re-emits a key's last step value on every later step until the epoch
    ends. Per-species step columns would therefore repeat a stale mouse value on every
    human step, and the reverse. Paired mode keeps its `_step` and `_epoch` columns, and
    validation logging is unchanged in both modes.

- **Epoch order.** Each species' rows are permuted from `(seed, epoch)` and cut into global
  batches of `batch_size × world size` rows. The global batches of all species are shuffled
  together, so species interleave in a seeded order that changes every epoch. Every rank
  computes the same order and takes its own slice, so all ranks train the same species at each
  step on disjoint rows.
- **Incomplete global batches.** A species' last global batch keeps its remaining rows, split
  across ranks as evenly as possible (per-rank sizes differ by at most one). If fewer rows remain
  than there are ranks, some rank would get no row, so those rows are left out of that epoch: at
  most `world size − 1` rows per species per epoch (none on one process), a different subset
  each epoch because the permutation changes. Example: 5 rows, `batch_size: 1`, two GPUs give
  two steps over four rows. `drop_last: true` also leaves out a step whose per-rank batch would
  be smaller than `batch_size`, so with `batch_size > 1` it can drop a whole tail (7 and 3 rows,
  `batch_size: 2`, two GPUs: 4 human rows and no mouse step). With `batch_size: 1` (the
  `published` datamodule) it changes nothing.
- **Uneven rank batches.** DDP averages gradients equally over ranks, so on a 2:1 split the lone
  row would count twice. Each rank's loss is scaled by its share of the step's supervised units,
  so the update and the logged `train__loss_step` equal those of one process holding the whole
  global batch. This holds for losses that average over values or windows (MSE, Poisson,
  Poisson-multinomial, `cosinemselogloss` with `max_weight: 1`). A sum-reduced loss, such as
  `loss=l1` (`reduction: sum`), is scaled by the world size instead, so the ranks add up to the
  one-process sum. A loss with any other `reduction` is rejected before the first step. `cosinemselogloss` with
  `max_weight ≠ 1` weights its cosine term by the batch's own MSE, which no reweighting of
  per-rank losses reproduces, so multi-GPU single mode rejects it before the first step.
- **Steps per epoch.** Paired mode takes about `min(rows) / (batch_size × world size)` steps, each
  over every species. Single mode takes about `Σ rows_s / (batch_size × world size)` steps (one
  per global batch, minus left-out tails), each over one species. For human and mouse the epoch therefore has more, cheaper steps, and
  step-based schedules (warmup, decay) and `gradient_clip_val` act per single-species step: a
  20,000-step warmup ends after fewer epochs than in paired mode.
- **Requirements.** `mode: multi-species`, `samples_per_specie: null` and
  `trainer.accumulate_grad_batches: 1`. Under DDP the other species' heads receive no gradient
  in a step, so use `trainer=ddp` (`find_unused_parameters: true`, `static_graph: false`).
  A DDP strategy without `find_unused_parameters`, or with `static_graph`, fails before training
  starts, because which heads go unused changes from step to step. Every species needs at least one training row per rank.
- **Unchanged.** Validation and test loaders, and the paired default.

### 8. Understanding the splits

The splitting algorithm:

1. **Builds a graph** where nodes are windows and edges represent:
   - Cross-species orthology (from alignment pipeline)
   - Within-species overlap (windows sharing >30% of sequence)

2. **Finds connected components** in this graph
   - Each component contains windows that are either orthologous or overlapping
   - Windows in the same component must be in the same split

3. **Assigns components to splits** while respecting the desired ratios
   - Large components may prevent exact ratio matching
   - The algorithm prioritizes avoiding data leakage over exact ratios

**Important notes:**

- **Uneven split sizes are expected** when large orthology groups exist
- In the example above: 93.3% train, 4.6% val, 2.2% test
- This is correct behavior to prevent leakage
- One large connected component containing most windows forces this distribution

**To improve split balance:**

- Use smaller window sizes (less overlap)
- Reduce overlap threshold (e.g., 20% instead of 30%)
- Accept that some imbalance is unavoidable with whole-genome alignments

## Loading Data for Training

Use the multi-species data module with your own config (created in the step above):

```python
from omegaconf import OmegaConf
import hydra
from regrex.utils import setup_logger

# Setup
logger = setup_logger("data_loader")
cfg = OmegaConf.load("path/to/your/multi_species.yaml")  # your config from step 7
cfg.seed = 42

logger.info("Configuration:")
logger.info(OmegaConf.to_yaml(cfg))

# Instantiate data module
datamodule = hydra.utils.instantiate(cfg)
datamodule.setup(stage="train")

# Get data loaders
train_loader = datamodule.train_dataloader()

# Inspect a batch
for batch in train_loader:
    logger.info(f"Batch keys: {list(batch.keys())}")
    logger.info(f"Sequence shape: {batch[list(batch.keys())[0]]['seq'].shape}")

    # Check number of cell types for each species
    for species in cfg.species:
        logger.info(f"{species} target shape: {batch[species]['target'].shape[2]}")

    break
```

**Batch structure:**

```python
batch = {
    'Homo_sapiens': {
        'seq': tensor([batch_size, seq_length, 4]),
        'target': tensor([batch_size, n_bins, n_celltypes]),
        'index': tensor([batch_size]),
        'similarity': tensor([batch_size, n_other_species]),
        'similarity_species': tensor([batch_size, n_other_species]),
    },
    'Macaca_mulatta': {
        'seq': tensor([batch_size, seq_length, 4]),
        'target': tensor([batch_size, n_bins, n_celltypes]),
         {...},
    },
    'Callithrix_jacchus': {
        'seq': tensor([batch_size, seq_length, 4]),
        'target': tensor([batch_size, n_bins, n_celltypes]),
         {...},
    }
}
```

## Verifying data quality

### Check split assignments

```python
from regrex.data.storage.annotation_storage import resolve

store = "/scratch1/basal_ganglia_overlap/dataset.zarr"

# Load split assignments for each species, from their own registered sequence annotation
for species in ['Homo_sapiens', 'Macaca_mulatta', 'Callithrix_jacchus']:
    df = resolve(store, species, "sequences").read()

    print(f"\n{species}:")
    print(f"  Total windows: {len(df)}")
    print(f"  Split distribution:")
    print(df['split'].value_counts().sort_index())

    # Check for unmapped windows (split variables cannot hold missing values;
    # "unassigned" is the sentinel for windows outside the orthology graph)
    unmapped = df[df['split'] == 'unassigned']
    if len(unmapped) > 0:
        print(f"  Unmapped windows: {len(unmapped)}")
```

### Check orthology relationships

```python
from regrex.data.storage.annotation_storage import resolve

store = "/scratch1/basal_ganglia_overlap/dataset.zarr"

# Load coordinates for all species
coords = {}
for species in ['Homo_sapiens', 'Macaca_mulatta', 'Callithrix_jacchus']:
    coords[species] = resolve(store, species, "sequences").read()

# Verify that orthologous windows are in the same split
# (This requires loading the orthology graph to map which windows are orthologous)
import pickle

with open('/data/datasets/sequence_models/alignments/3species_196kb_overlap/results/orthology_graph_remapped.pkl', 'rb') as f:
    orth_graph = pickle.load(f)

# Check a few examples
print("Sample orthologous windows (should be in same split):")
for edge in list(orth_graph.edges())[:5]:
    node1, node2 = edge
    species1, idx1 = node1.rsplit('_', 1)
    species2, idx2 = node2.rsplit('_', 1)
    idx1, idx2 = int(idx1), int(idx2)

    split1 = coords[species1].iloc[idx1]['split']
    split2 = coords[species2].iloc[idx2]['split']

    print(f"  {node1} ({split1}) <-> {node2} ({split2}): {'✓' if split1 == split2 else '✗'}")
```

### Verify cell type consistency

```python
from omegaconf import OmegaConf

cfg = OmegaConf.load("path/to/your/preprocess.yaml")  # your preprocess config

# Get cell types for each species
species_celltypes = {}
for species, spec_cfg in cfg.species.items():
    species_celltypes[species] = sorted(spec_cfg.bigwigs.keys())

# Check overlap
all_celltypes = set()
for celltypes in species_celltypes.values():
    all_celltypes.update(celltypes)

print(f"Total unique cell types: {len(all_celltypes)}")

# Find conserved cell types
conserved = set(species_celltypes[list(species_celltypes.keys())[0]])
for celltypes in species_celltypes.values():
    conserved &= set(celltypes)

print(f"Conserved across all species: {len(conserved)}")
print(f"Cell types: {sorted(conserved)}")
```

## Cell type coverage analysis

When generating the configuration, the script reports cell type overlap:

```console
All 3 species                           : 52 cell types
Homo_sapiens + Macaca_mulatta           :  5 cell types
Homo_sapiens + Callithrix_jacchus       :  2 cell types
Macaca_mulatta + Callithrix_jacchus     :  1 cell types
Homo_sapiens                            :  1 cell types
```

**Interpretation:**

- **52 cell types** have data in all 3 species (best for multi-species learning)
- **5 cell types** only in human and macaque
- **1 cell type** only in human
