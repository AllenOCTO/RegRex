# BigWig Files

## Issue

The bigwig directories contained more files than expected. Nelson confirmed the March files were an older version that needed to be removed.

## Process

### 1. Download updated cell type annotations

Nelson shared the most recent file with unified cell type nomenclature. Downloaded to: `/data/datasets/sequence_models/atac/basal_ganglia/HMBA_BG_consensus_annotation__consensus_anno_pre-print.csv`.

### 2. Match Files Against Current Annotations

Ran `bigwig_file_matcher.py` to verify that only June files match the current cell type names:

```bash
uv run python scripts/chores/bigwig_file_matcher.py 2>&1 | tee /data/datasets/sequence_models/atac/basal_ganglia/bigwig_cleanup_reports/big_wig_file_matcher.log
```

### 3. Clean up bigwig directories

Used the cleanup script to remove outdated files and standardize naming (can't use date-based removal since files were copied in October):

```bash
uv run python scripts/chores/clean_up_bigwigs.py
```

### 4. Remove old files from source directory

Removed bigwig files older than 6 months (March files, >180 days old):

```bash
find /data/datasets/aibs-octo-dnaseq-modeling/basal-ganglia/data/macaque/bigwigs/ -type f -mtime +180 -delete
find /data/datasets/aibs-octo-dnaseq-modeling/basal-ganglia/data/human/bigwigs/ -type f -mtime +180 -delete
find /data/datasets/aibs-octo-dnaseq-modeling/basal-ganglia/data/marmoset/bigwigs/ -type f -mtime +180 -delete
```
