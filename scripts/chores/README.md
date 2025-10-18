# Organizig some data changes

## BigWig Files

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

## Mismatch between HAL and fasta genome files

Since HAL was created the AIBS team worked with updated version of the genome files. Thankfully the changes did not require updating the coordinates but only the naming of the chromosomes. I got a mapping of th enames from Nelson and used it to 1. created a mapping between chromosome names (and sanity check with the overlaps & sizes of those chromosomes) and 2. included the chromosome mapping in the pipeline used to create sequence dataset.

To create the mapping file I used the following script:

```bash
uv run python scripts/chores/create_calJac4_map_table.py 2>&1 | tee /data/datasets/sequence_models/genomes/calJac4_hal_to_fasta_mapping.log
```

Output:

```console
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | INFO     | Loaded 253 HAL chromosomes
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | INFO     | Loaded 1234 FASTA chromosomes
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | INFO     | Created mapping with 1233 entries
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | INFO     | === Mapping Results ===
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | INFO     | Mappable HAL chromosomes: 79 / 253
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | INFO     | Coverage: 31.2%
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | WARNING  | Unmappable HAL chromosomes: 174
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | WARNING  | Total size of unmappable chromosomes: 11,902,139 bp
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | WARNING  | Top 10 largest unmappable chromosomes:
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | WARNING  |   NW_026528480.1: 747,917 bp
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | WARNING  |   NW_026528590.1: 469,493 bp
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | WARNING  |   NW_026528797.1: 329,695 bp
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | WARNING  |   NW_026528755.1: 304,148 bp
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | WARNING  |   NW_026528902.1: 284,506 bp
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | WARNING  |   NW_026528978.1: 213,285 bp
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | WARNING  |   NW_026528996.1: 209,736 bp
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | WARNING  |   NW_026529008.1: 193,531 bp
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | WARNING  |   NW_026529031.1: 184,567 bp
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | WARNING  |   NW_026528026.1: 161,587 bp
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | INFO     | Saved 174 unmappable chromosomes to: /data/datasets/sequence_models/genomes/calJac4_unmappable_hal_chroms.tsv
2025-10-14 22:09:53 | squalus.tail2acc6.ts.net | __main__ | INFO     | Saved mapping to: /data/datasets/sequence_models/genomes/calJac4_hal_to_fasta_mapping.tsv
```

Matthew and Nelson confirmed the contigs are pretty small so we can ignore them for now! :tada:
