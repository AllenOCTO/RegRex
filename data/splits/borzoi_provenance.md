# Borzoi split files (hg38)

Both files use BED coordinates (0-based start, end-exclusive) on hg38.

## `borzoi_sequences_human.bed.gz`

The published Borzoi human prediction intervals for all training, validation and test folds, copied byte-for-byte from the Borzoi repository and renamed locally:

- Source: [data/sequences_human.bed.gz](https://github.com/calico/borzoi/blob/f10f8c799639dd2cfc0c1eb09499bfc47ab9cf8a/data/sequences_human.bed.gz)
- Commit: `f10f8c799639dd2cfc0c1eb09499bfc47ab9cf8a` (2026-09-30)
- md5: `a32f2b21391403252e864e2f3543639a`

Columns: `chrom`, `start`, `end`, `fold`.

There are 55,497 intervals, each 196,608 bp. That length is Borzoi's prediction region; the model's 524,288 bp input adds 163,840 bp of context on each side. The four original published Borzoi model replicates use fold3 as test and fold4 as validation, and train on the remaining folds, as documented in the [upstream README](https://github.com/calico/borzoi/blob/f10f8c799639dd2cfc0c1eb09499bfc47ab9cf8a/README.md#model-availability). This assignment should not be assumed for every later model collection.

| Split | Folds | Intervals |
|---|---|---|
| train | 0, 1, 2, 5, 6, 7 | 41,699 |
| valid | 4 | 6,910 |
| test | 3 | 6,888 |

## `borzoi_fold_blocks_human.bed`

A file we derived from `borzoi_sequences_human.bed.gz`. It is not published by the Borzoi authors.

Consecutive Borzoi intervals in genomic order usually start 49,173 bp apart, so they overlap heavily. Within each fold, overlapping or book-ended intervals were merged into contiguous blocks with `bedtools merge`. The result gives every covered position exactly one fold label.

Columns: `chrom`, `start`, `end`, `fold`, `split`.

There are 340 blocks: 256 train, 38 valid and 46 test. Blocks from different folds do not overlap in this derived file. These blocks describe the union of published prediction intervals, not necessarily Borzoi's original partition boundaries or all DNA seen by the model. Uncovered positions have no label in this file; the BED alone does not establish why they are absent or whether they occur in model input context.

For a prediction-region containment policy, use the candidate windows as `-a` and this file as `-b` with `bedtools intersect -f 1.0 -wa -wb` to retain windows entirely inside one block and attach its fold label. This is a downstream assignment policy, not a guarantee against input-context overlap: Borzoi inputs extend 163,840 bp beyond each prediction interval on both sides.

The BG/M1 preparation scripts use a different policy. They compare full candidate input windows against blocks expanded by 163,840 bp per side. Any training-block overlap takes precedence; overlap only with held-out blocks becomes validation; no overlap becomes additional BG/M1 training data. This combines Borzoi validation and test folds into one validation split, with no separate test holdout. These are downstream choices, not the original Borzoi split assignment.

md5: `9f8b672d47026cb5a14d4fe334b4964f`

To regenerate from the repository root (requires `bedtools`, `gzip`, `awk` and `sort`; overwrites the derived BED):

```bash
cd data/splits
for f in fold0 fold1 fold2 fold3 fold4 fold5 fold6 fold7; do
  zcat borzoi_sequences_human.bed.gz | awk -v f="$f" '$4==f' | sort -k1,1 -k2,2n | bedtools merge -i - \
    | awk -v f=$f 'BEGIN{OFS="\t"} {s=(f=="fold3")?"test":(f=="fold4")?"valid":"train"; print $1,$2,$3,f,s}'
done | sort -k1,1V -k2,2n > borzoi_fold_blocks_human.bed
```
