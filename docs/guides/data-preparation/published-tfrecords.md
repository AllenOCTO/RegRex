# Published TFRecords → zarr (Enformer, Borzoi)

Design note for ingesting the published **Enformer** (Basenji2 "barnyard") and **Borzoi**
TFRecord training sets into the RegRex zarr layout, so models can be trained/benchmarked on the
*same* data and splits as the released models. Converter: `regrex/data/tfr_to_zarr.py`; one-shot
reproduction: `scripts/convert_published_tfrecords.py`; fidelity check: `scripts/validate_tfr_zarr.py`.

## Datasets

| | Enformer (`basenji_barnyard`) | Borzoi (`borzoi-paper`) |
| --- | --- | --- |
| Input | 196,608 bp | 524,288 bp |
| Output | 896 bins × 128 bp | **6,144** bins × 32 bp |
| Tracks | human 5,313 / mouse 1,643 | human 7,611 / mouse 2,608 (**stranded**) |
| Splits | train / valid / test | **8-fold** cross-validation |
| Records (h / m) | 38,171 / 33,521 | 55,497 / 49,369 |

Output: `gs://s2f-data/datasets/multi-species/{enformer_barnyard,borzoi_paper}/dataset.zarr`
(one group per species; `tables/<species>_coords.parquet` sidecar).

## Design decisions (Borzoi, `needs-design`)

- **Bins / cropping.** The scored output is **6,144 bins** (central 196,608 bp), not 16,384.
  16,384 = 524,288 / 32 is the *uncropped* grid; the released model crops to 6,144
  (`borzoi-pytorch` `bins_to_return`). `conf/model/borzoi.yaml` currently says `output_bins: 16384`
  and must be overridden to `6144` until fixed (see #323).
- **Tracks.** **All** tracks are ingested (no subset): 7,611 human / 2,608 mouse, stranded.
- **Storage / chunking.** Targets stored `float16` (lossless from source — the records are already
  float16). `chunk_size=1` so each ~93 MB record is one chunk object (optimal for random-access
  training and avoids read-modify-write on object storage). Written directly to GCS.
- **Splits are cross-validation, not a fixed partition.** The 8 folds are a homology-blocked
  partition; all four released replicates share **test=fold3 / val=fold4** and differ only by seed.
  The ground-truth `fold` column is stored, and `split` is derived from it, so any other replicate's
  split is a one-line rewrite via `assign_splits_from_folds` (in `regrex/data/tfr_to_zarr.py`) — no
  re-conversion of the multi-TB arrays. Enformer keeps its published train/valid/test split.

## What is stored

- `seq` `(N, L)` int8 (A=0,C=1,G=2,T=3,N=4). Enformer records are one-hot at 131,072 bp, so `seq`
  is re-extracted from the genome FASTA to the full 196,608 bp window; the central 131,072 bp is
  verified base-for-base against the record. Borzoi records carry the full 524,288 bp integer
  sequence, used directly.
- `target` `(N, bins, tracks)` float16, plus per-track attrs `celltype_names`, `descriptions`, and
  (Borzoi) the soft-clip params `clip`/`clip_soft`/`scale`/`sum_stat`/`strand_pair` needed to invert
  the squashed-scale transform (see #325).
- Coords parquet: `chrom,start,end,id,left_pad,right_pad,fold,split`.

## Reproduce & verify

```bash
uv sync --group tf --group gcs
uv run python scripts/convert_published_tfrecords.py            # both datasets, human+mouse
uv run python scripts/validate_tfr_zarr.py --source borzoi ...  # fidelity vs source records
```

Two layers of checking:

- **Conversion self-guards counts** (both directions): each split/shard must hold exactly as many
  records as its `sequences.bed` rows — a missing/short *or* extra/duplicate record fails the run,
  so a mis-sharded or duplicated dataset cannot be written as valid.
- **`validate_tfr_zarr.py`** compares source vs zarr and reports what it checked. Default is
  **sampled** (`--n-per-split` records from the **first, middle, and last shard of every
  split/fold**); on all four datasets the sampled records are exact (100% sequence + target
  exact-match, max |diff| 0.0). Pass `--exhaustive` to compare **every** record and verify every
  shard/offset/count. Read the reported `n_records_checked` / `n_shards_checked` to scope the claim
  — the headline "100% exact-match" is over the sampled/exhaustive set actually verified, not an
  unconditional guarantee.

## Dataset parity vs. training parity

This establishes **dataset** parity — sequences, transformed targets, track ordering, and the
published partitions are preserved. It does **not** establish full **training** parity: the
training pipeline still differs from the originals in sequence-shift augmentation, strand-aware
reverse-complement target remapping, the Borzoi soft-clip transform (#325), and explicit
`content_mask` (#328). Those are tracked separately.

## Source & licensing

The TFRecords are distributed by Calico (Basenji2/`baskerville`/Borzoi, Apache-2.0 code). The
underlying signal tracks come from public consortia — ENCODE, FANTOM (CAGE), GTEx — and genomes
are UCSC hg38 / mm10; each carries its own data-use terms. A copy lives in `gs://s2f-data`.

!!! note
    Confirm the data-use / redistribution terms of the source assays before publishing or
    re-sharing derived data — this is a human/legal check, not asserted here.

## Known follow-ups

See issues #323 (borzoi `output_bins` config), #325 (Borzoi soft-clip transform), #327 / #331
(checkpoint resume), #328 (explicit `content_mask`), #329 (per-track metric logging).
