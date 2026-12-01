# Published TFRecords → zarr (Enformer, Borzoi)

Design note for ingesting the published **Enformer** (Basenji2 "barnyard") and **Borzoi**
TFRecord training sets into the RegRex zarr layout, so models can be trained/benchmarked on the
*same* data and splits as the released models. Converter: `regrex/data/preparation/tfr_to_zarr.py`; one-shot
reproduction: `scripts/convert_published_tfrecords.py`; fidelity check: `scripts/validate_tfr_zarr.py`.

For this conversion as an optional step in a Python training recipe, see
[Training Enformer from scratch](../../generated/tutorials/train_enformer.ipynb).

## Datasets

| | Enformer (`basenji_barnyard`) | Borzoi (`borzoi-paper`) |
| --- | --- | --- |
| Input | 196,608 bp | 524,288 bp |
| Output | 896 bins × 128 bp | **6,144** bins × 32 bp |
| Tracks | human 5,313 / mouse 1,643 | human 7,611 / mouse 2,608 (**stranded**) |
| Splits | train / valid / test | **8-fold** cross-validation |
| Records (h / m) | 38,171 / 33,521 | 55,497 / 49,369 |

Output: `gs://s2f-data/datasets/multi-species/{enformer_barnyard,borzoi_paper}/dataset.zarr`
(one group per species, with its `sequences` annotation registered under
`<species>/annotations/sequences`).

## Design decisions (Borzoi)

- **Bins / cropping.** The scored output is **6,144 bins** (central 196,608 bp), not 16,384.
  16,384 = 524,288 / 32 is the *uncropped* grid; the released model crops to 6,144
  (`borzoi-pytorch` `bins_to_return`). `conf/model/borzoi.yaml` sets `output_bins: 6144`
  to match.
- **Tracks.** **All** tracks are ingested (no subset): 7,611 human / 2,608 mouse, stranded.
- **Storage / chunking.** Targets stored `float16` (lossless from source — the records are already
  float16). `chunk_size=1` so each ~93 MB record is one chunk object (optimal for random-access
  training and avoids read-modify-write on object storage). Written directly to GCS.
- **Splits are cross-validation, not a fixed partition.** The 8 folds are a homology-blocked
  partition; all four released replicates share **test=fold3 / val=fold4** and differ only by seed.
  The ground-truth `fold` column is stored, and `split` is derived from it, so any other replicate's
  split is a one-line rewrite via `assign_dataset_splits_from_folds` (in `regrex/data/preparation/tfr_to_zarr.py`;
  it rewrites the `split` variable of the dataset's registered `sequences` annotation and re-registers
  it) — no re-conversion of the multi-TB arrays. Enformer keeps its published train/valid/test split.

## What is stored

- `seq` `(N, L)` int8 (A=0,C=1,G=2,T=3,N=4). Enformer records are one-hot at 131,072 bp, so `seq`
  is re-extracted from the genome FASTA to the full 196,608 bp window; the central 131,072 bp is
  verified base-for-base against the record. Borzoi records carry the full 524,288 bp integer
  sequence, used directly.
- `target` `(N, bins, tracks)` float16, plus (Borzoi) the soft-clip params
  `track_clip`/`track_clip_soft`/`track_scale`/`track_sum_stat`/`track_strand_pair` attrs needed
  to invert the squashed-scale transform (see [Target space](#target-space)).
- `tracks` annotation: `track_id`, `description`.
- `sequences` annotation: `chromosome, start, end, id, left_pad, right_pad, wide_left_pad,
  wide_right_pad, tgt_n_left_invalid, tgt_n_right_invalid, fold, split`. `left_pad`/`right_pad`
  count contig-end fill in the central model-input window; `wide_left_pad`/`wide_right_pad` count
  it over the whole stored row, including any `shift_pad` flank (equal to the central pads when
  `shift_pad` is 0).

## Target space

Borzoi targets are not raw coverage. Coverage spans orders of magnitude, so baskerville
compresses it at data-writing time (`hound_data_read.py`, `--transform_old`) and stores the
compressed values. A Borzoi head therefore predicts in that compressed space, and its loss
expects targets there too. Per track:

```text
v = pooled_coverage ** power                                  # power 0.75 for sum_sqrt only
v = v if v <= clip_soft else clip_soft + sqrt(v - clip_soft)  # soft clip
v = clip(v, -clip, clip)                                      # hard clip (lossy)
y = scale * v
```

`regrex.data.targets.target_transforms.BorzoiSquashedScale` implements this and its inverse, driven by
`SoftClipParams` built either from the zarr `target` attrs or from a packaged `targets.txt`
(`load_target_metadata(species, source="borzoi")`).

Three things to know:

- **Parameters are per track and must not be hard-coded.** The published human tracks use at
  least 14 distinct `(sum_stat, clip_soft, scale, clip)` combinations. `borzoi-pytorch`'s
  `undo_squashed_scale` defaults (`clip_soft=384, track_scale=0.01, track_transform=3/4`)
  describe 89 of 7611 tracks; applied to the 4401 `mean` ATAC/DNase/ChIP tracks they are wrong.
  Any track subsetting must carry the parameters along via `SoftClipParams.select()`.
- **Zarrs built from these TFRecords are already squashed** — nothing to apply. Targets binned
  from bigWigs by `zarr_build.py` are *not*, and must be squashed before they can train or
  fine-tune a Borzoi head.
- **The inverse amplifies.** Undoing the compression stretches errors along with values: a 1%
  error in model space becomes roughly 3–5% in coverage space near the ceiling, and the hard
  clip is not recoverable at all. Predictions are deliberately not clamped to the target
  ceiling — that ceiling is an artifact of how targets were written, not a bound on the signal,
  and clamping would flatter metrics in exactly the high-signal regions. The inverse runs at
  float32 or better regardless of input dtype.

Two recipes exist upstream. Only `published` is implemented — the one the released Borzoi data
and weights were built with (baskerville `--transform_old`). The `smoothed` recipe applies the
scale before the power and adds ±1 offsets that remove the infinite derivatives `published` has
at zero and at the soft-clip knee; requesting it raises rather than silently producing a
different target space.
AlphaGenome uses a third parameterization, already implemented upstream in
`alphagenome_pytorch.heads`.

## Reproduce & verify

```bash
uv sync --extra tf --extra gcs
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
published partitions are preserved. It does **not** by itself establish **training** parity with
the original models. `conf/datamodule/published.yaml` applies uniform ±3 bp sequence shifts, which
need a stored `shift_pad` of at least 3, and reverse complement, which swaps stranded tracks by
their recorded `track_strand_pair`. The loader derives each window's `content_mask` from its stored
padding, and Borzoi targets stay in the squashed space described in [Target space](#target-space).
Matching the original training also depends on the model, loss and optimizer settings, which this
page does not compare.

## Source & licensing

The TFRecords are distributed by Calico (Basenji2/`baskerville`/Borzoi, Apache-2.0 code). The
underlying signal tracks come from public consortia — ENCODE, FANTOM (CAGE), GTEx — and genomes
are UCSC hg38 / mm10; each carries its own data-use terms. A copy lives in `gs://s2f-data`.

!!! note
    Confirm the data-use / redistribution terms of the source assays before publishing or
    re-sharing derived data — this is a human/legal check, not asserted here.

## Known limitations

The `profile_regression` metrics log one Pearson correlation per track, so these heads log
thousands of W&B keys during training: 5,313 human and 1,643 mouse tracks for Enformer, 7,611 and
2,608 for Borzoi. See [#329](https://github.com/AllenOCTO/RegRex/issues/329).
