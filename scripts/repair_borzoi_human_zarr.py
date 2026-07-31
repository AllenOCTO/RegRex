"""Repair Borzoi human zarr dataset: fix coords parquet and seq padding encoding.

The borzoi_paper/dataset.zarr human group has two issues detected during the
DP-05 assessment (2026-07-30):

1. Coords parquet reports left_pad=0 / right_pad=0 for all 55,497 records,
   but 92 windows (46 left-edge, 46 right-edge) cross chromosome boundaries
   and require non-zero padding.  The max implied padding is 153,840 bp.

2. Pre/post-chromosome positions in the seq array are encoded as 4 (N_INDEX)
   instead of -1 (PADDING_INDEX).  This prevents downstream content_mask
   construction from distinguishing synthetic fill from real genomic N bases.

Geometry (Borzoi):
  input_length  = 524,288 bp
  target_length = 196,608 bp  (6,144 bins × 32 bp)
  target_offset = (524,288 - 196,608) / 2 = 163,840 bp

All 92 affected records have max(left_pad, right_pad) < 163,840, so NO target
bins are geometrically invalid.  Only the coords parquet and seq encoding need
repair; the target arrays are correct and need no changes.

Usage
-----
Dry-run (default) — print what would change, write nothing:
    uv run python scripts/repair_borzoi_human_zarr.py \\
        --zarr gs://s2f-data/datasets/multi-species/borzoi_paper/dataset.zarr \\
        --tables gs://s2f-data/datasets/multi-species/borzoi_paper/tables \\
        --sequences-bed gs://s2f-data/borzoi-paper/data/hg38/sequences.bed \\
        --chrom-sizes gs://s2f-data/borzoi-paper/data/hg38/hg38.chrom.sizes

Apply repairs:
    uv run python scripts/repair_borzoi_human_zarr.py \\
        --zarr gs://s2f-data/datasets/multi-species/borzoi_paper/dataset.zarr \\
        --tables gs://s2f-data/datasets/multi-species/borzoi_paper/tables \\
        --sequences-bed gs://s2f-data/borzoi-paper/data/hg38/sequences.bed \\
        --chrom-sizes gs://s2f-data/borzoi-paper/data/hg38/hg38.chrom.sizes \\
        --apply

The script is idempotent: running it twice produces the same result.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX, PADDING_INDEX

logger = setup_logger(__name__)

# Borzoi input geometry constants
BORZOI_INPUT_LENGTH = 524_288
BORZOI_TARGET_LENGTH = 196_608
BORZOI_TARGET_OFFSET = (BORZOI_INPUT_LENGTH - BORZOI_TARGET_LENGTH) // 2  # 163,840
BORZOI_BIN_SIZE = 32


def _open_path(path: str):
    """Open a file from GCS or local filesystem; return a file-like object."""
    if path.startswith("gs://"):
        import gcsfs  # type: ignore[import]

        fs = gcsfs.GCSFileSystem()
        return fs.open(path, "rb")
    return open(path, "rb")  # noqa: SIM115


def _read_chrom_sizes(path: str) -> dict[str, int]:
    """Parse a 2-column chrom.sizes file into {chrom: length}."""
    sizes: dict[str, int] = {}
    with _open_path(path) as fh:
        for line in fh:
            parts = line.decode().strip().split()
            if len(parts) >= 2:
                sizes[parts[0]] = int(parts[1])
    return sizes


def _read_sequences_bed(path: str) -> pd.DataFrame:
    """Read the Borzoi sequences.bed (target-window coordinates, 3+1 columns)."""
    with _open_path(path) as fh:
        df = pd.read_csv(
            fh, sep="\t", header=None, usecols=[0, 1, 2, 3], names=["chrom", "tgt_start", "tgt_end", "split"]
        )
    return df


def compute_padding(
    tgt_start: int,
    tgt_end: int,
    chrom_len: int,
    input_length: int = BORZOI_INPUT_LENGTH,
    target_offset: int = BORZOI_TARGET_OFFSET,
) -> tuple[int, int]:
    """Compute (left_pad, right_pad) for one Borzoi window.

    The input window is [tgt_start - target_offset, tgt_end + target_offset).
    Padding occurs where this extends before 0 or beyond chrom_len.

    Returns:
        (left_pad, right_pad) in bp.  Both are >= 0.
    """
    inp_start = tgt_start - target_offset
    inp_end = tgt_end + target_offset
    assert inp_end - inp_start == input_length, (
        f"Geometry error: inp_end-inp_start={inp_end - inp_start} != {input_length}"
    )
    left_pad = max(0, -inp_start)
    right_pad = max(0, inp_end - chrom_len)
    return left_pad, right_pad


def build_padding_table(
    sequences_bed: pd.DataFrame,
    chrom_sizes: dict[str, int],
) -> pd.DataFrame:
    """Compute left_pad / right_pad for every Borzoi window.

    The zarr coords parquet stores the TARGET window [tgt_start, tgt_end) as its
    ``start``/``end`` columns (length = BORZOI_TARGET_LENGTH = 196,608 bp).  The
    padding applies to the 524,288 bp INPUT window centered on the same point.

    Args:
        sequences_bed: DataFrame with columns [chrom, tgt_start, tgt_end, split].
        chrom_sizes: Chromosome lengths.

    Returns:
        DataFrame with columns [chrom, tgt_start, tgt_end, split, left_pad, right_pad].
        ``tgt_start``/``tgt_end`` match the ``start``/``end`` columns in the zarr parquet.
    """
    rows = []
    missing_chroms: set[str] = set()
    for _, row in sequences_bed.iterrows():
        chrom = row["chrom"]
        tgt_start = int(row["tgt_start"])
        tgt_end = int(row["tgt_end"])
        split = row["split"]

        chrom_len = chrom_sizes.get(chrom)
        if chrom_len is None:
            if chrom not in missing_chroms:
                logger.warning(f"Chromosome {chrom!r} not found in chrom sizes; skipping")
                missing_chroms.add(chrom)
            continue

        left_pad, right_pad = compute_padding(tgt_start, tgt_end, chrom_len)

        rows.append(
            {
                "chrom": chrom,
                "tgt_start": tgt_start,
                "tgt_end": tgt_end,
                "split": split,
                "left_pad": left_pad,
                "right_pad": right_pad,
            }
        )

    return pd.DataFrame(rows)


def repair_coords_parquet(
    parquet_path: str,
    padding_table: pd.DataFrame,
    apply: bool,
) -> tuple[int, int]:
    """Update padding and target-invalidity columns in the human coords parquet.

    Args:
        parquet_path: GCS or local path to the parquet file.
        padding_table: Output of build_padding_table().
        apply: If False, only report; do not write.

    Returns:
        (n_updated, n_total) window counts.
    """
    with _open_path(parquet_path) as fh:
        coords = pd.read_parquet(fh)

    n_total = len(coords)
    logger.info(f"Loaded coords parquet: {n_total} rows, columns: {list(coords.columns)}")

    # Build lookup: (chrom, tgt_start, tgt_end) → (left_pad, right_pad).
    # The zarr coords parquet stores the TARGET window in its start/end columns.
    lookup: dict[tuple[str, int, int], tuple[int, int]] = {}
    for _, row in padding_table.iterrows():
        key = (row["chrom"], int(row["tgt_start"]), int(row["tgt_end"]))
        lookup[key] = (int(row["left_pad"]), int(row["right_pad"]))

    n_updated = 0
    new_left = coords["left_pad"].copy() if "left_pad" in coords.columns else pd.Series(0, index=coords.index)
    new_right = coords["right_pad"].copy() if "right_pad" in coords.columns else pd.Series(0, index=coords.index)

    for idx, row in coords.iterrows():
        key = (row["chrom"], int(row["start"]), int(row["end"]))
        if key in lookup:
            lp, rp = lookup[key]
            old_lp = int(new_left.iloc[idx]) if "left_pad" in coords.columns else 0
            old_rp = int(new_right.iloc[idx]) if "right_pad" in coords.columns else 0
            if old_lp != lp or old_rp != rp:
                new_left.iloc[idx] = lp
                new_right.iloc[idx] = rp
                n_updated += 1

    logger.info(f"Windows needing parquet update: {n_updated}/{n_total}")

    if apply:
        coords["left_pad"] = new_left.astype(np.int32)
        coords["right_pad"] = new_right.astype(np.int32)
        target_left_pad = (new_left - BORZOI_TARGET_OFFSET).clip(lower=0)
        target_right_pad = (new_right - BORZOI_TARGET_OFFSET).clip(lower=0)
        coords["tgt_n_left_invalid"] = ((target_left_pad + BORZOI_BIN_SIZE - 1) // BORZOI_BIN_SIZE).astype(np.int32)
        coords["tgt_n_right_invalid"] = ((target_right_pad + BORZOI_BIN_SIZE - 1) // BORZOI_BIN_SIZE).astype(np.int32)
        _write_parquet(parquet_path, coords)
        logger.info(f"Written updated parquet to {parquet_path}")
    else:
        logger.info("[DRY-RUN] Parquet not written.")

    return n_updated, n_total


def _write_parquet(path: str, df: pd.DataFrame) -> None:
    """Write a DataFrame to parquet (GCS or local)."""
    if path.startswith("gs://"):
        import gcsfs  # type: ignore[import]

        fs = gcsfs.GCSFileSystem()
        with fs.open(path, "wb") as fh:
            df.to_parquet(fh, index=False)
    else:
        df.to_parquet(path, index=False)


def repair_seq_encoding(
    zarr_path: str,
    padding_table: pd.DataFrame,
    coords: pd.DataFrame,
    apply: bool,
    batch_size: int = 16,
) -> tuple[int, int]:
    """Re-encode padding positions in seq from N_INDEX(4) to PADDING_INDEX(-1).

    Reads each affected row from the zarr seq array, replaces the leading
    left_pad and trailing right_pad positions, and writes back.

    Args:
        zarr_path: GCS or local path to the zarr root.
        padding_table: Output of build_padding_table().
        coords: Coords parquet DataFrame (after repair_coords_parquet).
        apply: If False, only sample-check and report.
        batch_size: Number of rows to patch per zarr write (reduce for GCS).

    Returns:
        (n_seq_patched, n_seq_affected) counts.
    """
    import zarr  # type: ignore[import]

    store = zarr.storage.FsspecStore.from_url(zarr_path) if zarr_path.startswith("gs://") else zarr_path
    root = zarr.open_group(store, mode="r+" if apply else "r")
    seq_arr = root["human"]["seq"]

    # Build lookup: (chrom, tgt_start, tgt_end) → zarr row index.
    # The zarr parquet stores the TARGET window in its start/end columns.
    coord_lookup: dict[tuple[str, int, int], int] = {
        (str(row["chrom"]), int(row["start"]), int(row["end"])): int(idx) for idx, row in coords.iterrows()
    }

    affected_rows: list[tuple[int, int, int]] = []  # (zarr_idx, left_pad, right_pad)
    for _, row in padding_table.iterrows():
        lp, rp = int(row["left_pad"]), int(row["right_pad"])
        if lp == 0 and rp == 0:
            continue
        key = (str(row["chrom"]), int(row["tgt_start"]), int(row["tgt_end"]))
        zarr_idx = coord_lookup.get(key)
        if zarr_idx is None:
            logger.warning(f"No zarr row for key {key}; skipping")
            continue
        affected_rows.append((zarr_idx, lp, rp))

    n_affected = len(affected_rows)
    n_patched = 0
    logger.info(f"Seq rows needing encoding fix: {n_affected}")

    if not apply:
        # Verify a sample of rows to confirm the issue exists
        for zarr_idx, lp, _rp in affected_rows[:5]:
            seq = seq_arr[zarr_idx]
            n4_left = int((seq[:lp] == N_INDEX).sum())
            n_pad_left = int((seq[:lp] == PADDING_INDEX).sum())
            logger.info(
                f"  Row {zarr_idx}: left_pad={lp} → N_INDEX(4) count={n4_left}, PADDING_INDEX(-1) count={n_pad_left}"
            )
        logger.info("[DRY-RUN] Seq array not modified.")
        return 0, n_affected

    # Apply: patch in batches
    for start_i in range(0, n_affected, batch_size):
        batch = affected_rows[start_i : start_i + batch_size]
        for zarr_idx, lp, rp in batch:
            seq = seq_arr[zarr_idx].copy()
            if lp > 0:
                # Replace N_INDEX in left padding positions with PADDING_INDEX
                mask_left = seq[:lp] == N_INDEX
                seq[:lp][mask_left] = PADDING_INDEX
            if rp > 0:
                # Replace N_INDEX in right padding positions with PADDING_INDEX
                mask_right = seq[-rp:] == N_INDEX
                seq[-rp:][mask_right] = PADDING_INDEX
            seq_arr[zarr_idx] = seq
            n_patched += 1

        logger.info(f"Patched {min(start_i + batch_size, n_affected)}/{n_affected} seq rows")

    return n_patched, n_affected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zarr", required=True, help="Path/GCS URI to dataset.zarr")
    parser.add_argument("--tables", required=True, help="Path/GCS URI to tables/ directory")
    parser.add_argument("--sequences-bed", required=True, help="Path/GCS URI to hg38/sequences.bed")
    parser.add_argument("--chrom-sizes", required=True, help="Path/GCS URI to hg38/hg38.chrom.sizes")
    parser.add_argument("--apply", action="store_true", default=False, help="Write changes (default: dry-run only)")
    parser.add_argument("--batch-size", type=int, default=16, help="Zarr write batch size (default: 16)")
    args = parser.parse_args()

    action = "APPLY" if args.apply else "DRY-RUN"
    logger.info(f"=== Borzoi human zarr repair [{action}] ===")
    logger.info(f"zarr: {args.zarr}")
    logger.info(f"tables: {args.tables}")

    logger.info("Reading chromosome sizes...")
    chrom_sizes = _read_chrom_sizes(args.chrom_sizes)
    logger.info(f"  {len(chrom_sizes)} chromosomes loaded")

    logger.info("Reading sequences.bed (target window coordinates)...")
    sequences_bed = _read_sequences_bed(args.sequences_bed)
    logger.info(f"  {len(sequences_bed)} windows")

    logger.info("Computing per-window padding...")
    padding_table = build_padding_table(sequences_bed, chrom_sizes)
    n_padded = ((padding_table["left_pad"] > 0) | (padding_table["right_pad"] > 0)).sum()
    logger.info(f"  {n_padded}/{len(padding_table)} windows have non-zero padding")
    logger.info(f"  max left_pad={padding_table['left_pad'].max()}, max right_pad={padding_table['right_pad'].max()}")

    parquet_path = f"{args.tables.rstrip('/')}/human_coords.parquet"
    logger.info(f"Repairing coords parquet: {parquet_path}")
    n_updated, n_total = repair_coords_parquet(parquet_path, padding_table, apply=args.apply)
    logger.info(f"  Updated {n_updated}/{n_total} rows")

    # Re-read coords for the seq repair step (needed to map (chrom, start, end) → row index)
    with _open_path(parquet_path) as fh:
        coords = pd.read_parquet(fh)

    logger.info("Repairing seq encoding (N_INDEX → PADDING_INDEX at padding positions)...")
    n_patched, n_affected = repair_seq_encoding(
        zarr_path=args.zarr,
        padding_table=padding_table,
        coords=coords,
        apply=args.apply,
        batch_size=args.batch_size,
    )
    if args.apply:
        logger.info(f"  Patched {n_patched}/{n_affected} seq rows")
    else:
        logger.info(f"  Would patch {n_affected} seq rows (dry-run)")

    logger.info(f"=== Repair complete [{action}] ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
