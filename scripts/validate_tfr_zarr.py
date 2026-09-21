"""Validate a TFRecord->zarr conversion by comparing the zarr against the source TFRecords.

For each checked record, compares the converted zarr against the source record:

* target: exact-match fraction, max abs diff, Pearson r, and sum ratio (zarr vs TFRecord);
* sequence: fraction of bases matching (Enformer: the central stored window vs the record
  one-hot; Borzoi: the full integer sequence).

By default this is **sampled** (`--n-per-split` records from the first, middle, and last shard of
every split/fold — records/shard is constant, so record (shard i, j) maps to zarr index
base + i*rps + j). Pass `--exhaustive` to compare *every* source record and verify every
shard/offset/count (slow; reads the full dataset). The report records how many shards and records
were checked so the fidelity claim is scoped to what was actually verified.

Writes a JSON summary and PNG figures (coverage overlays + per-track scatter) so the fidelity is
visible, not just asserted.

Usage:
    CUDA_VISIBLE_DEVICES="" uv run python scripts/validate_tfr_zarr.py \
        --source enformer --species-dir /scratch/kasia/basenji_barnyard/data/human \
        --zarr-root gs://.../dataset.zarr --tables gs://.../tables --species human \
        --input-length 196608 --bin-size 128 --genome-index 0 --out-dir /tmp/val_enformer
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # read TFRecords on CPU; jobs may hold the GPU

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import zarr
from scipy.stats import pearsonr

from regrex.data.table_access import load_table
from regrex.data.tfr_to_zarr import (
    SOURCE_SPECS,
    _iter_examples,
    _list_shards,
    _ordered_split_labels,
    _records_per_shard,
    decode_sequence,
    decode_target,
)
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import rjoin

logger = setup_logger("validate_tfr_zarr")


def _split_base_offsets(coords: pd.DataFrame) -> dict[str, int]:
    """Cumulative zarr offset where each fold's records start (fold appearance order)."""
    offsets, running = {}, 0
    for label in _ordered_split_labels(coords["fold"]):
        offsets[label] = running
        running += int((coords["fold"] == label).sum())
    return offsets


def validate(
    source: str,
    species_dir: str,
    zarr_root: str,
    tables: str | None,
    species: str,
    input_length: int,
    bin_size: int,
    genome_index: int | None,
    n_per_split: int,
    out_dir: Path,
    exhaustive: bool = False,
) -> dict:
    spec = SOURCE_SPECS[source]
    g = zarr.open_group(zarr_root, mode="r")[species]
    seq_arr, tgt_arr = g["seq"], g["target"]
    n_records, target_bins, num_targets = tgt_arr.shape
    stats = pd.read_json(rjoin(species_dir, "statistics.json"), typ="series").to_dict()
    tfr_seq_length = int(stats["seq_length"])  # 131072 (Enformer) / 524288 (Borzoi)
    shift_pad = int(seq_arr.attrs.get("shift_pad", 0))
    stored_width = input_length + 2 * shift_pad
    if seq_arr.shape[1] != stored_width:
        msg = f"seq width {seq_arr.shape[1]} != input_length {input_length} + 2*shift_pad {shift_pad}"
        logger.error(msg)
        raise ValueError(msg)

    coords = load_table(zarr_root, species, "coords", tables_dir_override=tables)
    base = _split_base_offsets(coords)
    tfr_dir = rjoin(species_dir, "tfrecords")
    # Records/shard is constant (last shard partial), so a source record at (shard i, record j)
    # maps to global zarr index base + i*rps + j -- lets us check any shard, not just shard 0.
    rps = _records_per_shard(tfr_dir, next(iter(base)), genome_index)

    samples: list[dict] = []
    agg = {
        "seq_match_frac_min": 1.0,
        "target_exact_frac_min": 1.0,
        "target_max_abs_diff_max": 0.0,
        "target_pearson_r_min": 1.0,
        "target_sum_ratio_min": float("inf"),
        "target_sum_ratio_max": float("-inf"),
    }
    n_shards_total = n_shards_checked = n_records_checked = 0
    for label, off in base.items():
        shards = _list_shards(tfr_dir, label, genome_index)
        n_shards_total += len(shards)
        # exhaustive: every shard/record; sampled: first, middle, last shard of the fold.
        shard_idxs = range(len(shards)) if exhaustive else sorted({0, len(shards) // 2, len(shards) - 1})
        for i in shard_idxs:
            n_shards_checked += 1
            for j, (seq_raw, tgt_raw) in enumerate(_iter_examples([shards[i]])):
                if not exhaustive and j >= n_per_split:
                    break
                zi = off + i * rps + j
                n_records_checked += 1
                z_tgt = np.asarray(tgt_arr[zi]).astype(np.float32)  # (T, F)
                s_tgt = decode_target(tgt_raw, target_bins, num_targets).astype(np.float32)

                # Stored width is input_length + 2*shift_pad; the record's window sits centered
                # inside it, so skip the shift flank plus the input/record length difference.
                z_seq = np.asarray(seq_arr[zi])  # int8 (input_length + 2*shift_pad,)
                s_idx = decode_sequence(seq_raw, spec.seq_encoding, tfr_seq_length)
                offb = shift_pad + (input_length - tfr_seq_length) // 2
                z_central = z_seq[offb : offb + tfr_seq_length]
                seq_match = float((z_central == s_idx).mean())

                diff = np.abs(z_tgt - s_tgt)
                # float64 gives a stable correlation on identical arrays (float32 variance
                # accumulation underreports r ~0.9997 even when identical), but the two float64
                # copies cost ~16 bytes/elem -- avoid it for very large targets (e.g. Borzoi's
                # 6144x7611 ~= 750 MB/copy) and fall back to float32 there. exact-match / max-diff
                # remain the authoritative fidelity checks in either case.
                zf, sf = z_tgt.ravel(), s_tgt.ravel()
                if zf.size <= 8_000_000:
                    zf, sf = zf.astype(np.float64), sf.astype(np.float64)
                r = pearsonr(zf, sf)[0] if s_tgt.std() > 0 else 1.0
                rec = {
                    "fold": label,
                    "shard": int(i),
                    "zarr_idx": int(zi),
                    "id": str(coords.iloc[zi]["id"]),
                    "seq_match_frac": seq_match,
                    "target_exact_frac": float((z_tgt == s_tgt).mean()),
                    "target_max_abs_diff": float(diff.max()),
                    "target_pearson_r": float(r),
                    "target_sum_ratio": float(z_tgt.sum() / s_tgt.sum()) if s_tgt.sum() > 0 else 1.0,
                }
                # Running aggregate covers *every* checked record (both modes); the per-record
                # `samples` list is capped so an exhaustive report doesn't bloat to millions of rows.
                agg["seq_match_frac_min"] = min(agg["seq_match_frac_min"], rec["seq_match_frac"])
                agg["target_exact_frac_min"] = min(agg["target_exact_frac_min"], rec["target_exact_frac"])
                agg["target_max_abs_diff_max"] = max(agg["target_max_abs_diff_max"], rec["target_max_abs_diff"])
                agg["target_pearson_r_min"] = min(agg["target_pearson_r_min"], rec["target_pearson_r"])
                agg["target_sum_ratio_min"] = min(agg["target_sum_ratio_min"], rec["target_sum_ratio"])
                agg["target_sum_ratio_max"] = max(agg["target_sum_ratio_max"], rec["target_sum_ratio"])
                if len(samples) < 500:
                    samples.append(rec)
    mode = "exhaustive" if exhaustive else "sampled (first/middle/last shard of every split/fold)"
    logger.info(
        f"[{species}] {mode}: checked {n_records_checked} records across "
        f"{n_shards_checked}/{n_shards_total} shards, {len(base)} splits/folds"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_coverage_overlay(
        source,
        species,
        seq_arr,
        tgt_arr,
        species_dir,
        tfr_dir,
        genome_index,
        list(base.items())[0],
        tfr_seq_length,
        target_bins,
        num_targets,
        bin_size,
        spec,
        out_dir,
    )
    _plot_track_scatter(
        seq_arr, tgt_arr, tfr_dir, genome_index, list(base.items())[0], target_bins, num_targets, out_dir
    )

    report = {
        "species": species,
        "source": source,
        "zarr_root": zarr_root,
        "mode": mode,
        "n_records_total": int(n_records),
        "n_records_checked": n_records_checked,
        "n_shards_checked": n_shards_checked,
        "n_shards_total": n_shards_total,
        "n_splits_folds": len(base),
        "target_shape": [int(x) for x in tgt_arr.shape],
        "aggregate": {
            "seq_match_frac_min": agg["seq_match_frac_min"],
            "target_exact_frac_min": agg["target_exact_frac_min"],
            "target_max_abs_diff_max": agg["target_max_abs_diff_max"],
            "target_pearson_r_min": agg["target_pearson_r_min"],
            "target_sum_ratio_range": [agg["target_sum_ratio_min"], agg["target_sum_ratio_max"]],
        },
        "samples": samples,  # capped at 500 rows
    }
    (out_dir / f"{species}_report.json").write_text(json.dumps(report, indent=2))
    logger.info(f"[{species}] {mode}: {report['aggregate']}")
    return report


def _read_shard_record(tfr_dir, label, genome_index, j):
    shard0 = _list_shards(tfr_dir, label, genome_index)[0]
    for k, rec in enumerate(_iter_examples([shard0])):
        if k == j:
            return rec
    raise IndexError(j)


def _plot_coverage_overlay(
    source,
    species,
    seq_arr,
    tgt_arr,
    species_dir,
    tfr_dir,
    genome_index,
    first_split,
    tfr_seq_length,
    target_bins,
    num_targets,
    bin_size,
    spec,
    out_dir,
):
    """Overlay source vs zarr coverage over bins for the top-signal tracks of one region."""
    label, off = first_split
    seq_raw, tgt_raw = _read_shard_record(tfr_dir, label, genome_index, 0)
    s_tgt = decode_target(tgt_raw, target_bins, num_targets).astype(np.float32)  # (T, F)
    z_tgt = np.asarray(tgt_arr[off]).astype(np.float32)
    top_tracks = np.argsort(s_tgt.sum(0))[::-1][:3]  # tracks with most signal
    x = np.arange(target_bins) * bin_size / 1000.0  # kb along the target window

    fig, axes = plt.subplots(len(top_tracks), 1, figsize=(9, 2.1 * len(top_tracks)), sharex=True)
    names = tgt_arr.attrs.get("celltype_names", [f"t{i}" for i in range(num_targets)])
    for ax, ti in zip(np.atleast_1d(axes), top_tracks, strict=False):
        ax.fill_between(x, s_tgt[:, ti], color="#94a3b8", label="source TFRecord", step="mid")
        ax.plot(x, z_tgt[:, ti], color="#2563eb", lw=0.7, label="zarr", drawstyle="steps-mid")
        ax.set_ylabel(f"track {ti}\n{str(names[ti])[:22]}", fontsize=8)
        ax.legend(fontsize=7, loc="upper right")
    axes_flat = np.atleast_1d(axes)
    axes_flat[-1].set_xlabel("position in target window (kb)")
    axes_flat[0].set_title(
        f"{species}: source vs zarr coverage (region {off}) — curves overlap = identical", fontsize=9
    )
    fig.tight_layout()
    fig.savefig(out_dir / f"{species}_coverage_overlay.png", dpi=130)
    plt.close(fig)


def _plot_track_scatter(seq_arr, tgt_arr, tfr_dir, genome_index, first_split, target_bins, num_targets, out_dir):
    """Per-track total signal: source vs zarr for one region (should lie on y=x)."""
    label, off = first_split
    _, tgt_raw = _read_shard_record(tfr_dir, label, genome_index, 0)
    s_tgt = decode_target(tgt_raw, target_bins, num_targets).astype(np.float32)
    z_tgt = np.asarray(tgt_arr[off]).astype(np.float32)
    s_sum, z_sum = s_tgt.sum(0), z_tgt.sum(0)
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    lim = float(max(s_sum.max(), z_sum.max())) * 1.02
    ax.plot([0, lim], [0, lim], color="#ef4444", lw=1, ls="--", label="y = x")
    ax.scatter(s_sum, z_sum, s=4, alpha=0.4, color="#2563eb")
    ax.set_xlabel("source per-track total signal")
    ax.set_ylabel("zarr per-track total signal")
    ax.set_title(f"all {num_targets} tracks (region {off})", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "track_total_scatter.png", dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, choices=list(SOURCE_SPECS))
    p.add_argument("--species-dir", required=True)
    p.add_argument("--zarr-root", required=True)
    p.add_argument(
        "--tables",
        default=None,
        help="directory of legacy <species>_coords.parquet files; default: the dataset's own coords table",
    )
    p.add_argument("--species", required=True)
    p.add_argument("--input-length", type=int, required=True)
    p.add_argument("--bin-size", type=int, required=True)
    p.add_argument("--genome-index", type=int, default=None)
    p.add_argument("--n-per-split", type=int, default=6, help="records checked per sampled shard")
    p.add_argument(
        "--exhaustive",
        action="store_true",
        help="compare EVERY source record against the zarr (verifies all shards/offsets/counts); "
        "slow and reads the full dataset. Default is sampled: first/middle/last shard of every split/fold.",
    )
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()
    validate(
        a.source,
        a.species_dir,
        a.zarr_root,
        a.tables,
        a.species,
        a.input_length,
        a.bin_size,
        a.genome_index,
        a.n_per_split,
        a.out_dir,
        exhaustive=a.exhaustive,
    )


if __name__ == "__main__":
    main()
