"""Validate a TFRecord->zarr conversion by comparing the zarr against the source TFRecords.

Samples records (the first shard of each split/fold, which needs no per-shard-count assumption)
and, for each, checks the converted zarr against the source record:

* target: exact-match fraction, max abs diff, Pearson r, and sum ratio (zarr vs TFRecord);
* sequence: fraction of bases matching (Enformer: the central stored window vs the record
  one-hot; Borzoi: the full integer sequence).

Writes a JSON summary and PNG figures (coverage overlays for selected regions/tracks, and a
per-track total-signal scatter) so the fidelity is visible, not just asserted.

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

from regrex.data.tfr_to_zarr import (
    SOURCE_SPECS,
    _iter_examples,
    _list_shards,
    _ordered_split_labels,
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
    tables: str,
    species: str,
    input_length: int,
    bin_size: int,
    genome_index: int | None,
    n_per_split: int,
    out_dir: Path,
) -> dict:
    spec = SOURCE_SPECS[source]
    g = zarr.open_group(zarr_root, mode="r")[species]
    seq_arr, tgt_arr = g["seq"], g["target"]
    n_records, target_bins, num_targets = tgt_arr.shape
    stats = pd.read_json(rjoin(species_dir, "statistics.json"), typ="series").to_dict()
    tfr_seq_length = int(stats["seq_length"])  # 131072 (Enformer) / 524288 (Borzoi)

    coords = pd.read_parquet(rjoin(tables, f"{species}_coords.parquet"))
    base = _split_base_offsets(coords)
    tfr_dir = rjoin(species_dir, "tfrecords")

    samples = []
    for label, off in base.items():
        shard0 = _list_shards(tfr_dir, label, genome_index)[0]
        for j, (seq_raw, tgt_raw) in enumerate(_iter_examples([shard0])):
            if j >= n_per_split:
                break
            zi = off + j
            z_tgt = np.asarray(tgt_arr[zi]).astype(np.float32)  # (T, F)
            s_tgt = decode_target(tgt_raw, target_bins, num_targets).astype(np.float32)

            z_seq = np.asarray(seq_arr[zi])  # int8 (input_length,)
            s_idx = decode_sequence(seq_raw, spec.seq_encoding, tfr_seq_length)
            if source == "borzoi":
                z_central = z_seq
            else:
                offb = (input_length - tfr_seq_length) // 2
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
            samples.append(
                {
                    "fold": label,
                    "zarr_idx": int(zi),
                    "id": str(coords.iloc[zi]["id"]),
                    "seq_match_frac": seq_match,
                    "target_exact_frac": float((z_tgt == s_tgt).mean()),
                    "target_max_abs_diff": float(diff.max()),
                    "target_pearson_r": float(r),
                    "target_sum_ratio": float(z_tgt.sum() / s_tgt.sum()) if s_tgt.sum() > 0 else 1.0,
                }
            )
    logger.info(f"[{species}] validated {len(samples)} records across {len(base)} folds")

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

    df = pd.DataFrame(samples)
    report = {
        "species": species,
        "source": source,
        "zarr_root": zarr_root,
        "n_records_total": int(n_records),
        "target_shape": [int(x) for x in tgt_arr.shape],
        "n_sampled": len(samples),
        "aggregate": {
            "seq_match_frac_min": float(df["seq_match_frac"].min()),
            "target_exact_frac_min": float(df["target_exact_frac"].min()),
            "target_max_abs_diff_max": float(df["target_max_abs_diff"].max()),
            "target_pearson_r_min": float(df["target_pearson_r"].min()),
            "target_sum_ratio_range": [float(df["target_sum_ratio"].min()), float(df["target_sum_ratio"].max())],
        },
        "samples": samples,
    }
    (out_dir / f"{species}_report.json").write_text(json.dumps(report, indent=2))
    logger.info(f"[{species}] aggregate: {report['aggregate']}")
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
    p.add_argument("--tables", required=True)
    p.add_argument("--species", required=True)
    p.add_argument("--input-length", type=int, required=True)
    p.add_argument("--bin-size", type=int, required=True)
    p.add_argument("--genome-index", type=int, default=None)
    p.add_argument("--n-per-split", type=int, default=6)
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
    )


if __name__ == "__main__":
    main()
