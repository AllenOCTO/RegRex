"""CREsted-style normalization for scalar peak targets stored in zarr."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import numpy as np
import zarr

from regrex.data.specificity import compute_gini
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

PEAK_NORMALIZATION_ATTR = "peak_normalization"

__all__ = [
    "PEAK_NORMALIZATION_ATTR",
    "compute_peak_normalization_weights",
    "get_peak_normalization_metadata",
    "normalize_peaks",
    "peak_normalization_fingerprint",
    "plot_normalization_weights",
]


def get_peak_normalization_metadata(target_array: zarr.Array) -> dict | None:
    """Return peak-normalization metadata stored on a target array."""
    metadata = target_array.attrs.get(PEAK_NORMALIZATION_ATTR)
    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        msg = f"Malformed target attribute '{PEAK_NORMALIZATION_ATTR}': expected a mapping"
        logger.error(msg)
        raise ValueError(msg)
    return dict(metadata)


def _metadata_fingerprint(metadata: dict) -> str:
    payload = {key: value for key, value in metadata.items() if key != "fingerprint"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def peak_normalization_fingerprint(target_array: zarr.Array) -> str | None:
    """Return a stable fingerprint of target normalization, or ``None`` when raw."""
    metadata = get_peak_normalization_metadata(target_array)
    if metadata is None:
        return None
    fingerprint = metadata.get("fingerprint")
    if fingerprint is not None:
        return str(fingerprint)
    return _metadata_fingerprint(metadata)


def _open_scalar_target(
    zarr_root: Path | str,
    species: str,
    *,
    mode: Literal["r", "a"],
) -> tuple[zarr.Group, zarr.Array, list[str]]:
    zarr_path = Path(zarr_root)
    if not zarr_path.exists():
        msg = f"zarr_root does not exist: {zarr_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    root = zarr.open_group(str(zarr_path), mode=mode)
    if species not in root:
        msg = f"Species group '{species}' not found in {zarr_path}"
        logger.error(msg)
        raise KeyError(msg)

    group = cast(zarr.Group, root[species])
    if "target" not in group:
        msg = f"[{species}] zarr group does not contain a 'target' array"
        logger.error(msg)
        raise ValueError(msg)

    target_array = cast(zarr.Array, group["target"])
    if target_array.ndim != 3 or target_array.shape[1] != 1:
        msg = f"[{species}] normalize_peaks requires scalar targets with shape (N, 1, C); got {target_array.shape}"
        logger.error(msg)
        raise ValueError(msg)
    if target_array.shape[0] == 0 or target_array.shape[2] == 0:
        msg = f"[{species}] target array must contain at least one region and one track"
        logger.error(msg)
        raise ValueError(msg)
    if not np.issubdtype(target_array.dtype, np.floating):
        msg = f"[{species}] normalize_peaks requires continuous floating-point targets; got {target_array.dtype}"
        logger.error(msg)
        raise TypeError(msg)

    raw_names = group.attrs.get("celltype_names", target_array.attrs.get("celltype_names"))
    if raw_names is None:
        track_names = [f"track_{index}" for index in range(target_array.shape[2])]
    elif not isinstance(raw_names, list):
        msg = f"[{species}] celltype_names metadata must be a list"
        logger.error(msg)
        raise ValueError(msg)
    else:
        track_names = [str(name) for name in raw_names]
    if len(track_names) != target_array.shape[2]:
        msg = f"[{species}] found {len(track_names)} celltype_names for {target_array.shape[2]} target tracks"
        logger.error(msg)
        raise ValueError(msg)

    return group, target_array, track_names


def _validate_parameters(
    peak_threshold: float,
    gini_std_threshold: float,
    top_k_percent: float,
    chunk_size: int,
) -> None:
    if not np.isfinite(peak_threshold) or peak_threshold < 0:
        msg = f"peak_threshold must be finite and >= 0, got {peak_threshold}"
        logger.error(msg)
        raise ValueError(msg)
    if not np.isfinite(gini_std_threshold) or gini_std_threshold < 0:
        msg = f"gini_std_threshold must be finite and >= 0, got {gini_std_threshold}"
        logger.error(msg)
        raise ValueError(msg)
    if not np.isfinite(top_k_percent) or not 0 < top_k_percent <= 1:
        msg = f"top_k_percent must be in (0, 1], got {top_k_percent}"
        logger.error(msg)
        raise ValueError(msg)
    if chunk_size < 1:
        msg = f"chunk_size must be >= 1, got {chunk_size}"
        logger.error(msg)
        raise ValueError(msg)


def _retain_top_candidates(
    current_values: np.ndarray,
    current_rows: np.ndarray,
    new_values: np.ndarray,
    new_rows: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.concatenate((current_values, new_values))
    rows = np.concatenate((current_rows, new_rows))
    order = np.lexsort((rows, -values))[:top_k]
    return values[order], rows[order]


def _compute_weights(
    target_array: zarr.Array,
    track_names: list[str],
    *,
    species: str,
    peak_threshold: float,
    gini_std_threshold: float,
    top_k_percent: float,
    chunk_size: int,
) -> dict:
    n_regions, _, n_tracks = target_array.shape
    gini_scores = np.empty(n_regions, dtype=np.float32)
    eligible_counts = np.zeros(n_tracks, dtype=np.int64)
    track_max_abs = np.zeros(n_tracks, dtype=np.float64)

    for start in range(0, n_regions, chunk_size):
        end = min(start + chunk_size, n_regions)
        matrix = np.asarray(target_array[start:end, 0, :])
        if not np.isfinite(matrix).all():
            msg = f"[{species}] target contains non-finite values in rows {start}:{end}"
            logger.error(msg)
            raise ValueError(msg)
        gini_scores[start:end] = compute_gini(np.clip(matrix, a_min=0.0, a_max=None))
        eligible_counts += np.sum(matrix > peak_threshold, axis=0, dtype=np.int64)
        track_max_abs = np.maximum(track_max_abs, np.max(np.abs(matrix), axis=0))

    gini_mean = float(gini_scores.mean())
    gini_std = float(gini_scores.std())
    gini_threshold = gini_mean - gini_std_threshold * gini_std
    top_counts = np.floor(eligible_counts * top_k_percent).astype(np.int64)

    invalid_top = np.flatnonzero(top_counts < 1)
    if invalid_top.size:
        names = [track_names[index] for index in invalid_top]
        msg = (
            f"[{species}] top_k_percent={top_k_percent} selects no peaks for tracks {names}; "
            "increase top_k_percent or lower peak_threshold"
        )
        logger.error(msg)
        raise ValueError(msg)

    top_values = [np.empty(0, dtype=np.float64) for _ in range(n_tracks)]
    top_rows = [np.empty(0, dtype=np.int64) for _ in range(n_tracks)]
    for start in range(0, n_regions, chunk_size):
        end = min(start + chunk_size, n_regions)
        matrix = np.asarray(target_array[start:end, 0, :], dtype=np.float64)
        for track_index in range(n_tracks):
            local_rows = np.flatnonzero(matrix[:, track_index] > peak_threshold)
            if local_rows.size == 0:
                continue
            values = matrix[local_rows, track_index]
            rows = local_rows.astype(np.int64, copy=False) + start
            top_values[track_index], top_rows[track_index] = _retain_top_candidates(
                top_values[track_index],
                top_rows[track_index],
                values,
                rows,
                int(top_counts[track_index]),
            )

    top_peak_means = np.empty(n_tracks, dtype=np.float64)
    broad_top_counts = np.empty(n_tracks, dtype=np.int64)
    for track_index in range(n_tracks):
        broad_mask = gini_scores[top_rows[track_index]] < gini_threshold
        broad_top_counts[track_index] = int(broad_mask.sum())
        if broad_top_counts[track_index] == 0:
            msg = (
                f"[{species}] no low-Gini top peaks remain for track '{track_names[track_index]}'; "
                "decrease gini_std_threshold or increase top_k_percent"
            )
            logger.error(msg)
            raise ValueError(msg)
        top_peak_means[track_index] = float(top_values[track_index][broad_mask].mean())

    if not np.isfinite(top_peak_means).all() or np.any(top_peak_means <= 0):
        msg = f"[{species}] normalization reference means must be finite and positive: {top_peak_means.tolist()}"
        logger.error(msg)
        raise ValueError(msg)

    weights = top_peak_means.max() / top_peak_means
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        msg = f"[{species}] computed invalid normalization weights: {weights.tolist()}"
        logger.error(msg)
        raise ValueError(msg)

    dtype_max = np.finfo(target_array.dtype).max
    if np.any(track_max_abs * weights > dtype_max):
        msg = f"[{species}] normalized values would overflow target dtype {target_array.dtype}"
        logger.error(msg)
        raise OverflowError(msg)

    return {
        "species": species,
        "n_regions": int(n_regions),
        "n_tracks": int(n_tracks),
        "celltype_names": track_names,
        "peak_threshold": float(peak_threshold),
        "gini_std_threshold": float(gini_std_threshold),
        "top_k_percent": float(top_k_percent),
        "chunk_size": int(chunk_size),
        "gini_mean": gini_mean,
        "gini_std": gini_std,
        "gini_threshold": gini_threshold,
        "eligible_peak_counts": eligible_counts.tolist(),
        "top_peak_counts": top_counts.tolist(),
        "broad_top_peak_counts": broad_top_counts.tolist(),
        "top_peak_means": top_peak_means.tolist(),
        "weights": weights.tolist(),
    }


def compute_peak_normalization_weights(
    zarr_root: Path | str,
    species: str,
    peak_threshold: float = 0.0,
    gini_std_threshold: float = 1.0,
    top_k_percent: float = 0.01,
    chunk_size: int = 8192,
) -> dict:
    """Compute CREsted-style per-track weights without modifying target values.

    Args:
        zarr_root: Path to the zarr root.
        species: Species group containing ``target`` with shape ``(N, 1, C)``.
        peak_threshold: Minimum target value considered a peak.
        gini_std_threshold: Standard deviations below mean Gini used to select
            broadly active peaks.
        top_k_percent: Fraction of each track's peaks considered for scaling.
        chunk_size: Number of regions read per block.

    Returns:
        JSON-serializable normalization statistics and weights.
    """
    _validate_parameters(peak_threshold, gini_std_threshold, top_k_percent, chunk_size)
    _, target_array, track_names = _open_scalar_target(zarr_root, species, mode="r")
    existing = get_peak_normalization_metadata(target_array)
    if existing is not None:
        msg = f"[{species}] target already has '{PEAK_NORMALIZATION_ATTR}' metadata"
        logger.error(msg)
        raise ValueError(msg)
    return _compute_weights(
        target_array,
        track_names,
        species=species,
        peak_threshold=peak_threshold,
        gini_std_threshold=gini_std_threshold,
        top_k_percent=top_k_percent,
        chunk_size=chunk_size,
    )


def normalize_peaks(
    zarr_root: Path | str,
    species: str,
    peak_threshold: float = 0.0,
    gini_std_threshold: float = 1.0,
    top_k_percent: float = 0.01,
    chunk_size: int = 8192,
) -> dict:
    """Normalize scalar zarr targets in place using CREsted-style weights.

    All weights and output-range checks are completed before target values are
    changed. The target records an ``in_progress`` marker before chunked writes
    and complete provenance afterward; any existing marker prevents reapplication.

    Args:
        zarr_root: Path to the zarr root.
        species: Species group containing ``target`` with shape ``(N, 1, C)``.
        peak_threshold: Minimum target value considered a peak.
        gini_std_threshold: Standard deviations below mean Gini used to select
            broadly active peaks.
        top_k_percent: Fraction of each track's peaks considered for scaling.
        chunk_size: Number of regions read and written per block.

    Returns:
        Normalization provenance stored on the target array.

    References:
        Kempynck, N., De Winter, S., Blaauw, C.H. *et al.* CREsted: modeling
        genomic and synthetic cell-type-specific enhancers across tissues and
        species. *Nat Methods* **23**, 946–959 (2026).
        https://doi.org/10.1038/s41592-026-03057-2
    """
    _validate_parameters(peak_threshold, gini_std_threshold, top_k_percent, chunk_size)
    _, target_array, track_names = _open_scalar_target(zarr_root, species, mode="a")
    existing = get_peak_normalization_metadata(target_array)
    if existing is not None:
        status = existing.get("status", "unknown")
        msg = f"[{species}] target normalization already exists with status='{status}'; rebuild the zarr to rerun"
        logger.error(msg)
        raise ValueError(msg)

    metadata = _compute_weights(
        target_array,
        track_names,
        species=species,
        peak_threshold=peak_threshold,
        gini_std_threshold=gini_std_threshold,
        top_k_percent=top_k_percent,
        chunk_size=chunk_size,
    )
    weights = np.asarray(metadata["weights"], dtype=np.float64).reshape(1, 1, -1)

    in_progress = dict(metadata)
    in_progress["status"] = "in_progress"
    target_array.attrs[PEAK_NORMALIZATION_ATTR] = in_progress

    n_regions = target_array.shape[0]
    for start in range(0, n_regions, chunk_size):
        end = min(start + chunk_size, n_regions)
        chunk = np.asarray(target_array[start:end], dtype=np.float64)
        target_array[start:end] = (chunk * weights).astype(target_array.dtype, copy=False)

    import regrex

    metadata["status"] = "complete"
    metadata["completed_at"] = datetime.now(UTC).isoformat()
    metadata["regrex_version"] = regrex.__version__
    metadata["fingerprint"] = _metadata_fingerprint(metadata)
    target_array.attrs[PEAK_NORMALIZATION_ATTR] = metadata
    logger.info(f"[{species}] normalized {n_regions:,} regions across {len(track_names)} tracks")
    return metadata


def plot_normalization_weights(
    zarr_root: Path | str,
    species: str,
    output_path: Path | str,
    *,
    dpi: int = 300,
) -> Path:
    """Plot per-track normalization weights stored on a zarr target.

    Args:
        zarr_root: Path to the normalized zarr root.
        species: Species group containing the normalized target.
        output_path: Destination image path.
        dpi: Output resolution.

    Returns:
        Path to the saved image.
    """
    if dpi < 1:
        msg = f"dpi must be >= 1, got {dpi}"
        logger.error(msg)
        raise ValueError(msg)

    _, target_array, track_names = _open_scalar_target(zarr_root, species, mode="r")
    metadata = get_peak_normalization_metadata(target_array)
    if metadata is None:
        msg = f"[{species}] target has not been peak-normalized"
        logger.error(msg)
        raise ValueError(msg)
    if metadata.get("status") != "complete":
        msg = f"[{species}] target normalization status is '{metadata.get('status', 'unknown')}', not 'complete'"
        logger.error(msg)
        raise ValueError(msg)

    weights = np.asarray(metadata.get("weights"), dtype=np.float64)
    metadata_names = [str(name) for name in metadata.get("celltype_names", track_names)]
    if weights.ndim != 1 or weights.size != len(metadata_names) or not np.isfinite(weights).all():
        msg = f"[{species}] stored normalization weights or celltype_names are malformed"
        logger.error(msg)
        raise ValueError(msg)

    import os

    import matplotlib

    matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    positions = np.arange(weights.size)
    fig_width = max(8.0, 0.55 * weights.size + 2.0)
    fig, ax = plt.subplots(figsize=(fig_width, 4.8))
    ax.bar(positions, weights, color="#287271", edgecolor="#153f3e", linewidth=0.6)
    ax.axhline(1.0, color="#b23a48", linestyle="--", linewidth=1.2, label="No scaling")
    ax.set_xticks(positions)
    ax.set_xticklabels(metadata_names, rotation=45, ha="right")
    ax.set_ylabel("Scaling factor")
    ax.set_xlabel("Cell type")
    ax.set_title(f"{species} peak-normalization weights")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"[{species}] wrote normalization-weight plot: {output_path}")
    return output_path
