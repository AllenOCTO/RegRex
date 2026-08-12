"""
Per-region specificity scoring for peak-regression fine-tuning.

Produces a per-region scalar (Gini or proportion) across cell types and a
boolean ``is_specific`` flag, stored as a sidecar parquet next to
``<species>_coords.parquet``. Downstream, :class:`~regrex.data.zarr_dataset.SingleSpecieDataset`
can filter its split indices to keep only rows flagged specific, enabling
two-stage training (pretrain on all peaks, then fine-tune on specific peaks).

Sidecar schema
--------------
Path: ``<tables_dir>/<species>_specificity.parquet``

Columns:
    id           str    Must match ``<species>/id[i]`` in the zarr.
    specificity  f32    Per-region scalar (e.g. max Gini across cell types).
    method       str    Constant across the file: "gini" or "proportion".
    is_specific  bool   Result of applying the configured rule + threshold.

Parquet key-value metadata carries provenance (method, rule, thresholds,
aggregator, zarr_root, and the RegRex version).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import zarr

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

__all__ = [
    "aggregate_target",
    "compute_gini",
    "compute_proportion",
    "apply_std_rule",
    "compute_specificity",
    "write_specificity_parquet",
    "load_specificity_mask",
]


# ---------------------------------------------------------------------------
# Aggregation across the bin (output_bins) axis
# ---------------------------------------------------------------------------


def aggregate_target(
    target: np.ndarray,
    aggregator: Literal["mean_all", "max"],
) -> np.ndarray:
    """Collapse a target array of shape ``(N, output_bins, C)`` to ``(N, C)``.

    Used before computing per-region specificity scores. When ``output_bins == 1`` this
    is a trivial squeeze regardless of the ``aggregator`` value.

    Args:
        target: Target array of shape ``(N, output_bins, C)``.
        aggregator: Reduction to apply across the ``output_bins`` axis:
            - ``"mean_all"``: average over all bins.
            - ``"max"``: max across bins.

    Returns:
        Array of shape ``(N, C)``.

    Raises:
        ValueError: If ``target`` is not 3D or the aggregator is unknown.
    """
    if target.ndim != 3:
        msg = f"aggregate_target expects (N, output_bins, C); got shape {target.shape}"
        logger.error(msg)
        raise ValueError(msg)

    if target.shape[1] == 1:
        return target[:, 0, :]

    match aggregator:
        case "mean_all":
            return target.mean(axis=1)
        case "max":
            return target.max(axis=1)
        case _:
            msg = f"Unknown aggregator '{aggregator}'. Use 'mean_all' or 'max'."
            logger.error(msg)
            raise ValueError(msg)


# ---------------------------------------------------------------------------
# Score functions
# ---------------------------------------------------------------------------


def _gini_1d(values: np.ndarray) -> float:
    """Gini coefficient of a 1D nonnegative array. Zero-vector maps to 0."""
    x = np.abs(values.astype(np.float64))
    n = x.size
    if n == 0 or x.sum() == 0:
        return 0.0
    x_sorted = np.sort(x)
    idx = np.arange(1, n + 1)
    num = 2.0 * np.sum((idx - (n + 1) / 2.0) * x_sorted)
    denom = n * x_sorted.sum()
    return float(abs(num / denom))


def compute_gini(matrix: np.ndarray) -> np.ndarray:
    """Per-row Gini across cell types.

    Args:
        matrix: ``(N, C)`` per-region-per-celltype values (nonnegative expected).

    Returns:
        ``(N,)`` array of per-region Gini scores.
    """
    if matrix.ndim != 2:
        msg = f"compute_gini expects (N, C); got shape {matrix.shape}"
        logger.error(msg)
        raise ValueError(msg)
    return np.array([_gini_1d(row) for row in matrix], dtype=np.float32)


def compute_proportion(matrix: np.ndarray) -> np.ndarray:
    """Per-row proportion = max / sum across cell types.

    Args:
        matrix: ``(N, C)`` per-region-per-celltype values (nonnegative expected).

    Returns:
        ``(N,)`` proportion scores in ``[0, 1]``. Zero-sum rows map to 0.
    """
    if matrix.ndim != 2:
        msg = f"compute_proportion expects (N, C); got shape {matrix.shape}"
        logger.error(msg)
        raise ValueError(msg)
    row_sum = matrix.sum(axis=1)
    row_max = matrix.max(axis=1)
    out = np.zeros_like(row_max, dtype=np.float32)
    nz = row_sum > 0
    out[nz] = (row_max[nz] / row_sum[nz]).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Rule application
# ---------------------------------------------------------------------------


def apply_std_rule(scores: np.ndarray, std_threshold: float) -> tuple[np.ndarray, dict]:
    """Flag rows whose score exceeds ``mean + std_threshold * std``.

    Applies to any per-region score (Gini, proportion, etc.).

    Args:
        scores: ``(N,)`` per-region scores.
        std_threshold: Number of standard deviations above the mean.

    Returns:
        Tuple of (boolean mask of shape ``(N,)``, stats dict for logging).
    """
    mean = float(scores.mean())
    std = float(scores.std())
    threshold = mean + std_threshold * std
    mask = scores > threshold
    stats = {
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "n_specific": int(mask.sum()),
        "n_total": int(scores.size),
    }
    return mask, stats


# ---------------------------------------------------------------------------
# Compute + write
# ---------------------------------------------------------------------------


def _score_matrix(matrix: np.ndarray, method: Literal["gini", "proportion"]) -> np.ndarray:
    """Dispatch a per-region score over an ``(N, C)`` matrix."""
    if method == "gini":
        return compute_gini(matrix)
    if method == "proportion":
        return compute_proportion(matrix)
    msg = f"Unknown method '{method}'. Use 'gini' or 'proportion'."
    logger.error(msg)
    raise ValueError(msg)


def compute_specificity(
    zarr_root: Path | str,
    species: str,
    method: Literal["gini", "proportion"] = "gini",
    rule: Literal["std"] = "std",
    std_threshold: float = 1.0,
    aggregator: Literal["mean_all", "max"] = "mean_all",
    chunk_size: int = 8192,
) -> tuple[pd.DataFrame, dict]:
    """Compute the specificity table for one species.

    Reads ``<zarr_root>/<species>/target`` and ``<zarr_root>/<species>/id`` and
    returns the sidecar dataframe alongside a metadata dict recording the
    exact parameters used (for provenance).

    The target array is streamed over the region (``N``) axis in ``chunk_size``
    blocks: only the aggregated ``(N, C)`` slice per chunk and the final
    ``(N,)`` scores are held in memory, never the full ``(N, output_bins, C)`` array. This
    keeps peak-height zarrs with millions of regions within RAM.

    Args:
        zarr_root: Path to the zarr root.
        species: Species group inside the zarr.
        method: Score to compute (``"gini"`` or ``"proportion"``).
        rule: Rule to derive ``is_specific`` from the score. Only ``"std"``
            (``mean + std_threshold * std``) is shipped in v1.
        std_threshold: Threshold in standard deviations above the mean.
        aggregator: Reduction across the ``output_bins`` axis when ``output_bins > 1``.
        chunk_size: Number of regions read per streaming block.

    Returns:
        Tuple of (dataframe with the sidecar schema, metadata dict).

    Raises:
        ValueError: If the zarr layout is not as expected, or the method/rule is
            unknown.
    """
    if rule != "std":
        msg = f"Unknown rule '{rule}'. Only 'std' is supported in v1."
        logger.error(msg)
        raise ValueError(msg)
    if chunk_size < 1:
        msg = f"chunk_size must be >= 1, got {chunk_size}"
        logger.error(msg)
        raise ValueError(msg)

    zarr_root = Path(zarr_root)
    grp = cast(zarr.Group, zarr.open_group(str(zarr_root), mode="r")[species])

    if "target" not in grp or "id" not in grp:
        msg = f"[{species}] zarr group must contain both 'target' and 'id' arrays"
        logger.error(msg)
        raise ValueError(msg)

    target_arr = cast(zarr.Array, grp["target"])  # (N, output_bins, C)
    ids = cast(np.ndarray, cast(zarr.Array, grp["id"])[:])

    from regrex.data.peak_normalization import get_peak_normalization_metadata, peak_normalization_fingerprint

    normalization_metadata = get_peak_normalization_metadata(target_arr)
    if normalization_metadata is not None and normalization_metadata.get("status") != "complete":
        msg = (
            f"[{species}] target normalization status is "
            f"'{normalization_metadata.get('status', 'unknown')}', not 'complete'"
        )
        logger.error(msg)
        raise ValueError(msg)
    target_normalization_fingerprint = peak_normalization_fingerprint(target_arr)

    n, n_bins, n_tracks = target_arr.shape
    logger.info(
        f"[{species}] target shape=(N={n}, output_bins={n_bins}, C={n_tracks}); aggregator={aggregator}; streaming in chunks of {chunk_size}"
    )

    # Only the (N,) scores are retained; the (N, output_bins, C) target is never fully loaded.
    scores = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = cast(np.ndarray, target_arr[start:end])  # (b, output_bins, C)
        matrix = aggregate_target(chunk, aggregator=aggregator)
        # Zero out negatives so score functions behave (targets are expected
        # nonnegative but bigwig binning can, in rare cases, produce small negatives).
        matrix = np.clip(matrix, a_min=0.0, a_max=None)
        scores[start:end] = _score_matrix(matrix, method)

    mask, stats = apply_std_rule(scores, std_threshold=std_threshold)

    logger.info(
        f"[{species}] method={method} rule={rule} "
        f"score(mean={stats['mean']:.4f}, std={stats['std']:.4f}, threshold={stats['threshold']:.4f}) "
        f"-> is_specific: {stats['n_specific']:,}/{stats['n_total']:,} "
        f"({100.0 * stats['n_specific'] / max(1, stats['n_total']):.2f}%)"
    )

    df = pd.DataFrame(
        {
            "id": np.asarray(ids, dtype=str),
            "specificity": scores.astype(np.float32),
            "method": method,
            "is_specific": mask,
        }
    )

    meta = {
        "method": method,
        "rule": rule,
        "std_threshold": std_threshold,
        "aggregator": aggregator,
        "chunk_size": chunk_size,
        "zarr_root": str(zarr_root),
        "species": species,
        "n_total": stats["n_total"],
        "n_specific": stats["n_specific"],
        "score_mean": stats["mean"],
        "score_std": stats["std"],
        "score_threshold": stats["threshold"],
        "target_normalization_fingerprint": target_normalization_fingerprint,
    }
    return df, meta


def write_specificity_parquet(
    df: pd.DataFrame,
    metadata: dict,
    out_path: Path | str,
) -> Path:
    """Write the specificity dataframe to parquet with metadata embedded.

    Args:
        df: Dataframe with columns id, specificity, method, is_specific.
        metadata: Provenance dict serialized under the ``regrex_specificity``
            parquet key.
        out_path: Destination file path. Parent directories are created.

    Returns:
        The resolved output path.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import regrex

    table = pa.Table.from_pandas(df, preserve_index=False)
    md = dict(table.schema.metadata or {})

    metadata_out = dict(metadata)
    metadata_out.setdefault("regrex_version", regrex.__version__)
    md[b"regrex_specificity"] = json.dumps(metadata_out).encode("utf-8")

    table = table.replace_schema_metadata(md)
    pq.write_table(table, out_path)
    logger.info(f"Wrote specificity sidecar: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Loading + verification (used at training time)
# ---------------------------------------------------------------------------


def load_specificity_mask(
    table_path: Path | str,
    zarr_id_array: zarr.Array | np.ndarray,
    species: str,
    n_random_checks: int = 20,
    zarr_target_array: zarr.Array | None = None,
) -> np.ndarray:
    """Load the boolean specificity mask and verify id alignment against zarr.

    Args:
        table_path: Path to ``<species>_specificity.parquet``.
        zarr_id_array: The zarr ``id`` array (or an equivalent numpy array).
        species: Species name (used only in log/error messages).
        n_random_checks: Number of random positions to sample-verify.
        zarr_target_array: Optional target array used to verify that the sidecar
            was computed from the current normalization state.

    Returns:
        Boolean mask of shape ``(N,)`` aligned to the zarr rows.

    Raises:
        FileNotFoundError: If ``table_path`` does not exist.
        ValueError: If lengths mismatch or verified ids do not match.
    """
    table_path = Path(table_path)
    if not table_path.exists():
        msg = f"[{species}] specificity sidecar not found: {table_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    df = pd.read_parquet(table_path, columns=["id", "is_specific"])

    if zarr_target_array is not None:
        from regrex.data.peak_normalization import (
            get_peak_normalization_metadata,
            peak_normalization_fingerprint,
        )

        normalization_metadata = get_peak_normalization_metadata(zarr_target_array)
        if normalization_metadata is not None and normalization_metadata.get("status") != "complete":
            msg = (
                f"[{species}] target normalization status is "
                f"'{normalization_metadata.get('status', 'unknown')}', not 'complete'"
            )
            logger.error(msg)
            raise ValueError(msg)

        parquet_metadata = pq.read_metadata(table_path).metadata or {}
        raw_provenance = parquet_metadata.get(b"regrex_specificity")
        provenance = json.loads(raw_provenance.decode("utf-8")) if raw_provenance is not None else {}
        sidecar_fingerprint = provenance.get("target_normalization_fingerprint")
        target_fingerprint = peak_normalization_fingerprint(zarr_target_array)
        if sidecar_fingerprint != target_fingerprint:
            msg = (
                f"[{species}] specificity sidecar normalization does not match the current target. "
                "Recompute the sidecar after normalizing the zarr."
            )
            logger.error(msg)
            raise ValueError(msg)

    zarr_len = int(zarr_id_array.shape[0])
    if len(df) != zarr_len:
        msg = (
            f"[{species}] specificity sidecar length {len(df)} does not match "
            f"zarr length {zarr_len}. Rebuild the sidecar for this zarr."
        )
        logger.error(msg)
        raise ValueError(msg)

    # Sample-verify id alignment (mirrors coords verification in zarr_dataset).
    check_positions = {0, zarr_len - 1}
    if zarr_len > 2 and n_random_checks > 0:
        n_random = min(n_random_checks, zarr_len - 2)
        rng = np.random.default_rng(0)
        check_positions.update(int(i) for i in rng.choice(zarr_len, size=n_random, replace=False))

    ids_df = df["id"].to_numpy()
    for pos in sorted(check_positions):
        z_id = str(zarr_id_array[pos])
        s_id = str(ids_df[pos])
        if z_id != s_id:
            msg = (
                f"[{species}] id mismatch at position {pos}: "
                f"zarr='{z_id}' sidecar='{s_id}'. Sidecar is out of sync with the zarr."
            )
            logger.error(msg)
            raise ValueError(msg)

    logger.debug(f"[{species}] specificity sidecar id alignment verified ({len(check_positions)} positions).")

    return df["is_specific"].to_numpy(dtype=bool)
