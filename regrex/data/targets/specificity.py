"""
Per-sequence specificity scoring for peak-regression fine-tuning.

Produces a per-sequence scalar (Gini or proportion) across cell types and a boolean
``is_specific`` flag, meant to be published as variables on the species' ``sequences``
annotation (see :mod:`regrex.data.storage.annotations`). Downstream,
:class:`~regrex.data.loading.zarr_dataset.SingleSpecieDataset` filters its split indices to keep only
rows flagged specific, enabling two-stage training (pretrain on all peaks, then fine-tune on
specific peaks).

:func:`score_specificity` returns a DataFrame with columns:
    id           str    Must match ``<species>/id[i]`` (and the sequence annotation's ``id``).
    specificity  f64    Per-sequence scalar, or NaN for target-invalid rows.
    method       str    Constant across the file: "gini" or "proportion".
    is_specific  bool   Result of applying the configured rule + threshold.

Provenance (method, rule, thresholds, aggregator, and population statistics) is returned
alongside for the caller to attach to the published annotation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import pandas as pd

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

__all__ = [
    "aggregate_target",
    "compute_gini",
    "compute_proportion",
    "apply_std_rule",
    "score_specificity",
]

type SpecificityMethod = Literal["gini", "proportion"]
GINI_OFFSET = 1e-7


# ---------------------------------------------------------------------------
# Aggregation across the bin (output_bins) axis
# ---------------------------------------------------------------------------


def aggregate_target(
    target: np.ndarray,
    aggregator: Literal["mean_all", "max"],
) -> np.ndarray:
    """Collapse a target array of shape ``(N, output_bins, C)`` to ``(N, C)``.

    Used before computing per-sequence specificity scores. When ``output_bins == 1`` this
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
    """Per-row Gini across cell types, adding a small offset before scoring.

    Args:
        matrix: ``(N, C)`` per-sequence-per-celltype values (nonnegative expected).

    Returns:
        ``(N,)`` array of per-sequence Gini scores.
    """
    if matrix.ndim != 2:
        msg = f"compute_gini expects (N, C); got shape {matrix.shape}"
        logger.error(msg)
        raise ValueError(msg)
    shifted = matrix.astype(np.float64) + GINI_OFFSET
    return np.array([_gini_1d(row) for row in shifted], dtype=np.float64)


def compute_proportion(matrix: np.ndarray) -> np.ndarray:
    """Per-row proportion = max / sum across cell types.

    Args:
        matrix: ``(N, C)`` per-sequence-per-celltype values (nonnegative expected).

    Returns:
        ``(N,)`` proportion scores in ``[0, 1]``. Zero-sum rows map to 0.
    """
    if matrix.ndim != 2:
        msg = f"compute_proportion expects (N, C); got shape {matrix.shape}"
        logger.error(msg)
        raise ValueError(msg)
    matrix = matrix.astype(np.float64, copy=False)
    row_sum = matrix.sum(axis=1)
    row_max = matrix.max(axis=1)
    out = np.zeros_like(row_max)
    nz = row_sum > 0
    out[nz] = row_max[nz] / row_sum[nz]
    return out


# ---------------------------------------------------------------------------
# Rule application
# ---------------------------------------------------------------------------


def apply_std_rule(scores: np.ndarray, std_threshold: float) -> tuple[np.ndarray, dict]:
    """Flag rows whose score exceeds ``mean + std_threshold * std``.

    Applies to any per-sequence score (Gini, proportion, etc.).

    Args:
        scores: ``(N,)`` per-sequence scores.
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


def _score_matrix(matrix: np.ndarray, method: SpecificityMethod) -> np.ndarray:
    """Dispatch a per-sequence score over an ``(N, C)`` matrix."""
    if method == "gini":
        return compute_gini(matrix)
    if method == "proportion":
        return compute_proportion(matrix)
    msg = f"Unknown method '{method}'. Use 'gini' or 'proportion'."
    logger.error(msg)
    raise ValueError(msg)


def score_specificity(
    ids: np.ndarray,
    read_chunk: Callable[[int, int], np.ndarray],
    *,
    valid_rows: np.ndarray,
    method: SpecificityMethod = "gini",
    rule: Literal["std"] = "std",
    std_threshold: float = 1.0,
    aggregator: Literal["mean_all", "max"] = "mean_all",
    chunk_size: int = 8192,
) -> tuple[pd.DataFrame, dict]:
    """Score an ordered population using bounded ``(B, output_bins, C)`` reads.

    Only valid rows enter scoring and the threshold. Invalid rows retain their IDs
    with a missing score and a false flag. No annotations are written.
    """
    if rule != "std":
        msg = f"Unknown rule '{rule}'. Only 'std' is supported in v1."
        logger.error(msg)
        raise ValueError(msg)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        msg = f"chunk_size must be >= 1, got {chunk_size}"
        logger.error(msg)
        raise ValueError(msg)

    if method not in ("gini", "proportion") or aggregator not in ("mean_all", "max"):
        msg = f"Unknown method {method!r} or aggregator {aggregator!r}."
        logger.error(msg)
        raise ValueError(msg)
    if ids.ndim != 1 or not len(ids) or not np.isfinite(std_threshold):
        msg = "Specificity requires a nonempty 1-D ID population and a finite std_threshold."
        logger.error(msg)
        raise ValueError(msg)
    n = len(ids)
    if valid_rows.shape != (n,) or valid_rows.dtype != bool or not valid_rows.any():
        msg = "Specificity requires a boolean validity mask aligned to IDs with at least one valid target row."
        logger.error(msg)
        raise ValueError(msg)

    # Only the (N,) scores are retained; the (N, output_bins, C) target is never fully loaded.
    scores = np.full(n, np.nan, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = read_chunk(start, end)
        if chunk.ndim != 3 or chunk.shape[0] != end - start or not chunk.shape[1] or not chunk.shape[2]:
            msg = f"Specificity chunk must have shape ({end - start}, output_bins, C) with nonempty axes; got {chunk.shape}."
            logger.error(msg)
            raise ValueError(msg)
        valid = valid_rows[start:end]
        if not valid.any():
            continue
        if not valid.all():
            chunk = chunk[valid]
        if not np.isfinite(chunk).all():
            msg = "Specificity targets must be finite; repair missing or infinite values before scoring."
            logger.error(msg)
            raise ValueError(msg)
        matrix = aggregate_target(chunk, aggregator=aggregator)
        # Zero out negatives so score functions behave (targets are expected
        # nonnegative but bigwig binning can, in rare cases, produce small negatives).
        matrix = np.clip(matrix, a_min=0.0, a_max=None)
        scores[start:end][valid] = _score_matrix(matrix, method)

    mask = np.zeros(n, dtype=bool)
    mask[valid_rows], stats = apply_std_rule(scores[valid_rows], std_threshold=std_threshold)

    logger.info(
        f"method={method} rule={rule} "
        f"score(mean={stats['mean']:.4f}, std={stats['std']:.4f}, threshold={stats['threshold']:.4f}) "
        f"-> is_specific: {stats['n_specific']:,}/{stats['n_total']:,} "
        f"({100.0 * stats['n_specific'] / max(1, stats['n_total']):.2f}%)"
    )

    df = pd.DataFrame(
        {
            "id": np.asarray(ids, dtype=object).astype(str),
            "specificity": scores,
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
        "n_total": n,
        "n_valid": stats["n_total"],
        "n_specific": stats["n_specific"],
        "score_mean": stats["mean"],
        "score_std": stats["std"],
        "score_threshold": stats["threshold"],
    }
    return df, meta
