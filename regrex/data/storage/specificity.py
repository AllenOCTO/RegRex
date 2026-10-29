"""Read stored targets and IDs for per-sequence specificity scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd
import zarr

from regrex.data.targets.specificity import score_specificity
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

__all__ = ["compute_specificity"]


def compute_specificity(
    zarr_root: Path | str,
    species: str,
    method: Literal["gini", "proportion"] = "gini",
    rule: Literal["std"] = "std",
    std_threshold: float = 1.0,
    aggregator: Literal["mean_all", "max"] = "mean_all",
    chunk_size: int = 8192,
) -> tuple[pd.DataFrame, dict]:
    """Compute per-sequence specificity scores for one species.

    Reads ``<zarr_root>/<species>/target`` and ``<zarr_root>/<species>/id`` and returns a
    dataframe with columns ``id``, ``specificity``, ``method`` and ``is_specific``, alongside a
    metadata dict recording the exact parameters used (for provenance).
    Stored targets and IDs must have shapes ``(N, output_bins, C)`` and ``(N,)``
    with the same row count; their shapes are checked before reading values.

    The target array is streamed over the sequence (``N``) axis in ``chunk_size``
    blocks: only the aggregated ``(N, C)`` slice per chunk and the final
    ``(N,)`` scores are held in memory, never the full ``(N, output_bins, C)`` array. This
    keeps peak-height zarrs with millions of sequences within RAM.

    Args:
        zarr_root: Path to the zarr root.
        species: Species group inside the zarr.
        method: Score to compute (``"gini"`` or ``"proportion"``).
        rule: Rule to derive ``is_specific`` from the score. Only ``"std"``
            (``mean + std_threshold * std``) is shipped in v1.
        std_threshold: Threshold in standard deviations above the mean.
        aggregator: Reduction across the ``output_bins`` axis when ``output_bins > 1``.
        chunk_size: Number of sequences read per streaming block.

    Returns:
        Tuple of (dataframe with columns ``id``, ``specificity``, ``method``, ``is_specific``,
        metadata dict).

    Raises:
        ValueError: If the zarr layout is not as expected, or the method/rule is
            unknown, the population is empty, or targets/threshold are non-finite.
    """
    # Do not wrap in Path: it mangles fsspec URLs ("gs://b/x" -> "gs:/b/x").
    grp = cast(zarr.Group, zarr.open_group(str(zarr_root), mode="r")[species])
    if "target" not in grp or "id" not in grp:
        msg = f"[{species}] zarr group must contain both 'target' and 'id' arrays"
        logger.error(msg)
        raise ValueError(msg)
    target_arr = cast(zarr.Array, grp["target"])
    id_arr = cast(zarr.Array, grp["id"])
    if target_arr.ndim != 3 or id_arr.shape != (target_arr.shape[0],):
        msg = (
            f"[{species}] 'target' and 'id' must have shapes (N, output_bins, C) and (N,) "
            f"with the same N; got {target_arr.shape} and {id_arr.shape}. Repair the stored arrays before scoring."
        )
        logger.error(msg)
        raise ValueError(msg)
    ids = np.asarray(id_arr[:])
    df, meta = score_specificity(
        ids,
        lambda start, stop: np.asarray(target_arr[start:stop]),
        method=method,
        rule=rule,
        std_threshold=std_threshold,
        aggregator=aggregator,
        chunk_size=chunk_size,
    )
    meta.update(zarr_root=str(zarr_root), species=species)
    return df, meta
