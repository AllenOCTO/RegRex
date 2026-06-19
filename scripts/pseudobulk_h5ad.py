"""Aggregate a cell-level h5ad into a pseudobulked h5ad for Decima training.

Each unique combination of the grouping columns is collapsed to a single
pseudobulk by summing raw counts.  The output h5ad has:

- ``adata.X``          — raw summed counts  (n_pseudobulks × n_genes)
- ``adata.obs``        — one row per pseudobulk with the grouping metadata
- ``adata.var``        — gene metadata from the input (kept as-is)
- ``adata.uns['n_cells_per_pseudobulk']``  — array of cell counts per group

Gene coordinate annotation (``chrom``, ``start``, ``end``, ``strand``) is **not**
performed here.  Pass ``--gtf`` to ``build_decima_zarr.py`` instead, which
annotates genes at sequence-extraction time.

Filtering (applied before pseudobulking)
-----------------------------------------
- ``--min-cells-per-pseudobulk``   drop groups with fewer than N cells
- ``--min-genes-detected``         drop pseudobulks in the lowest P% by gene
  detection rate
- ``--min-total-counts``           drop pseudobulks in the lowest P% by total
  counts
- ``--drop-obs-values``            drop cells where a metadata column equals
  a specified value  (e.g. ``--drop-obs-values cell_type "cell line"``)

Usage
-----
::

    python scripts/pseudobulk_h5ad.py \\
        --h5ad cells.h5ad \\
        --group-by cell_type tissue study \\
        --out pseudobulk.h5ad \\
        --min-cells-per-pseudobulk 50

Run ``python scripts/pseudobulk_h5ad.py --help`` for all options.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata
import numpy as np
import scanpy as sc
import scipy.sparse as sp

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


# ---------------------------------------------------------------------------
# Pseudobulking
# ---------------------------------------------------------------------------


def pseudobulk(
    h5ad_path: str | Path,
    group_by: list[str],
    out_path: str | Path,
    min_cells: int = 50,
    min_genes_pct: float = 0.10,
    min_counts_pct: float = 0.10,
    drop_obs_values: list[tuple[str, str]] | None = None,
) -> None:
    """Aggregate cells to pseudobulks and write a filtered h5ad.

    Gene coordinate annotation is intentionally **not** performed here — pass
    ``--gtf`` to ``build_decima_zarr.py``, which annotates genes at
    sequence-extraction time.

    Args:
        h5ad_path: Cell-level h5ad.  Must have raw counts in ``X`` or a
            ``counts`` layer.
        group_by: Metadata columns in ``adata.obs`` to group by
            (e.g. ``['cell_type', 'tissue', 'study']``).
        out_path: Output h5ad path.
        min_cells: Drop pseudobulks composed of fewer than this many cells.
        min_genes_pct: Drop pseudobulks in the lowest *P* fraction by number
            of genes detected (count > 0).  Set to 0 to disable.
        min_counts_pct: Drop pseudobulks in the lowest *P* fraction by total
            count.  Set to 0 to disable.
        drop_obs_values: List of ``(column, value)`` pairs.  Cells where
            ``adata.obs[column] == value`` are removed before pseudobulking.
    """
    h5ad_path = Path(h5ad_path)
    out_path = Path(out_path)

    logger.info("Reading %s", h5ad_path)
    adata = anndata.read_h5ad(h5ad_path)
    logger.info("  %d cells × %d genes", adata.n_obs, adata.n_vars)

    # Use raw counts
    if "counts" in adata.layers:
        adata.X = adata.layers["counts"]
        logger.info("Using 'counts' layer as X")

    # ── Pre-pseudobulk cell filters ──────────────────────────────────────── #
    if drop_obs_values:
        for col, val in drop_obs_values:
            if col not in adata.obs.columns:
                logger.warning("Column '%s' not in obs — skipping drop filter", col)
                continue
            keep = adata.obs[col] != val
            n_dropped = (~keep).sum()
            logger.info("Dropping %d cells where obs['%s'] == '%s'", n_dropped, col, val)
            adata = adata[keep].copy()

    # Validate group columns
    for col in group_by:
        if col not in adata.obs.columns:
            msg = f"Group column '{col}' not found in adata.obs"
            logger.error(msg)
            raise ValueError(msg)

    # ── Pseudobulk aggregation ────────────────────────────────────────────── #
    logger.info("Aggregating pseudobulks by: %s", group_by)
    pb = sc.get.aggregate(adata, by=group_by, func="sum")
    # sc.get.aggregate stores cell counts in obs['n_obs']
    pb.uns["n_cells_per_pseudobulk"] = pb.obs["n_obs"].values.copy() if "n_obs" in pb.obs.columns else None

    logger.info("  %d pseudobulks after aggregation", pb.n_obs)

    # ── Post-pseudobulk filters ───────────────────────────────────────────── #
    # Minimum cell count
    if "n_obs" in pb.obs.columns:
        mask_cells = pb.obs["n_obs"] >= min_cells
        n_dropped = (~mask_cells).sum()
        logger.info("Dropping %d pseudobulks with < %d cells", n_dropped, min_cells)
        pb = pb[mask_cells].copy()

    # Low-quality pseudobulk filter (bottom P% by gene detection and total counts)
    if min_genes_pct > 0 or min_counts_pct > 0:
        mat = pb.X.toarray() if sp.issparse(pb.X) else np.array(pb.X)
        keep_pb = np.ones(pb.n_obs, dtype=bool)
        if min_genes_pct > 0:
            n_detected = (mat > 0).sum(axis=1)
            thresh = np.quantile(n_detected, min_genes_pct)
            keep_pb &= n_detected >= thresh
            logger.info(
                "Keeping pseudobulks with ≥%d genes detected (≥%.0f%%ile)",
                int(thresh),
                (1 - min_genes_pct) * 100,
            )
        if min_counts_pct > 0:
            total_counts = mat.sum(axis=1)
            thresh = np.quantile(total_counts, min_counts_pct)
            keep_pb &= total_counts >= thresh
            logger.info(
                "Keeping pseudobulks with ≥%.0f total counts (≥%.0f%%ile)",
                thresh,
                (1 - min_counts_pct) * 100,
            )
        n_dropped = (~keep_pb).sum()
        logger.info("Dropping %d low-quality pseudobulks", n_dropped)
        pb = pb[keep_pb].copy()

    logger.info(
        "Final dataset: %d pseudobulks × %d genes",
        pb.n_obs,
        pb.n_vars,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pb.write_h5ad(out_path)
    logger.info("Wrote pseudobulked h5ad to %s", out_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--h5ad", required=True, type=Path, help="Cell-level h5ad")
    p.add_argument(
        "--group-by",
        nargs="+",
        required=True,
        help="adata.obs columns to group by (e.g. --group-by cell_type tissue study)",
    )
    p.add_argument("--out", required=True, type=Path, help="Output pseudobulked h5ad")
    p.add_argument(
        "--min-cells-per-pseudobulk", type=int, default=50, help="Minimum cells per pseudobulk (default: 50)"
    )
    p.add_argument(
        "--min-genes-pct",
        type=float,
        default=0.10,
        help="Drop pseudobulks in the lowest fraction by genes detected (default: 0.10)",
    )
    p.add_argument(
        "--min-counts-pct",
        type=float,
        default=0.10,
        help="Drop pseudobulks in the lowest fraction by total counts (default: 0.10)",
    )
    p.add_argument(
        "--drop-obs-values",
        nargs=2,
        action="append",
        metavar=("COLUMN", "VALUE"),
        default=[],
        help="Drop cells where obs[COLUMN] == VALUE (can repeat)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    pseudobulk(
        h5ad_path=args.h5ad,
        group_by=args.group_by,
        out_path=args.out,
        min_cells=args.min_cells_per_pseudobulk,
        min_genes_pct=args.min_genes_pct,
        min_counts_pct=args.min_counts_pct,
        drop_obs_values=[(c, v) for c, v in args.drop_obs_values] if args.drop_obs_values else None,
    )
