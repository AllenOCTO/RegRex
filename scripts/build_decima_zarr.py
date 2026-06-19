"""Build a gene-centric zarr dataset for training Decima.

Inputs
------
- A pseudobulked h5ad file (produced by ``scripts/pseudobulk_h5ad.py``) where:
    - ``adata.X`` contains raw summed counts, shape (n_pseudobulks × n_genes).
    - ``adata.obs_names`` are pseudobulk labels (used as target track names).
    - ``adata.var`` may optionally already have ``chrom``, ``start``, ``end``,
      ``strand`` columns; if not, supply ``--gtf`` to annotate them here.
- An hg38 genome FASTA file.

Output zarr layout
------------------
::

    <out_zarr>/
      seq/          int8   (N, input_length + 2*augment_shift)
      gene_mask/    int8   (N, input_length + 2*augment_shift)
      target/       float32 (N, n_pseudobulks)
      gene_id/      U30    (N,)   -- Ensembl gene IDs
      .attrs:
        pseudobulk_names : list[str]
        input_length     : int
        augment_shift    : int

    <out_zarr_parent>/tables/gene_coords.parquet
        columns: gene_id, chrom, window_start, window_end, n_frac

Usage
-----
::

    python scripts/build_decima_zarr.py \\
        --h5ad pseudobulk.h5ad \\
        --fasta /path/to/hg38.fa \\
        --gtf gencode.v49.basic.annotation.gtf.gz \\
        --out-zarr /path/to/decima_dataset.zarr \\
        --augment-shift 5000 \\
        --n-workers 8

Run ``python scripts/build_decima_zarr.py --help`` for all options.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import anndata
import numcodecs
import numpy as np
import pandas as pd
import zarr
from pyfaidx import Fasta

from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import N_INDEX
from enhancerdesigner.utils.sequence_utils import fetch_sequence

logger = setup_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_COMP = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)
_DEFAULT_INPUT_LENGTH = 524_288
_DEFAULT_TSS_OFFSET = 163_840  # gene start placed 163,840 bp from window start
_DEFAULT_N_THRESHOLD = 0.40  # drop windows with >40% Ns
_DEFAULT_CHROM_END_BUFFER = 10_000  # shift window if within 10 kb of chrom end

# Chromosome-based splits mirroring Borzoi's held-out test set.
# Override with --train-chroms / --val-chroms / --test-chroms if needed.
_DEFAULT_TEST_CHROMS = ["chr1", "chr9"]
_DEFAULT_VAL_CHROMS = ["chr8", "chr10"]
_AUTOSOMAL_CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]


# ---------------------------------------------------------------------------
# GTF annotation helper
# ---------------------------------------------------------------------------


def _annotate_var_from_gtf(var: pd.DataFrame, gtf_path: str | Path) -> pd.DataFrame:
    """Add chrom/start/end/strand to a gene metadata DataFrame from a GTF file.

    Genes are matched by Ensembl ``gene_id`` (version suffix stripped) or
    ``gene_name`` as a fallback.  Whichever key matches more genes is used.

    Args:
        var: Gene metadata DataFrame indexed by gene ID or symbol.
        gtf_path: Path to GTF or GTF.gz annotation file.

    Returns:
        Updated ``var`` with ``chrom``, ``start`` (1-based), ``end``
        (1-based inclusive), ``strand`` columns added.
    """
    import gzip
    import re

    logger.info("Parsing GTF for gene coordinates: %s", gtf_path)
    records: list[dict] = []
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    gene_ids_in_var = set(var.index)

    with opener(gtf_path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue
            attrs = parts[8]
            gid_match = re.search(r'gene_id "([^"]+)"', attrs)
            if gid_match is None:
                continue
            gene_id = gid_match.group(1).split(".")[0]  # strip version suffix
            gname_match = re.search(r'gene_name "([^"]+)"', attrs)
            gene_name = gname_match.group(1) if gname_match else gene_id
            if gene_id in gene_ids_in_var or gene_name in gene_ids_in_var:
                records.append(
                    {
                        "gene_id": gene_id,
                        "gene_name": gene_name,
                        "chrom": parts[0],
                        "start": int(parts[3]),
                        "end": int(parts[4]),
                        "strand": parts[6],
                    }
                )

    if not records:
        logger.warning("No GTF records matched var index — check gene ID format")
        return var

    gtf_id = pd.DataFrame(records).drop_duplicates("gene_id")
    gtf_name = pd.DataFrame(records).drop_duplicates("gene_name")
    coord_cols = ["chrom", "start", "end", "strand"]
    # Use whichever key matches more var entries
    if var.index.isin(gtf_id["gene_id"]).sum() >= var.index.isin(gtf_name["gene_name"]).sum():
        lookup = gtf_id.set_index("gene_id")[coord_cols]
    else:
        lookup = gtf_name.set_index("gene_name")[coord_cols]

    var = var.join(lookup, how="left")
    n_annotated = var[coord_cols].notna().all(axis=1).sum()
    logger.info("Annotated %d / %d genes with coordinates from GTF", n_annotated, len(var))
    return var


# ---------------------------------------------------------------------------
# Per-gene window helpers
# ---------------------------------------------------------------------------


def _compute_window(
    chrom: str,
    gene_start_1based: int,
    gene_end_1based: int,
    strand: str,
    input_length: int,
    tss_offset: int,
    augment_shift: int,
    chrom_sizes: dict[str, int],
    chrom_end_buffer: int,
) -> tuple[int, int, int, int] | None:
    """Compute a (window_start, window_end, mask_start, mask_end) tuple.

    The gene start (TSS for + strand, TES for - strand) is placed at
    ``tss_offset`` bp from the window start, then reverse-complemented windows
    shift the mask coordinates accordingly.

    Args:
        chrom: Chromosome name.
        gene_start_1based: 1-based inclusive gene start coordinate.
        gene_end_1based: 1-based inclusive gene end coordinate.
        strand: ``'+'`` or ``'-'``.
        input_length: Canonical model input length (e.g. 524,288 bp).
        tss_offset: Distance from window start to gene start/TSS.
        augment_shift: Extra bases stored on each side for shift augmentation.
        chrom_sizes: Dict mapping chrom name → chromosome length in bp.
        chrom_end_buffer: Minimum distance from chromosome ends.

    Returns:
        (window_start, window_end, mask_start_in_window, mask_end_in_window)
        in 0-based half-open coordinates, or ``None`` if the window cannot be
        placed (gene too close to chromosome end / not in chrom_sizes).
    """
    if chrom not in chrom_sizes:
        return None

    chrom_len = chrom_sizes[chrom]
    gene_start_0 = gene_start_1based - 1  # convert to 0-based
    gene_end_0 = gene_end_1based  # half-open

    total_len = input_length + 2 * augment_shift

    if strand == "+":
        anchor = gene_start_0  # TSS for plus strand
    else:
        anchor = gene_end_0 - 1  # TSS is last base of gene on minus strand

    win_start = anchor - tss_offset - augment_shift

    # Shift away from chromosome boundaries
    if win_start < chrom_end_buffer:
        win_start = chrom_end_buffer
    win_end = win_start + total_len
    if win_end > chrom_len - chrom_end_buffer:
        win_end = chrom_len - chrom_end_buffer
        win_start = win_end - total_len

    # Final boundary check
    if win_start < 0 or win_end > chrom_len:
        return None

    # Gene-body mask offsets within window (before any RC flip)
    mask_start = gene_start_0 - win_start
    mask_end = gene_end_0 - win_start

    # Clip mask to window
    mask_start = max(0, mask_start)
    mask_end = min(total_len, mask_end)

    if mask_end <= mask_start:
        return None

    # For minus-strand genes, Decima reverse-complements the window, so the
    # mask coordinates flip relative to the sequence end.
    if strand == "-":
        mask_start_rc = total_len - mask_end
        mask_end_rc = total_len - mask_start
        mask_start = mask_start_rc
        mask_end = mask_end_rc

    return win_start, win_end, mask_start, mask_end


def _process_gene(args: tuple) -> dict | None:
    """Worker function: fetch sequence for one gene, return encoded arrays.

    Args:
        args: Tuple of (gene_id, row, fasta_path, input_length, tss_offset,
              augment_shift, chrom_sizes, n_threshold, chrom_end_buffer).

    Returns:
        Dict with keys ``gene_id``, ``seq`` (int8), ``gene_mask`` (int8),
        ``chrom``, ``window_start``, ``window_end``, ``n_frac``, or ``None``
        if the gene is filtered.
    """
    (
        gene_id,
        row,
        fasta_path,
        input_length,
        tss_offset,
        augment_shift,
        chrom_sizes,
        n_threshold,
        chrom_end_buffer,
    ) = args

    chrom = str(row["chrom"])
    strand = str(row["strand"])

    result = _compute_window(
        chrom=chrom,
        gene_start_1based=int(row["start"]),
        gene_end_1based=int(row["end"]),
        strand=strand,
        input_length=input_length,
        tss_offset=tss_offset,
        augment_shift=augment_shift,
        chrom_sizes=chrom_sizes,
        chrom_end_buffer=chrom_end_buffer,
    )
    if result is None:
        return None

    win_start, win_end, mask_start, mask_end = result
    total_len = input_length + 2 * augment_shift

    # Open FASTA in worker (pyfaidx is not fork-safe as a shared handle)
    genome = Fasta(fasta_path, as_raw=False)
    try:
        seq_indices = fetch_sequence(genome, chrom, win_start, win_end)
    except Exception:
        genome.close()
        return None
    genome.close()

    if len(seq_indices) != total_len:
        return None

    # N fraction filter
    n_frac = float((seq_indices == N_INDEX).sum()) / total_len
    if n_frac > n_threshold:
        return None

    # Reverse complement for minus-strand genes (already handled mask flip above)
    if strand == "-":
        # rc: reverse then complement (3→0, 2→1, 1→2, 0→3); N and padding stay
        rc_map = np.array([3, 2, 1, 0, N_INDEX], dtype=np.int8)
        rc_indices = rc_map[np.clip(seq_indices[::-1], 0, 4)]
        seq_indices = rc_indices

    gene_mask = np.zeros(total_len, dtype=np.int8)
    gene_mask[mask_start:mask_end] = 1

    return {
        "gene_id": gene_id,
        "seq": seq_indices.astype(np.int8),
        "gene_mask": gene_mask,
        "chrom": chrom,
        "window_start": win_start,
        "window_end": win_end,
        "n_frac": n_frac,
    }


# ---------------------------------------------------------------------------
# Multi-h5ad merge helper
# ---------------------------------------------------------------------------


def _merge_h5ads(
    paths: list[str | Path],
    counts_layer: str | None = None,
) -> anndata.AnnData:
    """Load multiple pseudobulked h5ads and merge them into one by inner join on genes.

    Track names (obs_names) are prefixed with ``<parent_dir>__<stem>__`` so
    they remain unique across files.  For example, a file at
    ``soundlife/L1/older_adult_females_cmv_negative.h5ad`` gets the prefix
    ``L1__older_adult_females_cmv_negative__``.

    The ``X`` of the returned AnnData always holds the raw counts (either
    from ``adata.X`` or the requested layer), ready for normalisation.

    Args:
        paths: Ordered list of h5ad paths to merge.
        counts_layer: Layer name containing raw counts in each file.  ``None``
            → use ``adata.X``.

    Returns:
        Merged AnnData with shape (total_pseudobulks, n_intersection_genes).
    """
    import scipy.sparse as sp

    adatas: list[anndata.AnnData] = []
    for p in paths:
        a = anndata.read_h5ad(p)
        p = Path(p)
        prefix = f"{p.parent.name}__{p.stem}__"
        # Prefix obs names to guarantee uniqueness across files
        a.obs_names = [prefix + o for o in a.obs_names]
        # Promote the requested layer into X so concat is uniform
        if counts_layer is not None:
            if counts_layer not in a.layers:
                msg = f"{p}: layer '{counts_layer}' not found; available: {list(a.layers)}"
                logger.error(msg)
                raise ValueError(msg)
            mat = a.layers[counts_layer]
            a = anndata.AnnData(
                X=mat,
                obs=a.obs,
                var=a.var,
            )
        adatas.append(a)
        logger.info("  Loaded %s — %d pseudobulks, %d genes", p.name, a.n_obs, a.n_vars)

    # Inner join on genes
    gene_sets = [set(a.var_names) for a in adatas]
    shared_genes = sorted(gene_sets[0].intersection(*gene_sets[1:]))
    logger.info(
        "Merging %d h5ads: %d shared genes, %d total tracks",
        len(adatas),
        len(shared_genes),
        sum(a.n_obs for a in adatas),
    )
    # Subset each adata to shared genes and stack
    subsets = [a[:, shared_genes] for a in adatas]
    # Build a unified var from the first file (coordinates will be added later from GTF)
    merged_var = subsets[0].var.copy()

    # Stack counts matrices
    mats = []
    for a in subsets:
        mat = a.X
        mats.append(mat.toarray() if sp.issparse(mat) else np.asarray(mat))
    X_merged = np.vstack(mats).astype(np.float32)

    obs_df = pd.concat([a.obs for a in subsets], axis=0)
    merged = anndata.AnnData(
        X=X_merged,
        obs=obs_df,
        var=merged_var,
    )
    merged.var_names = shared_genes
    return merged


# ---------------------------------------------------------------------------
# Expression matrix helpers
# ---------------------------------------------------------------------------


def _normalize_pseudobulks(adata: anndata.AnnData, layer: str | None = None) -> np.ndarray:
    """Return log(1 + CPM) matrix of shape (n_pseudobulks, n_genes).

    Args:
        adata: AnnData with pseudobulks as rows and genes as columns.
            Raw counts are expected in ``adata.X`` or the specified layer.
        layer: Optional layer name containing raw counts.  Defaults to
            ``adata.X``.

    Returns:
        Float32 ndarray of shape (n_pseudobulks, n_genes) with log(CPM+1) values.
    """
    import scipy.sparse as sp

    mat = adata.layers[layer] if layer else adata.X
    if sp.issparse(mat):
        mat = mat.toarray()
    mat = mat.astype(np.float64)

    # CPM normalise each pseudobulk row
    row_sums = mat.sum(axis=1, keepdims=True)
    # Avoid divide-by-zero for zero-count pseudobulks
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    cpm = mat / row_sums * 1_000_000.0
    return np.log1p(cpm).astype(np.float32)


# ---------------------------------------------------------------------------
# Main build function
# ---------------------------------------------------------------------------


def build_decima_zarr(
    h5ad_path: str | Path | list[str | Path],
    fasta_path: str | Path,
    out_zarr: str | Path,
    gtf_path: str | Path | None = None,
    autosomal_only: bool = True,
    input_length: int = _DEFAULT_INPUT_LENGTH,
    tss_offset: int = _DEFAULT_TSS_OFFSET,
    n_threshold: float = _DEFAULT_N_THRESHOLD,
    augment_shift: int = 0,
    chrom_end_buffer: int = _DEFAULT_CHROM_END_BUFFER,
    counts_layer: str | None = None,
    chrom_col: str = "chrom",
    start_col: str = "start",
    end_col: str = "end",
    strand_col: str = "strand",
    n_workers: int = 1,
    train_chroms: list[str] | None = None,
    val_chroms: list[str] | None = None,
    test_chroms: list[str] | None = None,
) -> None:
    """Build a Decima zarr dataset from a pseudobulked h5ad and a genome FASTA.

    See module docstring for full pipeline description.

    Args:
        h5ad_path: Path (or list of paths) to pseudobulked h5ad files.  When
            multiple paths are given the files are merged by inner join on genes;
            track names are prefixed with ``<parent_dir>__<stem>__`` to keep
            them unique.  All files must share the same ``counts_layer``.
        fasta_path: Path to hg38 genome FASTA (must have ``.fai`` index).
        out_zarr: Output zarr path (created if absent).
        gtf_path: Optional GTF or GTF.gz file.  If ``adata.var`` does not
            already have ``chrom``/``start``/``end``/``strand`` columns, this
            file is parsed to add them.  Genes that cannot be annotated are
            dropped.
        autosomal_only: If ``True`` (default), drop genes not on autosomes or
            chrX after GTF annotation.  Ignored if ``gtf_path`` is ``None``
            and coordinates are already present in ``adata.var``.
        input_length: Model input length in bp.
        tss_offset: Bases between window start and gene start / TSS.
        n_threshold: Drop genes where >this fraction of window bases are N.
        augment_shift: Extra bases on each side for window-shift augmentation.
        chrom_end_buffer: Min distance from chrom end before shifting window.
        counts_layer: AnnData layer with raw counts.  ``None`` → use ``X``.
        chrom_col: Column in ``adata.var`` with chromosome names.
        start_col: Column in ``adata.var`` with 1-based gene start.
        end_col: Column in ``adata.var`` with gene end (1-based inclusive).
        strand_col: Column in ``adata.var`` with strand (``'+'`` / ``'-'``).
        n_workers: Parallel worker processes for sequence fetching.
        train_chroms: Training chromosome names.
        val_chroms: Validation chromosome names.
        test_chroms: Test chromosome names.
    """
    fasta_path = str(fasta_path)
    out_zarr = Path(out_zarr)

    train_chroms = train_chroms or [
        c for c in [f"chr{i}" for i in range(2, 23)] + ["chrX"] if c not in (_DEFAULT_VAL_CHROMS + _DEFAULT_TEST_CHROMS)
    ]
    val_chroms = val_chroms or _DEFAULT_VAL_CHROMS
    test_chroms = test_chroms or _DEFAULT_TEST_CHROMS

    if isinstance(h5ad_path, (str, Path)):
        h5ad_paths = [Path(h5ad_path)]
    else:
        h5ad_paths = [Path(p) for p in h5ad_path]

    if len(h5ad_paths) == 1:
        logger.info("Loading h5ad from %s", h5ad_paths[0])
        adata = anndata.read_h5ad(h5ad_paths[0])
        logger.info("  %d pseudobulks × %d genes", adata.n_obs, adata.n_vars)
        # Promote counts_layer → X for uniform processing below
        if counts_layer is not None:
            import scipy.sparse as sp

            mat = adata.layers[counts_layer]
            adata = anndata.AnnData(
                X=mat.toarray() if sp.issparse(mat) else np.asarray(mat),
                obs=adata.obs,
                var=adata.var,
            )
        counts_layer = None  # already in X
    else:
        logger.info("Merging %d h5ad files", len(h5ad_paths))
        adata = _merge_h5ads(h5ad_paths, counts_layer=counts_layer)
        counts_layer = None  # _merge_h5ads always puts counts in X

    # Annotate gene coordinates from GTF if not already present in adata.var
    coord_cols = [chrom_col, start_col, end_col, strand_col]
    missing_coords = any(c not in adata.var.columns for c in coord_cols)
    if missing_coords:
        if gtf_path is None:
            msg = (
                f"adata.var is missing coordinate columns {coord_cols} and no "
                "--gtf was provided.  Either include coordinates in the h5ad or "
                "pass --gtf to annotate genes here."
            )
            logger.error(msg)
            raise ValueError(msg)
        adata.var = _annotate_var_from_gtf(adata.var, gtf_path)

    # Autosomal filter (optionally applied after GTF annotation)
    if autosomal_only:
        keep_chroms = set(_AUTOSOMAL_CHROMS)
        mask_chrom = adata.var[chrom_col].isin(keep_chroms)
        n_dropped = (~mask_chrom).sum()
        if n_dropped:
            logger.info("Dropping %d genes not on autosomes/chrX", n_dropped)
            adata = adata[:, mask_chrom].copy()

    # Drop genes with missing coordinates after annotation
    has_coords = adata.var[coord_cols].notna().all(axis=1)
    n_missing = (~has_coords).sum()
    if n_missing:
        logger.info("Dropping %d genes without complete coordinate annotation", n_missing)
        adata = adata[:, has_coords].copy()

    # Validate var columns (may have been renamed via *_col args)
    for col in coord_cols:
        if col not in adata.var.columns:
            msg = f"adata.var is missing column '{col}'"
            logger.error(msg)
            raise ValueError(msg)

    # Build log(CPM+1) expression matrix  (n_pseudobulks × n_genes)
    logger.info("Normalising expression matrix → log(CPM+1)")
    expr_matrix = _normalize_pseudobulks(adata, layer=counts_layer)
    pseudobulk_names = list(adata.obs_names)

    # Chromosome sizes from FASTA index
    genome = Fasta(fasta_path)
    chrom_sizes = {k: len(genome[k]) for k in genome.keys()}
    genome.close()

    # Build per-gene argument list
    var = adata.var.rename(
        columns={
            chrom_col: "chrom",
            start_col: "start",
            end_col: "end",
            strand_col: "strand",
        }
    )

    worker_args = [
        (
            gene_id,
            var.loc[gene_id],
            fasta_path,
            input_length,
            tss_offset,
            augment_shift,
            chrom_sizes,
            n_threshold,
            chrom_end_buffer,
        )
        for gene_id in adata.var_names
    ]

    logger.info("Processing %d genes with %d worker(s)…", len(worker_args), n_workers)
    if n_workers > 1:
        ctx = mp.get_context("forkserver")
        with ctx.Pool(n_workers) as pool:
            results = list(pool.imap(_process_gene, worker_args, chunksize=64))
    else:
        results = [_process_gene(a) for a in worker_args]

    # Filter None (failed/skipped genes) and build index
    gene_ids_all = adata.var_names.tolist()
    kept = [(i, r) for i, (gid, r) in enumerate(zip(gene_ids_all, results, strict=False)) if r is not None]
    logger.info("Kept %d / %d genes after filtering", len(kept), len(gene_ids_all))

    if not kept:
        msg = "No genes passed filtering — check coordinates, FASTA path, and N threshold."
        logger.error(msg)
        raise RuntimeError(msg)

    n_genes = len(kept)
    n_pseudobulks = len(pseudobulk_names)
    total_len = input_length + 2 * augment_shift

    # ── Write zarr ──────────────────────────────────────────────────────── #
    out_zarr.parent.mkdir(parents=True, exist_ok=True)
    store = zarr.open(str(out_zarr), mode="w", zarr_format=2)

    seq_arr = store.create_array(
        "seq",
        shape=(n_genes, total_len),
        dtype=np.int8,
        chunks=(1, total_len),
        compressor=_COMP,
    )
    mask_arr = store.create_array(
        "gene_mask",
        shape=(n_genes, total_len),
        dtype=np.int8,
        chunks=(1, total_len),
        compressor=_COMP,
    )
    target_arr = store.create_array(
        "target",
        shape=(n_genes, n_pseudobulks),
        dtype=np.float32,
        chunks=(64, n_pseudobulks),
        compressor=_COMP,
    )
    gene_id_arr = store.create_array(
        "gene_id",
        shape=(n_genes,),
        dtype=f"U{max(len(g) for _, r in kept for g in [r['gene_id']])}",  # type: ignore[misc]
    )

    store.attrs["pseudobulk_names"] = pseudobulk_names
    store.attrs["input_length"] = input_length
    store.attrs["augment_shift"] = augment_shift

    coords_rows = []
    for out_idx, (gene_col_idx, r) in enumerate(kept):
        seq_arr[out_idx] = r["seq"]
        mask_arr[out_idx] = r["gene_mask"]
        target_arr[out_idx] = expr_matrix[:, gene_col_idx]
        gene_id_arr[out_idx] = r["gene_id"]

        coords_rows.append(
            {
                "gene_id": r["gene_id"],
                "chrom": r["chrom"],
                "window_start": r["window_start"],
                "window_end": r["window_end"],
                "n_frac": r["n_frac"],
            }
        )

    # ── Write coordinate table ───────────────────────────────────────────── #
    tables_dir = out_zarr.parent / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    coords_df = pd.DataFrame(coords_rows)
    # Merge back gene annotation (chrom already in coords_rows from chrom_sizes lookup)
    coords_df.to_parquet(tables_dir / "gene_coords.parquet", index=True)
    logger.info("Wrote gene coordinate table to %s", tables_dir / "gene_coords.parquet")
    logger.info(
        "Split summary — train: %d  val: %d  test: %d",
        coords_df["chrom"].isin(train_chroms).sum(),
        coords_df["chrom"].isin(val_chroms).sum(),
        coords_df["chrom"].isin(test_chroms).sum(),
    )

    logger.info("Done. Zarr written to %s", out_zarr)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--h5ad",
        required=True,
        nargs="+",
        type=Path,
        help="One or more pseudobulked h5ad files.  When multiple are "
        "given they are merged by inner join on genes; track names "
        "are prefixed with <parent_dir>__<stem>__ for uniqueness.",
    )
    p.add_argument("--fasta", required=True, type=Path, help="hg38 genome FASTA (must be indexed)")
    p.add_argument("--out-zarr", required=True, type=Path, help="Output zarr path")
    p.add_argument(
        "--gtf",
        type=Path,
        default=None,
        help="GTF or GTF.gz for gene coordinate annotation (required if adata.var lacks chrom/start/end/strand)",
    )
    p.add_argument(
        "--no-autosomal-filter",
        action="store_true",
        help="Keep genes on all chromosomes (default: autosomes + chrX only)",
    )
    p.add_argument(
        "--input-length",
        type=int,
        default=_DEFAULT_INPUT_LENGTH,
        help=f"Model input length in bp (default: {_DEFAULT_INPUT_LENGTH})",
    )
    p.add_argument(
        "--tss-offset",
        type=int,
        default=_DEFAULT_TSS_OFFSET,
        help=f"Bases from window start to gene TSS (default: {_DEFAULT_TSS_OFFSET})",
    )
    p.add_argument(
        "--n-threshold",
        type=float,
        default=_DEFAULT_N_THRESHOLD,
        help=f"Max fraction N bases before dropping a window (default: {_DEFAULT_N_THRESHOLD})",
    )
    p.add_argument(
        "--augment-shift",
        type=int,
        default=0,
        help="Extra context bases on each side for shift augmentation (default: 0)",
    )
    p.add_argument(
        "--chrom-end-buffer",
        type=int,
        default=_DEFAULT_CHROM_END_BUFFER,
        help=f"Min distance from chrom ends (default: {_DEFAULT_CHROM_END_BUFFER})",
    )
    p.add_argument("--counts-layer", type=str, default=None, help="AnnData layer with raw counts (default: adata.X)")
    p.add_argument("--chrom-col", default="chrom", help="adata.var column for chromosome (default: chrom)")
    p.add_argument("--start-col", default="start", help="adata.var column for 1-based gene start (default: start)")
    p.add_argument("--end-col", default="end", help="adata.var column for gene end (default: end)")
    p.add_argument("--strand-col", default="strand", help="adata.var column for strand (default: strand)")
    p.add_argument("--n-workers", type=int, default=1, help="Parallel worker processes (default: 1)")
    p.add_argument(
        "--train-chroms", nargs="+", default=None, help="Training chromosomes (default: all except val/test)"
    )
    p.add_argument(
        "--val-chroms",
        nargs="+",
        default=_DEFAULT_VAL_CHROMS,
        help=f"Validation chromosomes (default: {_DEFAULT_VAL_CHROMS})",
    )
    p.add_argument(
        "--test-chroms",
        nargs="+",
        default=_DEFAULT_TEST_CHROMS,
        help=f"Test chromosomes (default: {_DEFAULT_TEST_CHROMS})",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_decima_zarr(
        h5ad_path=args.h5ad if len(args.h5ad) > 1 else args.h5ad[0],
        fasta_path=args.fasta,
        out_zarr=args.out_zarr,
        gtf_path=args.gtf,
        autosomal_only=not args.no_autosomal_filter,
        input_length=args.input_length,
        tss_offset=args.tss_offset,
        n_threshold=args.n_threshold,
        augment_shift=args.augment_shift,
        chrom_end_buffer=args.chrom_end_buffer,
        counts_layer=args.counts_layer,
        chrom_col=args.chrom_col,
        start_col=args.start_col,
        end_col=args.end_col,
        strand_col=args.strand_col,
        n_workers=args.n_workers,
        train_chroms=args.train_chroms,
        val_chroms=args.val_chroms,
        test_chroms=args.test_chroms,
    )
