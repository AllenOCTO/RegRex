"""
Genomic annotation utilities.

Functions for loading genes, enhancers, and conservation scores from
genomic data files (GTF, TSV, BigWig).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyBigWig
import pyranges as pr

from regrex.data.preparation.bigwig_signal import bigwig_bins_intervals
from regrex.utils.crop_geometry import clip_window_to_chromosome
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def load_genes_from_gtf(gtf_file: str, chrom: str, start: int, end: int) -> list:
    """Load gene annotations with exons from GTF file for a specific region.

    Args:
        gtf_file: Path to GTF file (can be gzipped)
        chrom: Chromosome name
        start: Start position (0-based)
        end: End position (0-based, exclusive)

    Returns:
        List of gene dictionaries with keys: gene_name, start, end, strand, exons
        where exons is a list of (start, end) tuples

    Examples:
        >>> genes = load_genes_from_gtf("hg38.gtf", "chr1", 1000000, 2000000)
        >>> len(genes)
        15
        >>> genes[0]['gene_name']
        'GENE1'
    """
    genes: dict[str, Any] = {}

    # Read GTF (pyranges handles both plain and gzipped files) and filter to region
    gr = pr.read_gtf(gtf_file)
    query = pr.PyRanges(pd.DataFrame({"Chromosome": [chrom], "Start": [start], "End": [end]}))
    region_df = gr.overlap(query).df

    if region_df.empty:
        return []

    for _, row in region_df.iterrows():
        gene_name = row.get("gene_name")
        if not gene_name or (isinstance(gene_name, float) and pd.isna(gene_name)):
            continue

        feature_start = int(row["Start"])
        feature_end = int(row["End"])
        strand = str(row["Strand"])

        # Initialize gene entry if needed
        if gene_name not in genes:
            genes[gene_name] = {
                "gene_name": gene_name,
                "start": feature_start,
                "end": feature_end,
                "strand": strand,
                "exons": [],
            }

        # Update gene boundaries
        genes[gene_name]["start"] = min(genes[gene_name]["start"], feature_start)
        genes[gene_name]["end"] = max(genes[gene_name]["end"], feature_end)

        # Collect exons
        if row["Feature"] == "exon":
            genes[gene_name]["exons"].append((feature_start, feature_end))

    # Merge overlapping exons for each gene (in case of multiple transcripts)
    for gene_name in genes:
        if genes[gene_name]["exons"]:
            # Sort exons by start position
            exons = sorted(genes[gene_name]["exons"])
            merged = [exons[0]]

            for current_start, current_end in exons[1:]:
                last_start, last_end = merged[-1]
                if current_start <= last_end:
                    # Merge overlapping exons
                    merged[-1] = (last_start, max(last_end, current_end))
                else:
                    merged.append((current_start, current_end))

            genes[gene_name]["exons"] = merged

    return list(genes.values())


def load_enhancers_from_tsv(tsv_file: str, chrom: str, start: int, end: int, cell_type: str = None) -> list:
    """Load enhancer-promoter links from TSV file for a specific region.

    Args:
        tsv_file: Path to TSV file with enhancer-promoter links
        chrom: Chromosome name
        start: Start position (0-based)
        end: End position (0-based, exclusive)
        cell_type: Cell type identifier to filter for (e.g., 'CD8' matches 'CD8' or 'nCD8' entries).

    Returns:
        List of enhancer dictionaries with keys: start, end, gene, celltypes

    Examples:
        >>> enhancers = load_enhancers_from_tsv("enhancers.tsv", "chr1", 1000000, 2000000)
        >>> len(enhancers)
        5
        >>> enhancers[0]['gene']
        'GENE1'
    """
    enhancers = []

    cell_type_key = cell_type or None

    # Read TSV, map positional columns to PyRanges conventions, then filter by overlap
    df = pd.read_csv(tsv_file, sep="\t", dtype={"seqnames_oe": str})
    df = df.rename(columns={"seqnames_oe": "Chromosome", "start_oe": "Start", "end_oe": "End"})
    # Drop rows where coordinates are missing/invalid (NA) — matches original try/except behaviour
    df = df.dropna(subset=["Start", "End"])
    enh_pr = pr.PyRanges(df)
    query = pr.PyRanges(pd.DataFrame({"Chromosome": [chrom], "Start": [start], "End": [end]}))
    region_df = enh_pr.overlap(query).df

    for _, row in region_df.iterrows():
        celltypes_str = str(row["celltypes"])

        # Filter by cell type if specified.
        # Check both directions: the TSV token is a substring of the requested
        # cell type ("CD8" matches "CD8 T cell") and vice-versa ("CD8" matches "CD8").
        if cell_type_key:
            celltypes = celltypes_str.split(",")
            if not any(ct in cell_type_key or cell_type_key in ct for ct in celltypes):
                continue

        enhancers.append(
            {"start": int(row["Start"]), "end": int(row["End"]), "gene": str(row["Gene"]), "celltypes": celltypes_str}
        )

    return enhancers


def extract_bigwig_values(
    bigwig_file: str,
    chrom: str,
    start: int,
    end: int,
    n_bins: int,
    bin_size: int,
    *,
    chrom_length: int | None = None,
) -> np.ndarray:
    """Extract binned values from a BigWig file.

    With `chrom_length`, a window that overhangs a chromosome end is not shifted: the signal
    is read from the part inside the chromosome and binned in the window's own coordinate
    frame, with the bases beyond the end counted as zero, like any base the file does not
    cover. Without it, the window must lie inside the file's chromosome.

    Args:
        bigwig_file: Path to BigWig file
        chrom: Chromosome name
        start: Start position (0-based); negative when the window starts before the chromosome
        end: End position (0-based, exclusive); may exceed the chromosome length
        n_bins: Number of bins
        bin_size: Size of each bin in bp
        chrom_length: Length of `chrom` in the reference genome the window was taken from.
            The file must record the same length, which shows it was built on that assembly.

    Returns:
        Array of shape (n_bins,) with binned values

    Raises:
        ValueError: The file records a different length for `chrom` than `chrom_length`, the
            window lies entirely outside the chromosome, an overhanging window is not
            `n_bins * bin_size` long, or the window leaves the chromosome and no
            `chrom_length` was given.

    Examples:
        >>> values = extract_bigwig_values("track.bw", "chr1", 1000000, 1001280, 10, 128)
        >>> values.shape
        (10,)
    """
    bw = pyBigWig.open(str(bigwig_file))
    try:
        chroms = bw.chroms()
        if chrom_length is not None:
            alt = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
            file_length = chroms.get(chrom, chroms.get(alt))
            if file_length is not None and file_length != chrom_length:
                msg = (
                    f"Assembly mismatch: {chrom} is {file_length} bp in {bigwig_file} but {chrom_length} bp in the "
                    "reference. Use a bigWig built on the same genome assembly as the reference FASTA."
                )
                logger.error(msg)
                raise ValueError(msg)
            if file_length is not None and start < end and (start < 0 or end > chrom_length):
                return _overhanging_bigwig_values(bw, chrom, start, end, n_bins, bin_size, chrom_length, chroms)
        values = bigwig_bins_intervals(
            bw=bw, chrom=chrom, start=start, end=end, T=n_bins, agg_name="mean", require_chrom=False, chroms=chroms
        )
        return values
    finally:
        bw.close()


def _overhanging_bigwig_values(
    bw: pyBigWig.pyBigWig,
    chrom: str,
    start: int,
    end: int,
    n_bins: int,
    bin_size: int,
    chrom_length: int,
    chroms: dict[str, int],
) -> np.ndarray:
    """Mean signal per bin of a window `[start, end)` that overhangs a chromosome end.

    The part inside the chromosome is read per base and placed at its offset in the window,
    so a bin that straddles the end averages its real bases with zeros over the full bin width.
    """
    if end - start != n_bins * bin_size:
        msg = f"Window {chrom}:{start}-{end} is {end - start} bp, not n_bins * bin_size = {n_bins * bin_size} bp."
        logger.error(msg)
        raise ValueError(msg)
    try:
        clipped_start, clipped_end, left_pad, _ = clip_window_to_chromosome(start, end, chrom_length)
    except ValueError as exc:
        msg = (
            f"Window {chrom}:{start}-{end} lies outside the chromosome: {chrom} is {chrom_length} bp. "
            f"Choose coordinates between 0 and {chrom_length}."
        )
        logger.error(msg)
        raise ValueError(msg) from exc
    clipped_length = clipped_end - clipped_start
    per_base = np.zeros(end - start, dtype=np.float32)
    per_base[left_pad : left_pad + clipped_length] = bigwig_bins_intervals(
        bw=bw, chrom=chrom, start=clipped_start, end=clipped_end, T=clipped_length, agg_name="mean", chroms=chroms
    )
    return per_base.reshape(n_bins, bin_size).mean(axis=1)


def extract_cell_type_from_bigwig(bigwig_path: str) -> str:
    """Extract cell type name from BigWig filename.

    Args:
        bigwig_path: Path to BigWig file

    Returns:
        Cell type name (e.g., 'CD8 T cell')

    Examples:
        >>> extract_cell_type_from_bigwig("CD8__T__cell__All_Coverage.bw")
        'CD8 T cell'
        >>> extract_cell_type_from_bigwig("B_cell.bw")
        'B cell'
    """
    filename = Path(bigwig_path).stem  # Get filename without extension

    # Handle different naming conventions
    # Format 1: CD8__T__cell__All_Coverage -> CD8 T cell
    # Format 2: B_cell -> B cell
    if "__" in filename:
        # Remove suffix patterns like __All_Coverage
        parts = filename.split("__")
        # Filter out common suffixes
        parts = [p for p in parts if p not in ["All", "Coverage"]]
        cell_type = " ".join(parts)
    elif "_" in filename:
        parts = filename.split("_")
        cell_type = " ".join(parts)
    else:
        cell_type = filename

    return cell_type
