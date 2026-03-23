"""
Genomic annotation utilities.

Functions for loading genes, enhancers, and conservation scores from
genomic data files (GTF, TSV, BigWig).
"""

import gzip
import numpy as np
import pyBigWig
from pathlib import Path

from enhancerdesigner.data.zarr_build import bigwig_bins_intervals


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
    genes = {}
    
    # Determine if file is gzipped
    open_func = gzip.open if gtf_file.endswith('.gz') else open
    
    with open_func(gtf_file, 'rt') as f:
        for line in f:
            if line.startswith('#'):
                continue
            
            fields = line.strip().split('\t')
            if len(fields) < 9:
                continue
            
            gtf_chrom = fields[0]
            feature_type = fields[2]
            feature_start = int(fields[3]) - 1  # GTF is 1-based, convert to 0-based
            feature_end = int(fields[4])  # GTF end is inclusive, keep as is for 0-based exclusive
            strand = fields[6]
            attributes = fields[8]
            
            # Only process features in our region
            if gtf_chrom != chrom:
                continue
            if feature_end < start or feature_start > end:
                continue
            
            # Extract gene name
            gene_name = None
            for attr in attributes.split(';'):
                attr = attr.strip()
                if attr.startswith('gene_name'):
                    gene_name = attr.split('"')[1]
                    break
            
            if not gene_name:
                continue
            
            # Initialize gene entry if needed
            if gene_name not in genes:
                genes[gene_name] = {
                    'gene_name': gene_name,
                    'start': feature_start,
                    'end': feature_end,
                    'strand': strand,
                    'exons': []
                }
            
            # Update gene boundaries
            genes[gene_name]['start'] = min(genes[gene_name]['start'], feature_start)
            genes[gene_name]['end'] = max(genes[gene_name]['end'], feature_end)
            
            # Collect exons
            if feature_type == 'exon':
                genes[gene_name]['exons'].append((feature_start, feature_end))
    
    # Merge overlapping exons for each gene (in case of multiple transcripts)
    for gene_name in genes:
        if genes[gene_name]['exons']:
            # Sort exons by start position
            exons = sorted(genes[gene_name]['exons'])
            merged = [exons[0]]
            
            for current_start, current_end in exons[1:]:
                last_start, last_end = merged[-1]
                if current_start <= last_end:
                    # Merge overlapping exons
                    merged[-1] = (last_start, max(last_end, current_end))
                else:
                    merged.append((current_start, current_end))
            
            genes[gene_name]['exons'] = merged
    
    return list(genes.values())


def load_enhancers_from_tsv(tsv_file: str, chrom: str, start: int, end: int, cell_type: str = None) -> list:
    """Load enhancer-promoter links from TSV file for a specific region.
    
    Args:
        tsv_file: Path to TSV file with enhancer-promoter links
        chrom: Chromosome name
        start: Start position (0-based)
        end: End position (0-based, exclusive)
        cell_type: Cell type to filter for (e.g., 'CD8 T cell' -> filter for 'CD8' or 'nCD8')
        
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
    
    # Extract cell type identifier for filtering (e.g., "CD8 T cell" -> "CD8")
    cell_type_key = None
    if cell_type:
        # Map common cell type names to their identifiers in the file
        cell_type_lower = cell_type.lower()
        if 'cd8' in cell_type_lower:
            cell_type_key = 'CD8'
        elif 'cd4' in cell_type_lower:
            cell_type_key = 'CD4'
        elif 'b cell' in cell_type_lower or 'b_cell' in cell_type_lower:
            cell_type_key = 'B'
        elif 'nk' in cell_type_lower:
            cell_type_key = 'NK'
        elif 'myeloid' in cell_type_lower or 'mac' in cell_type_lower or 'mono' in cell_type_lower:
            cell_type_key = 'Mac'
        elif 'neutrophil' in cell_type_lower or 'neu' in cell_type_lower:
            cell_type_key = 'Neu'
    
    with open(tsv_file, 'r') as f:
        header = f.readline().strip().split('\t')
        
        # Find column indices
        seqnames_oe_idx = header.index('seqnames_oe')
        start_oe_idx = header.index('start_oe')
        end_oe_idx = header.index('end_oe')
        gene_idx = header.index('Gene')
        celltypes_idx = header.index('celltypes')
        
        for line in f:
            fields = line.strip().split('\t')
            if len(fields) < len(header):
                continue
            
            try:
                enh_chrom = fields[seqnames_oe_idx]
                enh_start = int(fields[start_oe_idx])
                enh_end = int(fields[end_oe_idx])
                gene = fields[gene_idx]
                celltypes_str = fields[celltypes_idx]
            except (ValueError, IndexError):
                # Skip rows with NA, invalid, or missing data
                continue
            
            # Check if enhancer overlaps our region
            if enh_chrom != chrom:
                continue
            if enh_end < start or enh_start > end:
                continue
            
            # Filter by cell type if specified
            if cell_type_key:
                # Check if cell type is in the comma-separated list
                celltypes = celltypes_str.split(',')
                if not any(cell_type_key in ct or f'n{cell_type_key}' in ct for ct in celltypes):
                    continue
            
            enhancers.append({
                'start': enh_start,
                'end': enh_end,
                'gene': gene,
                'celltypes': celltypes_str
            })
    
    return enhancers


def extract_bigwig_values(bigwig_file: str, chrom: str, start: int, end: int, 
                         n_bins: int, bin_size: int) -> np.ndarray:
    """Extract binned values from a BigWig file.
    
    Args:
        bigwig_file: Path to BigWig file
        chrom: Chromosome name
        start: Start position (0-based)
        end: End position (0-based, exclusive)
        n_bins: Number of bins
        bin_size: Size of each bin in bp
        
    Returns:
        Array of shape (n_bins,) with binned values
        
    Examples:
        >>> values = extract_bigwig_values("track.bw", "chr1", 1000000, 1001280, 10, 128)
        >>> values.shape
        (10,)
    """
    bw = pyBigWig.open(str(bigwig_file))
    try:
        values = bigwig_bins_intervals(
            bw=bw,
            chrom=chrom,
            start=start,
            end=end,
            T=n_bins,
            agg_name="mean",
            require_chrom=False
        )
        return values
    finally:
        bw.close()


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
    if '__' in filename:
        # Remove suffix patterns like __All_Coverage
        parts = filename.split('__')
        # Filter out common suffixes
        parts = [p for p in parts if p not in ['All', 'Coverage']]
        cell_type = ' '.join(parts)
    elif '_' in filename:
        parts = filename.split('_')
        cell_type = ' '.join(parts)
    else:
        cell_type = filename
    
    return cell_type
