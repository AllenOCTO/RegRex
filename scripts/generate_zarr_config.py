#!/usr/bin/env python3
"""Generate zarr build config from bigwig directory."""

from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

__SPECIES_TO_NAME = {
    "Homo_sapiens": "human",
    "Macaca_mulatta": "macaque",
    "Callithrix_jacchus": "marmoset",
}


def generate_config(
    base_dir: Path,
    genome_mapping: dict,
    bed_dir: Path,
    fasta_dir: Path,
    output_path: Path,
    out_zarr: Path,
    bed_file_suffix: str = "_windows",
    n_workers: int = 4,
    batch_size: int = 64,
    sequence_length: int = 196_608,
    bin_size: int = 128,
    chrom_mapping: dict[str, Path] | None = None,
    agg_name: Literal["mean", "sum", "max", "min", "cov"] = "mean",
    alignment_dir: Path | None = None,
):
    """
    Generate config from directory structure.

    Args:
        base_dir: Base directory containing species subdirs with bigwigs/
        genome_mapping: Dict mapping dir names to genome names
            e.g., {"human": "hg38", "macaque": "rheMac10"}
        bed_dir: Directory with BED files
        fasta_dir: Directory with FASTA files
        output_path: Where to save YAML config
    """
    config: dict[str, Any] = {
        "sequence_length": sequence_length,
        "bin_size": bin_size,
        "batch_size": batch_size,
        "n_workers": n_workers,
        "aggregation_method": agg_name,
        "store_seq_onehot": False,
        "alignment_dir": str(alignment_dir) if alignment_dir else None,
        "out_zarr": str(out_zarr),
        "species": {},
    }

    cell_type_labels: dict[str, list[str]] = {species_name: [] for species_name in genome_mapping.keys()}

    for species_name, genome_name in genome_mapping.items():
        bigwig_dir = base_dir / __SPECIES_TO_NAME[species_name]

        if not bigwig_dir.exists():
            msg = f"{bigwig_dir} doesn't exist"
            logger.error(msg)
            raise ValueError(msg)

        # Find all bigwigs
        bigwigs = {}
        for bw_path in sorted(bigwig_dir.glob("*.bw")):
            cell_type = bw_path.stem  # filename without .bw
            bigwigs[cell_type] = str(bw_path)
            cell_type_labels[species_name].append(cell_type)

        if not bigwigs:
            msg = f"No bigwigs found in {bigwig_dir}"
            logger.error(msg)
            raise ValueError(msg)

        # find the windows bed file path
        # in the directory look for a file that matches the pattern {species_name}*{bed_file_suffix}.bed or {genome_name}*{bed_file_suffix}.bed
        bed_file_candidates = list(bed_dir.glob(f"{species_name}*{bed_file_suffix}.bed")) + list(
            bed_dir.glob(f"{genome_name}*{bed_file_suffix}.bed")
        )
        if not bed_file_candidates:
            msg = f"No BED file found for {species_name} or {genome_name} in {bed_dir} with suffix {bed_file_suffix}"
            logger.error(msg)
            raise ValueError(msg)
        elif len(bed_file_candidates) > 1:
            msg = (
                f"Multiple BED files found for {species_name} or {genome_name} in {bed_dir} with suffix "
                f"{bed_file_suffix}: {[str(p) for p in bed_file_candidates]}. Using the first one: {bed_file_candidates[0]}"
            )
            logger.warning(msg)

        bed_file_path = bed_file_candidates[0]

        # Add species config
        config["species"][species_name] = {
            "fasta": str(fasta_dir / f"{genome_name}.fa"),
            "bed": str(bed_file_path),
            "chrom_mapping": str(chrom_mapping.get(species_name))
            if chrom_mapping and species_name in chrom_mapping
            else None,
            "bigwigs": bigwigs,
        }

        logger.info(f"{species_name}: {len(bigwigs)} cell types")

    # Save config
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    logger.info("")
    logger.info("=" * 80)
    logger.info("CONFIG SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Saved config to: {output_path}")
    logger.info(f"Total species: {len(config['species'])}")

    # Analyze cell type overlap
    _report_cell_type_overlap(cell_type_labels)


def _report_cell_type_overlap(cell_type_labels: dict[str, list[str]]) -> None:
    """
    Report cell type overlap statistics across species.

    Args:
        cell_type_labels: Dict mapping species name to list of cell types
    """
    unique_cell_types = {ct for sublist in cell_type_labels.values() for ct in sublist}

    logger.info("")
    logger.info("=" * 80)
    logger.info("CELL TYPE ANALYSIS")
    logger.info("=" * 80)
    logger.info(f"Total unique cell types: {len(unique_cell_types)}")

    # Build presence matrix
    df = pd.DataFrame(index=sorted(unique_cell_types))
    for species_name, ct_list in cell_type_labels.items():
        df[species_name] = df.index.isin(ct_list).astype(int)

    # Count overlap patterns
    overlap_counts = (
        df.groupby(list(df.columns)).size().reset_index(name="count").sort_values(by="count", ascending=False)
    )

    # Pretty print overlap summary
    logger.info("")
    logger.info("Cell type overlap patterns:")
    logger.info("-" * 80)

    species_names = list(cell_type_labels.keys())
    for _, row in overlap_counts.iterrows():
        # Create pattern string like "human+macaque" or "all 3 species"
        present_in = [sp for sp in species_names if row[sp] == 1]

        if len(present_in) == len(species_names):
            pattern = f"All {len(species_names)} species"
        else:
            pattern = " + ".join(present_in)

        logger.info(f"  {pattern:40s}: {row['count']:3d} cell types")

    # Show examples of conserved cell types (present in all species)
    if len(species_names) > 1:
        conserved_mask = df.sum(axis=1) == len(species_names)
        conserved_cts = df.index[conserved_mask].tolist()

        logger.info("")
        logger.info(f"Conserved cell types (n={len(conserved_cts)}):")
        logger.info("-" * 80)

        if conserved_cts:
            # Show first 10 as examples
            for ct in conserved_cts[:10]:
                logger.info(f"  • {ct}")

            if len(conserved_cts) > 10:
                logger.info(f"  ... and {len(conserved_cts) - 10} more")
        else:
            logger.info("  (none)")

    # Species-specific cell types
    logger.info("")
    logger.info("Species-specific cell types:")
    logger.info("-" * 80)

    for species_name in species_names:
        species_specific_mask = (df[species_name] == 1) & (df.sum(axis=1) == 1)
        species_specific = df.index[species_specific_mask].tolist()

        logger.info(f"  {species_name:20s}: {len(species_specific):3d} unique cell types")

        # Show examples
        if species_specific and len(species_specific) <= 5:
            for ct in species_specific:
                logger.info(f"    • {ct}")

    logger.info("=" * 80)


if __name__ == "__main__":
    generate_config(
        base_dir=Path("/data/datasets/sequence_models/atac/basal_ganglia"),
        genome_mapping={
            "Homo_sapiens": "hg38",
            "Macaca_mulatta": "rheMac10",
            "Callithrix_jacchus": "calJac4",
        },
        out_zarr=Path("/scratch1/basal_ganglia/dataset.zarr"),
        chrom_mapping={
            "Callithrix_jacchus": Path("/data/datasets/sequence_models/genomes/calJac4_hal_to_fasta_mapping.tsv")
        },
        n_workers=12,
        bed_dir=Path("/data/datasets/sequence_models/alignments/3species_196kb_nonoverlap/windows"),
        fasta_dir=Path("/data/datasets/sequence_models/genomes/fasta"),
        output_path=Path("conf/preprocess/non_overlap_build.yaml"),
        alignment_dir=Path("/data/datasets/sequence_models/alignments/3species_196kb_nonoverlap/filtered"),
        bed_file_suffix="windows",
        agg_name="sum",
        batch_size=2048,
    )
    generate_config(
        base_dir=Path("/data/datasets/sequence_models/atac/basal_ganglia"),
        genome_mapping={
            "Homo_sapiens": "hg38",
            "Macaca_mulatta": "rheMac10",
            "Callithrix_jacchus": "calJac4",
        },
        out_zarr=Path("/scratch1/basal_ganglia_overlap/dataset.zarr"),
        chrom_mapping={
            "Callithrix_jacchus": Path("/data/datasets/sequence_models/genomes/calJac4_hal_to_fasta_mapping.tsv")
        },
        n_workers=60,
        bed_dir=Path("/data/datasets/sequence_models/alignments/3species_196kb_overlap/windows"),
        fasta_dir=Path("/data/datasets/sequence_models/genomes/fasta"),
        output_path=Path("conf/preprocess/overlap_build.yaml"),
        alignment_dir=Path("/data/datasets/sequence_models/alignments/3species_196kb_overlap/filtered"),
        bed_file_suffix="windows",
        agg_name="sum",
        batch_size=2048,
    )
