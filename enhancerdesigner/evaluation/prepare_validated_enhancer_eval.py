"""Prepare manifest inputs for validated-enhancer evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from pyfaidx import Fasta

from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import indices_to_seq
from enhancerdesigner.utils.sequence_utils import fetch_sequence, parse_region

logger = setup_logger(__name__)


def _build_manifest_yaml(
    df: pd.DataFrame,
    target_column: str,
    enhancer_table: str,
    sequence_column: str = "enhancer_sequence",
    enhancer_id_column: str = "Enhancer ID",
    species_filter: list[str] | None = None,
    batch_size: int = 16,
    topk: int = 5,
) -> str:
    """Build a full evaluation manifest YAML for validated-enhancer evaluation.

    Args:
        df: Enhancer table (already filtered if needed).
        target_column: Column that holds the target cell-type labels.
        enhancer_table: Path string to the enhancer table file (for the manifest).
        sequence_column: Column name containing DNA sequences.
        enhancer_id_column: Column name for unique enhancer identifiers.
        species_filter: Species filter list to include in the manifest.
        batch_size: Batch size for inference.
        topk: k for top-k accuracy metric.

    Returns:
        Multi-line YAML string for a complete evaluation manifest.
    """
    labels = sorted(df[target_column].dropna().astype(str).unique().tolist())

    lines = [
        "# Validated-enhancer evaluation manifest.",
        "# Fill in `model` with a name from conf/model_zoo.yaml.",
        "# Map target_to_track values to model track names. Each value may be:",
        "#   - a single track name string (one-to-one mapping)",
        "#   - a list of track names (one label collapses across multiple model tracks)",
        "#   - null or [] to skip rows with that label",
        "manifest:",
        "  entries:",
        "    - entry_type: validated_enhancer_eval",
        '      model: ""',
        f"      enhancer_table: {enhancer_table}",
        f"      sequence_column: {sequence_column}",
        f"      enhancer_id_column: {enhancer_id_column}",
        f"      target_column: {target_column}",
        f"      batch_size: {batch_size}",
        f"      topk: {topk}",
    ]
    if species_filter is not None:
        lines.append("      species_filter:")
        for sp in species_filter:
            lines.append(f"        - {sp}")
    lines.append("      target_to_track:")
    for label in labels:
        lines.append(f"        {label}: null")
    lines.append("      metrics:")
    lines.append("        - validated_enhancer_top1_accuracy")
    lines.append("        - validated_enhancer_topk_accuracy")
    lines.append("        - validated_enhancer_target_rank")
    lines.append("        - validated_enhancer_specificity_ratio")
    return "\n".join(lines)


def _fetch_enhancer_sequence(genome: Fasta, coord_str: str) -> str | None:
    """Fetch the raw enhancer DNA string for a UCSC-style coordinate.

    Returns the uppercase A/C/G/T/N sequence exactly as wide as the
    coordinate range (no padding or centering).  Returns ``None`` and
    emits a ``WARNING`` if the region cannot be fetched.

    Args:
        genome: Open ``pyfaidx.Fasta`` handle.
        coord_str: Coordinate in ``chr:start-end`` format (0-based, half-open).

    Returns:
        Uppercase DNA string, or ``None`` on failure.
    """
    try:
        chrom, start, end = parse_region(coord_str)
    except ValueError:
        logger.warning("Could not parse coordinate '%s' — skipping row", coord_str)
        return None

    if chrom not in genome:
        logger.warning("Chromosome '%s' not found in FASTA — skipping row", chrom)
        return None

    try:
        encoded = fetch_sequence(genome, chrom, start, end)
    except (KeyError, ValueError, IndexError) as exc:
        logger.warning("Failed to fetch sequence at '%s': %s — skipping row", coord_str, exc)
        return None

    return indices_to_seq(encoded)


def _parse_fasta_arg(values: list[str]) -> dict[str, str]:
    """Parse ``--fasta`` CLI values into a species→path mapping.

    Each value is either ``SPECIES=PATH`` or a bare ``PATH`` (stored
    under ``"_default"`` for single-species tables).  Mixing bare paths
    with keyed entries is not supported.

    Args:
        values: Raw CLI strings from ``--fasta``.

    Returns:
        Dict mapping assembly names (or ``"_default"``) to FASTA paths.

    Raises:
        ValueError: If bare paths are mixed with keyed ``species=path`` entries.
    """
    result: dict[str, str] = {}
    mode: str | None = None  # "default" for bare paths, "keyed" for species=path entries
    for val in values:
        if "=" in val:
            if mode == "default":
                msg = "Cannot mix a bare --fasta path with 'species=path' entries."
                logger.error(msg)
                raise ValueError(msg)
            mode = "keyed"
            species, path = val.split("=", 1)
            result[species.strip()] = path.strip()
        else:
            if mode == "keyed":
                msg = "Cannot mix a bare --fasta path with 'species=path' entries."
                logger.error(msg)
                raise ValueError(msg)
            mode = "default"
            result["_default"] = val
    return result


def prepare_validated_enhancer_eval(
    csv_path: Path,
    target_column: str,
    species_filter: list[str] | None = None,
    fasta_map: dict[str, str | Path] | None = None,
    coord_column: str = "Coordinates",
    species_column: str = "Species",
    sequence_column: str = "enhancer_sequence",
    enhancer_id_column: str = "Enhancer ID",
    output_table: Path | None = None,
    output_yaml: Path | None = None,
    input_length: int | None = None,
    batch_size: int = 16,
    topk: int = 5,
) -> tuple[str, pd.DataFrame | None]:
    """Prepare a full evaluation manifest for validated-enhancer evaluation.

    Writes a complete manifest YAML file (compatible with ``evaluate.py``)
    and, when FASTA paths are provided, derives enhancer sequences from
    genomic coordinates and writes the extended table to disk.

    The fetched sequences cover exactly the bp range given by each row's
    ``coord_column`` — no centering or padding.  The validated-enhancer
    evaluator handles centering/padding downstream via
    ``SequenceData.from_model``.

    Args:
        csv_path: Path to the enhancer CSV.
        target_column: Column name for target cell-type labels.
        species_filter: If given, only rows whose ``species_column``
            value is in this list are retained.
        fasta_map: Species→FASTA-path mapping.  Use ``{"_default": path}``
            for single-species tables.  When ``None`` or empty, only the
            manifest YAML is produced.
        coord_column: Column name containing genomic coordinates
            (``chr:start-end`` format).
        species_column: Column name for the genome assembly per row.
        sequence_column: Column name to write fetched sequences into.
        enhancer_id_column: Column name for unique enhancer identifiers.
        output_table: Destination path for the extended table.  Suffix
            determines format: ``.parquet`` (default) or ``.csv``.
            If ``None``, defaults to ``<csv_stem>.with_seq.parquet``
            alongside the input file.
        output_yaml: Destination path for the manifest YAML file.  If
            ``None``, defaults to ``<csv_stem>.manifest.yaml``
            alongside the input file.
        input_length: If provided, log a warning for any enhancer wider
            than this value (they will be cropped downstream).
        batch_size: Batch size for inference (written into the manifest).
        topk: k for top-k accuracy metric (written into the manifest).

    Returns:
        Tuple of ``(manifest_yaml, table)`` where ``manifest_yaml`` is the
        full manifest YAML string (ready to use with ``evaluate.py``)
        and ``table`` is the extended DataFrame (with ``sequence_column``
        populated) when ``fasta_map`` was given, else ``None``.

    Raises:
        ValueError: If a row's species value is not present in ``fasta_map``.
    """
    df = pd.read_csv(csv_path)

    if species_filter is not None:
        before = len(df)
        df = df[df[species_column].isin(species_filter)].copy()
        logger.info("Species filter retained %d / %d rows", len(df), before)

    # Determine the enhancer_table path for the manifest
    # Use the output_table if FASTA derivation will happen, otherwise the original CSV
    csv_path_resolved = Path(csv_path)
    if fasta_map:
        if output_table is None:
            table_path_for_manifest = str(csv_path_resolved.with_name(csv_path_resolved.stem + ".with_seq.parquet"))
        else:
            table_path_for_manifest = str(output_table)
    else:
        table_path_for_manifest = str(csv_path_resolved)

    manifest_yaml = _build_manifest_yaml(
        df=df,
        target_column=target_column,
        enhancer_table=table_path_for_manifest,
        sequence_column=sequence_column,
        enhancer_id_column=enhancer_id_column,
        species_filter=species_filter,
        batch_size=batch_size,
        topk=topk,
    )

    # Save manifest YAML to file
    if output_yaml is None:
        output_yaml = csv_path_resolved.with_name(csv_path_resolved.stem + ".manifest.yaml")
    output_yaml = Path(output_yaml)
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    output_yaml.write_text(manifest_yaml + "\n")
    logger.info("Wrote evaluation manifest to %s", output_yaml)

    if not fasta_map:
        return manifest_yaml, None

    # Open all FASTA handles
    genomes: dict[str, Fasta] = {}
    out_df: pd.DataFrame = df.copy()
    try:
        for assembly, fasta_path in fasta_map.items():
            genomes[assembly] = Fasta(str(fasta_path))
            logger.info("Opened genome %s: %s", assembly, fasta_path)

        sequences: list[str | None] = []
        skipped = 0
        use_default = len(genomes) == 1 and "_default" in genomes

        for _, row in df.iterrows():
            coord_str = row.get(coord_column)
            if pd.isna(coord_str) or str(coord_str).strip() == "":
                logger.warning("Missing coordinate in column '%s' — skipping row", coord_column)
                sequences.append(None)
                skipped += 1
                continue

            if use_default:
                genome = genomes["_default"]
            else:
                assembly = row.get(species_column)
                if assembly not in genomes:
                    msg = (
                        f"Row species '{assembly}' not in FASTA map "
                        f"{[k for k in genomes if k != '_default']}. "
                        "Provide --fasta for each species in the table."
                    )
                    logger.error(msg)
                    raise ValueError(msg)
                genome = genomes[assembly]

            seq = _fetch_enhancer_sequence(genome, str(coord_str))
            if seq is None:
                skipped += 1
            elif input_length is not None and len(seq) > input_length:
                logger.warning(
                    "Enhancer at '%s' has length %d > input_length %d — it will be cropped downstream",
                    coord_str,
                    len(seq),
                    input_length,
                )
            sequences.append(seq)
    finally:
        for genome in genomes.values():
            genome.close()

    if skipped:
        logger.warning("Skipped %d rows (bad coordinates or missing chromosome)", skipped)

    out_df[sequence_column] = sequences

    # Resolve output path and write
    if output_table is None:
        csv_path = Path(csv_path)
        output_table = csv_path.with_name(csv_path.stem + ".with_seq.parquet")

    output_table = Path(output_table)
    output_table.parent.mkdir(parents=True, exist_ok=True)

    if output_table.suffix.lower() == ".csv":
        out_df.to_csv(output_table, index=False)
    else:
        out_df.to_parquet(output_table, index=False)

    logger.info("Wrote extended table with sequences to %s", output_table)

    return manifest_yaml, out_df


def main() -> None:
    """CLI entry point for preparing validated-enhancer evaluation manifests."""
    parser = argparse.ArgumentParser(
        prog="python -m enhancerdesigner.evaluation.prepare_validated_enhancer_eval",
        description=(
            "Prepare a full evaluation manifest for validated-enhancer evaluation.\n\n"
            "Writes a manifest YAML file compatible with evaluate.py.  "
            "When --fasta is supplied, also derives enhancer sequences from "
            "genomic coordinates and writes an extended table to --output-table."
        ),
    )
    parser.add_argument("--csv", type=Path, required=True, help="Path to the enhancer CSV.")
    parser.add_argument("--target-column", type=str, required=True, help="Column name for target cell-type labels.")
    parser.add_argument(
        "--species-filter",
        nargs="+",
        default=None,
        help="Retain only rows whose species column value is in this list.",
    )
    parser.add_argument(
        "--fasta",
        action="append",
        default=None,
        metavar="[SPECIES=]PATH",
        help=(
            "Genome FASTA path, optionally prefixed with 'SPECIES='. "
            "Repeat for multiple assemblies, e.g. --fasta hg38=/path/hg38.fa --fasta mm10=/path/mm10.fa. "
            "A bare path (no 'SPECIES=') is used for all rows."
        ),
    )
    parser.add_argument(
        "--coord-column",
        type=str,
        default="Coordinates",
        help="Column name containing genomic coordinates (default: Coordinates).",
    )
    parser.add_argument(
        "--species-column",
        type=str,
        default="Species",
        help="Column name for genome assembly per row (default: Species).",
    )
    parser.add_argument(
        "--sequence-column",
        type=str,
        default="enhancer_sequence",
        help="Column name to write fetched sequences into (default: enhancer_sequence).",
    )
    parser.add_argument(
        "--enhancer-id-column",
        type=str,
        default="Enhancer ID",
        help="Column name for unique enhancer identifiers (default: 'Enhancer ID').",
    )
    parser.add_argument(
        "--input-length",
        type=int,
        default=None,
        help="Model input length in bp. Used to warn when an enhancer is wider than the model window.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for inference (written into the manifest, default: 16).",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=5,
        help="k for top-k accuracy metric (written into the manifest, default: 5).",
    )
    parser.add_argument(
        "--output-table",
        type=Path,
        default=None,
        help=(
            "Destination for the extended table with sequences. "
            "Suffix determines format (.parquet or .csv). "
            "Defaults to <csv_stem>.with_seq.parquet alongside the input CSV."
        ),
    )
    parser.add_argument(
        "--output-yaml",
        type=Path,
        default=None,
        help=(
            "Destination for the evaluation manifest YAML file. "
            "Defaults to <csv_stem>.manifest.yaml alongside the input CSV."
        ),
    )
    parser.add_argument(
        "--emit",
        choices=["manifest", "derived-table"],
        default=None,
        help=(
            "Output mode. "
            "'manifest' (default when no --fasta): generate manifest only. "
            "'derived-table' (default when --fasta is given): fetch sequences, write table, and generate manifest."
        ),
    )

    args = parser.parse_args()

    fasta_map: dict[str, str | Path] | None = None
    if args.fasta:
        fasta_map = _parse_fasta_arg(args.fasta)

    # Resolve emit mode: default to derived-table when FASTA is provided
    emit = args.emit
    if emit is None:
        emit = "derived-table" if fasta_map else "manifest"

    if emit == "derived-table" and not fasta_map:
        parser.error("--emit derived-table requires at least one --fasta argument.")

    manifest_yaml, _ = prepare_validated_enhancer_eval(
        csv_path=args.csv,
        target_column=args.target_column,
        species_filter=args.species_filter,
        fasta_map=fasta_map if emit == "derived-table" else None,
        coord_column=args.coord_column,
        species_column=args.species_column,
        sequence_column=args.sequence_column,
        enhancer_id_column=args.enhancer_id_column,
        output_table=args.output_table,
        output_yaml=args.output_yaml,
        input_length=args.input_length,
        batch_size=args.batch_size,
        topk=args.topk,
    )

    print(manifest_yaml)


if __name__ == "__main__":
    main()
