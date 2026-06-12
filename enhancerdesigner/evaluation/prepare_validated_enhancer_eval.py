"""Prepare manifest inputs for validated-enhancer evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from pyfaidx import Fasta

from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_utils import parse_region

logger = setup_logger(__name__)


def _build_target_stub(df: pd.DataFrame, target_column: str) -> str:
    """Build the ``target_to_track:`` YAML stub from the label set.

    Args:
        df: Enhancer table (already filtered if needed).
        target_column: Column that holds the target cell-type labels.

    Returns:
        Multi-line YAML string with labels sorted alphabetically and ``null`` values.
    """
    labels = sorted(df[target_column].dropna().astype(str).unique().tolist())
    lines = ["target_to_track:"]
    for label in labels:
        lines.append(f"  {label}: null")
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
        seq = str(genome[chrom][start:end].seq).upper()
    except (KeyError, ValueError, IndexError) as exc:
        logger.warning("Failed to fetch sequence at '%s': %s — skipping row", coord_str, exc)
        return None

    return seq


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
    output_table: Path | None = None,
    input_length: int | None = None,
) -> tuple[str, pd.DataFrame | None]:
    """Prepare manifest inputs for validated-enhancer evaluation.

    Emits the ``target_to_track:`` YAML stub and, when FASTA paths are
    provided, derives enhancer sequences from genomic coordinates and
    writes the extended table to disk.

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
            YAML stub is produced.
        coord_column: Column name containing genomic coordinates
            (``chr:start-end`` format).
        species_column: Column name for the genome assembly per row.
        sequence_column: Column name to write fetched sequences into.
        output_table: Destination path for the extended table.  Suffix
            determines format: ``.parquet`` (default) or ``.csv``.
            If ``None``, defaults to ``<csv_stem>.with_seq.parquet``
            alongside the input file.
        input_length: If provided, log a warning for any enhancer wider
            than this value (they will be cropped downstream).

    Returns:
        Tuple of ``(yaml_stub, table)`` where ``yaml_stub`` is the
        ``target_to_track:`` YAML block (ready to paste into a manifest)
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

    yaml_stub = _build_target_stub(df, target_column)

    if not fasta_map:
        return yaml_stub, None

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

    return yaml_stub, out_df


def main() -> None:
    """CLI entry point for preparing validated-enhancer evaluation manifests."""
    parser = argparse.ArgumentParser(
        prog="python -m enhancerdesigner.evaluation.prepare_validated_enhancer_eval",
        description=(
            "Prepare manifest inputs for validated-enhancer evaluation.\n\n"
            "By default, prints a target_to_track: YAML stub to stdout.  "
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
        "--input-length",
        type=int,
        default=None,
        help="Model input length in bp. Used to warn when an enhancer is wider than the model window.",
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
        "--emit",
        choices=["target-stub", "derived-table"],
        default=None,
        help=(
            "Output mode. "
            "'target-stub' (default when no --fasta): print YAML stub only. "
            "'derived-table' (default when --fasta is given): fetch sequences, write table, and print stub."
        ),
    )

    args = parser.parse_args()

    fasta_map: dict[str, str | Path] | None = None
    if args.fasta:
        fasta_map = _parse_fasta_arg(args.fasta)

    # Resolve emit mode: default to derived-table when FASTA is provided
    emit = args.emit
    if emit is None:
        emit = "derived-table" if fasta_map else "target-stub"

    if emit == "derived-table" and not fasta_map:
        parser.error("--emit derived-table requires at least one --fasta argument.")

    yaml_stub, _ = prepare_validated_enhancer_eval(
        csv_path=args.csv,
        target_column=args.target_column,
        species_filter=args.species_filter,
        fasta_map=fasta_map if emit == "derived-table" else None,
        coord_column=args.coord_column,
        species_column=args.species_column,
        sequence_column=args.sequence_column,
        output_table=args.output_table,
        input_length=args.input_length,
    )

    print(yaml_stub)


if __name__ == "__main__":
    main()
