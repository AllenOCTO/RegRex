"""Prepare manifest inputs for validated-enhancer evaluation.

Generates a Hydra-compatible evaluation manifest that points at the original
enhancer CSV plus one or more genome FASTA files. Sequences are fetched at
evaluation time via :class:`~enhancerdesigner.data.genomic_data.GenomicData`,
so no derived sequence table is written here.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def _build_manifest_yaml(
    df: pd.DataFrame,
    target_column: str,
    enhancer_table: str,
    fasta_map: dict[str, str],
    coord_column: str = "Coordinates",
    species_column: str = "Species",
    enhancer_id_column: str = "Enhancer ID",
    sequence_column: str | None = None,
    species_filter: list[str] | None = None,
    batch_size: int = 16,
    topk: int = 5,
) -> str:
    """Build a full evaluation manifest YAML for validated-enhancer evaluation."""
    labels = sorted(df[target_column].dropna().astype(str).unique().tolist())

    lines = [
        "# Validated-enhancer evaluation manifest.",
        "# Fields under `manifest:` are shared across every entry in `manifest.entries`.",
        "# Each entry only needs `model` and `target_to_track` (and may override any",
        "# shared field); an optional `name` labels it (defaults to `model`). Sequences",
        "# come from `sequence_column` when set, otherwise they are fetched from `fasta`",
        "# using the `coord_column` of `enhancer_table`.",
        "# Map target_to_track values to model track names. Each value may be:",
        "#   - a single track name string (one-to-one mapping)",
        "#   - a list of track names (one label collapses across multiple model tracks)",
        "#   - null or [] to skip rows with that label",
        "manifest:",
        "  entry_type: validated_enhancer_eval",
        f"  enhancer_table: {enhancer_table}",
        f"  coord_column: {coord_column}",
        f"  species_column: {species_column}",
        f"  enhancer_id_column: {enhancer_id_column}",
        f"  target_column: {target_column}",
        f"  batch_size: {batch_size}",
        f"  topk: {topk}",
    ]
    if sequence_column is not None:
        lines.append(f"  sequence_column: {sequence_column}")
    if fasta_map:
        lines.append("  fasta:")
        for assembly, path in fasta_map.items():
            lines.append(f"    {assembly}: {path}")
    if species_filter is not None:
        lines.append("  species_filter:")
        for sp in species_filter:
            lines.append(f"    - {sp}")
    lines.append("  metrics:")
    lines.append("    - validated_enhancer_top1_accuracy")
    lines.append("    - validated_enhancer_topk_accuracy")
    lines.append("    - validated_enhancer_target_rank")
    lines.append("    - validated_enhancer_specificity_ratio")
    lines.append("")
    lines.append("  entries:")
    lines.append('    - model: ""')
    lines.append("      target_to_track:")
    for label in labels:
        lines.append(f"        {label}: null")
    return "\n".join(lines)


def _parse_fasta_arg(values: list[str]) -> dict[str, str]:
    """Parse ``--fasta`` CLI values into an assembly→path mapping.

    Each value is either ``SPECIES=PATH`` or a bare ``PATH`` (stored under
    ``"_default"`` for single-assembly tables). Bare paths cannot be mixed
    with keyed entries.
    """
    result: dict[str, str] = {}
    mode: str | None = None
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
    fasta_map: Mapping[str, str | Path] | None = None,
    sequence_column: str | None = None,
    species_filter: list[str] | None = None,
    coord_column: str = "Coordinates",
    species_column: str = "Species",
    enhancer_id_column: str = "Enhancer ID",
    output_yaml: Path | None = None,
    batch_size: int = 16,
    topk: int = 5,
) -> str:
    """Write a validated-enhancer evaluation manifest YAML.

    Args:
        csv_path: Path to the enhancer CSV referenced by the manifest.
        target_column: Column name for target cell-type labels.
        fasta_map: Assembly→FASTA-path mapping. Use ``{"_default": path}`` for
            single-assembly tables. Optional when ``sequence_column`` is set.
        sequence_column: If given, the eval reads sequences directly from this
            column of the CSV (fasta/coord are not required at runtime). If
            the column does not exist in the CSV, this raises ``ValueError``.
        species_filter: If given, only rows whose ``species_column`` value is in
            this list are scanned when enumerating target labels.
        coord_column: Column containing genomic coordinates.
        species_column: Column naming the assembly per row.
        enhancer_id_column: Column for unique enhancer identifiers.
        output_yaml: Destination for the manifest YAML. Defaults to
            ``<repo_root>/conf/eval/<csv_stem>.manifest.yaml``.
        batch_size: Batch size for inference (written into the manifest).
        topk: k for top-k accuracy metric (written into the manifest).

    Returns:
        The manifest YAML string that was written to ``output_yaml``.
    """
    fasta_map = fasta_map or {}
    if not fasta_map and sequence_column is None:
        msg = "Must provide either 'fasta_map' or 'sequence_column'."
        logger.error(msg)
        raise ValueError(msg)

    df = pd.read_csv(csv_path)
    if sequence_column is not None and sequence_column not in df.columns:
        msg = f"sequence_column '{sequence_column}' not found in {csv_path}"
        logger.error(msg)
        raise ValueError(msg)
    if species_filter is not None:
        before = len(df)
        df = df[df[species_column].isin(species_filter)].copy()
        logger.info("Species filter retained %d / %d rows", len(df), before)

    csv_path_resolved = Path(csv_path)
    fasta_map_str = {str(key): str(value) for key, value in fasta_map.items()}

    manifest_yaml = _build_manifest_yaml(
        df=df,
        target_column=target_column,
        enhancer_table=str(csv_path_resolved),
        fasta_map=fasta_map_str,
        coord_column=coord_column,
        species_column=species_column,
        enhancer_id_column=enhancer_id_column,
        sequence_column=sequence_column,
        species_filter=species_filter,
        batch_size=batch_size,
        topk=topk,
    )

    if output_yaml is None:
        repo_root = Path(__file__).resolve().parents[2]
        output_yaml = repo_root / "conf" / "eval" / f"{csv_path_resolved.stem}.manifest.yaml"
    output_yaml = Path(output_yaml)
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    output_yaml.write_text(manifest_yaml + "\n")
    logger.info("Wrote evaluation manifest to %s", output_yaml)

    return manifest_yaml


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="python -m enhancerdesigner.evaluation.prepare_manifest",
        description=(
            "Generate a validated-enhancer evaluation manifest YAML. "
            "Sequences are fetched at evaluation time via GenomicData using "
            "the FASTA paths and coordinate column declared in the manifest."
        ),
    )
    parser.add_argument("--csv", type=Path, required=True, help="Path to the enhancer CSV.")
    parser.add_argument("--target-column", type=str, required=True, help="Column name for target cell-type labels.")
    parser.add_argument(
        "--fasta",
        action="append",
        default=None,
        metavar="[SPECIES=]PATH",
        help=(
            "Genome FASTA path, optionally prefixed with 'SPECIES='. "
            "Repeat for multiple assemblies, e.g. --fasta hg38=/path/hg38.fa --fasta mm10=/path/mm10.fa. "
            "A bare path (no 'SPECIES=') is used for all rows. Optional when --sequence-column is given."
        ),
    )
    parser.add_argument(
        "--sequence-column",
        type=str,
        default=None,
        help=(
            "Column in the CSV containing pre-extracted DNA sequences. "
            "When set, FASTA fetching is skipped at evaluation time."
        ),
    )
    parser.add_argument(
        "--species-filter",
        nargs="+",
        default=None,
        help="Retain only rows whose species column value is in this list.",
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
        "--enhancer-id-column",
        type=str,
        default="Enhancer ID",
        help="Column name for unique enhancer identifiers (default: 'Enhancer ID').",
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
        "--output-yaml",
        type=Path,
        default=None,
        help="Destination for the manifest YAML. Defaults to <repo_root>/conf/eval/<csv_stem>.manifest.yaml.",
    )

    args = parser.parse_args()
    fasta_map = _parse_fasta_arg(args.fasta) if args.fasta else {}

    manifest_yaml = prepare_validated_enhancer_eval(
        csv_path=args.csv,
        target_column=args.target_column,
        fasta_map=fasta_map,
        sequence_column=args.sequence_column,
        species_filter=args.species_filter,
        coord_column=args.coord_column,
        species_column=args.species_column,
        enhancer_id_column=args.enhancer_id_column,
        output_yaml=args.output_yaml,
        batch_size=args.batch_size,
        topk=args.topk,
    )
    print(manifest_yaml)


if __name__ == "__main__":
    main()
