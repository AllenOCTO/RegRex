"""Prepare evaluation manifests.

Generates Hydra-compatible evaluation manifests. Two flavours are supported:

* A single validated-enhancer manifest via :func:`prepare_validated_enhancer_eval`
  (shared fields at the ``manifest:`` level, one entry). This is what the CLI
  (``python -m regrex.evaluation.prepare_manifest``) scaffolds: a stub
  with ``target_to_track`` pre-seeded for the user to fill in.
* A combined, multi-entry manifest via :func:`prepare_evaluation_manifest`, which
  mixes any number of Stage 1 and validated-enhancer entries built with
  :func:`build_stage1_entry` / :func:`build_validated_enhancer_entry`. Each entry
  carries its own ``entry_type`` so the evaluator dispatches per entry. This is a
  programmatic API; for hand-authored manifests, copy the example in ``conf/eval/``.

For validated-enhancer entries, sequences are fetched at evaluation time via
:class:`~regrex.data.inputs.genomic_data.GenomicData`, so no derived sequence
table is written here.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from regrex.evaluation.manifest import STAGE1_ENTRY_TYPE, VALIDATED_ENHANCER_ENTRY_TYPE, _validate_eval_tracks
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


class _Omitted(Enum):
    VALUE = "omitted"


def _target_labels(df: pd.DataFrame, target_column: str) -> list[str]:
    """Return sorted unique non-null target labels (as strings) from ``df``."""
    return sorted(df[target_column].dropna().astype(str).unique().tolist())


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
    labels = _target_labels(df, target_column)

    lines = [
        "# Validated-enhancer evaluation manifest.",
        "# Fields under `manifest:` are shared across every entry in `manifest.entries`.",
        "# Each entry only needs `model` and `target_to_track` (and may override any",
        "# shared field); an optional `name` labels it (defaults to `model`). Sequences",
        "# come from `sequence_column` when set, otherwise they are fetched from `fasta`",
        "# using the `coord_column` of `enhancer_table`.",
        "# To compare several models on one matched population, give their entries the",
        "# same `cohort`; entries without `cohort` are evaluated independently.",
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


# ---------------------------------------------------------------------------
# Combined, multi-entry manifests (mix Stage 1 and validated-enhancer entries)
# ---------------------------------------------------------------------------

# When the enhancer table has this column, the scaffolder seeds `class_column`
# (+ `positive_class_prefixes`) so the eval computes the `is_positive` flag and
# AUROC by default. A row is positive when its class value starts with one of
# the prefixes.
DEFAULT_CLASS_COLUMN = "Class"
DEFAULT_POSITIVE_CLASS_PREFIXES = ["On_Target"]

_COMBINED_HEADER = (
    "# Evaluation manifest. Each entry declares its own `entry_type`:\n"
    "#   - stage1: model x dataset x split benchmarking (`dataset` + `datamodule` for Zarr).\n"
    "#   - validated_enhancer_eval: rank metrics on validated enhancers (needs\n"
    "#     `enhancer_table` + `target_to_track`; replace each null with a model\n"
    "#     track name, a list of track names, or leave null to skip that label).\n"
    "# Entry types may be freely mixed; the evaluator runs each entry through the\n"
    "# pipeline matching its `entry_type`.\n"
)


def build_validated_enhancer_entry(
    csv_path: Path,
    target_column: str,
    model: str | None = None,
    name: str | None = None,
    fasta_map: Mapping[str, str | Path] | None = None,
    sequence_column: str | None = None,
    species_filter: list[str] | None = None,
    coord_column: str = "Coordinates",
    species_column: str = "Species",
    enhancer_id_column: str = "Enhancer ID",
    class_column: str | None = None,
    batch_size: int = 16,
    topk: int = 5,
    model_groups: list[list[str]] | None = None,
    cohort: str | None = None,
) -> dict[str, object]:
    """Build a single validated-enhancer manifest entry as a plain dict.

    All fields live at the entry level (not shared) so the entry can be combined
    with entries of other types in one manifest. The target-to-track mapping is
    seeded with every target label mapped to ``null`` for the user to fill in.

    Args:
        csv_path: Path to the enhancer CSV (becomes ``enhancer_table``).
        target_column: Column holding cell-type / target labels.
        model: Model reference. Omit to supply the model(s) at the shared
            ``manifest`` level instead (see :func:`prepare_evaluation_manifest`).
        name: Optional identity label (defaults to ``model`` at eval time).
        fasta_map: Assembly→FASTA-path mapping. Use ``{"_default": path}`` for
            single-assembly tables. Optional when ``sequence_column`` is set.
        sequence_column: Column with pre-extracted sequences; skips FASTA fetch.
        species_filter: Restrict label enumeration to these species.
        coord_column: Column with genomic coordinates.
        species_column: Column naming the assembly per row.
        enhancer_id_column: Column with unique enhancer identifiers.
        class_column: Experimental hit-class column. When ``None``, a column named
            ``"Class"`` is auto-detected from the CSV and seeded (with
            ``positive_class_prefixes``) so the eval computes ``is_positive`` /
            AUROC by default; pass a name to override, or omit the field from the
            YAML afterwards to disable.
        batch_size: Inference batch size written into the entry.
        topk: ``k`` for the top-k accuracy metric.
        model_groups: Groups of models that share a track vocabulary. When given,
            the entry emits a ``model_groups`` block instead of a flat ``model`` +
            ``target_to_track``; each group gets its own seeded mapping to fill
            in. Mutually exclusive with ``model``.
        cohort: Matched-comparison cohort written into the entry. Models fanned
            out from this entry (a ``model`` list or ``model_groups``) inherit it
            and are evaluated on the enhancer rows every one of them retains;
            omit it for an independent job.

    Returns:
        Entry dict ready to drop into ``manifest.entries``.

    Raises:
        ValueError: If neither ``fasta_map`` nor ``sequence_column`` is given,
            ``sequence_column`` is missing from the CSV, or both ``model`` and
            ``model_groups`` are given.
    """
    if model and model_groups:
        msg = "Provide either 'model' or 'model_groups', not both."
        logger.error(msg)
        raise ValueError(msg)
    fasta_map = dict(fasta_map or {})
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

    labels = _target_labels(df, target_column)
    entry: dict[str, object] = {"entry_type": VALIDATED_ENHANCER_ENTRY_TYPE}
    if name:
        entry["name"] = name
    if cohort:
        entry["cohort"] = cohort
    if model:
        entry["model"] = model
    entry["enhancer_table"] = str(csv_path)
    entry["coord_column"] = coord_column
    entry["species_column"] = species_column
    entry["enhancer_id_column"] = enhancer_id_column
    entry["target_column"] = target_column
    entry["batch_size"] = int(batch_size)
    entry["topk"] = int(topk)
    if sequence_column is not None:
        entry["sequence_column"] = sequence_column
    if fasta_map:
        entry["fasta"] = {str(key): str(value) for key, value in fasta_map.items()}
    if species_filter is not None:
        entry["species_filter"] = list(species_filter)
    resolved_class_column = class_column
    if resolved_class_column is None and DEFAULT_CLASS_COLUMN in df.columns:
        resolved_class_column = DEFAULT_CLASS_COLUMN
        logger.info(
            "Auto-detected class column '%s'; seeding class_column + positive_class_prefixes so the eval "
            "computes is_positive/AUROC (edit or delete them in the YAML to change).",
            DEFAULT_CLASS_COLUMN,
        )
    if resolved_class_column is not None:
        entry["class_column"] = resolved_class_column
        entry["positive_class_prefixes"] = list(DEFAULT_POSITIVE_CLASS_PREFIXES)
    if model_groups:
        entry["model_groups"] = [
            {"models": list(group), "target_to_track": dict.fromkeys(labels)} for group in model_groups
        ]
    else:
        entry["target_to_track"] = dict.fromkeys(labels)
    return entry


def build_stage1_entry(
    dataset: str,
    model: str | None = None,
    name: str | None = None,
    splits: list[str] | None = None,
    metrics: list[str] | None = None,
    eval_species: list[str] | None = None,
    inverse_transform: str | Mapping[str, object] | None = None,
    datamodule: str | None | _Omitted = _Omitted.VALUE,
    *,
    eval_tracks: list[str] | None | _Omitted = _Omitted.VALUE,
) -> dict[str, object]:
    """Build a single Stage 1 manifest entry as a plain dict.

    Args:
        dataset: Name of a ``conf/data/*`` config.
        model: Checkpoint path, model-zoo name, or HuggingFace id. Omit to supply
            the model(s) at the shared ``manifest`` level instead (see
            :func:`prepare_evaluation_manifest`).
        name: Optional identity label (defaults to ``model`` at eval time).
        splits: Splits to evaluate (defaults to ``["test"]``).
        metrics: Metric keys; omitted to use the evaluator defaults.
        eval_species: Species to score for multi-species datasets.
        inverse_transform: Opt into coverage-space reporting; ``"auto"`` reads the stored
            target-transform params, or an explicit transform-spec mapping.
        datamodule: Loading preset from ``conf/datamodule/*`` for dataset-only configs.
            Omit to inherit a shared manifest selector; pass ``None`` to disable it.
        eval_tracks: Ordered target names to score. Omit to inherit a shared selector;
            pass ``None`` to score all targets.

    Returns:
        Entry dict ready to drop into ``manifest.entries``.

    Raises:
        ValueError: If ``dataset``, ``datamodule``, or ``eval_tracks`` is invalid.
    """
    if not dataset:
        msg = "stage1 entry requires a non-empty 'dataset'."
        logger.error(msg)
        raise ValueError(msg)
    if (
        datamodule is not _Omitted.VALUE
        and datamodule is not None
        and (not isinstance(datamodule, str) or not datamodule.strip())
    ):
        msg = "stage1 'datamodule' must be a non-empty string or null."
        logger.error(msg)
        raise ValueError(msg)

    entry: dict[str, object] = {"entry_type": STAGE1_ENTRY_TYPE}
    if name:
        entry["name"] = name
    if model:
        entry["model"] = model
    entry["dataset"] = dataset
    if datamodule is not _Omitted.VALUE:
        entry["datamodule"] = datamodule
    entry["splits"] = list(splits) if splits else ["test"]
    if metrics:
        entry["metrics"] = list(metrics)
    if eval_species:
        entry["eval_species"] = list(eval_species)
    if eval_tracks is not _Omitted.VALUE:
        entry["eval_tracks"] = _validate_eval_tracks(eval_tracks, "stage1")
    if inverse_transform is not None:
        entry["inverse_transform"] = (
            inverse_transform if isinstance(inverse_transform, str) else dict(inverse_transform)
        )
    return entry


def render_manifest_yaml(
    entries: Sequence[Mapping[str, object]],
    shared: Mapping[str, object] | None = None,
) -> str:
    """Render entry dicts into a combined manifest YAML string.

    Args:
        entries: Entry dicts (e.g. from :func:`build_stage1_entry` /
            :func:`build_validated_enhancer_entry`).
        shared: Optional fields placed at the ``manifest`` level and merged into
            every entry by the evaluator. A shared ``model`` (string or list) is
            the idiom for running one model set across all entries; a list fans
            every entry out across the models.

    Returns:
        Manifest YAML with a documentation header.

    Raises:
        ValueError: If ``entries`` is empty.
    """
    if not entries:
        msg = "Cannot render a manifest with no entries."
        logger.error(msg)
        raise ValueError(msg)
    manifest_block: dict[str, object] = dict(shared or {})
    manifest_block["entries"] = [dict(entry) for entry in entries]
    cfg = OmegaConf.create({"manifest": manifest_block})
    return _COMBINED_HEADER + OmegaConf.to_yaml(cfg)


def prepare_evaluation_manifest(
    entries: Sequence[Mapping[str, object]],
    output_yaml: Path,
    shared: Mapping[str, object] | None = None,
) -> str:
    """Render and write a combined multi-entry evaluation manifest.

    Args:
        entries: Entry dicts mixing Stage 1 and validated-enhancer entries.
        output_yaml: Destination for the manifest YAML.
        shared: Optional ``manifest``-level fields merged into every entry (e.g.
            ``{"model": [...]}`` to benchmark a model set across all entries).

    Returns:
        The manifest YAML string that was written.
    """
    manifest_yaml = render_manifest_yaml(entries, shared=shared)
    output_yaml = Path(output_yaml)
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    output_yaml.write_text(manifest_yaml if manifest_yaml.endswith("\n") else manifest_yaml + "\n")
    logger.info("Wrote evaluation manifest with %d entries to %s", len(entries), output_yaml)
    return manifest_yaml


def main() -> None:
    """CLI entry point — scaffold a single validated-enhancer manifest stub.

    Reads the enhancer CSV, enumerates the labels in ``--target-column``, and
    writes a manifest YAML with ``target_to_track`` pre-seeded (every label mapped
    to ``null``) for the user to fill in. For combined multi-entry manifests
    (mixing Stage 1 and validated-enhancer entries, shared models, or model
    groups), use the library functions :func:`build_stage1_entry`,
    :func:`build_validated_enhancer_entry`, and :func:`prepare_evaluation_manifest`,
    or copy the example manifest in ``conf/eval/``.
    """
    parser = argparse.ArgumentParser(
        prog="python -m regrex.evaluation.prepare_manifest",
        description=(
            "Scaffold a validated-enhancer evaluation manifest from a CSV: "
            "enumerate the labels in --target-column and emit a stub YAML with "
            "target_to_track pre-filled for you to map to model tracks. Sequences "
            "are fetched at evaluation time via GenomicData using the FASTA paths "
            "and coordinate column, or read from --sequence-column when given."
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
    sys.stdout.write(manifest_yaml + "\n")


if __name__ == "__main__":
    main()
