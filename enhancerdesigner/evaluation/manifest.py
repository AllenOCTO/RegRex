"""Evaluation manifest — declares what to evaluate.

An :class:`EvalManifest` is a list of :class:`EvalEntry` objects, each describing
one model × dataset × split(s) evaluation job. Entries reference existing Hydra
configs by name and are materialized at evaluation time.

:class:`ValidatedEnhancerEntry` extends the manifest for validated natural enhancer
evaluation, where the user supplies an explicit label-to-track mapping.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import DictConfig, ListConfig, OmegaConf

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

# Default metrics applied when an entry does not specify any.
DEFAULT_METRICS: list[str] = [
    "pearson_per_target",
    "mae",
    "mse",
    "cosine",
]


@dataclass
class EvalEntry:
    """A single evaluation job: one model checkpoint on one dataset/split(s).

    Args:
        name: Human-readable identifier for this evaluation entry.
        checkpoint: Path to a Lightning ``.ckpt`` file.
        dataset: Name of a ``conf/data/*`` config (resolved by Hydra compose).
        splits: Which data splits to evaluate on.
        metrics: Which metrics to compute (keys into :data:`METRIC_REGISTRY`).
        eval_species: Species whose data to score (for multi-species datasets).
        model_species: Head to route predictions through (multi-species models).
            Reserved for stage 2+ (multi-head routing); currently unused.
    """

    name: str
    checkpoint: str
    dataset: str
    splits: list[str] = field(default_factory=lambda: ["test"])
    metrics: list[str] = field(default_factory=lambda: list(DEFAULT_METRICS))
    eval_species: list[str] | None = None
    model_species: str | None = None


@dataclass
class EvalManifest:
    """Collection of evaluation entries loaded from config.

    Args:
        entries: List of evaluation entries.
    """

    entries: list[EvalEntry]

    @classmethod
    def from_config(cls, cfg: DictConfig | dict[str, Any]) -> EvalManifest:
        """Build a manifest from a Hydra config subtree.

        Expects ``cfg.entries`` to be a list of dicts, each mapping to
        :class:`EvalEntry` fields.

        Args:
            cfg: Hydra config (or plain dict) with an ``entries`` key.

        Returns:
            Parsed manifest.

        Raises:
            ValueError: If config is missing required fields or malformed.
        """
        if isinstance(cfg, DictConfig):
            raw_entries = OmegaConf.to_container(cfg.get("entries", []), resolve=True)
        else:
            raw_entries = cfg.get("entries", [])

        if not raw_entries:
            logger.error("Manifest config contains no entries")
            raise ValueError("Manifest config must contain at least one entry under 'entries'")

        entries: list[EvalEntry] = []
        for i, raw in enumerate(raw_entries):
            if not isinstance(raw, dict):
                logger.error("Entry %d is not a dict: %s", i, type(raw))
                raise ValueError(f"Entry {i} must be a dict, got {type(raw)}")

            missing = [k for k in ("name", "checkpoint", "dataset") if k not in raw]
            if missing:
                logger.error("Entry %d missing required fields: %s", i, missing)
                raise ValueError(f"Entry {i} missing required fields: {missing}")

            # Normalize list fields that might come as ListConfig
            splits = raw.get("splits", ["test"])
            if isinstance(splits, (ListConfig, list)):
                splits = list(splits)

            metrics = raw.get("metrics", list(DEFAULT_METRICS))
            if isinstance(metrics, (ListConfig, list)):
                metrics = list(metrics)

            eval_species = raw.get("eval_species")
            if isinstance(eval_species, (ListConfig, list)):
                eval_species = list(eval_species)

            entry = EvalEntry(
                name=raw["name"],
                checkpoint=raw["checkpoint"],
                dataset=raw["dataset"],
                splits=splits,
                metrics=metrics,
                eval_species=eval_species,
                model_species=raw.get("model_species"),
            )

            # Validate checkpoint path exists
            if not Path(entry.checkpoint).exists():
                logger.warning("Checkpoint not found for entry '%s': %s", entry.name, entry.checkpoint)

            entries.append(entry)

        logger.info("Loaded manifest with %d entries", len(entries))
        return cls(entries=entries)


# ---------------------------------------------------------------------------
# Validated-enhancer evaluation entry
# ---------------------------------------------------------------------------


@dataclass
class ValidatedEnhancerEntry:
    """Manifest entry for validated natural enhancer evaluation.

    Sequences come from one of two sources:

    1. If ``sequence_column`` is set and present in the table, the column is
       read directly. Each sequence must equal ``model.input_length`` in
       length; rows that do not match are reported in the skipped table.
    2. Otherwise sequences are fetched from genome FASTA(s) using coordinates
       in the enhancer table.

    Args:
        entry_type: Must be ``"validated_enhancer_eval"``.
        model: Model name from the model zoo.
        metrics: Metric names to compute.
        enhancer_table: Path to a ``.csv`` or ``.parquet`` file with enhancer data.
        sequence_column: Optional column containing pre-extracted DNA sequence
            strings. When set, ``fasta`` is not required.
        fasta: Mapping from species/assembly name to FASTA path. Use the
            single key ``"_default"`` for single-assembly tables
            (``species_column`` is ignored in that case).
        coord_column: Column containing ``chr:start-end`` coordinates.
        species_column: Column naming the assembly per row (used when
            ``fasta`` contains multiple assemblies).
        enhancer_id_column: Column containing unique enhancer identifiers.
        target_column: Column containing cell-type / target labels.
        target_to_track: Mapping from target label to a model track name, a list
            of track names (multi-track target), or ``None``/empty list to
            explicitly skip rows with that label.
        species_filter: Optional list of species to keep (requires a ``Species`` column).
        species: Species key for multi-species models (passed to ``forward_onehot``).
        batch_size: Batch size for inference.
        topk: ``k`` for top-k accuracy metric.
        class_column: Optional column containing experimental hit-class labels
            (e.g., ``On_Target_strong`` / ``Off_Target_weak`` / ``No_Labeling_none``).
            When set, rows whose value starts with any prefix in
            ``positive_class_prefixes`` are treated as true positives for AUROC;
            ranking/accuracy plots restrict to those rows.
        positive_class_prefixes: Prefixes that identify positive (true target hit)
            rows in ``class_column``. A row is positive iff its class value starts
            with any of these prefixes. Defaults to ``["On_Target"]``. May be
            specified in YAML as a single string or a list.
    """

    entry_type: str
    model: str
    fasta: dict[str, str] = field(default_factory=dict)
    sequence_column: str | None = None
    metrics: list[str] = field(default_factory=list)
    enhancer_table: Path = field(default_factory=lambda: Path(""))
    coord_column: str = "Coordinates"
    species_column: str = "Species"
    enhancer_id_column: str = "Enhancer ID"
    target_column: str = "Primary TCP"
    target_to_track: dict[str, list[str]] = field(default_factory=dict)
    species_filter: list[str] | None = None
    species: str | None = None
    batch_size: int = 16
    topk: int = 5
    class_column: str | None = None
    positive_class_prefixes: list[str] = field(default_factory=lambda: ["On_Target"])


def load_table(table_path: Path) -> pd.DataFrame:
    """Load a CSV or parquet enhancer table from disk."""
    suffix = table_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(table_path)
    if suffix == ".parquet":
        return pd.read_parquet(table_path)
    msg = f"Unsupported enhancer_table format: {table_path}. Expected .csv or .parquet."
    logger.error(msg)
    raise ValueError(msg)


def _resolve_track_names_for_entry(model: BaseModel, species: str | None) -> list[str]:
    target_names = model.target_names
    if isinstance(target_names, dict):
        if species is None:
            msg = "Validated enhancer evaluation requires `species` when model.target_names is a dict."
            logger.error(msg)
            raise ValueError(msg)
        if species not in target_names:
            available = sorted(target_names)
            msg = f"Unknown species '{species}' for model target names. Available species: {available}"
            logger.error(msg)
            raise ValueError(msg)
        return target_names[species]
    return target_names


def _normalize_track_value(label: str, value: object) -> list[str]:
    """Coerce a ``target_to_track`` value to a list of track names.

    ``None`` and empty list both indicate "skip rows with this label".
    A bare string is wrapped into a single-element list.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, ListConfig)):
        tracks = [str(track) for track in value]
        if any(not track for track in tracks):
            msg = f"target_to_track['{label}'] contains an empty track name"
            logger.error(msg)
            raise ValueError(msg)
        return tracks
    msg = f"target_to_track['{label}'] must be null, a string, or a list of strings; got {type(value).__name__}"
    logger.error(msg)
    raise ValueError(msg)


def validate_validated_enhancer_entry(entry: ValidatedEnhancerEntry, model: BaseModel) -> None:
    """Validate table/mapping consistency for a validated-enhancer entry."""
    table = load_table(entry.enhancer_table)

    required_columns = [entry.enhancer_id_column, entry.target_column]
    if entry.sequence_column is None:
        required_columns.append(entry.coord_column)
    else:
        required_columns.append(entry.sequence_column)
    missing_columns = [column for column in required_columns if column not in table.columns]
    if missing_columns:
        msg = f"Missing required columns in enhancer_table {entry.enhancer_table}: {missing_columns}"
        logger.error(msg)
        raise ValueError(msg)

    if entry.sequence_column is None:
        if not entry.fasta:
            msg = (
                "validated_enhancer_eval entry must declare either 'sequence_column' "
                "or at least one fasta path under 'fasta'."
            )
            logger.error(msg)
            raise ValueError(msg)

        missing_fastas = [path for path in entry.fasta.values() if not Path(path).exists()]
        if missing_fastas:
            msg = f"FASTA paths declared in entry.fasta do not exist: {missing_fastas}"
            logger.error(msg)
            raise ValueError(msg)

        multi_assembly = not (len(entry.fasta) == 1 and "_default" in entry.fasta)
        if multi_assembly and entry.species_column not in table.columns:
            msg = (
                f"fasta has multiple assemblies but species_column '{entry.species_column}' "
                f"is missing from {entry.enhancer_table}"
            )
            logger.error(msg)
            raise ValueError(msg)

    if entry.species_filter is not None:
        if entry.species_column not in table.columns:
            msg = f"species_filter is set but enhancer_table has no '{entry.species_column}' column."
            logger.error(msg)
            raise ValueError(msg)
        table = table[table[entry.species_column].isin(entry.species_filter)].copy()

    unique_targets = set(table[entry.target_column].dropna().astype(str).unique().tolist())
    mapping_keys = set(entry.target_to_track.keys())

    missing_keys = sorted(unique_targets - mapping_keys)
    if missing_keys:
        msg = f"target_to_track is missing keys for labels: {missing_keys}"
        logger.error(msg)
        raise ValueError(msg)

    extra_keys = sorted(mapping_keys - unique_targets)
    if extra_keys:
        msg = f"target_to_track contains extra keys not present in table targets: {extra_keys}"
        logger.error(msg)
        raise ValueError(msg)

    known_tracks = set(_resolve_track_names_for_entry(model=model, species=entry.species))
    mapped_tracks = {track for tracks in entry.target_to_track.values() for track in tracks}
    unknown_tracks = sorted(mapped_tracks - known_tracks)
    if unknown_tracks:
        msg = f"target_to_track contains track names not in model.target_names: {unknown_tracks}"
        logger.error(msg)
        raise ValueError(msg)

    if entry.class_column is not None and entry.class_column not in table.columns:
        msg = f"class_column '{entry.class_column}' not found in enhancer_table {entry.enhancer_table}"
        logger.error(msg)
        raise ValueError(msg)


def _normalize_positive_class_prefixes(raw: Mapping[str, object]) -> list[str]:
    """Accept either a single string or a list for ``positive_class_prefixes``.

    Also accepts the legacy singular key ``positive_class_prefix`` (string) for
    backwards compatibility with older manifest files.
    """
    if "positive_class_prefixes" in raw:
        value = raw["positive_class_prefixes"]
    elif "positive_class_prefix" in raw:
        value = raw["positive_class_prefix"]
    else:
        return ["On_Target"]
    if value is None:
        return ["On_Target"]
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, ListConfig)):
        prefixes = [str(item) for item in value]
        if not prefixes or any(not p for p in prefixes):
            msg = f"positive_class_prefixes must be a non-empty list of non-empty strings; got {list(value)!r}"
            logger.error(msg)
            raise ValueError(msg)
        return prefixes
    msg = f"positive_class_prefixes must be a string or list of strings; got {type(value).__name__}"
    logger.error(msg)
    raise ValueError(msg)


def load_validated_enhancer_entry(
    entry_cfg: Mapping[str, object] | DictConfig, model: BaseModel
) -> ValidatedEnhancerEntry:
    """Create and validate a :class:`ValidatedEnhancerEntry` from config.

    Args:
        entry_cfg: Raw config mapping (Hydra ``DictConfig`` or plain dict).
        model: Loaded model; used to validate ``target_to_track`` values.

    Returns:
        Validated :class:`ValidatedEnhancerEntry`.

    Raises:
        ValueError: If the config is invalid or mapping references unknown tracks.
    """
    raw = (
        dict(OmegaConf.to_container(entry_cfg, resolve=True)) if isinstance(entry_cfg, DictConfig) else dict(entry_cfg)
    )
    metrics = [
        "validated_enhancer_top1_accuracy",
        "validated_enhancer_topk_accuracy",
        "validated_enhancer_target_rank",
        "validated_enhancer_specificity_ratio",
        "validated_enhancer_top1_top2_gap",
    ]
    raw_mapping = raw.get("target_to_track", {}) or {}
    target_to_track = {
        str(label): _normalize_track_value(label=str(label), value=value) for label, value in raw_mapping.items()
    }
    raw_fasta = raw.get("fasta", {}) or {}
    if not isinstance(raw_fasta, dict):
        msg = f"'fasta' must be a mapping of assembly to path; got {type(raw_fasta).__name__}"
        logger.error(msg)
        raise ValueError(msg)
    fasta = {str(key): str(value) for key, value in raw_fasta.items()}
    entry = ValidatedEnhancerEntry(
        entry_type=str(raw.get("entry_type", "validated_enhancer_eval")),
        model=str(raw["model"]),
        fasta=fasta,
        sequence_column=str(raw["sequence_column"]) if raw.get("sequence_column") is not None else None,
        metrics=list(raw.get("metrics", metrics)),
        enhancer_table=Path(str(raw["enhancer_table"])),
        coord_column=str(raw.get("coord_column", "Coordinates")),
        species_column=str(raw.get("species_column", "Species")),
        enhancer_id_column=str(raw["enhancer_id_column"]),
        target_column=str(raw["target_column"]),
        target_to_track=target_to_track,
        species_filter=list(raw["species_filter"]) if raw.get("species_filter") is not None else None,
        species=str(raw["species"]) if raw.get("species") is not None else None,
        batch_size=int(raw.get("batch_size", 16)),
        topk=int(raw.get("topk", 5)),
        class_column=str(raw["class_column"]) if raw.get("class_column") is not None else None,
        positive_class_prefixes=_normalize_positive_class_prefixes(raw),
    )
    validate_validated_enhancer_entry(entry=entry, model=model)
    return entry
