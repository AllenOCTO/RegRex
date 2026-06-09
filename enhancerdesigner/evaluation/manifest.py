"""Manifest entry parsing and validation for evaluation runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class EvalEntry:
    """Base entry type for all evaluation tasks."""

    entry_type: str
    model: str
    metrics: list[str] = field(default_factory=list)


@dataclass
class ValidatedEnhancerEntry(EvalEntry):
    """Manifest entry for validated natural enhancer evaluation."""

    enhancer_table: Path = Path("")
    sequence_column: str = "enhancer_sequence"
    enhancer_id_column: str = "Enhancer ID"
    target_column: str = "Primary TCP"
    target_to_track: dict[str, str | None] = field(default_factory=dict)
    species_filter: list[str] | None = None
    species: str | None = None
    batch_size: int = 16
    topk: int = 5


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


def _resolve_track_names(model: BaseModel, species: str | None) -> list[str]:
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


def validate_validated_enhancer_entry(entry: ValidatedEnhancerEntry, model: BaseModel) -> None:
    """Validate table/mapping consistency for a validated-enhancer entry."""
    table = load_table(entry.enhancer_table)

    required_columns = [entry.sequence_column, entry.enhancer_id_column, entry.target_column]
    missing_columns = [column for column in required_columns if column not in table.columns]
    if missing_columns:
        msg = f"Missing required columns in enhancer_table {entry.enhancer_table}: {missing_columns}"
        logger.error(msg)
        raise ValueError(msg)

    if entry.species_filter is not None:
        if "Species" not in table.columns:
            msg = "species_filter is set but enhancer_table has no 'Species' column."
            logger.error(msg)
            raise ValueError(msg)
        table = table[table["Species"].isin(entry.species_filter)].copy()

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

    known_tracks = set(_resolve_track_names(model=model, species=entry.species))
    mapped_tracks = {track_name for track_name in entry.target_to_track.values() if track_name is not None}
    unknown_tracks = sorted(mapped_tracks - known_tracks)
    if unknown_tracks:
        msg = f"target_to_track contains track names not in model.target_names: {unknown_tracks}"
        logger.error(msg)
        raise ValueError(msg)


def load_validated_enhancer_entry(
    entry_cfg: Mapping[str, object] | DictConfig, model: BaseModel
) -> ValidatedEnhancerEntry:
    """Create and validate a :class:`ValidatedEnhancerEntry` from config."""
    if isinstance(entry_cfg, DictConfig):
        raw = dict(OmegaConf.to_container(entry_cfg, resolve=True))
    else:
        raw = dict(entry_cfg)
    metrics = [
        "validated_enhancer_top1_accuracy",
        "validated_enhancer_topk_accuracy",
        "validated_enhancer_target_rank",
        "validated_enhancer_specificity_ratio",
    ]
    entry = ValidatedEnhancerEntry(
        entry_type=str(raw.get("entry_type", "validated_enhancer_eval")),
        model=str(raw["model"]),
        metrics=list(raw.get("metrics", metrics)),
        enhancer_table=Path(str(raw["enhancer_table"])),
        sequence_column=str(raw["sequence_column"]),
        enhancer_id_column=str(raw["enhancer_id_column"]),
        target_column=str(raw["target_column"]),
        target_to_track=dict(raw.get("target_to_track", {})),
        species_filter=list(raw.get("species_filter", [])) if raw.get("species_filter") is not None else None,
        species=str(raw["species"]) if raw.get("species") is not None else None,
        batch_size=int(raw.get("batch_size", 16)),
        topk=int(raw.get("topk", 5)),
    )
    validate_validated_enhancer_entry(entry=entry, model=model)
    return entry
