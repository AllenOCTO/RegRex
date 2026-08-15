"""Human-readable per-track bound artifacts for sequence generation."""

import csv
import json
import math
from collections.abc import Mapping
from pathlib import Path

import yaml

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _validate_bounds(raw_bounds: Mapping[object, object], path: Path) -> dict[str, float]:
    bounds: dict[str, float] = {}
    for raw_name, raw_value in raw_bounds.items():
        if not isinstance(raw_name, str) or not raw_name:
            msg = f"Bound artifact {path} contains an invalid track name {raw_name!r}"
            logger.error(msg)
            raise ValueError(msg)
        name = raw_name
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float, str)):
            msg = f"Bound for track {name!r} in {path} must be numeric, got {raw_value!r}"
            logger.error(msg)
            raise ValueError(msg)
        try:
            value = float(raw_value)
        except ValueError as error:
            msg = f"Bound for track {name!r} in {path} must be numeric, got {raw_value!r}"
            logger.error(msg)
            raise ValueError(msg) from error
        if not math.isfinite(value):
            msg = f"Bound for track {name!r} in {path} must be finite, got {value}"
            logger.error(msg)
            raise ValueError(msg)
        bounds[name] = value
    if not bounds:
        msg = f"Bound artifact {path} must contain at least one track"
        logger.error(msg)
        raise ValueError(msg)
    return bounds


def load_track_bounds(path: str | Path) -> dict[str, float]:
    """Load per-track numeric bounds from YAML, JSON, or TSV.

    YAML and JSON files must be mappings from track name to numeric bound. TSV
    files must contain ``track_name`` and ``upper_bound`` columns.

    Args:
        path: Human-readable bound artifact path.

    Returns:
        Mapping from track name to finite numeric bound.

    Raises:
        FileNotFoundError: If the artifact does not exist.
        ValueError: If the format or values are invalid.
    """
    artifact_path = Path(path)
    if not artifact_path.is_file():
        msg = f"Track-bound artifact does not exist: {artifact_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    suffix = artifact_path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        with artifact_path.open() as handle:
            raw_bounds = yaml.safe_load(handle)
    elif suffix == ".json":
        with artifact_path.open() as handle:
            raw_bounds = json.load(handle)
    elif suffix == ".tsv":
        raw_bounds = {}
        with artifact_path.open(newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            required_columns = {"track_name", "upper_bound"}
            if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
                msg = f"TSV bound artifact {artifact_path} must contain columns {sorted(required_columns)}"
                logger.error(msg)
                raise ValueError(msg)
            for row in reader:
                name = row["track_name"]
                if name in raw_bounds:
                    msg = f"TSV bound artifact {artifact_path} contains duplicate track {name!r}"
                    logger.error(msg)
                    raise ValueError(msg)
                raw_bounds[name] = row["upper_bound"]
    else:
        msg = f"Unsupported track-bound artifact format {suffix!r}; expected .yaml, .yml, .json, or .tsv"
        logger.error(msg)
        raise ValueError(msg)

    if not isinstance(raw_bounds, Mapping):
        msg = f"Bound artifact {artifact_path} must contain a mapping keyed by track name"
        logger.error(msg)
        raise ValueError(msg)
    return _validate_bounds(raw_bounds, artifact_path)
