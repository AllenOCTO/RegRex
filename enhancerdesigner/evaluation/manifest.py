"""Evaluation manifest — declares what to evaluate.

An :class:`EvalManifest` is a list of :class:`EvalEntry` objects, each describing
one model × dataset × split(s) evaluation job. Entries reference existing Hydra
configs by name and are materialized at evaluation time.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf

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
    def from_config(cls, cfg: DictConfig | dict[str, Any]) -> "EvalManifest":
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
