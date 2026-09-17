"""``DataPreparationJob``: a thin, previewable, provenance-tracked wrapper over zarr_build.

This module adds no second preprocessing algorithm. All science stays in
:func:`regrex.data.zarr_build.build_from_cfg`; the Hydra CLI
(``python -m regrex.data.zarr_build``) and :meth:`DataPreparationJob.run` both call that
same function, so there is exactly one build implementation. ``DataPreparationJob`` only
adds the uniform, config-driven job surface (``config``, ``experiment_id``, ``preview``,
``save_config``, ``run``) built entirely from the ``regrex.experiments`` foundation
helpers (identity, provenance, preview, compose).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

from omegaconf import DictConfig, OmegaConf

from regrex.data.zarr_build import build_from_cfg
from regrex.experiments.compose import compose_experiment_config
from regrex.experiments.identity import DEFAULT_EXCLUDED_KEY_NAMES, compute_experiment_id
from regrex.experiments.preview import (
    CompatibilityIssue,
    ExperimentPreview,
    check_serializability,
)
from regrex.experiments.provenance import Provenance, build_provenance, write_provenance
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

#: Name of the top-level Hydra config this job composes by default (``conf/data_preprocess.yaml``).
DEFAULT_CONFIG_NAME = "data_preprocess"


@dataclass(frozen=True)
class DataPreparationResult:
    """Typed result of a completed :meth:`DataPreparationJob.run`."""

    config: DictConfig
    experiment_id: str
    output_dir: Path
    provenance: Provenance
    provenance_path: Path


class DataPreparationJob:
    """Config-driven job wrapping the existing ``regrex.data.zarr_build`` build.

    ``output_dir`` is the explicit ``preprocess.out_zarr`` path from config -- the dataset
    store itself -- not a template-derived run directory, matching the existing CLI's
    behaviour (``build_from_cfg`` already writes there).
    """

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    @classmethod
    def from_inputs(
        cls,
        *,
        fasta: str | Path,
        regions: str | Path,
        tracks: Mapping[str, str | Path],
        species: str,
        output: str | Path,
        sequence_length: int,
        bin_size: int | None = None,
        batch_size: int = 64,
        aggregation_method: Literal["mean", "sum"] = "mean",
        chrom_mapping: str | Path | None = None,
    ) -> DataPreparationJob:
        """Create a single-species job without constructing a configuration manually.

        Args:
            fasta: Reference genome FASTA path.
            regions: BED path defining the regions to process.
            tracks: Output track names mapped to BigWig paths, in target order.
            species: Name of the species group in the output store.
            output: Destination Zarr store path.
            sequence_length: Input sequence window length in base pairs.
            bin_size: Target bin width in base pairs; None scores each original
                BED region as a single bin.
            batch_size: Number of regions processed per batch.
            aggregation_method: Reduction applied to BigWig signal within each bin.
            chrom_mapping: Optional chromosome-name mapping file.

        Returns:
            A job with an inspectable, saveable configuration. No input files are read.

        Raises:
            ValueError: Species or tracks are empty, sizes are not positive integers,
                or the aggregation method is unsupported.
        """
        if not species.strip() or not tracks or any(not name.strip() for name in tracks):
            message = "species and tracks must contain non-empty names"
            logger.error(message)
            raise ValueError(message)
        sizes = {"sequence_length": sequence_length, "batch_size": batch_size}
        if bin_size is not None:
            sizes["bin_size"] = bin_size
        for name, value in sizes.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                message = f"{name} must be a positive integer"
                logger.error(message)
                raise ValueError(message)
        if aggregation_method not in ("mean", "sum"):
            message = "aggregation_method must be 'mean' or 'sum'"
            logger.error(message)
            raise ValueError(message)

        return cls(
            OmegaConf.create(
                {
                    "preprocess": {
                        "out_zarr": str(output),
                        "sequence_length": sequence_length,
                        "bin_size": bin_size,
                        "batch_size": batch_size,
                        "aggregation_method": aggregation_method,
                        "species": {
                            species: {
                                "fasta": str(fasta),
                                "bed": str(regions),
                                "bigwigs": {name: str(path) for name, path in tracks.items()},
                                "chrom_mapping": str(chrom_mapping) if chrom_mapping is not None else None,
                            }
                        },
                    }
                }
            )
        )

    @classmethod
    def from_config(
        cls,
        config_name: str = DEFAULT_CONFIG_NAME,
        overrides: Mapping[str, object] | None = None,
        *,
        extra_overrides: Sequence[str] = (),
    ) -> DataPreparationJob:
        """Compose ``config_name`` via the Hydra Compose API and build a job from it.

        Args:
            config_name: Name of a top-level config under ``conf/`` (without ``.yaml``).
            overrides: Dotted-key/value pairs applied to the composed config; a ``None``
                value keeps the composed default (see
                :func:`regrex.experiments.compose.compose_experiment_config`).
            extra_overrides: Raw Hydra override strings applied after ``overrides``, so
                they always take precedence.

        Returns:
            A job wrapping the resolved config.
        """
        config = compose_experiment_config(config_name, overrides, extra_overrides=extra_overrides)
        return cls(config)

    @property
    def experiment_id(self) -> str:
        """Deterministic id for the scientific content of ``self.config``."""
        return compute_experiment_id(
            cast(dict, OmegaConf.to_container(self.config, resolve=True)),
            excluded_key_names=DEFAULT_EXCLUDED_KEY_NAMES | {"out_zarr"},
        )

    @property
    def output_dir(self) -> Path:
        """Explicit output path: the configured zarr store, not a derived run directory."""
        return Path(str(self.config.preprocess.out_zarr))

    def preview(self) -> ExperimentPreview:
        """Return a metadata-only preview: no filesystem or zarr I/O is performed."""
        preprocess_cfg = self.config.preprocess
        compatibility: list[CompatibilityIssue] = []

        species = dict(preprocess_cfg.get("species") or {})
        if not species:
            compatibility.append(
                CompatibilityIssue(
                    severity="error",
                    code="no_species_configured",
                    message="preprocess.species is empty; at least one species is required to build a dataset",
                )
            )
        if not preprocess_cfg.get("sequence_length"):
            compatibility.append(
                CompatibilityIssue(
                    severity="error",
                    code="missing_sequence_length",
                    message="preprocess.sequence_length is required to build a dataset",
                )
            )
        if preprocess_cfg.get("alignment_dir") and len(species) < 2:
            compatibility.append(
                CompatibilityIssue(
                    severity="warning",
                    code="alignment_dir_needs_multiple_species",
                    message="preprocess.alignment_dir is set but fewer than two species are configured; "
                    "cross-species similarity will not be computed",
                )
            )

        estimated_work = {
            "n_species": len(species),
            "n_bigwigs": sum(len(spec.get("bigwigs") or {}) for spec in species.values()),
        }
        non_serializable = check_serializability({"config": self.config})

        return ExperimentPreview(
            experiment_id=self.experiment_id,
            output_dir=self.output_dir,
            non_serializable=non_serializable,
            compatibility=tuple(compatibility),
            estimated_work=estimated_work,
        )

    def save_config(self, path: str | Path) -> Path:
        """Save the resolved config to ``path`` (creating parent directories as needed)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(self.config, path)
        return path

    def run(self) -> DataPreparationResult:
        """Build the dataset by delegating to ``build_from_cfg`` and write provenance.

        This is the same code path as ``python -m regrex.data.zarr_build``: both call
        ``build_from_cfg`` with the resolved ``preprocess`` config, so results are
        identical for the same configuration.
        """
        started_at = datetime.now(UTC)
        experiment_id = self.experiment_id
        output_dir = self.output_dir

        preprocess_cfg = cast(dict, OmegaConf.to_container(self.config.preprocess, resolve=True))
        build_from_cfg(preprocess_cfg)
        logger.info("DataPreparationJob %s wrote dataset to %s", experiment_id, output_dir)

        completed_at = datetime.now(UTC)
        provenance = build_provenance(
            cast(dict, OmegaConf.to_container(self.config, resolve=True)),
            experiment_id,
            started_at=started_at,
            completed_at=completed_at,
        )
        provenance_path = write_provenance(output_dir, provenance)

        return DataPreparationResult(
            config=self.config,
            experiment_id=experiment_id,
            output_dir=output_dir,
            provenance=provenance,
            provenance_path=provenance_path,
        )
