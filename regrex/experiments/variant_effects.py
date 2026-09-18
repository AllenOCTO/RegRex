"""``VariantEffectExperiment``: config-driven, artifact-producing variant-effect runs.

The Phase 2 vertical slice of ``experiment_design_plan.md``: a config-driven facade over
the existing compute-core/runner split in
:mod:`regrex.inference_tasks.variant_effects`. This class adds config composition,
deterministic identity, a metadata-only preview, provenance, explicit output-path
control, and support for injecting live ``model``/``variants`` objects outside the
config. It contains no variant-effect science of its own: :meth:`VariantEffectExperiment.run`
delegates entirely to :func:`predict_variants` (pure compute core, used when live
``variants`` are injected) or :func:`run_variant_effects` (artifact runner, used when
variants are loaded from ``config``, producing the same TSV/ranking/plot artifacts as
the ``regrex/variant_effects.py`` CLI).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from regrex.experiments.compose import compose_experiment_config
from regrex.experiments.identity import compute_experiment_id
from regrex.experiments.paths import resolve_output_dir
from regrex.experiments.preview import ExperimentPreview, check_serializability
from regrex.experiments.provenance import build_provenance, resolve_run_config, write_provenance
from regrex.inference_tasks.variant_effects import (
    VariantEffectResult,
    normalize_target_idx,
    predict_variants,
    run_variant_effects,
)
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.data.variant_data import VariantData

logger = setup_logger(__name__)

#: Default top-level Hydra config composed by :meth:`VariantEffectExperiment.from_config`.
DEFAULT_CONFIG_NAME = "config_variant_effects"


class VariantEffectExperiment:
    """Config-driven variant-effect experiment.

    Args:
        config: Resolved experiment configuration, typically produced by
            `@hydra.main` (CLI) or :meth:`from_config` (notebooks/tests).
        model: An already-loaded model to use instead of instantiating
            `config.model`. Held on the experiment, never placed in `config`
            (see :meth:`preview`'s `non_serializable` report). Moved to the
            configured device when `run()` is called.
        variants: Already-loaded variant data to use instead of loading
            `config.variant_effects.vcf_file`/`gwas_file`. When provided,
            `run()` calls the pure `predict_variants` compute core directly
            and produces no TSV/plot artifacts (there is no runner-owned
            file to load); when omitted, `run()` delegates to
            `run_variant_effects`, which writes the full artifact set.
        output_dir: Explicit output directory, overriding the directory
            resolved from `config`/Hydra.
    """

    def __init__(
        self,
        config: DictConfig,
        *,
        model: BaseModel | None = None,
        variants: VariantData | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        self._config = config
        self._model = model
        self._variants = variants
        self._explicit_output_dir = Path(output_dir) if output_dir is not None else None

    @classmethod
    def from_inputs(
        cls,
        *,
        model: BaseModel,
        variants: VariantData,
        output: str | Path,
        target_indices: int | Sequence[int] | None = None,
        batch_size: int = 32,
        species: str | None = None,
        device: str | torch.device | None = None,
        seed: int = 42,
    ) -> VariantEffectExperiment:
        """Create a variant-effect experiment directly from loaded inputs without I/O.

        Args:
            model: Loaded model; no weights are loaded during construction.
            variants: Paired WT/ALT sequences and metadata compatible with the model.
            output: Directory for provenance; live inputs do not produce TSVs or plots.
            target_indices: Target index or indices to report, or None for all tracks.
            batch_size: Variants per inference batch; must be a positive integer.
            species: Required head name for multi-species models.
            device: Device used at run time, including "auto". None records the
                model's current device without moving it during construction.
            seed: Random seed applied when the experiment runs.

        Returns:
            An experiment with inspectable configuration. Injected model and variant
            data must be supplied again after reloading a saved configuration.

        Raises:
            ValueError: If batch_size is not a positive integer.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            message = "batch_size must be a positive integer"
            logger.error(message)
            raise ValueError(message)

        config = OmegaConf.create(
            {
                "name": "variant_effects",
                "seed": seed,
                "species": species,
                "device": str(device) if device is not None else str(next(model.parameters()).device),
                "hydra": {"run": {"dir": str(output)}},
                "variant_effects": {
                    "target_idx": normalize_target_idx(target_indices),
                    "batch_size": batch_size,
                },
            }
        )
        return cls(config=config, model=model, variants=variants)

    @classmethod
    def from_config(
        cls,
        overrides: Mapping[str, object] | None = None,
        *,
        config_name: str = DEFAULT_CONFIG_NAME,
        model: BaseModel | None = None,
        variants: VariantData | None = None,
        output_dir: str | Path | None = None,
        extra_overrides: Sequence[str] = (),
    ) -> VariantEffectExperiment:
        """Compose `config_name` via the Hydra Compose API and build an experiment.

        Args:
            overrides: Dotted-key/value pairs applied as Hydra overrides
                (`None` values are omitted, so the composed default wins).
            config_name: Name of a config under `conf/` (default
                `"config_variant_effects"`).
            model: See `__init__`.
            variants: See `__init__`.
            output_dir: See `__init__`.
            extra_overrides: Raw Hydra override strings applied after
                `overrides`, so explicit overrides always win.

        Returns:
            A `VariantEffectExperiment` over the composed config.
        """
        config = compose_experiment_config(config_name, overrides, extra_overrides=extra_overrides)
        return cls(config=config, model=model, variants=variants, output_dir=output_dir)

    @property
    def config(self) -> DictConfig:
        """The resolved experiment configuration."""
        return self._config

    @property
    def experiment_id(self) -> str:
        """Deterministic id computed from the scientific content of `config`.

        Stable across `save_config()` -> `from_config()` round-trips and across
        operational-only config changes (output paths, `hydra.*`, `trainer.devices`).
        """
        return compute_experiment_id(self._config)

    @property
    def output_dir(self) -> Path:
        """The run's output directory: the explicit override, else resolved from `config`."""
        if self._explicit_output_dir is not None:
            return self._explicit_output_dir
        return resolve_output_dir(self._config)

    def preview(self) -> ExperimentPreview:
        """Return a metadata-only summary of what `run()` would do, without doing it.

        Never instantiates `config.model`, never reads a VCF/FASTA/TSV file, and
        never mutates state. Reports injected `model`/`variants` as
        non-serializable (they block a headless/remote run) and the requested
        target-track/variant counts from config/injected metadata only.
        """
        non_serializable = check_serializability({"model": self._model, "variants": self._variants})
        ve_cfg = self._config.get("variant_effects")
        target_idx_cfg = ve_cfg.get("target_idx") if ve_cfg is not None else None
        target_indices = normalize_target_idx(target_idx_cfg)
        model_choice = (
            "<injected>" if self._model is not None else str(OmegaConf.select(self._config, "model._target_"))
        )
        resolved_choices = {
            "model": model_choice,
            "species": str(self._config.get("species")),
        }
        estimated_work: dict[str, int] = {
            "n_models": 1,
            "n_variants": len(self._variants) if self._variants is not None else -1,
            "n_target_tracks": len(target_indices) if target_indices is not None else -1,
        }
        return ExperimentPreview(
            experiment_id=self.experiment_id,
            output_dir=self.output_dir,
            resolved_choices=resolved_choices,
            non_serializable=non_serializable,
            compatibility=(),
            estimated_work=estimated_work,
        )

    def save_config(self, path: str | Path) -> Path:
        """Save the resolved config as YAML to `path`, creating parent directories.

        Returns:
            `path`, for chaining. Round-trips with `from_config`: composing the
            saved YAML's directory/name reproduces the same `experiment_id`.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(self._config, path)
        return path

    def run(self) -> VariantEffectResult:
        """Run variant-effect prediction, delegating all science to the shared task functions.

        Returns:
            The `VariantEffectResult` from `predict_variants` (injected
            `variants`) or `run_variant_effects` (config-loaded variants,
            including the resulting TSV/ranking/plot artifacts).
        """
        started_at = datetime.now()
        output_dir = self.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        seed = self._config.get("seed")
        if seed is not None:
            torch.manual_seed(seed)
        model = self._resolve_model()

        if self._variants is not None:
            ve_cfg = self._config.get("variant_effects")
            target_indices = normalize_target_idx(ve_cfg.get("target_idx") if ve_cfg is not None else None)
            batch_size = ve_cfg.get("batch_size", 32) if ve_cfg is not None else 32
            result = predict_variants(
                model,
                self._variants,
                target_indices=target_indices,
                batch_size=batch_size,
                species=self._config.get("species"),
            )
        else:
            result = run_variant_effects(model, self._config, output_dir)

        provenance = build_provenance(
            resolve_run_config(self._config),
            self.experiment_id,
            started_at=started_at,
            completed_at=datetime.now(),
            seed=seed,
            device=str(next(model.parameters()).device),
        )
        write_provenance(output_dir, provenance)
        return result

    def _resolve_model(self) -> BaseModel:
        """Place either the injected or instantiated model on the configured device."""
        model = self._model
        if model is None:
            model = hydra.utils.instantiate(self._config.model)
            model.eval()
        model.to(self._resolve_device())
        return model

    def _resolve_device(self) -> str:
        """Resolve `config.device`, mapping `"auto"` to CUDA when available (unchanged from the CLI)."""
        device_cfg = self._config.get("device", "auto")
        if device_cfg == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return str(device_cfg)
