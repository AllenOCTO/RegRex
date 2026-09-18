"""Config-driven interpretation experiment facade.

This is the config-backed vertical slice over the shared interpretation runner in
``regrex.inference_tasks.interpretation``. It mirrors the existing experiment
patterns: deterministic identity, ``from_config`` composition, metadata-only
preview, explicit output-dir control, and support for injecting live model and
sequence-data objects outside the config.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from regrex.data.base import BaseSequenceData
from regrex.experiments.compose import compose_experiment_config
from regrex.experiments.identity import compute_experiment_id
from regrex.experiments.paths import resolve_output_dir
from regrex.experiments.preview import CompatibilityIssue, ExperimentPreview, check_serializability
from regrex.experiments.provenance import Provenance
from regrex.inference_tasks.interpretation import resolve_interpretation_task, run_interpretation
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

DEFAULT_CONFIG_NAME = "config_interpret"


@dataclass(frozen=True)
class InterpretationExperimentResult:
    """Result returned by :meth:`InterpretationExperiment.run`."""

    task: str
    experiment_id: str
    output_dir: Path
    provenance: Provenance
    artifacts: dict[str, Path]
    notes: tuple[str, ...]

    @property
    def config(self) -> dict[str, object]:
        """Canonicalized scientific config, sourced from provenance."""
        return self.provenance.config


class InterpretationExperiment:
    """Config-driven interpretation experiment.

    Args:
        config: Resolved experiment configuration, typically produced by
            ``@hydra.main`` or :meth:`from_config`.
        model: Optional already-loaded model. When provided, ``config.model`` is
            not instantiated.
        seq_data: Optional already-loaded sequence data. When provided,
            ``config.data`` is not read and no sequence file is loaded.
        output_dir: Explicit output directory, overriding the directory resolved
            from ``config``/Hydra.
    """

    def __init__(
        self,
        config: DictConfig,
        *,
        model: BaseModel | None = None,
        seq_data: BaseSequenceData | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        self._config = config
        self._model = model
        self._seq_data = seq_data
        self._explicit_output_dir = Path(output_dir) if output_dir is not None else None

    @classmethod
    def from_inputs(
        cls,
        *,
        model: BaseModel,
        seq_data: BaseSequenceData,
        output: str | Path,
        task: str = "contributions",
        task_options: Mapping[str, object] | None = None,
        species: str | None = None,
        device: str | torch.device | None = None,
        seed: int = 42,
    ) -> InterpretationExperiment:
        """Build an experiment from loaded inputs and the selected bundled task preset.

        Args:
            model: Already-loaded model; no weights are loaded during construction.
            seq_data: Compatible sequence container, with optional metadata.
            output: Directory for task outputs and provenance.
            task: Interpretation task name; defaults to contributions.
            task_options: Settings merged into the selected task section, such as
                method, target_idx, n_sequences, or batch_size. Nested mappings merge.
            species: Required head name for multi-species models.
            device: Requested device, or None to record the model's current device.
                "auto" selects CUDA when available at construction time, else CPU.
            seed: Random seed applied when the experiment runs.

        Returns:
            An experiment with editable configuration. Construction reads bundled
            presets only: no sequence files, model loading, prediction, or output
            creation. Saved configuration requires reinjecting the live inputs.

        Raises:
            ValueError: If task is not a supported interpretation task.
        """
        task = resolve_interpretation_task({"task": task})
        config = compose_experiment_config(
            DEFAULT_CONFIG_NAME,
            {"task": task},
            extra_overrides=["~model"],
            return_hydra_config=False,
        )
        OmegaConf.set_struct(config, False)
        parameter = next(model.parameters(), None)
        model_device = parameter.device if parameter is not None else seq_data.model_device
        config.task = task
        config.species = species
        config.seed = seed
        config.device = _resolve_device(str(device)) if device is not None else str(model_device)
        config.data.file_path = None
        config.hydra = {"run": {"dir": str(output)}}
        if "species" in config[task]:
            config[task].species = species
        config[task] = OmegaConf.merge(config[task], dict(task_options or {}))
        return cls(config, model=model, seq_data=seq_data)

    @classmethod
    def from_config(
        cls,
        overrides: Mapping[str, object] | None = None,
        *,
        config_name: str = DEFAULT_CONFIG_NAME,
        model: BaseModel | None = None,
        seq_data: BaseSequenceData | None = None,
        output_dir: str | Path | None = None,
        extra_overrides: Sequence[str] = (),
    ) -> InterpretationExperiment:
        """Compose ``config_name`` via the Hydra Compose API and build an experiment."""
        config = compose_experiment_config(config_name, overrides, extra_overrides=extra_overrides)
        return cls(config, model=model, seq_data=seq_data, output_dir=output_dir)

    @property
    def config(self) -> DictConfig:
        """The resolved experiment configuration."""
        return self._config

    @property
    def experiment_id(self) -> str:
        """Deterministic id computed from the scientific content of ``config``."""
        return compute_experiment_id(self._config)

    @property
    def output_dir(self) -> Path:
        """The run's output directory: explicit override first, then Hydra/config."""
        if self._explicit_output_dir is not None:
            return self._explicit_output_dir
        return resolve_output_dir(self._config)

    def preview(self) -> ExperimentPreview:
        """Return a metadata-only summary of what :meth:`run` would do."""
        task, compatibility = self._preview_task()
        resolved_choices = {
            "task": task,
            "device": _resolve_device(str(self._config.get("device", "auto"))),
            "model": "<injected>" if self._model is not None else str(OmegaConf.select(self._config, "model._target_")),
            "data_source": _preview_data_source(self._config, self._seq_data),
            "species": str(self._config.get("species")),
        }
        estimated_work = _estimate_work(task, self._config, self._seq_data)

        return ExperimentPreview(
            experiment_id=self.experiment_id,
            output_dir=self.output_dir,
            resolved_choices=resolved_choices,
            non_serializable=check_serializability({"model": self._model, "seq_data": self._seq_data}),
            compatibility=compatibility,
            estimated_work=estimated_work,
        )

    def save_config(self, path: str | Path) -> Path:
        """Write configuration as YAML; reinject live models and sequence data on reload."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(self._config, path)
        return path

    def run(self) -> InterpretationExperimentResult:
        """Run the interpretation task through the shared runner."""
        result = run_interpretation(
            self._config,
            model=self._model,
            seq_data=self._seq_data,
            output_dir=self._explicit_output_dir,
        )
        return InterpretationExperimentResult(
            task=result.task,
            experiment_id=result.experiment_id,
            output_dir=result.output_dir,
            provenance=result.provenance,
            artifacts=result.artifacts,
            notes=result.notes,
        )

    def _preview_task(self) -> tuple[str, tuple[CompatibilityIssue, ...]]:
        """Resolve the task for preview, surfacing config errors without running."""
        try:
            task = resolve_interpretation_task(self._config)
        except ValueError as exc:
            return (
                "<invalid>",
                (CompatibilityIssue(severity="error", code="task_configuration", message=str(exc)),),
            )

        issues: list[CompatibilityIssue] = []
        if self._model is not None and isinstance(self._model.target_names, dict):
            species = self._config.get("species")
            if species is None:
                issues.append(
                    CompatibilityIssue(
                        severity="error",
                        code="species_required",
                        message=(
                            "Model has multiple species heads but 'species' is not set; "
                            "a concrete species is required to run this interpretation task."
                        ),
                    )
                )
            elif species not in self._model.target_names:
                issues.append(
                    CompatibilityIssue(
                        severity="error",
                        code="species_unknown",
                        message=f"Species {species!r} is not available on the injected model.",
                    )
                )
        return task, tuple(issues)


def _preview_data_source(cfg: DictConfig, seq_data: BaseSequenceData | None) -> str:
    """Describe how sequences will be obtained without loading them."""
    if seq_data is not None:
        return "<injected>"
    if "genomic_region" in cfg and cfg.genomic_region.get("fasta_file") is not None:
        return "genomic_region.fasta"
    if "data" in cfg and cfg.data.get("source") is not None:
        return str(cfg.data.get("source"))
    return "tabular"


def _estimate_work(
    task: str,
    cfg: DictConfig,
    seq_data: BaseSequenceData | None,
) -> dict[str, int]:
    """Provide a small numeric estimate for preview output."""
    estimated: dict[str, int] = {}
    task_cfg = cfg.get(task)
    if seq_data is not None:
        estimated["n_sequences"] = len(seq_data)
    elif task_cfg is not None and task_cfg.get("n_sequences") is not None:
        estimated["n_sequences"] = int(task_cfg.get("n_sequences"))

    if task == "genomic_region" and task_cfg is not None and task_cfg.get("n_regions") is not None:
        estimated["n_regions"] = int(task_cfg.get("n_regions"))

    target_count = _count_target_indices(task_cfg)
    if target_count is not None:
        estimated["n_target_tracks"] = target_count
    return estimated


def _count_target_indices(task_cfg: object) -> int | None:
    """Return the number of configured target indices when it is explicit."""
    if task_cfg is None or not hasattr(task_cfg, "get"):
        return None
    target_idx = task_cfg.get("target_idx")
    if target_idx is None:
        return None
    if isinstance(target_idx, int):
        return 1
    if isinstance(target_idx, Sequence) and not isinstance(target_idx, str | bytes):
        return len(target_idx)
    return None


def _resolve_device(device: str) -> str:
    """Map ``auto`` to CUDA when available, else CPU."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device
