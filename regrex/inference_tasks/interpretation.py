"""Shared orchestration for interpretation tasks.

This module holds the CLI/experiment dispatch that used to live in
``regrex/interpret.py`` so the Hydra entry point can stay thin while the
config-backed :class:`regrex.experiments.interpretation.InterpretationExperiment`
reuses the exact same orchestration path.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from regrex.data.base import BaseSequenceData
from regrex.data.inference_inputs import load_seq_data
from regrex.experiments.identity import compute_experiment_id
from regrex.experiments.paths import resolve_output_dir
from regrex.experiments.provenance import Provenance, build_provenance, write_provenance
from regrex.inference_tasks.contributions import run_contributions
from regrex.inference_tasks.genomic_region import run_genomic_region
from regrex.inference_tasks.marginalization import run_marginalization
from regrex.inference_tasks.saturation_mutagenesis import run_saturation_mutagenesis
from regrex.inference_tasks.seqlets import run_seqlets
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

VALID_TASKS = (
    "contributions",
    "seqlets",
    "saturation_mutagenesis",
    "marginalization",
    "genomic_region",
)

_TASK_ARTIFACT_NOTE = (
    "Task-specific files are written by the underlying runners and are not "
    "enumerated here; this manifest records the provenance file only."
)


@dataclass(frozen=True)
class InterpretationRunResult:
    """Typed run summary returned by :func:`run_interpretation`.

    The task runners currently return ``None`` and write their own outputs
    directly. This result therefore records the run-level provenance plus the
    provenance file itself as a concrete artifact manifest.
    """

    task: str
    experiment_id: str
    output_dir: Path
    provenance: Provenance
    artifacts: dict[str, Path]
    notes: tuple[str, ...] = (_TASK_ARTIFACT_NOTE,)

    @property
    def config(self) -> dict[str, object]:
        """Canonicalized scientific config stored in the provenance record."""
        return self.provenance.config


def resolve_interpretation_task(cfg: Mapping[str, object]) -> str:
    """Return the requested interpretation task, or infer it from config keys."""
    task = cfg.get("task")
    if task is None:
        detected = [candidate for candidate in VALID_TASKS if candidate in cfg]
        if len(detected) == 1:
            task = detected[0]
        elif len(detected) == 0:
            msg = f"No task config found. Add one of: {', '.join(VALID_TASKS)}"
            logger.error(msg)
            raise ValueError(msg)
        else:
            msg = f"Multiple task configs found: {detected}. Specify task=<name> to disambiguate."
            logger.error(msg)
            raise ValueError(msg)

    task = str(task)
    if task not in VALID_TASKS:
        msg = f"Unknown interpretation task: {task!r}. Valid tasks: {', '.join(VALID_TASKS)}"
        logger.error(msg)
        raise ValueError(msg)
    return task


def run_interpretation(
    cfg: DictConfig,
    *,
    model: BaseModel | None = None,
    seq_data: BaseSequenceData | None = None,
    output_dir: str | Path | None = None,
) -> InterpretationRunResult:
    """Run a task on the configured device, rebinding injected data without mutating it."""
    logger.info("Configuration:\n%s", OmegaConf.to_yaml(cfg))

    started_at = datetime.now()
    seed = cfg.get("seed")
    if seed is not None:
        torch.manual_seed(int(seed))

    task = resolve_interpretation_task(cfg)

    output_path = Path(output_dir) if output_dir is not None else resolve_output_dir(cfg)
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", output_path)

    device = _resolve_device(str(cfg.get("device", "auto")))

    resolved_model = _resolve_model(cfg, device, model=model)
    device = _model_device(resolved_model, fallback=device)
    logger.info("Device: %s", device)
    logger.info("Model: %s, input_length=%d", type(resolved_model).__name__, resolved_model.input_length)

    _validate_species(cfg, resolved_model)

    resolved_seq_data = (
        seq_data.with_model_device(device) if seq_data is not None else load_seq_data(cfg, resolved_model)
    )
    resolved_seq_data.assert_compatible_with(resolved_model)

    logger.info("Running task: %s", task)

    if task == "contributions":
        run_contributions(resolved_model, resolved_seq_data, cfg, output_path)
    elif task == "seqlets":
        run_seqlets(resolved_model, resolved_seq_data, cfg, output_path)
    elif task == "saturation_mutagenesis":
        run_saturation_mutagenesis(resolved_model, resolved_seq_data, cfg, output_path)
    elif task == "marginalization":
        run_marginalization(resolved_model, resolved_seq_data, cfg, device, output_path)
    elif task == "genomic_region":
        run_genomic_region(resolved_model, resolved_seq_data, cfg, output_path)

    provenance_path = output_path / "provenance.json"
    provenance = build_provenance(
        cfg,
        experiment_id=compute_experiment_id(cfg),
        started_at=started_at,
        completed_at=datetime.now(),
        seed=int(seed) if seed is not None else None,
        device=device,
        artifacts={"provenance": provenance_path},
    )
    provenance_path = write_provenance(output_path, provenance)
    logger.info("Interpretation complete.")

    return InterpretationRunResult(
        task=task,
        experiment_id=provenance.experiment_id,
        output_dir=output_path,
        provenance=provenance,
        artifacts={"provenance": provenance_path},
    )


def _resolve_model(cfg: DictConfig, device: str, *, model: BaseModel | None = None) -> BaseModel:
    """Return an injected model or instantiate ``cfg.model`` and place it on ``device``."""
    if model is not None:
        resolved = model
    else:
        resolved = hydra.utils.instantiate(cfg.model)
    resolved.to(device)
    resolved.eval()
    return resolved


def _validate_species(cfg: DictConfig, model: BaseModel) -> None:
    """Mirror the CLI's multi-species validation."""
    if isinstance(model.target_names, dict):
        available = list(model.target_names)
        species = cfg.get("species")
        if species in model.target_names:
            return
        if species is not None:
            msg = f"Species {species!r} is not available on this model. Available species: {available}."
            logger.error(msg)
            raise ValueError(msg)
        msg = (
            f"Model has multiple species heads {available} but 'species' is not set. "
            f"Add species={available[0]!r} (or another species) to your command."
        )
        logger.error(msg)
        raise ValueError(msg)


def _resolve_device(device: str) -> str:
    """Map ``auto`` to CUDA when available, else CPU."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _model_device(model: BaseModel, *, fallback: str) -> str:
    """Return the parameter device, or the requested device for parameterless models."""
    parameter = next(model.parameters(), None)
    return str(parameter.device) if parameter is not None else fallback
