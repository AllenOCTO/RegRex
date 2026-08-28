"""Shared generation orchestration extracted from ``regrex/generate.py`` (G12).

Owns oracle-model/provider/generator instantiation, the W&B run lifecycle, output-dir
wiring, and provenance/identity metadata for sequence generation. All scientific work
(oracle inference, Ledidi optimization, sequence design, artifact writing) stays in
``regrex.generating.generator.LedidiGenerator`` and the ``regrex.models``/
``regrex.data`` components this module instantiates -- this runner only assembles and
calls them, so ``regrex/generate.py`` and ``regrex.experiments.generation.GenerationExperiment``
share exactly one implementation.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import hydra
import torch
import wandb
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict
from omegaconf.errors import InterpolationResolutionError

from regrex.experiments.identity import compute_experiment_id
from regrex.experiments.provenance import build_provenance, write_provenance
from regrex.generating.generator import LedidiGenerator
from regrex.generating.results import GenerationResult
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

#: Matches ``conf/generator/*.yaml``'s default ``output_path: ${hydra:run.dir}/generated_sequences``.
_DEFAULT_ARTIFACT_SUBDIR = "generated_sequences"


def _resolve_generator_output_path(generator_cfg: DictConfig, fallback: Path) -> Path:
    """Resolve the generator's artifact directory, falling back outside a Hydra runtime.

    ``conf/generator/*.yaml`` sets ``output_path: ${hydra:run.dir}/generated_sequences``,
    which only resolves under an active ``@hydra.main`` runtime (``HydraConfig``
    initialized). Under the Compose API (``GenerationExperiment``), that interpolation
    raises ``InterpolationResolutionError``, so this substitutes the caller's explicitly
    resolved ``output_dir`` instead -- the same directory ``@hydra.main`` would have
    produced for an equivalent config. A literal (non-interpolated) ``output_path``
    override is always resolved and respected unchanged.
    """
    if "output_path" not in generator_cfg:
        return fallback
    try:
        return Path(str(generator_cfg.output_path))
    except InterpolationResolutionError:
        return fallback


def _resolve_runtime_config(cfg: DictConfig, output_dir: Path) -> dict[str, Any]:
    """Resolve a full config after replacing Hydra-runtime-only artifact paths."""
    unresolved = OmegaConf.to_container(cfg, resolve=False)
    if not isinstance(unresolved, Mapping):
        raise TypeError("generation config must resolve to a mapping")
    runtime_cfg = OmegaConf.create(dict(unresolved))
    with open_dict(runtime_cfg):
        runtime_cfg.generator.output_path = str(
            _resolve_generator_output_path(cfg.generator, output_dir / _DEFAULT_ARTIFACT_SUBDIR)
        )
        if runtime_cfg.get("logger") is not None and runtime_cfg.logger.get("save_dir") is not None:
            runtime_cfg.logger.save_dir = str(output_dir)
    resolved = OmegaConf.to_container(runtime_cfg, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError("generation config must resolve to a dictionary")
    return cast(dict[str, Any], resolved)


def _instantiate_models(cfg: DictConfig, device: torch.device) -> list[BaseModel]:
    """Instantiate the oracle model(s), exactly as ``generate.py::main`` did before extraction.

    Supports two patterns for specifying the oracle model(s): a ``generator.models`` list
    embedded in the generator config (multi-model), or a top-level ``model`` config group
    (single-model, the default).
    """
    gen_model_cfg = cfg.generator.get("models", None)
    if isinstance(gen_model_cfg, ListConfig):
        logger.info(f"Multi-model configuration detected ({len(gen_model_cfg)} models)...")
        models = [hydra.utils.instantiate(m).to(device) for m in gen_model_cfg]
        logger.info(f"Instantiated {len(models)} models: {[type(m).__name__ for m in models]}")
        return models
    logger.info("Creating oracle model...")
    model = hydra.utils.instantiate(cfg.model)
    logger.info(f"Model type: {type(model).__name__}")
    return [model.to(device)]


def run_generation(
    cfg: DictConfig,
    output_dir: Path,
    *,
    models: list[BaseModel] | None = None,
    sequence_provider: Any | None = None,
    generator: LedidiGenerator | None = None,
) -> GenerationResult:
    """Run the sequence-generation workflow described by ``cfg``.

    Extracted from ``regrex/generate.py::main`` (G12): owns oracle-model/provider/generator
    instantiation, the W&B lifecycle, and artifact-directory wiring; delegates every
    scientific step to ``LedidiGenerator.generate()``/``log_results()``. Accepts
    already-constructed ``models``/``sequence_provider``/``generator`` so
    ``GenerationExperiment`` can inject live objects that are not (and need not be)
    representable in ``cfg``, without duplicating this instantiation logic.

    Args:
        cfg: Resolved generation config (``config_generate.yaml`` shape).
        output_dir: Directory generated artifacts and ``provenance.json`` are written
            under. Always passed in explicitly; never derived from ``HydraConfig`` here
            (fixes G7 for this task).
        models: Pre-instantiated oracle model(s); if omitted, instantiated from
            ``cfg.model`` or ``cfg.generator.models`` exactly as the CLI did.
        sequence_provider: Pre-instantiated sequence provider; if omitted, instantiated
            from ``cfg.data``.
        generator: Pre-instantiated generator; if omitted, instantiated from
            ``cfg.generator`` with the resolved ``models``/``sequence_provider``.

    Returns:
        A :class:`GenerationResult` wrapping ``LedidiGenerator.generate()``'s raw results
        together with config/experiment-id/provenance/artifact metadata.

    Raises:
        Exception: Re-raises any exception from generation after logging it, matching the
            CLI's previous behaviour; the W&B run (if started) is always finished first.
    """
    experiment_id = compute_experiment_id(cfg)
    resolved_config = _resolve_runtime_config(cfg, output_dir)
    started_at = datetime.now()
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    wandb_run = None
    if cfg.get("logger"):
        logger.info("Initializing W&B logging...")
        wandb_run = wandb.init(
            project=cfg.logger.project,
            name=cfg.logger.name,
            config=resolved_config,
            reinit=True,
        )

    try:
        logger.info(f"Device: {device}")

        resolved_models = models if models is not None else _instantiate_models(cfg, device)

        if sequence_provider is None:
            logger.info("Creating sequence provider...")
            sequence_provider = hydra.utils.instantiate(cfg.data)

        resolved_generator = generator
        if resolved_generator is None:
            logger.info("Creating generator...")
            # Strip "models" from the generator config in multi-model mode to avoid Hydra
            # instantiation conflicts; models are passed separately via kwarg.
            gen_model_cfg = cfg.generator.get("models", None)
            if isinstance(gen_model_cfg, ListConfig):
                generator_cfg = OmegaConf.masked_copy(cfg.generator, [k for k in cfg.generator if k != "models"])
            else:
                generator_cfg = cfg.generator
            artifact_dir = _resolve_generator_output_path(cfg.generator, output_dir / _DEFAULT_ARTIFACT_SUBDIR)
            resolved_generator = hydra.utils.instantiate(
                generator_cfg,
                models=resolved_models,
                sequence_provider=sequence_provider,
                output_path=str(artifact_dir),
            )

        logger.info("Running generation workflow...")
        raw_results = resolved_generator.generate()

        if wandb_run:
            logger.info("Logging results to W&B...")
            resolved_generator.log_results(raw_results)

        logger.info("Generation workflow completed successfully!")
    except Exception:
        logger.exception("Generation failed")
        raise
    finally:
        if wandb_run:
            wandb.finish()

    completed_at = datetime.now()
    save_paths = raw_results.get("save_paths") or {}
    artifacts: dict[str, Path | list[Path]] = {
        name: [Path(p) for p in value] if isinstance(value, list) else Path(value)
        for name, value in save_paths.items()
        if value is not None
    }
    provenance = build_provenance(
        resolved_config,
        experiment_id,
        started_at=started_at,
        completed_at=completed_at,
        seed=cfg.get("seed"),
        device=str(device),
        artifacts=artifacts,
    )
    artifacts["provenance"] = write_provenance(output_dir, provenance)
    return GenerationResult(
        raw=raw_results,
        config=resolved_config,
        experiment_id=experiment_id,
        provenance=provenance,
        output_dir=output_dir,
        artifacts=artifacts,
    )
