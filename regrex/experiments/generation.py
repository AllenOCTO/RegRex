"""Sequence-generation experiments, shared orchestration, and typed results.

Scientific generation logic remains in ``regrex.generating.generator.LedidiGenerator``.
The CLI and Python facade share the configuration, lifecycle, and artifact handling here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import hydra
import torch
import wandb
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict
from omegaconf.errors import InterpolationResolutionError

from regrex.data.sequences import SequenceProvider
from regrex.experiments.compose import compose_experiment_config
from regrex.experiments.identity import compute_experiment_id
from regrex.experiments.paths import resolve_output_dir
from regrex.experiments.preview import ExperimentPreview, check_serializability
from regrex.experiments.provenance import Provenance, build_provenance, resolve_run_config, write_provenance
from regrex.generating.generator import LedidiGenerator
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

#: Default ``conf/`` config name this experiment composes, matching ``regrex/generate.py``.
DEFAULT_CONFIG_NAME = "config_generate"
_DEFAULT_ARTIFACT_SUBDIR = "generated_sequences"


@dataclass
class GenerationResult:
    """Typed wrapper around a Ledidi generation run.

    ``raw`` preserves the full dict returned by ``LedidiGenerator.generate()`` unchanged.
    Experiment metadata adds the resolved configuration, identity, provenance, output
    directory, and an artifact index built from the generator's own saved paths.
    """

    raw: dict[str, Any]
    config: dict[str, Any]
    experiment_id: str
    provenance: Provenance
    output_dir: Path
    artifacts: dict[str, Path | list[Path]] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        """Support ``result["designed_sequences"]``-style access for backward compatibility."""
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        """Dict-like ``.get`` over the raw generation results."""
        return self.raw.get(key, default)


class GenerationExperiment:
    """Config-driven facade over Ledidi sequence generation.

    Mirrors ``regrex/generate.py``'s behaviour exactly, but as an importable, previewable,
    notebook-friendly object: ``config`` is the resolved ``DictConfig``, ``experiment_id``
    is a deterministic hash of its scientific content, ``preview()`` inspects it without
    loading model weights or sequence data, ``save_config()`` persists it, and ``run()``
    performs the same model/provider/generator instantiation and W&B lifecycle as the CLI,
    via the shared :func:`run_generation`.

    Live objects (``model``/``models``, ``sequence_provider``, ``generator``) are injected
    separately from ``config`` -- they are never embedded in the config, and ``preview()``
    reports them as non-serializable so headless/multirun launches can detect them before
    ``run()`` is called.
    """

    def __init__(
        self,
        config: DictConfig,
        *,
        model: BaseModel | None = None,
        models: Sequence[BaseModel] | None = None,
        sequence_provider: Any | None = None,
        generator: Any | None = None,
    ) -> None:
        if model is not None and models is not None:
            msg = "pass either 'model' or 'models' to GenerationExperiment, not both"
            logger.error(msg)
            raise ValueError(msg)
        self.config: DictConfig = config
        self._models: list[BaseModel] | None
        if models is not None:
            self._models = list(models)
        elif model is not None:
            self._models = [model]
        else:
            self._models = None
        self._sequence_provider = sequence_provider
        self._generator = generator
        self._resolved_output_dir: Path | None = None

    @classmethod
    def from_inputs(
        cls,
        *,
        sequence_provider: SequenceProvider,
        target_configs: Mapping[str, object] | Sequence[Mapping[str, object]],
        output: str | Path,
        model: BaseModel | None = None,
        models: Sequence[BaseModel] | None = None,
        ledidi_params: Mapping[str, object] | None = None,
        device: str | torch.device | None = None,
        seed: int = 42,
    ) -> GenerationExperiment:
        """Build a generation experiment from loaded models and a sequence provider.

        Args:
            sequence_provider: Live provider returning one-hot inputs ``(B, 4, L)``.
            target_configs: One shared target mapping, or one mapping per model.
                Accepts the same track names/indices, signals, and species as Ledidi.
            output: Run directory; sequence artifacts go in ``generated_sequences``.
            model: Single loaded oracle; mutually exclusive with models.
            models: Nonempty sequence of loaded oracles; mutually exclusive with model.
            ledidi_params: Serializable Ledidi settings, using Ledidi defaults when omitted.
                Loss functions can be specified with Hydra ``_target_`` mappings.
            device: Overrides ledidi_params.device. If neither is set, record the first
                model's current device, falling back to CPU for a model without tensors.
                "auto" selects CUDA when available at construction time, otherwise CPU.
            seed: Seed recorded in provenance; live providers retain their own RNG settings.

        Returns:
            An experiment with editable config and logging disabled. Construction does
            not load inputs, move models, generate sequences, or create outputs. Saved
            configuration requires reinjecting models and the provider after reloading.

        Raises:
            ValueError: If models are absent/ambiguous or target counts do not match.
        """
        if model is not None and models is not None:
            message = "pass either 'model' or 'models' to GenerationExperiment, not both"
            logger.error(message)
            raise ValueError(message)
        resolved_models = list(models) if models is not None else ([model] if model is not None else [])
        if not resolved_models:
            message = "from_inputs requires a model or a nonempty sequence of models"
            logger.error(message)
            raise ValueError(message)
        if not isinstance(target_configs, Mapping) and len(target_configs) != len(resolved_models):
            message = "target_configs must contain one mapping per model or a shared mapping"
            logger.error(message)
            raise ValueError(message)

        parameters = dict(ledidi_params or {})
        requested_device = device if device is not None else parameters.get("device")
        if requested_device is None:
            model_tensor: torch.Tensor | None = next(resolved_models[0].parameters(), None)
            if model_tensor is None:
                model_tensor = next(resolved_models[0].buffers(), None)
            requested_device = model_tensor.device if model_tensor is not None else "cpu"
        elif str(requested_device) == "auto":
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        parameters["device"] = str(requested_device)

        config = OmegaConf.create(
            {
                "name": "generation",
                "seed": seed,
                "hydra": {"run": {"dir": str(output)}},
                "generator": {
                    "_target_": "regrex.generating.generator.LedidiGenerator",
                    "target_configs": (
                        dict(target_configs)
                        if isinstance(target_configs, Mapping)
                        else [dict(target) for target in target_configs]
                    ),
                    "ledidi_params": parameters,
                    "output_path": str(Path(output) / _DEFAULT_ARTIFACT_SUBDIR),
                },
            }
        )
        return cls(config, models=resolved_models, sequence_provider=sequence_provider)

    @classmethod
    def from_config(
        cls,
        config_name: str = DEFAULT_CONFIG_NAME,
        overrides: Mapping[str, object] | None = None,
        *,
        extra_overrides: Sequence[str] = (),
        model: BaseModel | None = None,
        models: Sequence[BaseModel] | None = None,
        sequence_provider: Any | None = None,
        generator: Any | None = None,
    ) -> GenerationExperiment:
        """Compose ``config_name`` via the Hydra Compose API and wrap it as an experiment.

        Args:
            config_name: Name of a config under ``conf/`` (defaults to ``config_generate``).
            overrides: Dotted-key/value overrides translated to Hydra override strings; a
                ``None`` value keeps the composed default (see
                :func:`regrex.experiments.compose.compose_experiment_config`).
            extra_overrides: Raw Hydra override strings applied after ``overrides``, so
                advanced overrides always win.
            model, models, sequence_provider, generator: Optional live objects injected
                outside of ``config``; see the class docstring.

        Returns:
            A ``GenerationExperiment`` wrapping the composed config.
        """
        config = compose_experiment_config(config_name, overrides, extra_overrides=extra_overrides)
        return cls(
            config,
            model=model,
            models=models,
            sequence_provider=sequence_provider,
            generator=generator,
        )

    @property
    def experiment_id(self) -> str:
        """Deterministic id derived from the config's scientific content only."""
        return compute_experiment_id(self.config)

    @property
    def output_dir(self) -> Path:
        """Directory this experiment's artifacts and ``provenance.json`` are written under.

        Delegates to :func:`regrex.experiments.paths.resolve_output_dir`, which reads
        ``config.name`` outside an active Hydra runtime. Configs without a ``name`` (e.g.
        ad hoc configs built directly for tests or notebooks) fall back to a directory
        keyed on ``experiment_id`` instead of raising, since ``name`` is cosmetic for
        generation, not part of the scientific identity.
        """
        if self._resolved_output_dir is None:
            try:
                self._resolved_output_dir = resolve_output_dir(self.config)
            except KeyError:
                self._resolved_output_dir = resolve_output_dir({"name": self.experiment_id})
        return self._resolved_output_dir

    def _live_objects(self) -> dict[str, Any]:
        """Map live (non-config) inputs by name, for serializability reporting."""
        live: dict[str, Any] = {}
        if self._models is not None:
            live["model" if len(self._models) == 1 else "models"] = (
                self._models[0] if len(self._models) == 1 else self._models
            )
        if self._sequence_provider is not None:
            live["sequence_provider"] = self._sequence_provider
        if self._generator is not None:
            live["generator"] = self._generator
        return live

    def preview(self) -> ExperimentPreview:
        """Summarize what ``run()`` would do, without loading weights, data, or running compute.

        Reports the resolved model/generator/data Hydra group choices and the number of
        oracle models, flags any injected live objects as non-serializable, and never
        instantiates a model, sequence provider, or generator.
        """
        gen_model_cfg = self.config.generator.get("models", None)
        n_models = (
            len(self._models)
            if self._models is not None
            else (len(gen_model_cfg) if isinstance(gen_model_cfg, ListConfig) else 1)
        )
        resolved_choices = {
            "model": self._describe_model_choice(gen_model_cfg),
            "generator": self._target_name(self.config.get("generator")),
            "data": "<injected>" if self._sequence_provider is not None else self._target_name(self.config.get("data")),
        }
        return ExperimentPreview(
            experiment_id=self.experiment_id,
            output_dir=self.output_dir,
            resolved_choices=resolved_choices,
            non_serializable=check_serializability(self._live_objects()),
            estimated_work={"n_models": n_models, "n_sequences": 1},
        )

    def _describe_model_choice(self, gen_model_cfg: object) -> str:
        if self._models is not None:
            return "<injected>"
        if isinstance(gen_model_cfg, ListConfig):
            return f"{len(gen_model_cfg)} models (generator.models)"
        return self._target_name(self.config.get("model"))

    @staticmethod
    def _target_name(node: object) -> str:
        if isinstance(node, Mapping) and "_target_" in node:
            return str(node["_target_"])
        return "unknown"

    def save_config(self, path: str | Path) -> Path:
        """Persist the resolved config as YAML to ``path``.

        Returns:
            The path the config was written to.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(self.config, path)
        return path

    def run(self) -> GenerationResult:
        """Run generation, producing the same artifacts/behaviour as ``regrex/generate.py``.

        Resolves the output directory and forwards any injected live objects to
        :func:`run_generation`, which owns every remaining
        instantiation, scientific, and artifact-writing step.
        """
        return run_generation(
            self.config,
            self.output_dir,
            models=self._models,
            sequence_provider=self._sequence_provider,
            generator=self._generator,
        )


def _resolve_generator_output_path(generator_cfg: DictConfig, fallback: Path) -> Path:
    """Resolve artifact paths, substituting the run directory outside a Hydra runtime.

    Literal overrides are respected. Hydra runtime interpolations in the default
    output path are unavailable under the Compose API, so use the resolved fallback.
    """
    if "output_path" not in generator_cfg:
        return fallback
    try:
        return Path(str(generator_cfg.output_path))
    except InterpolationResolutionError:
        return fallback


def _resolve_runtime_config(cfg: DictConfig, output_dir: Path) -> dict[str, object]:
    """Resolve runtime paths and settings while preserving unused Hydra metadata."""
    unresolved = OmegaConf.to_container(cfg, resolve=False)
    if not isinstance(unresolved, Mapping):
        raise TypeError("generation config must resolve to a mapping")
    runtime_cfg = OmegaConf.create(dict(unresolved))
    with open_dict(runtime_cfg):
        runtime_cfg.generator.output_path = str(
            _resolve_generator_output_path(cfg.generator, output_dir / _DEFAULT_ARTIFACT_SUBDIR)
        )
        if runtime_cfg.get("logger") is not None and "save_dir" in runtime_cfg.logger:
            runtime_cfg.logger.save_dir = str(output_dir)
    return resolve_run_config(runtime_cfg)


def _instantiate_models(cfg: DictConfig, device: torch.device) -> list[BaseModel]:
    """Instantiate the oracle models from ``generator.models`` or the ``model`` group."""
    gen_model_cfg = cfg.generator.get("models", None)
    if isinstance(gen_model_cfg, ListConfig):
        logger.info(f"Multi-model configuration detected ({len(gen_model_cfg)} models)...")
        models = [hydra.utils.instantiate(model_cfg).to(device) for model_cfg in gen_model_cfg]
        logger.info(f"Instantiated {len(models)} models: {[type(model).__name__ for model in models]}")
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
    """Run generation with shared instantiation, logging, and artifact handling.

    Args:
        cfg: Generation config with the ``config_generate.yaml`` shape.
        output_dir: Explicit directory for the run's artifacts and provenance.
        models: Live oracle models; otherwise instantiate the configured models.
        sequence_provider: Live provider; otherwise instantiate ``cfg.data``.
        generator: Live generator; when supplied, model/provider instantiation is skipped.

    Returns:
        Raw Ledidi results with config, identity, provenance, and artifact metadata.
        The provenance device comes from the original sequence tensor retained on the
        execution device by Ledidi; it is unknown when a generator omits that tensor.

    Raises:
        Exception: Generation errors are logged and re-raised after closing W&B.
    """
    experiment_id = compute_experiment_id(cfg)
    resolved_config = _resolve_runtime_config(cfg, output_dir)
    started_at = datetime.now()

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
        resolved_generator = generator
        if resolved_generator is None:
            device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            logger.info(f"Initial model device: {device}")
            resolved_models = models if models is not None else _instantiate_models(cfg, device)

            if sequence_provider is None:
                logger.info("Creating sequence provider...")
                sequence_provider = hydra.utils.instantiate(cfg.data)

            logger.info("Creating generator...")
            gen_model_cfg = cfg.generator.get("models", None)
            if isinstance(gen_model_cfg, ListConfig):
                generator_cfg = OmegaConf.masked_copy(cfg.generator, [key for key in cfg.generator if key != "models"])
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
    original_sequences = raw_results.get("original_sequences")
    execution_device = str(original_sequences.device) if isinstance(original_sequences, torch.Tensor) else None
    save_paths = raw_results.get("save_paths") or {}
    artifacts: dict[str, Path | list[Path]] = {
        name: [Path(path) for path in value] if isinstance(value, list) else Path(value)
        for name, value in save_paths.items()
        if value is not None
    }
    provenance = build_provenance(
        resolved_config,
        experiment_id,
        started_at=started_at,
        completed_at=completed_at,
        seed=cfg.get("seed"),
        device=execution_device,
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
