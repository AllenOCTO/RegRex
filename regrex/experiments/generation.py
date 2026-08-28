"""``GenerationExperiment``: the config-driven facade over sequence generation.

Wraps :func:`regrex.generating.runner.run_generation` with the uniform experiment surface
(``config``, ``experiment_id``, ``preview()``, ``save_config()``, ``run()``) from the
experiment design document, built entirely on the Phase 0 foundations in
``regrex.experiments`` (identity, paths, preview, provenance, compose) instead of a second
implementation of any of them. No scientific generation logic lives here; every algorithmic
step is delegated to ``regrex.generating.runner.run_generation`` and, beneath it,
``regrex.generating.generator.LedidiGenerator``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf

from regrex.experiments.compose import compose_experiment_config
from regrex.experiments.identity import compute_experiment_id
from regrex.experiments.paths import resolve_output_dir
from regrex.experiments.preview import ExperimentPreview, check_serializability
from regrex.generating.results import GenerationResult
from regrex.generating.runner import run_generation
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

#: Default ``conf/`` config name this experiment composes, matching ``regrex/generate.py``.
DEFAULT_CONFIG_NAME = "config_generate"


class GenerationExperiment:
    """Config-driven facade over Ledidi sequence generation.

    Mirrors ``regrex/generate.py``'s behaviour exactly, but as an importable, previewable,
    notebook-friendly object: ``config`` is the resolved ``DictConfig``, ``experiment_id``
    is a deterministic hash of its scientific content, ``preview()`` inspects it without
    loading model weights or sequence data, ``save_config()`` persists it, and ``run()``
    performs the same model/provider/generator instantiation and W&B lifecycle as the CLI,
    via the shared ``regrex.generating.runner.run_generation``.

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
        n_models = len(gen_model_cfg) if isinstance(gen_model_cfg, ListConfig) else 1
        resolved_choices = {
            "model": self._describe_model_choice(gen_model_cfg),
            "generator": self._target_name(self.config.get("generator")),
            "data": self._target_name(self.config.get("data")),
        }
        return ExperimentPreview(
            experiment_id=self.experiment_id,
            output_dir=self.output_dir,
            resolved_choices=resolved_choices,
            non_serializable=check_serializability(self._live_objects()),
            estimated_work={"n_models": n_models, "n_sequences": 1},
        )

    def _describe_model_choice(self, gen_model_cfg: object) -> str:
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
        :func:`regrex.generating.runner.run_generation`, which owns every remaining
        instantiation, scientific, and artifact-writing step.
        """
        return run_generation(
            self.config,
            self.output_dir,
            models=self._models,
            sequence_provider=self._sequence_provider,
            generator=self._generator,
        )
