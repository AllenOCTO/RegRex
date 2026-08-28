"""``TrainingExperiment``: the training/fine-tuning facade over ``run_training``.

A concrete (non-abstract) facade over :func:`regrex.training.runner.run_training`. It
composes ``conf/config_train.yaml`` / ``conf/config_finetune*.yaml`` with the Hydra Compose
API (:func:`regrex.experiments.compose.compose_experiment_config`) instead of a second
config system: every keyword argument on :meth:`TrainingExperiment.train` and
:meth:`TrainingExperiment.finetune` maps to a Hydra override, ``None`` means "use the
composed default", and ``overrides``/``extra_overrides`` always win over the mapped
keyword arguments.

Live objects (a pre-built ``LightningModule`` or ``LightningDataModule``) are never placed
into ``self.config`` -- they are held on the instance and injected into
:func:`~regrex.training.runner.run_training` at :meth:`run` time. :meth:`preview` reports
them as non-serializable via
:func:`regrex.experiments.preview.check_serializability`, matching the documented
"serializability is a first-class, previewable property" contract.

Example -- a concise Borzoi fine-tuning preview::

    from regrex.experiments.training import TrainingExperiment

    experiment = TrainingExperiment.finetune(
        preset="borzoi",
        data="single_species_tables",
        policy="head_only",
        name="borzoi_finetune_demo",
    )
    preview = experiment.preview()
    print(preview.experiment_id, preview.resolved_choices, preview.estimated_work)
    # result = experiment.run()  # actually fits, once the preview looks right
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import lightning as L
from omegaconf import DictConfig, OmegaConf

from regrex.experiments.compose import _format_override_value as _format_adapter_value
from regrex.experiments.compose import compose_experiment_config
from regrex.experiments.identity import compute_experiment_id, resolve_config_for_identity
from regrex.experiments.paths import resolve_output_dir
from regrex.experiments.preview import ExperimentPreview, check_serializability
from regrex.training.runner import TrainingResult, _ensure_hydra_runtime, run_training
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

#: Base config for from-scratch training (``TrainingExperiment.train``).
TRAIN_CONFIG_NAME = "config_train"

#: Fine-tuning presets: short ``preset`` name -> ``conf/config_finetune*.yaml`` config name.
#: Each preset config already bundles a compatible ``pretrained_model``/``adapter``/``loss``
#: default for that model family; ``TrainingExperiment.finetune`` overrides live on top of it.
FINETUNE_PRESETS: dict[str, str] = {
    "enformer": "config_finetune",
    "borzoi": "config_finetune_borzoi",
    "dilated_cnn": "config_finetune_dilated_cnn",
    "classification_dilated_cnn": "config_finetune_classification_dilated_cnn",
    "alphagenome": "config_finetune_alphagenome",
    "alphagenome_mpra": "config_finetune_alphagenome_mpra",
    "specific": "config_finetune_specific",
}

_DEFAULT_FINETUNE_PRESET = "enformer"


def _resolve_finetune_config_name(preset: str | None) -> str:
    """Map a short fine-tuning ``preset`` name to its ``conf/config_finetune*.yaml`` name."""
    key = preset or _DEFAULT_FINETUNE_PRESET
    try:
        return FINETUNE_PRESETS[key]
    except KeyError:
        valid = sorted(FINETUNE_PRESETS)
        raise ValueError(f"Unknown fine-tuning preset {key!r}. Valid presets: {valid}.") from None


def _resolved_choices(config: DictConfig) -> dict[str, str]:
    """Return Hydra defaults-group choices (e.g. ``{"model": "borzoi"}``) if available.

    Only populated when ``config`` was composed with ``return_hydra_config=True`` (as
    :meth:`TrainingExperiment.from_config` does); empty otherwise.
    """
    if "hydra" not in config:
        return {}
    choices = OmegaConf.select(config, "hydra.runtime.choices", default={})
    return {str(key): str(value) for key, value in dict(choices).items() if not str(key).startswith("hydra/")}


def _estimated_work(config: DictConfig) -> dict[str, int]:
    """Return cheap, config-only work-size estimates (no data or weights loaded)."""
    work: dict[str, int] = {}
    max_epochs = OmegaConf.select(config, "trainer.max_epochs", default=None)
    if isinstance(max_epochs, int):
        work["n_epochs"] = max_epochs
    batch_size = OmegaConf.select(config, "data.batch_size", default=None)
    if isinstance(batch_size, int):
        work["batch_size"] = batch_size
    return work


class TrainingExperiment:
    """Config-driven facade over :func:`regrex.training.runner.run_training`.

    Construct via :meth:`train`, :meth:`finetune`, or :meth:`from_config`; use
    :attr:`config`/:attr:`experiment_id`/:meth:`preview`/:meth:`save_config` to inspect a
    run before committing to it, then :meth:`run` to actually train or fine-tune.
    """

    def __init__(
        self,
        config: DictConfig,
        *,
        model: L.LightningModule | None = None,
        datamodule: L.LightningDataModule | None = None,
    ) -> None:
        """Wrap a fully resolved config, optionally with live model/datamodule objects.

        Args:
            config: Resolved ``config_train``/``config_finetune*`` config, typically
                produced by :meth:`train`, :meth:`finetune`, or :meth:`from_config`.
            model: Optional pre-built Lightning module injected at :meth:`run` time instead
                of being constructed from ``config``. Reported by :meth:`preview` as
                non-serializable.
            datamodule: Optional pre-built datamodule injected at :meth:`run` time instead
                of ``hydra.utils.instantiate(config.data)``. Same live-object caveat as
                ``model``.
        """
        self.config = config
        self._model = model
        self._datamodule = datamodule

    # -- construction --------------------------------------------------

    @classmethod
    def from_config(
        cls,
        config_name: str,
        overrides: Mapping[str, object] | None = None,
        *,
        extra_overrides: Sequence[str] = (),
        model: L.LightningModule | None = None,
        datamodule: L.LightningDataModule | None = None,
    ) -> TrainingExperiment:
        """Compose ``conf/<config_name>.yaml`` and wrap it as a :class:`TrainingExperiment`.

        ``overrides`` are dotted-key/value pairs (``None`` means "use the composed
        default"); ``extra_overrides`` are raw Hydra override strings applied after them,
        so they always win. See
        :func:`regrex.experiments.compose.compose_experiment_config`. The config is
        composed with ``return_hydra_config=True`` so ``${hydra:...}`` interpolations in
        the callback/logger configs (e.g. checkpoint ``dirpath``) resolve the same way for
        composed and ``@hydra.main`` runs (see
        :func:`regrex.training.runner._ensure_hydra_runtime`).
        """
        config = compose_experiment_config(
            config_name,
            overrides,
            extra_overrides=extra_overrides,
            return_hydra_config=True,
        )
        _ensure_hydra_runtime(config, resolve_output_dir(config))
        return cls(config, model=model, datamodule=datamodule)

    @classmethod
    def train(
        cls,
        *,
        model: str | None = None,
        data: str | None = None,
        loss: str | None = None,
        optimizer: str | None = None,
        name: str | None = None,
        overrides: Mapping[str, object] | None = None,
        extra_overrides: Sequence[str] = (),
        model_object: L.LightningModule | None = None,
        datamodule_object: L.LightningDataModule | None = None,
    ) -> TrainingExperiment:
        """Build a from-scratch training experiment over ``conf/config_train.yaml``.

        Args:
            model: ``conf/model/*.yaml`` preset (e.g. ``"dilated_cnn"``, ``"enformer"``,
                ``"borzoi"``). ``None`` keeps the composed default.
            data: ``conf/data/*.yaml`` preset. ``None`` keeps the composed default.
            loss: ``conf/loss/*.yaml`` preset. ``None`` keeps the composed default.
            optimizer: ``conf/optimizer/*.yaml`` preset. ``None`` keeps the composed
                default.
            name: Run name (``config.name``); required by ``config_train.yaml`` unless
                supplied here or via ``overrides``.
            overrides: Additional dotted-key overrides, applied after the keyword
                overrides above (so they win over them) and before ``extra_overrides``.
            extra_overrides: Raw Hydra override strings, applied last (always win).
            model_object: Optional live ``LightningModule`` used instead of building one
                from config; :meth:`preview` reports it as non-serializable.
            datamodule_object: Optional live datamodule used instead of
                ``hydra.utils.instantiate(config.data)``; same caveat as ``model_object``.

        Returns:
            The composed, not-yet-run :class:`TrainingExperiment`.
        """
        group_overrides: dict[str, object] = {"model": model, "data": data, "loss": loss, "optimizer": optimizer}
        if name is not None:
            group_overrides["name"] = name
        merged = {**group_overrides, **dict(overrides or {})}
        return cls.from_config(
            TRAIN_CONFIG_NAME,
            merged,
            extra_overrides=extra_overrides,
            model=model_object,
            datamodule=datamodule_object,
        )

    @classmethod
    def finetune(
        cls,
        *,
        preset: str | None = None,
        data: str | None = None,
        policy: str | None = None,
        head: Mapping[str, object] | None = None,
        adapter: Mapping[str, object] | None = None,
        loss: str | None = None,
        optimizer: str | None = None,
        name: str | None = None,
        overrides: Mapping[str, object] | None = None,
        extra_overrides: Sequence[str] = (),
        model_object: L.LightningModule | None = None,
        datamodule_object: L.LightningDataModule | None = None,
    ) -> TrainingExperiment:
        """Build a fine-tuning experiment over a ``conf/config_finetune*.yaml`` preset.

        Args:
            preset: Selects the base fine-tuning config; see :data:`FINETUNE_PRESETS`
                (e.g. ``"borzoi"`` -> ``config_finetune_borzoi.yaml``). ``None`` uses the
                ``"enformer"`` preset (``config_finetune.yaml``).
            data: ``conf/data/*.yaml`` preset. ``None`` keeps the preset's default.
            policy: ``conf/finetune_policy/*.yaml`` selector (``"head_only"``, ``"full"``,
                ``"custom"``). ``None`` keeps the preset's default policy.
            head: Overrides merged onto ``finetuning.adapter`` (RegRex has no separate
                ``head`` config group yet; this is an alias for ``adapter`` so a caller can
                talk about "the model's output head" without a second config system).
                Mutually exclusive with ``adapter``.
            adapter: Overrides merged onto ``finetuning.adapter`` (e.g.
                ``{"num_tracks": 32}``). Mutually exclusive with ``head``.
            loss: ``conf/loss/*.yaml`` preset. ``None`` keeps the preset's default.
            optimizer: ``conf/optimizer/*.yaml`` preset. ``None`` keeps the preset's
                default.
            name: Run name (``config.name``). ``None`` keeps the preset's default name
                (only ``config_finetune.yaml`` itself requires one explicitly).
            overrides: Additional dotted-key overrides, applied after the keyword
                overrides above (so they win over them) and before ``extra_overrides``.
            extra_overrides: Raw Hydra override strings, applied last (always win).
            model_object: Optional live ``LightningModule`` used instead of building one
                from config; :meth:`preview` reports it as non-serializable.
            datamodule_object: Optional live datamodule used instead of
                ``hydra.utils.instantiate(config.data)``; same caveat as ``model_object``.

        Returns:
            The composed, not-yet-run :class:`TrainingExperiment`.

        Raises:
            ValueError: If both ``head`` and ``adapter`` are given, or ``preset`` is not a
                known key of :data:`FINETUNE_PRESETS`.
        """
        if head is not None and adapter is not None:
            raise ValueError("Pass at most one of 'head' or 'adapter' -- both configure finetuning.adapter.")

        config_name = _resolve_finetune_config_name(preset)

        group_overrides: dict[str, object] = {"data": data, "loss": loss, "optimizer": optimizer}
        if name is not None:
            group_overrides["name"] = name
        if policy is not None:
            group_overrides["finetune_policy@finetuning.policy"] = policy

        # "++" force-adds/overrides so this works whether the adapter config already
        # defines the key (e.g. ``model_type``) or not (e.g. ``num_tracks``, usually only
        # a comment in the preset's YAML).
        adapter_overrides = head if head is not None else adapter
        adapter_override_strings = [
            f"++finetuning.adapter.{key}={_format_adapter_value(value)}"
            for key, value in (adapter_overrides or {}).items()
            if value is not None
        ]

        merged = {**group_overrides, **dict(overrides or {})}
        return cls.from_config(
            config_name,
            merged,
            extra_overrides=[*adapter_override_strings, *extra_overrides],
            model=model_object,
            datamodule=datamodule_object,
        )

    # -- identity / preview / io ----------------------------------------

    @property
    def experiment_id(self) -> str:
        """Deterministic id of the scientific content of :attr:`config`."""
        return compute_experiment_id(resolve_config_for_identity(self.config))

    @property
    def output_dir(self) -> Path:
        """Resolved output directory this run would write into."""
        return resolve_output_dir(self.config)

    def preview(self) -> ExperimentPreview:
        """Return a metadata-only summary of what :meth:`run` would do.

        Never fits a model, never loads a pretrained checkpoint, and never touches the
        dataset -- it only inspects ``config`` (resolved Hydra choices, cheap work-size
        estimates) and the live ``model``/``datamodule`` objects the experiment was built
        with (reported as non-serializable, since only JSON-safe config can run headless).
        """
        return ExperimentPreview(
            experiment_id=self.experiment_id,
            output_dir=self.output_dir,
            resolved_choices=_resolved_choices(self.config),
            non_serializable=check_serializability({"model": self._model, "datamodule": self._datamodule}),
            estimated_work=_estimated_work(self.config),
        )

    def save_config(self, path: str | Path) -> Path:
        """Write :attr:`config` to ``path`` as YAML and return the path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(self.config, path)
        return path

    def run(self) -> TrainingResult:
        """Run training/fine-tuning via :func:`regrex.training.runner.run_training`."""
        return run_training(self.config, model=self._model, datamodule=self._datamodule)
