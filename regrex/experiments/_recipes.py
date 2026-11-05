"""Public typed recipe declarations; composition, validation and evaluation live in ``regrex._config``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from omegaconf import DictConfig, OmegaConf

from regrex._config import _config_error, _ConfigContext
from regrex._config.recipes import _compose_inference, _export, _inference_config, _load, _obligations
from regrex._config.task import _mapping
from regrex.api._config_context import _capture_config_context
from regrex.api._contracts import _OMITTED, _Omitted
from regrex.api.task import Task, _filtered, _recipe_facts

if TYPE_CHECKING:
    from regrex._config.obligations import Obligation
    from regrex.api.data import Data
    from regrex.api.model import Model


class TrainingTask(Task):
    """Declare a supervised training recipe from a ``task/`` preset or inline pieces.

    This is the same declaration as ``regrex.Task``: the task supplies the loss,
    metrics, task-owned callbacks, ``target_array`` and ``requires``. Options
    follow ``Task``; ``list(model=..., data=...)`` filters by metadata.
    """


class InferenceTask:
    """Declare an inference recipe from a ``method/`` preset that declares inference capability.

    ``config`` names the preset, such as ``"predict"`` (model predictions; no
    measured targets) or ``"dilated_cnn_embeddings"`` (DilatedCNN backbone output
    before the output head, pooled over content-mask positions with
    ``pooling="mean"``). Options are the preset's own keys; options of another
    recipe and the fixed ``recipe`` capability metadata are rejected. Interpretation
    methods in the same group are not inference recipes. Declaring a recipe builds
    nothing and runs nothing; shape, mask and value checks happen at execution.
    """

    _context: _ConfigContext
    _config: DictConfig

    def __init__(
        self,
        config: str,
        *,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
        **options: object,
    ) -> None:
        """Declare method preset *config* with recipe *options*, capturing ``config_dirs`` once."""
        self._declare(_capture_config_context(config_dirs), config, options)

    def _declare(self, context: _ConfigContext, config: str, options: Mapping[str, object]) -> None:
        self._config = _compose_inference(config, options, context, f"inference recipe {config!r}")
        self._context = context

    @classmethod
    def list(
        cls,
        *,
        model: Model | None = None,
        data: Data | None = None,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
    ) -> list[InferenceTask]:
        """List the inference recipes on this call's captured search path.

        Only ``method/`` presets whose runner declares inference capability are
        listed; a preset that claims the capability but cannot be declared raises.
        With ``model`` and/or ``data``, a recipe is kept only if every rule of its
        ``recipe.requires`` on the supplied sides passes, from metadata only, as in
        ``TrainingTask.list``; each exclusion is logged with its reasons.
        """
        from regrex._config.recipes import _inference_options_on_path

        facts = _recipe_facts(model=model, data=data)
        context = _capture_config_context(config_dirs)
        recipes = []
        for name in _inference_options_on_path(context):
            recipe = cls.__new__(cls)
            recipe._declare(context, name, {})
            recipes.append(recipe)
        return _filtered("inference", recipes, facts)

    @classmethod
    def from_yaml(cls, path: str | Path) -> InferenceTask:
        """Load inference recipe YAML written by ``to_yaml``, replaying its recorded search directories."""
        context, content = _load(path, "inference")
        recipe = cls.__new__(cls)
        recipe._context = context
        recipe._config = _inference_config(content["method"], f"inference recipe YAML {str(path)!r}")
        return recipe

    def preview(self) -> Mapping[str, object]:
        """Describe ``config``, ``requires`` and ``exportable`` without building anything."""
        return {"config": _mapping(self._config), "requires": self.requires, "exportable": True}

    def to_yaml(self, path: str | Path) -> Path:
        """Write reusable inference recipe YAML with the captured search directories."""
        return _export(self._config, self._context, path)

    @property
    def requires(self) -> Mapping[str, object]:
        """Return a copy of the recipe's data and model requirements; measured targets are never required."""
        return _mapping(self._config.method.recipe.requires)

    def _obligations(self) -> tuple[Obligation, ...]:
        """Return the shape, mask and geometry checks that executing this recipe must perform."""
        return _obligations("inference", self._config)

    def __repr__(self) -> str:
        return f"InferenceTask({OmegaConf.select(self._config, 'method.name')!r})"


def _as_recipe(
    task: object,
    recipe_type: type[TrainingTask] | type[InferenceTask],
    config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
) -> Task | InferenceTask:
    """Return *task* as a *recipe_type* recipe: the declaration itself, or a preset name declared by its constructor.

    The single normalization path for operations that take ``task=``. A preset name is
    looked up with the operation's *config_dirs*. A plain ``Task`` is a training recipe.
    A recipe of the other family, or another object, is rejected.
    """
    family = Task if recipe_type is TrainingTask else InferenceTask
    if isinstance(task, family):
        return task
    if isinstance(task, str):
        return recipe_type(task, config_dirs=config_dirs)
    if isinstance(task, Task | InferenceTask):
        found = "a training" if isinstance(task, Task) else "an inference"
        raise _config_error(TypeError, f"{task!r} is {found} recipe; this operation needs a {recipe_type.__name__}.")
    raise _config_error(
        TypeError, f"task must be a {recipe_type.__name__} or a preset name, got {type(task).__name__}."
    )
