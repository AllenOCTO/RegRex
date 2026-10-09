"""Public Training: binds Data, Model and a TrainingTask through core composition in ``regrex.training``."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from omegaconf import OmegaConf

from regrex._config import _config_error
from regrex.api._config_context import _capture_config_context
from regrex.api._contracts import _OMITTED, _Omitted
from regrex.api.task import _data_snapshot
from regrex.api.training import TrainingResult, TrainingStageResult
from regrex.training.composition import (
    TrainingComposition,
    TrainingData,
    compose_loaded,
    compose_training,
    load_training,
    training_data,
)
from regrex.training.composition import (
    TrainingTask as _TaskInput,
)

from ._recipes import TrainingTask, _as_recipe

if TYPE_CHECKING:
    from regrex.api.data import Data
    from regrex.api.model import Model
    from regrex.api.task import Task

# Data(config=...) preset whose keys a written Data view replaces in full (packaged configs only).
_VIEW_PRESET = "single_species"


class Training:
    """Bind a Model, Data and a training task into one run on the CLI's training configuration.

    Construction composes the CLI's training config with the chosen ``training/`` setup and
    binds the Model to the Data from metadata only: values the Model leaves to the Data (such
    as ``input_length`` and ``target_names`` of ``Model("dilated_cnn")``) are filled, and fixed
    or explicit values must agree, track names in order. The Model is not built, loaded,
    copied, moved or changed; it remains the object a run trains. Nothing reads sequence or
    target values, seeds random generators, creates directories or contacts the network.
    The composed config and input facts are a snapshot: later changes to the caller's
    mappings, Model or Data do not change this Training. ``run`` trains the Model in place.
    """

    _composition: TrainingComposition
    _model: Model
    _data: Data

    def __init__(
        self,
        *,
        model: Model,
        data: Data,
        task: Task | str,
        config: str | _Omitted = _OMITTED,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
        max_epochs: int | None | _Omitted = _OMITTED,
        batch_size: int | _Omitted = _OMITTED,
        learning_rate: float | _Omitted = _OMITTED,
        num_workers: int | _Omitted = _OMITTED,
        augment: Sequence[str | Mapping[str, object]] | None | _Omitted = _OMITTED,
        seed: int | _Omitted = _OMITTED,
        output_dir: str | Path | _Omitted = _OMITTED,
        freezing: Mapping[str, Sequence[str] | None] | None | _Omitted = _OMITTED,
        two_stage: object = _OMITTED,
        resume: object = _OMITTED,
        overrides: Sequence[str] = (),
    ) -> None:
        """Compose the run; see the class docstring and ``docs/api/python-contracts.md``.

        ``config`` names a ``training/`` setup. Omitted, it is ``finetune`` for a Model that
        starts from a checkpoint and ``default`` for a declaration without weights; a borrowed
        module (``Model.from_module``) needs it explicitly. ``task`` is a ``Task`` (``TrainingTask``
        is the same declaration) or a ``task/`` preset name, looked up with ``config_dirs`` (captured as by ``set_config_dirs``). ``max_epochs``, ``batch_size``, ``learning_rate``,
        ``num_workers``, ``augment`` (names or ``{name: params}`` mappings), ``seed`` and
        ``freezing`` (``freeze_groups`` or ``unfreeze_groups``) set the matching config values;
        omitted ones keep the setup's. ``None`` is a supplied null, valid only for
        ``max_epochs``, ``augment`` and ``freezing``. ``output_dir`` is resolved against the
        working directory now; omitted, it is ``hydraruns/<name>``. ``overrides`` are Hydra
        override strings applied last; one that sets the same value as an argument, or a
        value the Model, Data or task owns, fails. ``two_stage`` and ``resume`` are not
        supported yet and fail when given.

        Raises:
            TypeError, ValueError: An invalid argument or override, a setup that does not
                fit the Model, or Data with several species.
            NotImplementedError: ``two_stage`` or ``resume`` is given, or the setup is two-stage.
        """
        from regrex.api.data import Data
        from regrex.api.model import Model

        for name, value in (("two_stage", two_stage), ("resume", resume)):
            if value is not _OMITTED:
                _not_implemented(f"Training({name}=...)", f"{name} is not supported by Training yet")
        if not isinstance(model, Model):
            raise _config_error(TypeError, f"model must be a regrex.Model, got {type(model).__name__}.")
        if not isinstance(data, Data):
            raise _config_error(TypeError, f"data must be a regrex.Data, got {type(data).__name__}.")
        if not isinstance(config, _Omitted | str):
            raise _config_error(TypeError, f"config must be a training/ setup name, got {config!r}.")
        recipe = _as_recipe(task, TrainingTask, config_dirs)
        supplied = {
            "max_epochs": max_epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "num_workers": num_workers,
            "augment": augment,
            "seed": seed,
            "output_dir": output_dir,
            "freezing": freezing,
        }
        controls = {name: copy.deepcopy(value) for name, value in supplied.items() if not isinstance(value, _Omitted)}
        self._composition = compose_training(
            model=model._state,
            data=_training_data(data),
            task=_task_input(recipe),
            setup=None if isinstance(config, _Omitted) else config,
            controls=controls,
            overrides=tuple(overrides) if isinstance(overrides, list | tuple) else overrides,
            context=_capture_config_context(config_dirs),
        )
        self._model, self._data = model, data

    @classmethod
    def from_yaml(cls, path: str | Path) -> Training:
        """Compose the run an exported YAML file describes, with a new Model declaration.

        The file's ``hydra.searchpath`` is the only config-directory source. The Data is
        reopened from the written view (metadata only) and must match it; the Model is
        declared again from the written model and checkpoint references, unbuilt.
        """
        from regrex.api.data import Data
        from regrex.api.model import Model
        from regrex.models._model_binding import declaration_from_config
        from regrex.models._model_state import _ModelState

        loaded = load_training(path)
        model_node, finetuning = loaded.model_nodes()
        declaration = declaration_from_config(
            model_name=loaded.model_name,
            model=model_node,
            finetuning=finetuning,
            checkpoint_name=loaded.checkpoint_name,
            context=loaded.context,
        )
        model = Model._wrap(_ModelState.declared(declaration))
        settings = loaded.data_settings()
        data = Data(config=_VIEW_PRESET, config_dirs=[], **settings)
        training = cls.__new__(cls)
        training._composition = compose_loaded(loaded, model=model._state, data=_training_data(data))
        training._model, training._data = model, data
        return training

    def preview(self) -> Mapping[str, object]:
        """Describe the composed run from metadata; nothing is built, loaded, read or written.

        Keys: ``config`` (the composed config, resolved as the run resolves it, ``???`` kept),
        ``origins`` (where set values came from), ``compatibility`` (``status`` plus
        ``failures``, ``missing`` declarations, ``deferred`` checks that need loaded weights,
        ``pending`` checks that need values or execution, and ``passed``), ``components``
        (model, data and task facts), ``exportable`` and ``export_blockers``, ``setup``,
        ``seed``, ``output_dir`` and ``stages``. ``status`` is ``incompatible``,
        ``incomplete`` or ``pending``, never a claim that training is safe to start.
        Exportability reads the weights of a built or loaded Model once to detect edits.
        """
        return self._composition.preview()

    def to_yaml(self, path: str | Path) -> Path:
        """Write the run as CLI training YAML; fail naming every input YAML cannot replay.

        Memory-only Data, a borrowed live loss or module, and weights changed since they were
        built or loaded are not replayable. The file is the CLI's primary config:
        ``python -m regrex.train --config-dir <dir> --config-name <name>`` composes it.
        """
        return self._composition.export(path)

    def run(self) -> TrainingResult:
        """Train and validate the supplied Model in place on the CLI's core path; return the result.

        An unbuilt Model is built once under the run ``seed``; a loaded or borrowed one starts
        from its current weights. The run writes Lightning checkpoints under ``output_dir``
        (which must hold none yet), then restores the selected best checkpoint into the Model and
        returns its modules to the train/eval modes and device they had before the run. The
        caller's random generators and matmul precision are restored. ``to_yaml`` keeps
        describing this run's inputs afterwards. The Model is described by that best checkpoint
        from then on, so a later Training continuing from it (with a new ``output_dir``)
        exports and replays from the file; a borrowed ``Model.from_module`` stays borrowed.

        Raises:
            ValueError: The preview has failures or missing declarations, the built model does
                not fit the Data, the split selects no train or validation rows, or a batch
                breaks a task requirement (for example a negative count target).
            NotImplementedError: A requirement the runner cannot check yet, such as a Data
                ``selection`` or in-memory Data.
            FileExistsError: ``output_dir`` already holds checkpoints.
        """
        from regrex.utils.global_state import preserved_global_state

        with preserved_global_state():  # importing Lightning reseeds Python's random generator
            from regrex.training.execution import execute
        run = execute(self._composition)
        self._composition = run.composition
        artifacts = run.artifacts
        stage = TrainingStageResult(
            metrics=run.metrics,
            config=run.config,
            provenance=run.provenance,
            artifacts=artifacts,
            best_checkpoint=run.best_checkpoint,
            last_checkpoint=run.last_checkpoint,
        )
        return TrainingResult(
            model=self._model,
            metrics=run.metrics,
            stages={"train": stage},
            config=run.config,
            provenance=run.provenance,
            artifacts=artifacts,
            best_checkpoint=run.best_checkpoint,
            last_checkpoint=run.last_checkpoint,
        )

    def __repr__(self) -> str:
        composition = self._composition
        return f"Training({composition.model.state.describe()}, task={composition.task.label!r})"


def _not_implemented(operation: str, reason: str) -> NoReturn:
    raise _config_error(
        NotImplementedError,
        f"{operation}: {reason}. Training.run executes one stage from fresh weights or the Model's current "
        "weights; run a second Training for a further stage.",
    )


def _training_data(data: Data) -> TrainingData:
    """Snapshot *data*'s metadata facts for core composition; reads no stored values."""
    preview, track_ids = _data_snapshot(data)
    if preview["source"] == "store":
        return training_data(preview, track_ids, data.config)
    return training_data(
        preview,
        track_ids,
        None,
        "The Data is held in memory (Data.from_arrays), so no path replays it; write it to a stored "
        "dataset and open that with Data(path).",
    )


def _task_input(recipe: Any) -> _TaskInput:
    label = OmegaConf.select(recipe._config, "task.name")
    return _TaskInput(recipe._config, recipe._live_loss, str(label) if label is not None else "inline")
