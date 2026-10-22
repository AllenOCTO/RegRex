"""Training composition: bind Model state, Data facts and a task recipe into one CLI training config.

:func:`compose_training` composes the CLI's own primary config (``config_train`` for a Model
declared without weights, ``config_finetune`` for one that starts from weights) with the
chosen ``training/`` setup, then applies, in increasing precedence: the task's loss, metrics,
callbacks and ``task`` node; the bound model and the Data view; named controls; and Hydra
value overrides. A value set both by a named control and an override fails. The result is a
:class:`TrainingComposition`: the canonical config, the bound inputs with their provenance,
and every compatibility check, kept apart as failures, missing declarations and checks that
only execution can perform.

Core inputs are core state and plain facts: a :class:`~regrex.models._model_state._ModelState`
(the runtime owner, never replaced or changed), a :class:`TrainingData` snapshot and a declared
task config. Nothing here builds a model, loads weights, reads sequence or target values,
creates directories, seeds random generators or changes Hydra's global state. Only
:meth:`TrainingComposition.export` writes, and only the requested YAML file.
"""

from __future__ import annotations

import copy
import hashlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict
from omegaconf.errors import OmegaConfBaseException

from regrex._config import _compose_config, _config_error, _ConfigContext
from regrex._config.facts import AugmentFacts, data_facts
from regrex._config.hydra import _apply_value_overrides, _split_overrides
from regrex._config.obligations import Obligation
from regrex._config.recipes import _obligations
from regrex._config.requirements import RuleResult, evaluate_training
from regrex._config.task import _mapping, _requires, _task_keys, _validate_task_config
from regrex.data.data_view import escape_config_literals
from regrex.models._model_binding import BoundModel, ModelConfig, bind_model, model_config, replay_reason
from regrex.models._model_state import _ModelState
from regrex.training.data_defaults import metadata_defaults
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

TRAIN_CONFIG = "config_train"
FINETUNE_CONFIG = "config_finetune"
# Defaults the composition replaces with its own inputs, per CLI primary config.
_REPLACED_DEFAULTS = {
    TRAIN_CONFIG: ("~data", "~model", "~task"),
    FINETUNE_CONFIG: ("~data", "~task", "~checkpoint@finetuning.pretrained_model", "~head@finetuning.adapter"),
}
SCRATCH_SETUP = "default"
FINETUNE_SETUP = "finetune"
# Named controls and the config paths they set; ``output_dir`` sets ``hydra.run.dir`` on export.
CONTROL_PATHS = {
    "max_epochs": "trainer.max_epochs",
    "batch_size": "data.batch_size",
    "learning_rate": "learning_rate",
    "num_workers": "data.num_workers",
    "augment": "data.augmentations",
    "seed": "seed",
    "freezing": "finetuning.freezing",
    "output_dir": "hydra.run.dir",
}
# The run instantiates ``optimizer`` as configured, so ``optimizer.lr`` is the rate it trains with;
# the preview and the named control report ``learning_rate``, so ``optimizer.lr`` must be set and
# equal to it (normally ``${learning_rate}``). An absent ``lr`` would train with the optimizer's default.
OPTIMIZER_LR_PATH = "optimizer.lr"
# The Model's keys under ``finetuning`` and the Data view's keys under ``data``: the composition
# writes them from its inputs, and YAML replay reads them back.
_MODEL_FINETUNING_KEYS = ("pretrained_model", "adapter", "output_tracks")
_DATA_VIEW_KEYS = ("zarr_root", "mode", "species", "split_config", "selection")
# Values the Model, Data and task own; an override would describe objects other than the run's.
_OWNED_PATHS = (
    "model",
    *(f"finetuning.{key}" for key in _MODEL_FINETUNING_KEYS),
    *(f"data.{key}" for key in _DATA_VIEW_KEYS),
    "data.target_array",
    "task",
    "mode",
)
_OWNED_GROUPS = ("model", "task", "data", "checkpoint", "head", "loss", "metrics", "training")
_FREEZING_KEYS = ("freeze_groups", "unfreeze_groups")
_NULLABLE_CONTROLS = ("max_epochs", "augment", "freezing")
_HYDRA_OUTPUT_DIR = "${hydra:runtime.output_dir}"
_JOB_LOGGING = {"override hydra/job_logging": "custom"}
Status = Literal["incompatible", "incomplete", "pending"]


@dataclass(frozen=True)
class TrainingData:
    """A snapshot of the training Data view's metadata; no Data object reaches core.

    ``preview`` is ``Data.preview()``; ``track_ids`` the selected track IDs per species, in
    order; ``config`` the replayable ``Data.config`` (escaped strings) of a persistent store,
    or ``None`` with ``config_reason`` when the Data is held in memory. ``partitions`` counts
    the selected rows per ``train``/``val``/``test`` assignment of the chosen split, or is
    ``None`` when no split is chosen or the store is in memory. Build it with :func:`training_data`.
    """

    preview: Mapping[str, Any]
    track_ids: Mapping[str, tuple[str, ...]]
    config: Mapping[str, Any] | None
    config_reason: str | None = None
    partitions: Mapping[str, int] | None = None
    defaults: Mapping[str, Any] = field(default_factory=dict)


_PARTITIONS = ("train", "val", "test")
_REQUIRED_PARTITIONS = ("train", "val")


def training_data(
    preview: Mapping[str, Any],
    track_ids: Mapping[str, tuple[str, ...]],
    config: Mapping[str, Any] | None,
    config_reason: str | None = None,
) -> TrainingData:
    """Snapshot a Data view's metadata, counting its selected rows per split partition.

    For a persistent single-species view with a chosen split, reads only the split's sequences
    annotation column (the split column, or ``chromosome``), without the sequence-hash
    verification; no sequence or target values are read. Chromosome splits assign rows as the
    loader does: listed ``val_chroms``/``test_chroms``, then ``train_chroms`` or, for ``"auto"``,
    every other chromosome.

    Missing target kinds default to continuous and missing strand declarations to unstranded
    in this owned snapshot only. Applied defaults are logged and retained for run provenance;
    the original Data and store are unchanged. Explicit declarations always take precedence.
    """
    preview = copy.deepcopy(dict(preview))
    defaults = {}
    for name, entry in preview["species"].items():
        applied = metadata_defaults(
            (array for array, metadata in entry["target_metadata"].items() if metadata["kind"] is None),
            strand_declared=entry["stranded"] is not None,
        )
        for array, metadata in applied.get("target_metadata", {}).items():
            entry["target_metadata"][array].update(metadata)
        if "strand" in applied:
            entry["stranded"] = False
        if applied:
            defaults[name] = applied
            logger.warning(
                "Training [%s]: missing metadata; using defaults %s. Source data is unchanged.", name, applied
            )
    partitions = None
    species = list(preview["species"])
    split = preview["species"][species[0]]["split"] if len(species) == 1 else None
    if config is not None and split is not None:
        from regrex.data.dataset_store import resolve

        column = split["column"] if split["method"] == "annotation" else "chromosome"
        values = resolve(preview["path"], species[0], "sequences", verify=False).read([column])[column]
        rows = (config.get("selection") or {}).get("sequences")
        values = values if rows is None else values.iloc[np.asarray(rows, dtype=np.intp)]
        if split["method"] == "annotation":
            partitions = {name: int((values == name).sum()) for name in _PARTITIONS}
        else:
            partitions = {name: int(values.isin(_chromosomes(split, name, values)).sum()) for name in _PARTITIONS}
    return TrainingData(preview, dict(track_ids), copy.deepcopy(config), config_reason, partitions, defaults)


@dataclass(frozen=True)
class TrainingTask:
    """A task's read-only resolution context, borrowed live loss and label for names.

    On YAML replay the context is the exported config: custom root values remain
    available to task interpolations, but training settings are not task parameters.
    """

    config: DictConfig
    live_loss: object | None = None
    label: str = "task"


@dataclass(frozen=True)
class TrainingComposition:
    """One bound training run, from metadata only; see the module docstring.

    ``config`` is the canonical composed config, read-only, with lazy interpolations (such as
    ``${hydra:runtime.output_dir}``) left for the run. ``model`` keeps the caller's model state
    as runtime owner and the Data-bound declaration the runner builds. ``results`` are metadata
    checks; ``obligations`` are checks only execution can perform. ``blockers`` say why YAML
    cannot replay these inputs, apart from weights edited in place (checked at export, or once
    by :meth:`for_run` before execution changes them).
    """

    config: DictConfig
    context: _ConfigContext
    model: BoundModel
    model_config: ModelConfig
    data: TrainingData
    task: TrainingTask
    species: str
    seed: int
    output_dir: Path
    setup: str | None
    origins: Mapping[str, str]
    results: tuple[RuleResult, ...]
    obligations: tuple[Obligation, ...]
    blockers: tuple[str, ...] = field(default=())
    weights_checked: bool = False

    @property
    def status(self) -> Status:
        """``incompatible`` (a known failure), ``incomplete`` (a missing declaration) or ``pending``.

        ``pending`` means every metadata check passed or waits for loaded weights; execution
        checks remain. No status means training is safe to start.
        """
        if any(result.outcome == "FAIL" for result in self.results):
            return "incompatible"
        if any(result.outcome == "UNKNOWN" and result.cause == "undeclared" for result in self.results):
            return "incomplete"
        return "pending"

    def export_blockers(self) -> list[str]:
        """Return every reason YAML cannot replay this run, reading live weights once to detect edits."""
        blockers = list(self.blockers)
        if self.model_config.reason is None and not self.weights_checked:
            reason = self.model_recipe_reason() or replay_reason(self.model.state, self.seed)
            if reason is not None:
                blockers.append(reason)
        return blockers

    def model_recipe_reason(self) -> str | None:
        """Compare the live state's recipe with this composition's captured, Data-bound recipe.

        A matching weight digest only proves the state's *current* recipe. Another run
        can adopt a new checkpoint and reset that digest without updating this composition.
        Compare the CLI descriptions first; an unbuilt declaration and its Data-bound
        materialization have the same description, but a newly adopted checkpoint does not.
        """
        if self.model_config.reason is None and model_config(self.rebind(), self.context) != self.model_config:
            return (
                "The model recipe has changed since this Training was constructed (for example, another "
                "Training used the shared Model). Construct a new Training with the current Model, or use "
                "a separate Model for the original recipe."
            )
        return None

    def for_run(self) -> TrainingComposition:
        """Return this composition with its export blockers fixed now, before a run trains the Model.

        Export then describes the run's inputs, not the weights the run leaves in the Model.
        """
        return replace(self, blockers=tuple(self.export_blockers()), weights_checked=True)

    def rebind(self) -> BoundModel:
        """Bind the Model to the Data again; after it is built or loaded, its actual facts are compared."""
        return _bind(self.model.state, self.data, self.species, OmegaConf.select(self.config, "data.target_array"))

    def recheck(self) -> tuple[RuleResult, ...]:
        """Re-evaluate binding, task and freezing requirements using the materialized Model's facts."""
        bound = self.rebind()
        return (
            *bound.results,
            *_task_results(self.config, self.task, self.data, bound),
            *_freezing_results(self.config, bound),
        )

    def run_config(self) -> DictConfig:
        """Return a new, writable config to execute, with ``${hydra:runtime.output_dir}`` filled in."""
        output_dir = str(escape_config_literals(str(self.output_dir)))
        return OmegaConf.create(cast(dict[str, Any], _substitute(_mapping(self.config), output_dir)))

    def preview(self) -> dict[str, Any]:
        """Describe the composition as plain values; see ``Training.preview``."""
        blockers = self.export_blockers()
        results = [asdict(result) for result in self.results]
        model = self.model
        return {
            "config": _resolved(self.config, self.output_dir),
            "origins": dict(self.origins),
            "compatibility": {
                "status": self.status,
                "failures": [result for result in results if result["outcome"] == "FAIL"],
                "missing": [r for r in results if r["outcome"] == "UNKNOWN" and r["cause"] == "undeclared"],
                "deferred": [r for r in results if r["outcome"] == "UNKNOWN" and r["cause"] == "deferred"],
                "pending": [asdict(obligation) for obligation in self.obligations],
                "passed": [result for result in results if result["outcome"] == "PASS"],
            },
            "components": {
                "model": {
                    "origin": model.state.origin,
                    "live": model.state.live,
                    "starts_from_weights": model.starts_from_weights,
                    "values": {name: asdict(value) for name, value in model.values.items()},
                },
                "data": {
                    "source": self.data.preview["source"],
                    "path": self.data.preview["path"],
                    "species": self.species,
                    "split": self.data.preview["species"][self.species]["split"],
                    "target_array": OmegaConf.select(self.task.config, "task.target_array"),
                    "target_metadata": copy.deepcopy(self.data.preview["species"][self.species]["target_metadata"]),
                    "stranded": self.data.preview["species"][self.species]["stranded"],
                    "defaults": copy.deepcopy(dict(self.data.defaults)),
                },
                "task": {"name": self.task.label, "live_loss": self.task.live_loss is not None},
            },
            "exportable": not blockers,
            "export_blockers": blockers,
            "setup": self.setup,
            "seed": self.seed,
            "output_dir": self.output_dir,
            "stages": (
                {
                    "name": "train",
                    "max_epochs": _select(self.config, "trainer.max_epochs"),
                    # Equal to the optimizer's rate: _check_setup requires optimizer.lr == learning_rate.
                    "learning_rate": _select(self.config, CONTROL_PATHS["learning_rate"]),
                    "freezing": _mapping_or_none(OmegaConf.select(self.config, "finetuning.freezing")),
                },
            ),
        }

    def export(self, path: str | Path) -> Path:
        """Write the canonical config as CLI training YAML; fail with every blocker otherwise.

        The file names the model (and a ``checkpoint/`` config reference) in ``defaults``,
        records the captured search directories in ``hydra.searchpath`` and the output
        directory in ``hydra.run.dir``, and keeps interpolations and escaped literals as composed.
        """
        blockers = self.export_blockers()
        if blockers:
            raise _config_error(
                ValueError,
                "This Training cannot be exported as replayable YAML:\n" + "\n".join(f"  - {b}" for b in blockers),
            )
        content = _mapping(self.config)
        content.pop("model", None)
        finetuning = content.get("finetuning")
        if isinstance(finetuning, dict):
            for key in _MODEL_FINETUNING_KEYS:
                finetuning.pop(key, None)
        for key, node in self.model_config.written.items():
            if key == "finetuning":
                content.setdefault("finetuning", {}).update(copy.deepcopy(node))
            else:
                content[key] = copy.deepcopy(node)
        written = {
            "defaults": [*map(dict, self.model_config.defaults), dict(_JOB_LOGGING), "_self_"],
            "hydra": {
                "searchpath": self.context.searchpath(),
                "run": {"dir": escape_config_literals(str(self.output_dir))},
                "job": {"chdir": False},
            },
            **content,
        }
        path = Path(path)
        OmegaConf.save(OmegaConf.create(written), path, resolve=False)
        return path


# ---------------------------------------------------------------------------
# Composition from inputs
# ---------------------------------------------------------------------------
def compose_training(
    *,
    model: _ModelState,
    data: TrainingData,
    task: TrainingTask,
    setup: str | None,
    controls: Mapping[str, object],
    overrides: Sequence[str],
    context: _ConfigContext,
) -> TrainingComposition:
    """Compose a training run from Model state, Data facts and a task; see the module docstring.

    *setup* is a ``training/`` option, or ``None`` to choose it from the Model: ``finetune``
    when it starts from a checkpoint, ``default`` for a declaration without weights; a borrowed
    module needs an explicit setup. *controls* holds only the supplied named controls (see
    ``CONTROL_PATHS``); an explicit ``None`` is kept as null where null is valid and rejected
    elsewhere. *overrides* are Hydra override strings: group overrides select setup presets,
    value overrides apply last.

    Raises:
        TypeError, ValueError: An invalid control, a forbidden or conflicting override, a
            setup that does not fit the Model, or Data with several species.
        NotImplementedError: The setup enables two-stage training.
    """
    species = _single_species(data)
    target_array = OmegaConf.select(task.config, "task.target_array")
    bound = _bind(model, data, species, target_array)
    described = model_config(bound, context)
    origins: dict[str, str] = {}

    if setup is None:
        setup = _default_setup(bound)
        origins["setup"] = (
            f"default {setup!r} for a Model that starts from weights"
            if bound.starts_from_weights
            else f"default {setup!r} for a Model declared without weights"
        )
    else:
        origins["setup"] = "argument config"
    primary = FINETUNE_CONFIG if bound.starts_from_weights else TRAIN_CONFIG
    origins["primary"] = f"{primary}.yaml"
    _check_controls(controls, bound)
    groups, values = _overrides(primary, setup, overrides, controls, context)
    config = _compose_config(primary, groups, context)

    with open_dict(config):
        _apply_task(config, task, origins)
        _apply_model(config, described, origins)
        _apply_data(config, data, species, target_array, origins)
        _apply_controls(config, controls, origins)
    _apply_value_overrides(config, values)
    _check_setup(
        config, f"setup {setup!r} with overrides {list(overrides)}" if overrides else f"setup {setup!r}", bound
    )
    for override in values:
        origins[override.key_or_group] = f"override {override.input_line!r}"
    if OmegaConf.is_missing(config, "name"):
        with open_dict(config):
            config.name = _default_name(config, bound, task)
        origins["name"] = "default <model>_<task>_<config hash>"
    output_dir = _output_dir(controls, config, origins)
    OmegaConf.set_readonly(config, True)
    return _finish(
        config,
        context=context,
        bound=bound,
        described=described,
        data=data,
        task=task,
        species=species,
        output_dir=output_dir,
        setup=setup,
        origins=origins,
    )


def _finish(
    config: DictConfig,
    *,
    context: _ConfigContext,
    bound: BoundModel,
    described: ModelConfig,
    data: TrainingData,
    task: TrainingTask,
    species: str,
    output_dir: Path,
    setup: str | None,
    origins: dict[str, str],
) -> TrainingComposition:
    seed = _select(config, "seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise _config_error(TypeError, f"The training seed must be an int, got {seed!r}.")
    results = (*bound.results, *_data_results(data, species, config), *_task_results(config, task, data, bound))
    results += (*_freezing_results(config, bound), *_missing_values(config))
    blockers = [reason for reason in (data.config_reason, described.reason) if reason is not None]
    if task.live_loss is not None:
        blockers.append(
            f"The task borrows a live {type(task.live_loss).__name__} loss; declare the loss by config name "
            "or recipe mapping to export the training config."
        )
    return TrainingComposition(
        config=config,
        context=context,
        model=bound,
        model_config=described,
        data=data,
        task=task,
        species=species,
        seed=seed,
        output_dir=output_dir,
        setup=setup,
        origins=origins,
        results=results,
        obligations=_execution_obligations(config, task, data, live=bound.state.live),
        blockers=tuple(blockers),
    )


def _single_species(data: TrainingData) -> str:
    species = list(data.preview["species"])
    if len(species) != 1:
        raise _config_error(
            ValueError,
            f"Training supports one species for now; this Data has species {species}. "
            f"Select one: data.select(species={species[0]!r}).",
        )
    return species[0]


def _bind(model: _ModelState, data: TrainingData, species: str, target_array: object) -> BoundModel:
    entry = data.preview["species"][species]
    target = entry["target_metadata"].get(target_array) if isinstance(target_array, str) else None
    return bind_model(
        model,
        species=species,
        track_ids=data.track_ids[species],
        input_length=entry["input_length"],
        output_bins=None if target is None else target["output_bins"],
    )


def _default_setup(bound: BoundModel) -> str:
    if bound.state.origin == "module":
        raise _config_error(
            ValueError,
            f"{bound.state.describe()} borrows a live module, so its weights' origin cannot choose a training "
            f"setup; pass config={SCRATCH_SETUP!r} or config={FINETUNE_SETUP!r}.",
        )
    return FINETUNE_SETUP if bound.starts_from_weights else SCRATCH_SETUP


def _check_setup(config: DictConfig, source: str, bound: BoundModel) -> None:
    """Reject a final composed config (*source* describes it) that Training cannot run or that misfits the Model."""
    if _select(config, "two_stage.enabled"):
        raise _config_error(
            NotImplementedError,
            f"The training config from {source} enables two-stage training, which Training does not run yet; "
            "choose a single-stage setup.",
        )
    if "finetuning" in config and not bound.starts_from_weights:
        raise _config_error(
            ValueError,
            f"The training config from {source} configures finetuning, but {bound.state.describe()} starts "
            f"without weights; use config={SCRATCH_SETUP!r}, or declare the Model with checkpoint=.",
        )
    optimizer_lr = _select(config, OPTIMIZER_LR_PATH)
    learning_rate = _select(config, CONTROL_PATHS["learning_rate"])
    if optimizer_lr is None:
        raise _config_error(
            ValueError,
            f"The training config from {source} does not set {OPTIMIZER_LR_PATH}, so the run would train with "
            f"the optimizer's default rate, not learning_rate={learning_rate!r}; set {OPTIMIZER_LR_PATH} to "
            "${learning_rate} in the optimizer config.",
        )
    if optimizer_lr != learning_rate:
        raise _config_error(
            ValueError,
            f"The training config from {source} sets {OPTIMIZER_LR_PATH}={optimizer_lr!r} but "
            f"learning_rate={learning_rate!r}; the run trains with {OPTIMIZER_LR_PATH} while Training reports "
            f"learning_rate, so set {OPTIMIZER_LR_PATH} to ${{learning_rate}} and change learning_rate instead.",
        )


def _check_controls(controls: Mapping[str, object], bound: BoundModel) -> None:
    """Check supplied named controls together; ``None`` is valid only for nullable ones.

    Raises ``TypeError`` when every problem is a wrong type or null, otherwise ``ValueError``.
    """
    problems: list[tuple[type[Exception], str]] = []
    for name, value in controls.items():
        if value is None:
            if name not in _NULLABLE_CONTROLS:
                problems.append((TypeError, f"{name} cannot be None; omit it to keep the configured value."))
            continue
        problem = _control_problem(name, value)
        if problem is not None:
            problems.append((problem[0], f"{name}: {problem[1]}"))
    if "freezing" in controls and not bound.starts_from_weights:
        problems.append((ValueError, "freezing applies to a Model that starts from weights; this Model has none."))
    if problems:
        error = TypeError if all(kind is TypeError for kind, _ in problems) else ValueError
        raise _config_error(
            error, "Invalid Training arguments:\n" + "\n".join(f"  - {message}" for _, message in problems)
        )


def _control_problem(name: str, value: object) -> tuple[type[Exception], str] | None:
    def integer(minimum: int) -> tuple[type[Exception], str] | None:
        if isinstance(value, bool) or not isinstance(value, int):
            return TypeError, f"must be an int, got {value!r}"
        return None if value >= minimum else (ValueError, f"must be >= {minimum}, got {value}")

    if name == "max_epochs":
        return integer(-1)
    if name == "batch_size":
        return integer(1)
    if name == "num_workers":
        return integer(0)
    if name == "seed":
        return integer(0)
    if name == "learning_rate":
        if isinstance(value, bool) or not isinstance(value, int | float):
            return TypeError, f"must be a number, got {value!r}"
        return None if value > 0 else (ValueError, f"must be > 0, got {value}")
    if name == "output_dir":
        valid = isinstance(value, str | os.PathLike) and bool(os.fspath(value))
        return None if valid else (TypeError, f"must be a non-empty path, got {value!r}")
    problem = _augment_problem(value) if name == "augment" else _freezing_problem(value)
    return None if problem is None else (ValueError, problem)


def _augment_problem(value: object) -> str | None:
    from regrex.data.augmentations import AUGMENTATION_REGISTRY

    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        return f"must be a list of augmentation names or {{name: params}} mappings, got {value!r}"
    for entry in value:
        if isinstance(entry, Mapping) and len(entry) == 1:
            name, params = next(iter(entry.items()))
            if params is not None and not isinstance(params, Mapping):
                return f"the parameters of {name!r} must be a mapping, got {params!r}"
        elif isinstance(entry, str):
            name = entry
        else:
            return (
                f"entries must be augmentation names or single-key mappings, got {entry!r}; live Augmentation "
                "objects are not supported by Training yet"
            )
        if name not in AUGMENTATION_REGISTRY:
            return f"unknown augmentation {name!r}; registered: {sorted(AUGMENTATION_REGISTRY)}"
    return None


def _freezing_problem(value: object) -> str | None:
    if not isinstance(value, Mapping):
        return f"must be a mapping with freeze_groups or unfreeze_groups, got {value!r}"
    unknown = sorted(set(value) - set(_FREEZING_KEYS))
    if unknown:
        return f"unknown keys {unknown}; use {list(_FREEZING_KEYS)}"
    for key, groups in value.items():
        if groups is not None and (
            isinstance(groups, str) or not isinstance(groups, Sequence) or not all(isinstance(g, str) for g in groups)
        ):
            return f"{key} must be a list of group names, got {groups!r}"
    if value.get("freeze_groups") and value.get("unfreeze_groups"):
        return "set freeze_groups or unfreeze_groups, not both"
    return None


def _overrides(
    primary: str,
    setup: str,
    overrides: Sequence[str],
    controls: Mapping[str, object],
    context: _ConfigContext,
) -> tuple[list[str], list[Any]]:
    """Return the group overrides to compose with and the value overrides to apply last."""
    if isinstance(overrides, str) or not isinstance(overrides, Sequence):
        raise _config_error(TypeError, f"overrides must be a list of Hydra override strings, got {overrides!r}.")
    if not all(isinstance(override, str) for override in overrides):
        raise _config_error(TypeError, f"overrides must be strings, got {list(overrides)!r}.")
    own = [*_REPLACED_DEFAULTS[primary], f"training={setup}"]
    groups, values = _split_overrides(primary, [*own, *overrides], context)
    problems = []
    for line in groups[len(own) :]:
        group = line.lstrip("~+").split("=", 1)[0].split("@", 1)[0]
        if group.startswith("hydra") or group in _OWNED_GROUPS:
            problems.append(
                f"{line!r} selects {group!r}, which the Model, Data, task or config= argument sets; change that "
                "input instead."
            )
    supplied = {name: CONTROL_PATHS[name] for name in controls}
    for override in values:
        key = override.key_or_group
        if override.is_hydra_override():
            problems.append(f"{override.input_line!r} sets Hydra settings; use output_dir= or config_dirs=.")
            continue
        owned = [path for path in _OWNED_PATHS if _overlaps(key, path)]
        if owned:
            problems.append(f"{override.input_line!r} changes {owned[0]!r}, which the Model, Data or task sets.")
        if key == OPTIMIZER_LR_PATH:
            problems.append(
                f"{override.input_line!r} sets the optimizer's learning rate, which follows learning_rate; use "
                "the learning_rate= argument or a learning_rate= override."
            )
            continue
        named = [name for name, path in supplied.items() if _overlaps(key, path)]
        if named:
            problems.append(f"{override.input_line!r} conflicts with the {named[0]}= argument; give one of them.")
    if problems:
        raise _config_error(ValueError, "Invalid Training overrides:\n" + "\n".join(f"  - {p}" for p in problems))
    return groups, values


def _overlaps(key: str, path: str) -> bool:
    return key == path or key.startswith(f"{path}.") or path.startswith(f"{key}.")


def _apply_task(config: DictConfig, task: TrainingTask, origins: dict[str, str]) -> None:
    task_config = _mapping(task.config)
    for key, value in task_config.items():
        if key == "callbacks":
            continue
        config[key] = value
        origins[key] = "task"
    callbacks = task_config.get("callbacks") or {}
    if callbacks:
        if config.get("callbacks") is None:
            config.callbacks = {}
        for name, entry in callbacks.items():
            config.callbacks[name] = entry
            origins[f"callbacks.{name}"] = "task"


def _apply_model(config: DictConfig, described: ModelConfig, origins: dict[str, str]) -> None:
    # Absence is part of the Model declaration too: a setup must not supply a head
    # or output selection the Model does not own. Keep setup-owned options (freezing).
    finetuning = config.get("finetuning")
    if isinstance(finetuning, DictConfig):
        for name in _MODEL_FINETUNING_KEYS:
            if name in finetuning.keys():
                del finetuning[name]
            origins.pop(f"finetuning.{name}", None)
    for key, node in described.nodes.items():
        if key == "finetuning":
            if config.get("finetuning") is None:
                config.finetuning = {}
            for name, value in node.items():
                config.finetuning[name] = value
                origins[f"finetuning.{name}"] = "model"
        else:
            config[key] = node
            origins[key] = "model"


def _apply_data(
    config: DictConfig, data: TrainingData, species: str, target_array: object, origins: dict[str, str]
) -> None:
    entry = data.preview["species"][species]
    if data.config is not None:
        view = copy.deepcopy(dict(data.config))
    else:
        view = {"zarr_root": None, "mode": "single-species", "species": escape_config_literals(species)}
        if entry["split"] is not None:
            view["split_config"] = escape_config_literals(entry["split"])
    # No chosen split must not fall back to the loading preset's split.
    view.setdefault("split_config", None)
    view["target_array"] = escape_config_literals(target_array) if isinstance(target_array, str) else None
    for key, value in view.items():
        config.data[key] = value
        origins[f"data.{key}"] = "task" if key == "target_array" else "data"


def _apply_controls(config: DictConfig, controls: Mapping[str, object], origins: dict[str, str]) -> None:
    for name, value in controls.items():
        if name == "output_dir":
            continue
        path = CONTROL_PATHS[name]
        if name == "augment" and value is not None:
            value = [escape_config_literals(_plain(entry)) for entry in cast(Sequence[object], value)]
        elif name == "freezing" and value is not None:
            value = {key: None if groups is None else list(groups) for key, groups in cast(Mapping, value).items()}
        OmegaConf.update(config, path, value, merge=False, force_add=True)
        origins[path] = f"argument {name}"


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


def _default_name(config: DictConfig, bound: BoundModel, task: TrainingTask) -> str:
    """Return ``<model>_<task>_<hash>``: a short SHA-256 of the composed config, without its name."""
    content = _mapping(config)
    content.pop("name", None)
    digest = hashlib.sha256(OmegaConf.to_yaml(OmegaConf.create(content), resolve=False).encode()).hexdigest()[:8]
    state = bound.state
    if state.declaration is not None:
        model = state.declaration.name
    elif state.origin == "checkpoint":
        model = "checkpoint"
    else:
        model = type(state.module()).__name__
    return f"{model}_{task.label}_{digest}".replace("/", "_")


def _output_dir(controls: Mapping[str, object], config: DictConfig, origins: dict[str, str]) -> Path:
    if "output_dir" in controls:
        origins["output_dir"] = "argument output_dir"
        return Path(os.path.abspath(os.path.expanduser(os.fspath(cast(str, controls["output_dir"])))))
    origins["output_dir"] = "default hydraruns/<name> under the working directory"
    return Path(os.path.abspath(os.path.join("hydraruns", str(_select(config, "name")))))


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def _chromosomes(split: Mapping[str, Any], partition: str, chromosomes: Any) -> list[str]:
    """Return the chromosomes of *partition*, as the loader's chromosome split selects each partition."""
    listed = split.get(f"{partition}_chroms") or []
    if listed != "auto":
        return list(listed)
    reserved = {chrom for key in ("val_chroms", "test_chroms") for chrom in split.get(key) or []}
    return sorted(set(chromosomes) - reserved)


def _data_results(data: TrainingData, species: str, config: DictConfig) -> list[RuleResult]:
    entry = data.preview["species"][species]
    results = []
    for axis in ("sequences", "tracks"):
        count = entry[f"num_{axis}"]
        if count == 0:
            results.append(
                RuleResult(f"data.{axis}", "FAIL", f"the Data selects no {axis}", f"select {axis} to train on", species)
            )
    if entry["split"] is None:
        results.append(
            RuleResult(
                "data.split",
                "FAIL",
                "the Data chooses no split, so it has no train and validation partitions",
                f"choose one with data.split(column) from {list(entry['split_options'])}, or declare a "
                "chromosome split_config with Data(config=...)",
                species,
            )
        )
    else:
        results.append(RuleResult("data.split", "PASS", f"split {entry['split']}", species=species))
    if data.partitions is not None:
        empty = [name for name in _REQUIRED_PARTITIONS if data.partitions[name] == 0]
        counts = ", ".join(f"{name}={count}" for name, count in data.partitions.items())
        if empty:
            results.append(
                RuleResult(
                    "data.partitions",
                    "FAIL",
                    f"the selected rows have no {' or '.join(empty)} rows under the chosen split ({counts})",
                    "select rows from every required partition; test rows stay held out",
                    species,
                )
            )
        else:
            results.append(
                RuleResult("data.partitions", "PASS", f"selected rows per partition: {counts}", species=species)
            )
    target_array = _select(config, "data.target_array")
    target = entry["target_metadata"].get(target_array) if isinstance(target_array, str) else None
    if target is not None and target_array != "target" and "processing" not in target:
        results.append(
            RuleResult(
                "data.target_array",
                "FAIL",
                f"{target_array!r} has no materialization record; Data.target can read it, but the training "
                "loader requires a record for every array other than 'target', which also guarantees its track "
                "order (D37)",
                "train on 'target', or publish the array with a materialization record",
                species,
            )
        )
    return results


def _task_results(config: DictConfig, task: TrainingTask, data: TrainingData, bound: BoundModel) -> list[RuleResult]:
    augmentations = _select(config, "data.augmentations") or []
    names = [next(iter(entry)) if isinstance(entry, Mapping) else entry for entry in augmentations]
    augment: AugmentFacts = {"reverse_complement": "reverse_complement" in names, "strand_pairing_verified": None}
    return list(
        evaluate_training(
            _requires(config, "task"),
            target_array=OmegaConf.select(config, "task.target_array"),
            data=data_facts(data.preview, data.track_ids),
            model=bound.facts,
            augment=augment,
        )
    )


def _missing_values(config: DictConfig | ListConfig, prefix: str = "") -> list[RuleResult]:
    """Return one ``missing`` result for each mandatory ``???`` value the composition leaves."""
    results = []
    keys: list[Any] = list(range(len(config))) if isinstance(config, ListConfig) else list(config.keys())
    for key in keys:
        path = f"{prefix}{key!s}"
        if OmegaConf.is_missing(config, key):
            results.append(
                RuleResult(
                    f"config.{path}",
                    "UNKNOWN",
                    f"{path} is a mandatory value (???) with no value",
                    f"set it with overrides=['{path}=...'] or the matching argument",
                    cause="undeclared",
                )
            )
            continue
        child = config._get_node(key)  # pylint: disable=protected-access
        if isinstance(child, DictConfig | ListConfig) and not child._is_none() and not child._is_interpolation():
            results.extend(_missing_values(child, f"{path}."))
    return results


def _freezing_groups(config: DictConfig) -> list[str]:
    freezing = _select(config, "finetuning.freezing")
    if not isinstance(freezing, dict):
        return []
    return [group for key in _FREEZING_KEYS for group in freezing.get(key) or []]


def _freezing_results(config: DictConfig, bound: BoundModel) -> list[RuleResult]:
    """Check freezing groups against a live module's ``freezing_structure``; an unbuilt one checks at the run."""
    groups = _freezing_groups(config)
    if not groups or not bound.state.live:
        return []
    available = list(bound.state.module().freezing_structure)
    unknown = [group for group in groups if group not in available]
    if unknown:
        return [
            RuleResult(
                "finetuning.freezing",
                "FAIL",
                f"freezing groups {unknown} are not in the model's freezing_structure {available}",
                "choose groups from the model's freezing_structure",
            )
        ]
    return [RuleResult("finetuning.freezing", "PASS", f"freezing groups {groups} exist")]


def _execution_obligations(
    config: DictConfig, task: TrainingTask, data: TrainingData, *, live: bool
) -> tuple[Obligation, ...]:
    # The final config, after overrides, decides the effective loss and its checks.
    obligations = list(_obligations("training", config, live_loss=task.live_loss))
    if data.partitions is None:
        obligations.append(
            Obligation(
                "partitions.membership",
                "data.split_config",
                "the selected rows include train and validation assignments; test rows stay held out and "
                "unassigned rows are not trained on (read when values load)",
            )
        )
    if OmegaConf.select(config, "data.selection") is not None:
        obligations.append(
            Obligation(
                "loader.selection",
                "data.selection",
                "the loader reads only the selected rows and tracks, in view order; the current ZarrDataModule "
                "takes no selection, so the runner must adapt it",
            )
        )
    if data.config is None:
        obligations.append(
            Obligation(
                "loader.memory_store",
                "data.zarr_root",
                "the loader reads the in-memory store this process holds; no path replays it",
            )
        )
    if _freezing_groups(config) and not live:
        obligations.append(
            Obligation(
                "freezing.groups",
                "finetuning.freezing",
                "every freezing group names an entry of the built model's freezing_structure",
            )
        )
    return tuple(obligations)


# ---------------------------------------------------------------------------
# Plain values
# ---------------------------------------------------------------------------
def _select(config: DictConfig, path: str) -> Any:
    value = OmegaConf.select(config, path, throw_on_missing=False)
    return OmegaConf.to_container(value, resolve=True) if isinstance(value, DictConfig | ListConfig) else value


def _mapping_or_none(node: object) -> dict[str, Any] | None:
    return None if node is None else cast(dict[str, Any], OmegaConf.to_container(node, resolve=True))


def _resolved(config: DictConfig, output_dir: Path) -> dict[str, Any]:
    """Return *config* resolved as the run resolves it, with ``???`` kept and errors in place.

    ``${hydra:runtime.output_dir}`` is the output directory the run will use. A value that
    cannot resolve is shown as ``<unresolved: reason>``.
    """
    plain = cast(dict[str, Any], _substitute(_mapping(config), str(escape_config_literals(str(output_dir)))))
    return cast(dict[str, Any], _resolve_node(OmegaConf.create(plain)))


def _substitute(value: object, output_dir: str) -> object:
    if isinstance(value, str):
        return value.replace(_HYDRA_OUTPUT_DIR, output_dir)
    if isinstance(value, dict):
        return {key: _substitute(item, output_dir) for key, item in value.items()}
    if isinstance(value, list):
        return [_substitute(item, output_dir) for item in value]
    return value


def _resolve_node(node: DictConfig | ListConfig) -> object:
    keys: list[Any] = list(range(len(node))) if isinstance(node, ListConfig) else list(node.keys())
    resolved: dict[Any, object] = {}
    for key in keys:
        if OmegaConf.is_missing(node, key):
            resolved[key] = "???"
            continue
        try:
            value = node[key]
        except OmegaConfBaseException as exc:
            resolved[key] = f"<unresolved: {str(exc).splitlines()[0]}>"
            continue
        resolved[key] = _resolve_node(value) if isinstance(value, DictConfig | ListConfig) else value
    return list(resolved.values()) if isinstance(node, ListConfig) else resolved


# ---------------------------------------------------------------------------
# Composition from exported YAML
# ---------------------------------------------------------------------------
_TASK_ROOT_KEYS = ("loss", "metrics", "task")


@dataclass(frozen=True)
class LoadedTraining:
    """An exported training config read back: its search context, output directory and content.

    ``content`` is the file without ``defaults`` and ``hydra``, as written (escaped literals and
    interpolations intact). ``model_name`` and ``checkpoint_name`` come from ``defaults``.
    """

    path: Path
    context: _ConfigContext
    output_dir: Path
    content: Mapping[str, Any]
    model_name: str | None
    checkpoint_name: str | None

    def _resolved(self, path: str) -> Any:
        return _select(OmegaConf.create(copy.deepcopy(dict(self.content))), path)

    def model_nodes(self) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Return the written ``model`` node and the model part of ``finetuning``, literals resolved."""
        finetuning = {key: self._resolved(f"finetuning.{key}") for key in _MODEL_FINETUNING_KEYS}
        finetuning = {key: value for key, value in finetuning.items() if value is not None}
        return self._resolved("model"), finetuning or None

    def data_settings(self) -> dict[str, Any]:
        """Return the Data view keys with literals resolved, as ``Data(config=...)`` parameters."""
        data = self.content.get("data")
        if not isinstance(data, dict):
            raise _config_error(ValueError, f"{self.path}: 'data' must be a mapping, got {data!r}.")
        return {key: self._resolved(f"data.{key}") for key in _DATA_VIEW_KEYS if key in data}


def load_training(path: str | Path) -> LoadedTraining:
    """Read training YAML written by :meth:`TrainingComposition.export`; nothing else is consulted.

    The file's ``hydra.searchpath`` is the only config-directory source and ``hydra.run.dir`` the
    output directory. Raises ``ValueError`` for a file that export did not write.
    """
    path = Path(path)
    loaded = OmegaConf.load(path)
    content = _mapping(loaded) if isinstance(loaded, DictConfig) else None

    def invalid(reason: str) -> Exception:
        return _config_error(
            ValueError, f"{path} is not exported training YAML: {reason}. Write it with Training.to_yaml(path)."
        )

    if content is None:
        raise invalid("it is not a mapping")
    defaults, hydra = content.pop("defaults", None), content.pop("hydra", None)
    if not (isinstance(hydra, dict) and set(hydra) == {"searchpath", "run", "job"}):
        raise invalid("'hydra' must record only searchpath, run.dir and job.chdir")
    if hydra["job"] != {"chdir": False} or not (isinstance(hydra["run"], dict) and set(hydra["run"]) == {"dir"}):
        raise invalid("'hydra' must record run.dir and job.chdir: false")
    if not (isinstance(defaults, list) and defaults[-2:] == [_JOB_LOGGING, "_self_"]):
        raise invalid(f"'defaults' must end with {_JOB_LOGGING} and _self_")
    choices: dict[str, str] = {}
    for entry in defaults[:-2]:
        if not (isinstance(entry, dict) and len(entry) == 1):
            raise invalid(f"unexpected defaults entry {entry!r}")
        ((group, choice),) = entry.items()
        if group not in ("model", "checkpoint@finetuning.pretrained_model") or group in choices:
            raise invalid(f"unexpected defaults entry {entry!r}")
        choices[group] = choice
    output_dir = OmegaConf.create({"dir": hydra["run"]["dir"]}).dir
    if not isinstance(output_dir, str) or not os.path.isabs(output_dir):
        raise invalid(f"hydra.run.dir must be an absolute path, got {output_dir!r}")
    return LoadedTraining(
        path=path,
        context=_ConfigContext.from_searchpath(hydra["searchpath"]),
        output_dir=Path(output_dir),
        content=content,
        model_name=choices.get("model"),
        checkpoint_name=choices.get("checkpoint@finetuning.pretrained_model"),
    )


def compose_loaded(loaded: LoadedTraining, *, model: _ModelState, data: TrainingData) -> TrainingComposition:
    """Bind the Model and Data an exported config describes, keeping its content as written.

    The Model and Data must reproduce the written model nodes and Data view exactly; a model
    config, checkpoint config or store that now describes something else fails.
    """
    source = f"training YAML {str(loaded.path)!r}"
    content = copy.deepcopy(dict(loaded.content))
    # Validate only task-owned fields, but resolve references against the complete
    # exported context. Passing all training settings through task-parameter merging
    # would invent ambiguous parameters (e.g. root trainer versus task.trainer).
    task_fields = {key: content[key] for key in _TASK_ROOT_KEYS if key in content}
    _task_keys(task_fields, {}, source)
    task_config = OmegaConf.create(content)
    OmegaConf.set_readonly(task_config, True)
    _validate_task_config(task_fields, task_config, has_live_loss=False, source=source)
    task = TrainingTask(task_config, None, str(OmegaConf.select(task_config, "task.name") or "task"))
    species = _single_species(data)
    target_array = OmegaConf.select(task_config, "task.target_array")
    bound = _bind(model, data, species, target_array)
    described = model_config(bound, loaded.context)
    written_model = {key: content[key] for key in ("model",) if key in content}
    finetuning = content.get("finetuning") or {}
    written_model |= {"finetuning": {key: finetuning[key] for key in _MODEL_FINETUNING_KEYS if key in finetuning}}
    expected = {key: node for key, node in described.written.items() if key != "finetuning"}
    expected["finetuning"] = {
        key: node for key, node in described.written.get("finetuning", {}).items() if key in _MODEL_FINETUNING_KEYS
    }
    defaults = {group: choice for entry in described.defaults for group, choice in entry.items()}
    choices = {"model": loaded.model_name, "checkpoint@finetuning.pretrained_model": loaded.checkpoint_name}
    if written_model != expected or {k: v for k, v in choices.items() if v is not None} != defaults:
        raise _config_error(
            ValueError,
            f"{source}: its model no longer declares the same config (written {written_model}, defaults "
            f"{ {k: v for k, v in choices.items() if v is not None} }; declared now {expected}, defaults {defaults}). "
            "Its model or checkpoint config changed; compose the Training again.",
        )
    view = {key: content["data"].get(key) for key in _DATA_VIEW_KEYS}
    reopened = {key: (data.config or {}).get(key) for key in _DATA_VIEW_KEYS}
    if view != reopened:
        raise _config_error(
            ValueError,
            f"{source}: the reopened Data describes {reopened}, not the written view {view}; the store changed.",
        )
    config = OmegaConf.create(content)
    _check_setup(config, source, bound)
    with open_dict(config):
        _apply_model(config, described, {})
    origins = {"config": source}
    OmegaConf.set_readonly(config, True)
    return _finish(
        config,
        context=loaded.context,
        bound=bound,
        described=described,
        data=data,
        task=task,
        species=species,
        output_dir=loaded.output_dir,
        setup=None,
        origins=origins,
    )
