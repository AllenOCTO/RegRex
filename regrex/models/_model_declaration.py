"""Private Model declarations: offline config capture, geometry fill and seeded construction.

:func:`_declare` composes the model (and head) config under a captured config context,
fills values derived from plain :class:`_DataFacts` and checks every known geometry
rule without building, loading or reaching the network. :func:`_materialize` builds a
new module from a declaration under a seed and checks the built module against it;
:mod:`regrex.models._model_state` calls it once per declaration and owns the result.

Geometry rules follow the path a head creates: without a head, or with a head at the
backbone's ``output``, the backbone's constraints apply and a checkpoint keeps its
saved length; a head at a cut point takes the Data length under the cut point's and
the head's own rules instead (:mod:`regrex.models.head_builder`).
"""

from __future__ import annotations

import copy
import difflib
import inspect
from collections.abc import Mapping, Sequence
from dataclasses import asdict, astuple, dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn, cast

import hydra.utils
import torch
from omegaconf import DictConfig, OmegaConf, open_dict

from regrex._config import _compose_config, _ConfigContext, _group_options
from regrex.models._checkpoint_reference import (
    CheckpointSource,
    _check_checkpoint_source,
    _CheckpointReference,
    _classify_checkpoint_reference,
    _load_checkpoint_descriptor,
    _load_checkpoint_reference,
    _resolve_checkpoint_reference,
)
from regrex.models.base import BaseModel, raise_constraint_violations
from regrex.models.head_adapters import BaseAdapter
from regrex.models.head_builder import (
    OUTPUT_CUT_POINT,
    _check_backbone,
    _head_class,
    attach_head,
    check_model_geometry,
    replaces_saved_head,
    resolve_head_config,
    select_outputs,
)
from regrex.models.model_factory import build_model_from_config
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

_MODEL_GROUP = "model"
_HEAD_GROUP = "head"
GEOMETRY_KEYS = ("input_length", "bin_size", "output_bins")
# Keys a declaration fills from Data; an explicit value must agree with the Data.
_DATA_KEYS = ("input_length", "target_names")

_CheckpointKind = Literal["zoo", "config", "s3", "huggingface", "unprobed", "local", "mapping"]


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


@dataclass(frozen=True)
class _DataFacts:
    """Plain single-species Data facts a declaration fills from: no Data object reaches core."""

    species: str
    track_ids: tuple[str, ...]
    input_length: int


@dataclass(frozen=True)
class _Checkpoint:
    """A checkpoint reference classified locally; it is resolved and loaded at materialization.

    ``reference`` is the string as given, an absolute path for ``local`` (explicit
    local spellings and ``Path`` arguments), or the loader descriptor for ``mapping``.
    ``unprobed`` is a valid Hugging Face repo ID that may also name a local file under
    ``checkpoint_source="auto"``; the Hugging Face probe decides at load. ``huggingface`` is a repo
    ID read with ``checkpoint_source="huggingface"``, also probed only at load.
    """

    kind: _CheckpointKind
    reference: str | Mapping[str, Any]
    source: CheckpointSource
    context: _ConfigContext

    def config(self) -> dict[str, Any]:
        """Return the ``Model.config["checkpoint"]`` record."""
        return {"reference": copy.deepcopy(self.reference), "kind": self.kind, "checkpoint_source": self.source}


@dataclass(frozen=True)
class _Declaration:
    """Everything a Model declaration knows before any module exists.

    ``model_config`` is the resolved plain model config: Data-filled for a config-only
    model; with a checkpoint, the architecture config plus explicit geometry only.
    ``model_class`` is the declared architecture class, or ``None`` for an undeclared
    factory (no pre-build checks). ``head`` is the head config, with ``auto`` values
    resolved when ``length`` is known. ``length`` is the required input length: the
    Data length (``data_length``), else an explicit ``input_length``, else ``None``.
    ``output_tracks`` are the checkpoint's learned outputs to keep, in this order, or
    ``None``; they are looked up by name when the checkpoint is loaded.
    """

    name: str
    context: _ConfigContext
    model_config: Mapping[str, Any]
    model_class: type[BaseModel] | None
    explicit: frozenset[str]
    checkpoint: _Checkpoint | None
    head: Mapping[str, Any] | None
    length: int | None
    data_length: int | None
    track_ids: tuple[str, ...] | None
    output_tracks: tuple[str, ...] | None = None
    regularization_defaults: Mapping[str, Any] | None = None

    @property
    def keeps_saved_head(self) -> bool:
        """Whether a checkpoint is used with its own outputs, names and order."""
        return self.checkpoint is not None and self.head is None and self.output_tracks is None

    @property
    def attach(self) -> str | None:
        """The head's cut point, ``"output"``, or ``None`` without a head."""
        return None if self.head is None else self.head.get("attach", OUTPUT_CUT_POINT)

    @property
    def at_cut_point(self) -> bool:
        """Whether a head at a cut point sets the geometry (it takes the Data length)."""
        return self.attach not in (None, OUTPUT_CUT_POINT)

    def describe(self) -> str:
        """Return a short ``Model(...)`` spelling for messages."""
        parts = [repr(self.name)]
        if self.checkpoint is not None:
            parts.append("checkpoint=...")
        if self.head is not None:
            parts.append("head=...")
        if self.output_tracks is not None:
            parts.append("output_tracks=...")
        return f"Model({', '.join(parts)})"


# ---------------------------------------------------------------------------
# Declaration (offline: local config composition and filesystem stat only)
# ---------------------------------------------------------------------------
def _declare(
    config: str,
    *,
    data: _DataFacts | None,
    checkpoint: str | Path | Mapping[str, object] | None,
    checkpoint_source: CheckpointSource,
    head: str | Mapping[str, object] | None,
    output_tracks: Sequence[str] | None = None,
    context: _ConfigContext,
    config_params: Mapping[str, object],
) -> _Declaration:
    """Compose, fill and check a Model declaration without building or loading anything."""
    if not isinstance(config, str):
        _fail(TypeError, f"Model config must be a model config name (str), got {type(config).__name__}.")
    checkpoint_source = _check_checkpoint_source(checkpoint_source)
    if checkpoint is None and checkpoint_source != "auto":
        _fail(
            TypeError,
            f"checkpoint_source={checkpoint_source!r} selects how checkpoint= is read, but no checkpoint was given.",
        )
    species, track_ids, data_length = (None, None, None) if data is None else astuple(data)
    _check_params(config, config_params, checkpoint is not None)
    selected = _check_output_tracks(output_tracks, checkpoint is not None, head is not None, track_ids)

    root = _compose_group(_MODEL_GROUP, config, context)
    model_node = root[_MODEL_GROUP]
    model_config = cast(dict[str, Any], OmegaConf.to_container(model_node, resolve=False))
    # A from-scratch factory receives only declared keys (plus the Data-filled ones); with a
    # checkpoint, geometry keys are assertions checked against the loaded module.
    allowed = set(model_config) | set(_DATA_KEYS) | (set(GEOMETRY_KEYS) if checkpoint is not None else set())
    unknown = sorted(set(config_params) - allowed)
    if unknown:
        hints = []
        for key in unknown:
            close = difflib.get_close_matches(key, list(model_config), n=1)
            hints.append(f"{key!r} (did you mean {close[0]!r}?)" if close else repr(key))
        _fail(
            TypeError, f"Model config {config!r} has no parameter {', '.join(hints)}; options: {sorted(model_config)}."
        )
    model_class = _model_class(config, model_node.get("_target_"))
    if checkpoint is not None and model_class is None:
        _fail(
            ValueError,
            f"Model config {config!r} declares no model class, so a checkpoint's architecture cannot be "
            "checked against it. Use the architecture's model config, or annotate its factory's return "
            "type with a BaseModel subclass.",
        )
    if checkpoint is None:
        filled = {key for key in _DATA_KEYS if key in config_params}
        filled |= {"input_length"} if data_length is not None else set()
        filled |= {"target_names"} if track_ids is not None else set()
        _check_target_accepts(config, model_node["_target_"], filled - set(model_config))
    conflicts = _data_conflicts(config_params, data_length, track_ids)

    length = data_length if data_length is not None else cast("int | None", config_params.get("input_length"))
    try:
        head_config = _declare_head(config, head, model_class, length, context) if head is not None else None
    except ValueError as exc:
        if not conflicts:
            raise
        # Report the Data conflicts together with the head's problems, in one message.
        raise_constraint_violations(f"model {config!r} with its head", [*conflicts, str(exc)])

    if checkpoint is None:
        model_config = _fill(model_node, config_params, species, track_ids, data_length)
    else:
        # The checkpoint's loader builds the architecture; record only explicit geometry.
        model_config = _fill(model_node, config_params, None, None, None)
    regularization_node = root.get("model_regularization")
    if regularization_node is not None and not isinstance(regularization_node, DictConfig):
        _fail(TypeError, f"Model config {config!r} must declare model_regularization as a mapping.")
    declaration = _Declaration(
        name=config,
        context=context,
        model_config=model_config,
        model_class=model_class,
        explicit=frozenset(config_params),
        checkpoint=None if checkpoint is None else _classify_checkpoint(checkpoint, checkpoint_source, context),
        head=head_config,
        length=length,
        data_length=data_length,
        track_ids=track_ids,
        output_tracks=selected,
        regularization_defaults=(
            None
            if regularization_node is None
            else cast(dict[str, Any], OmegaConf.to_container(regularization_node, resolve=True))
        ),
    )
    _check_output_architecture(declaration)
    _check_declared_geometry(declaration, conflicts)
    return declaration


def _check_output_tracks(
    output_tracks: Sequence[str] | None, has_checkpoint: bool, has_head: bool, track_ids: tuple[str, ...] | None
) -> tuple[str, ...] | None:
    """Validate ``output_tracks`` offline: ordered distinct names, a checkpoint, no head, agreeing Data.

    Whether the checkpoint has these outputs is checked when it is loaded.
    """
    if output_tracks is None:
        return None
    if isinstance(output_tracks, (str, bytes)) or not isinstance(output_tracks, Sequence):
        _fail(
            TypeError,
            f"output_tracks must be an ordered list of track names, got {type(output_tracks).__name__}; "
            "an unordered collection or a single string cannot define the output order.",
        )
    names = tuple(output_tracks)
    if not names:
        _fail(ValueError, "output_tracks is empty; name at least one checkpoint output to keep.")
    bad = [name for name in names if not isinstance(name, str) or not name]
    if bad:
        _fail(TypeError, f"output_tracks must be non-empty strings, got {bad[:5]!r}.")
    if len(set(names)) != len(names):
        repeated = sorted({name for name in names if names.count(name) > 1})
        _fail(ValueError, f"output_tracks must be distinct; repeated: {repeated}.")
    if not has_checkpoint:
        _fail(
            ValueError,
            "output_tracks selects learned outputs of a checkpoint, so it needs checkpoint=. A model built from "
            "its config has no learned outputs; name its tracks with Data or target_names instead.",
        )
    if has_head:
        _fail(
            ValueError,
            "output_tracks keeps learned outputs while head= creates new ones; use only one. Drop head= to keep "
            "outputs, or drop output_tracks to replace them.",
        )
    if track_ids is not None and track_ids != names:
        _fail(
            ValueError,
            f"output_tracks {list(names)[:10]} conflict with the Data tracks {list(track_ids)[:10]}; they must "
            "match in order. Omit data= or make output_tracks the Data's tracks: a selection is never inferred "
            "from the Data.",
        )
    return names


def _check_output_architecture(declaration: _Declaration) -> None:
    """Reject ``output_tracks`` for an architecture with no output-selection implementation."""
    from regrex.models.dilated_cnn import DilatedCNN

    model_class = declaration.model_class
    if declaration.output_tracks is not None and not issubclass(model_class, DilatedCNN):
        _fail(
            ValueError,
            f"output_tracks is supported for DilatedCNN checkpoints only; model config {declaration.name!r} "
            f"builds {model_class.__name__}.",
        )


def _check_params(config: str, config_params: Mapping[str, object], has_checkpoint: bool) -> None:
    """Reject Hydra directives, null geometry and, with a checkpoint, every non-geometry parameter."""
    reserved = sorted(key for key in config_params if key.startswith("_"))
    if reserved:
        _fail(
            TypeError,
            f"Model {config!r}: {reserved} are reserved Hydra keys, not parameters; "
            "choose another model config instead of replacing its _target_.",
        )
    nulls = sorted(key for key in {*GEOMETRY_KEYS, *_DATA_KEYS} if key in config_params and config_params[key] is None)
    if nulls:
        _fail(TypeError, f"Model {config!r}: {nulls} cannot be None; omit a parameter to keep the config value.")
    if has_checkpoint:
        extra = sorted(set(config_params) - set(GEOMETRY_KEYS))
        if extra:
            _fail(
                TypeError,
                f"Model {config!r} with checkpoint= accepts only geometry parameters {list(GEOMETRY_KEYS)}; "
                f"got {extra}. The checkpoint's loader builds the architecture, so other parameters cannot apply.",
            )


def _check_target_accepts(config: str, target: str, keys: set[str]) -> None:
    """Reject values the declaration would set that the config's target has no parameter for."""
    parameters = inspect.signature(hydra.utils.get_object(target)).parameters.values()
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters):
        return
    missing = sorted(keys - {parameter.name for parameter in parameters})
    if missing:
        _fail(
            TypeError,
            f"Model config {config!r} cannot take {missing}: its target {target} has no such parameter. "
            "A config that loads saved weights is not an architecture config; pass the weights as "
            "checkpoint= to the architecture's model config instead.",
        )


def _compose_node(group: str, name: str, context: _ConfigContext) -> DictConfig:
    """Compose ``group/name`` under *context*, unresolved, keeping its interpolation root."""
    return _compose_group(group, name, context)[group]


def _compose_group(group: str, name: str, context: _ConfigContext) -> DictConfig:
    """Compose a named preset and retain nodes it adds outside its own group."""
    options = _group_options(group, context)
    if name not in options:
        close = difflib.get_close_matches(name, options, n=3)
        hint = f" Did you mean {close}?" if close else ""
        _fail(ValueError, f"Unknown {group} config {name!r}.{hint} Available {group} configs: {sorted(options)}.")
    return _compose_config(overrides=[f"+{group}={name}"], context=context)


def _compose_named(group: str, name: str, context: _ConfigContext) -> dict[str, Any]:
    """Compose ``group/name`` under *context* as a resolved plain dict (see :func:`_compose_node`)."""
    return cast(dict[str, Any], OmegaConf.to_container(_compose_node(group, name, context), resolve=True))


def _model_class(config: str, target: object) -> type[BaseModel] | None:
    """Return the architecture class a model ``_target_`` declares, or ``None`` if undeclared.

    A class target is the class; a factory declares its annotated return class. A
    factory annotated with a ``BaseModel`` base (``BaseModel``, ``nn.Module``) or not
    annotated is undeclared: it is filled from Data and checked after building only.
    """
    if not isinstance(target, str):
        _fail(ValueError, f"Model config {config!r} has no '_target_' naming a model class or factory.")
    obj = hydra.utils.get_object(target)
    if inspect.isclass(obj):
        declared: object = obj
    else:
        try:
            declared = inspect.signature(obj, eval_str=True).return_annotation
        except NameError as exc:
            logger.warning(
                f"Model config {config!r}: cannot evaluate the return annotation of {target} ({exc}); "
                "it is treated as undeclared, so only post-build checks apply."
            )
            return None
    if declared is inspect.Signature.empty or not inspect.isclass(declared):
        return None
    if issubclass(declared, BaseModel):
        return declared if declared is not BaseModel else None
    if issubclass(BaseModel, declared):
        return None
    return _fail(
        ValueError,
        f"Config {config!r} targets {declared.__name__}, which is not a BaseModel; it cannot be a model config.",
    )


def _data_conflicts(
    config_params: Mapping[str, object], data_length: int | None, track_ids: tuple[str, ...] | None
) -> list[str]:
    """Return one message for each explicit value that differs from the Data's."""
    problems = []
    if data_length is not None and "input_length" in config_params and config_params["input_length"] != data_length:
        problems.append(
            f"explicit input_length={config_params['input_length']} conflicts with Data.input_length={data_length}; "
            "the Data decides the length (crop or shift it in the Data instead)."
        )
    if track_ids is not None and "target_names" in config_params:
        names = config_params["target_names"]
        if not isinstance(names, Sequence) or isinstance(names, str) or tuple(names) != track_ids:
            problems.append(
                f"explicit target_names conflict with the Data tracks {list(track_ids)[:10]}; omit target_names."
            )
    return problems


def _fill(
    node: DictConfig,
    config_params: Mapping[str, object],
    species: str | None,
    track_ids: tuple[str, ...] | None,
    data_length: int | None,
) -> dict[str, Any]:
    """Set explicit parameters, then Data values, on the composed node; then resolve it.

    Resolving last makes interpolations follow the overridden and Data-filled values.
    """
    with open_dict(node):
        for key, value in config_params.items():
            node[key] = value
        if data_length is not None:
            node["input_length"] = data_length
        if track_ids is not None:
            node["target_names"] = list(track_ids)
        if species is not None and "species_list" in node and node["species_list"] is None:
            node["species_list"] = [species]
    return cast(dict[str, Any], OmegaConf.to_container(node, resolve=True))


def _declare_head(
    config: str,
    head: str | Mapping[str, object],
    model_class: type[BaseModel] | None,
    length: int | None,
    context: _ConfigContext,
) -> dict[str, Any]:
    """Compose a head config and check it against the backbone class; resolve ``auto`` if possible."""
    if isinstance(head, str):
        head_config = _compose_named(_HEAD_GROUP, head, context)
    elif isinstance(head, Mapping):
        head_config = cast(dict[str, Any], OmegaConf.to_container(OmegaConf.create(dict(head)), resolve=True))
    else:
        _fail(TypeError, f"head must be a head config name or mapping, got {type(head).__name__}.")
    if model_class is None:
        _fail(
            ValueError,
            "A head needs a declared backbone class; this model config's factory declares none "
            "(annotate its return type with a BaseModel subclass).",
        )
    attach = head_config.get("attach", OUTPUT_CUT_POINT)
    try:
        _check_backbone(_head_class(head_config), model_class, attach)
    except ValueError as exc:
        supported = _supported_heads(model_class, context)
        _fail(ValueError, f"{exc} Heads supported by model config {config!r}: {supported}.")
    if attach != OUTPUT_CUT_POINT and length is None:
        return head_config  # The cut point takes the Data length; `auto` resolves once it is known.
    return resolve_head_config(head_config, model_class, input_length=length)


def _classify_checkpoint(
    checkpoint: str | Path | Mapping[str, object], source: CheckpointSource, context: _ConfigContext
) -> _Checkpoint:
    """Classify a checkpoint offline with the shared resolver's rules for *source*.

    A mapping is an inline loader descriptor and a ``Path`` is always local, so an
    explicit *source* that contradicts either form raises instead of reinterpreting it.
    """
    if isinstance(checkpoint, Mapping):
        if source != "auto":
            _fail(
                ValueError,
                f"checkpoint_source={source!r} cannot apply to a checkpoint mapping: a mapping is an inline "
                "loader descriptor. Omit checkpoint_source, or pass the checkpoint as a string.",
            )
        descriptor = cast(dict[str, Any], OmegaConf.to_container(OmegaConf.create(dict(checkpoint)), resolve=True))
        if not isinstance(descriptor.get("_target_"), str):
            _fail(
                ValueError,
                "checkpoint mapping needs '_target_' naming its loader, as in conf/checkpoint/*.yaml "
                "(e.g. _target_: regrex.models.checkpoint_utils._load_checkpoint_source).",
            )
        return _Checkpoint("mapping", descriptor, source, context)
    if isinstance(checkpoint, Path):
        if source not in ("auto", "local"):
            _fail(
                ValueError,
                f"checkpoint_source={source!r} cannot apply to a Path, which is always a local file. "
                "Pass the reference as a string to read it from another source.",
            )
        path = checkpoint.expanduser().absolute()
        if not path.is_file():
            _fail(FileNotFoundError, f"checkpoint path {str(checkpoint)!r} is not a file (a Path is always local).")
        return _Checkpoint("local", str(path), source, context)
    if not isinstance(checkpoint, str):
        _fail(TypeError, f"checkpoint must be a str, Path or mapping, got {type(checkpoint).__name__}.")
    # Offline: a repo ID that only the Hugging Face probe can confirm is left for load.
    classified = _classify_checkpoint_reference(checkpoint, context, checkpoint_source=source)
    if classified is None:
        return _Checkpoint("unprobed" if source == "auto" else "huggingface", checkpoint, source, context)
    return _Checkpoint(classified.kind, classified.location, source, context)


def _check_declared_geometry(declaration: _Declaration, problems: list[str]) -> None:
    """Raise one ``ValueError`` for Data conflicts and the backbone's known geometry rules."""
    model = declaration.model_config
    model_class = declaration.model_class
    constraints = None if model_class is None else model_class.geometry_constraints(model)
    if declaration.checkpoint is None and not declaration.at_cut_point and constraints is not None:
        if isinstance(model.get("input_length"), int) and isinstance(model.get("output_bins"), int):
            problems = problems + constraints.violations(
                input_length=model["input_length"],
                bin_size=_get(declaration, "bin_size"),
                output_bins=model["output_bins"],
            )
    subject = declaration.name if declaration.model_class is None else declaration.model_class.__name__
    raise_constraint_violations(f"model {declaration.name!r} ({subject})", problems)


# ---------------------------------------------------------------------------
# Properties known before a build
# ---------------------------------------------------------------------------
PROPERTIES = ("input_length", "bin_size", "output_bins", "target_names", "output_geometry")


@dataclass(frozen=True)
class _Value:
    """A property value and its source, or ``reason`` it is not known before a build.

    ``source`` is ``"data"``, ``"parameter"``, ``"config"``, ``"constraints"``, ``"head"``,
    ``"output_tracks"`` (requested names, checked against the checkpoint when it is loaded)
    or ``"unresolved"`` (then ``value`` is ``None`` and ``reason`` is the error message).
    """

    value: Any
    source: str
    reason: str | None = None


def _resolve(declaration: _Declaration, name: str) -> _Value:
    """Return property *name* of *declaration* without raising or logging."""
    described = f"{declaration.describe()}.{name}"
    after_loading = _Value(
        None,
        "unresolved",
        f"{described} is fixed by the checkpoint and known after loading; use Model.from_checkpoint(...) to inspect it.",
    )
    from_data = _Value(
        None,
        "unresolved",
        f"{described} is filled from Data; pass data= to Model, or let the experiment's Data fill it.",
    )
    constraints = None if declaration.model_class is None else declaration.model_class.constraints
    if name == "target_names":
        if declaration.output_tracks is not None:
            return _Value(list(declaration.output_tracks), "output_tracks")
        if declaration.keeps_saved_head:
            return after_loading
        if declaration.track_ids is not None:
            return _Value(list(declaration.track_ids), "data")
        names = declaration.model_config.get("target_names")
        if names is None:
            return from_data
        return _Value(copy.deepcopy(names), "parameter" if name in declaration.explicit else "config")
    if name == "output_geometry":
        if declaration.at_cut_point:
            return _Value("scalar", "head")
        if constraints is None:
            return _Value(
                None,
                "unresolved",
                f"{described}: the architecture declares no ModelConstraints, so it is unknown before building.",
            )
        return _Value(constraints.output_geometry, "constraints")
    if declaration.at_cut_point:
        if name != "input_length":
            return _Value(1, "head")
        if declaration.length is None:
            return from_data
        return _Value(declaration.length, "data" if declaration.data_length is not None else "parameter")
    if declaration.checkpoint is not None:
        return after_loading
    value = declaration.model_config.get(name)
    if isinstance(value, int):
        if name == "input_length" and declaration.data_length is not None:
            return _Value(value, "data")
        return _Value(value, "parameter" if name in declaration.explicit else "config")
    if name == "bin_size" and constraints is not None and constraints.bin_size is not None:
        return _Value(constraints.bin_size, "constraints")
    return _Value(None, "unresolved", f"{described}: the model config has no integer {name} (got {value!r}); set it.")


def _get(declaration: _Declaration, name: str) -> Any:
    """Return property *name*, raising its ``ValueError`` (logged) when it is not known yet."""
    resolved = _resolve(declaration, name)
    if resolved.reason is not None:
        _fail(ValueError, resolved.reason)
    return resolved.value


def _supported_heads(backbone: type[BaseModel] | None, context: _ConfigContext) -> tuple[str, ...]:
    """Return the head configs whose class accepts *backbone* (from ``conf/head/`` declarations)."""
    if backbone is None:
        return ()
    supported = []
    for name in sorted(_group_options(_HEAD_GROUP, context)):
        head_config = _compose_named(_HEAD_GROUP, name, context)
        attach = head_config.get("attach", OUTPUT_CUT_POINT)
        accepted = _head_class(head_config).accepted_backbones()  # type: ignore[attr-defined]
        if attach == OUTPUT_CUT_POINT:
            ok = accepted is not None and issubclass(backbone, accepted)
        else:
            ok = attach in backbone.cut_points and (accepted is None or issubclass(backbone, accepted))
        if ok:
            supported.append(name)
    return tuple(supported)


def _config(declaration: _Declaration) -> dict[str, Any]:
    return {
        "model": copy.deepcopy(dict(declaration.model_config)),
        "checkpoint": None if declaration.checkpoint is None else declaration.checkpoint.config(),
        "head": None if declaration.head is None else copy.deepcopy(dict(declaration.head)),
        "output_tracks": None if declaration.output_tracks is None else list(declaration.output_tracks),
    }


def _preview(declaration: _Declaration) -> dict[str, Any]:
    """Describe the declaration offline: config, checkpoint kind and each value with its source."""
    checkpoint = declaration.checkpoint
    return {
        "config": _config(declaration),
        "checkpoint": None
        if checkpoint is None
        else {
            **checkpoint.config(),
            "resolution": "Hugging Face repo or local path; the Hub probe decides at load"
            if checkpoint.kind == "unprobed"
            else "resolved and loaded when the model is materialized",
        },
        "input_length_fixed": checkpoint is not None and not declaration.at_cut_point,
        "values": {name: asdict(_resolve(declaration, name)) for name in PROPERTIES},
    }


# ---------------------------------------------------------------------------
# Seeded construction (called once per declaration by ``_model_state``)
# ---------------------------------------------------------------------------
def _materialize(declaration: _Declaration, *, seed: int) -> BaseModel:
    """Build a new module from *declaration* under *seed*, then check it against the declaration.

    Configured initialization and a new head's initialization follow *seed*; a
    checkpoint is resolved (replaying the captured context and ``checkpoint_source``)
    and loaded. Construction runs on the CPU: only the CPU generator is seeded, and
    its global state is restored afterwards. Every call builds another module; the
    caller owns caching it.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        _fail(TypeError, f"seed must be an int, got {type(seed).__name__}.")
    target_names = None if declaration.keeps_saved_head else _get(declaration, "target_names")
    if declaration.at_cut_point:
        _get(declaration, "input_length")

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)  # torch.manual_seed would also reseed CUDA
        if declaration.checkpoint is None:
            built = build_model_from_config(dict(declaration.model_config))
            if not isinstance(built, BaseModel):
                _fail(TypeError, f"model config {declaration.name!r} built {type(built).__name__}, not a BaseModel.")
            backbone = built
        else:
            backbone = _load_checkpoint(declaration)
        module: BaseModel
        if declaration.output_tracks is not None:
            module, _ = select_outputs(backbone, declaration.output_tracks)
        elif declaration.head is None:
            module = backbone
        else:
            names = cast(list[str], target_names)
            attached, _ = attach_head(
                backbone,
                declaration.head,
                num_tracks=len(names),
                input_length=declaration.length if declaration.at_cut_point else None,
            )
            attached.target_names = names
            module = attached
    _check_built(declaration, module, target_names)
    return module


def _load_checkpoint(declaration: _Declaration) -> BaseModel:
    """Load the checkpoint and check it holds the declared architecture without a saved head."""
    checkpoint = declaration.checkpoint
    if checkpoint.kind == "mapping":
        loaded = _load_checkpoint_descriptor(cast(Mapping[str, Any], checkpoint.reference))
    elif checkpoint.kind in ("unprobed", "huggingface"):
        reference = _resolve_checkpoint_reference(
            cast(str, checkpoint.reference), checkpoint.context, checkpoint_source=checkpoint.source
        )
        loaded = _load_checkpoint_reference(reference)
    else:
        kind = cast(Literal["zoo", "config", "s3", "local"], checkpoint.kind)
        context = checkpoint.context if kind == "config" else None
        loaded = _load_checkpoint_reference(_CheckpointReference(kind, cast(str, checkpoint.reference), context))
    if not isinstance(loaded, BaseModel):
        _fail(TypeError, f"checkpoint loader returned {type(loaded).__name__}, not a BaseModel.")
    backbone = loaded.base_model if isinstance(loaded, BaseAdapter) else loaded
    expected = declaration.model_class
    if expected is not None and not isinstance(backbone, expected):
        _fail(
            ValueError,
            f"The checkpoint was made for another architecture: model config {declaration.name!r} builds "
            f"{expected.__name__}, but the checkpoint holds {type(backbone).__name__}. "
            "Choose the model config for the checkpoint's architecture.",
        )
    if (
        declaration.head is not None
        and isinstance(loaded, BaseAdapter)
        and not replaces_saved_head(loaded, declaration.head)
    ):
        _fail(
            NotImplementedError,
            f"The checkpoint already carries a head ({type(loaded).__name__}); only a DilatedCNNAdapter can be "
            "replaced, by another DilatedCNNAdapter head at the output. Use head=None to keep it.",
        )
    return loaded


def _check_built(
    declaration: _Declaration, module: BaseModel, target_names: list[str] | dict[str, list[str]] | None
) -> None:
    """Check the built module (after any head) against the declared tracks and geometry.

    A checkpoint used without a head must carry the Data's tracks in order. A
    checkpoint whose geometry is kept must match the required length and any explicit
    geometry; a config-built model or a head at a cut point must match its declaration.
    The built model's own constraints are checked last.
    """
    if declaration.keeps_saved_head and declaration.track_ids is not None:
        saved = module.target_names
        if isinstance(saved, dict) or list(saved) != list(declaration.track_ids):
            logger.error(
                f"Checkpoint targets={saved if isinstance(saved, dict) else list(saved)[:10]}; "
                f"Data tracks={list(declaration.track_ids)[:10]} (count={len(declaration.track_ids)})."
            )
            _fail(
                ValueError,
                "Using a checkpoint without a head requires the checkpoint and the Data to have identical "
                "target names in the same order. Configure a head when the prediction interface changes.",
            )
    elif target_names is not None and module.target_names != target_names:
        _fail(
            ValueError,
            f"The built {type(module).__name__} has target_names {module.target_names!r}; "
            f"the declaration requires {target_names!r}.",
        )

    keeps_checkpoint_geometry = declaration.checkpoint is not None and not declaration.at_cut_point
    if keeps_checkpoint_geometry:
        expected: dict[str, object] = {key: declaration.model_config[key] for key in declaration.explicit}
        expected["input_length"] = declaration.length
    elif declaration.at_cut_point:
        expected = {"input_length": declaration.length}
    else:
        expected = {key: declaration.model_config.get(key) for key in GEOMETRY_KEYS}
    for key, value in expected.items():
        actual = getattr(module, key)
        if value is None or actual == value:
            continue
        if keeps_checkpoint_geometry and key == "input_length" and value == declaration.data_length:
            _fail(
                ValueError,
                f"The {declaration.name} checkpoint fixes input_length={actual}; Data.input_length is {value}. "
                f"Use Data of length {actual}; adapting a checkpoint to a new length is not supported yet.",
            )
        source = "checkpoint" if keeps_checkpoint_geometry else "built model"
        _fail(ValueError, f"The {declaration.name} {source} has {key}={actual}; the declaration requires {value}.")
    check_model_geometry(module)
