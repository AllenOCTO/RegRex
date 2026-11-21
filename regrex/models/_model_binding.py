"""Bind a Model's core state to training Data facts, and describe it as CLI training config.

:func:`bind_model` fills what an unbuilt declaration leaves to the Data by re-running the
declaration rules of :mod:`regrex.models._model_declaration` with the Data's facts, and
checks the bound (or live) model against those facts. Nothing is built, loaded, hashed,
moved or changed: the caller's :class:`~regrex.models._model_state._ModelState` stays the
runtime owner, and the bound declaration is a separate value for the runner to build.

:func:`model_config` describes the bound model in the CLI's training/finetuning layout, and
:func:`declaration_from_config` reads that layout back into a declaration (for YAML replay).
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from omegaconf import OmegaConf

from regrex._config import _ConfigContext, _group_options
from regrex._config.facts import ModelFacts, model_facts
from regrex._config.requirements import RuleResult, UnknownCause
from regrex.data.storage.data_view import escape_config_literals
from regrex.models._model_declaration import (
    GEOMETRY_KEYS,
    PROPERTIES,
    _Checkpoint,
    _compose_group,
    _compose_node,
    _DataFacts,
    _Declaration,
    _declare,
    _fail,
    _preview,
    _resolve,
    _Value,
)
from regrex.models._model_state import _ModelState
from regrex.models.head_adapters import BaseAdapter
from regrex.models.head_builder import AttachedHeadModel

# The loader every non-config checkpoint reference replays through; config references use the
# ``checkpoint`` group so external config directories stay on Hydra's search path.
LOAD_MODEL_TARGET = "regrex.models.model_zoo.load_model"
_CHECKPOINT_DEFAULT = "checkpoint@finetuning.pretrained_model"
_MODEL_DEFAULT = "model"
# Checkpoint kinds whose reference was already classified offline load through that kind only,
# as the declaration itself would load them; the others replay their source's resolution.
_EXACT_KINDS = ("zoo", "s3", "local", "huggingface")


@dataclass(frozen=True)
class BoundModel:
    """A Model bound to one species' training Data, with every binding check.

    ``state`` is the caller's model state, unchanged and still the runtime owner.
    ``declaration`` is the Data-bound declaration the runner builds for an unbuilt Model;
    ``None`` for a live module or when binding failed (see ``results``). ``values`` are the
    properties with their sources after binding; ``facts`` are the task evaluator's model facts.
    """

    state: _ModelState
    declaration: _Declaration | None
    values: Mapping[str, _Value]
    facts: ModelFacts
    results: tuple[RuleResult, ...]

    @property
    def starts_from_weights(self) -> bool:
        """Whether training starts from existing weights: a checkpoint, a loaded or a borrowed module."""
        if self.state.origin != "declaration":
            return True
        declaration = self.state.declaration
        return declaration is not None and declaration.checkpoint is not None


def bind_model(
    state: _ModelState,
    *,
    species: str,
    track_ids: Sequence[str],
    input_length: int,
    output_bins: int | None,
) -> BoundModel:
    """Bind *state* to one species' Data facts; never build, load, hash or change it.

    An unbuilt declaration that has not seen Data is declared again with the Data's facts, so
    flexible values are filled and explicit or fixed values are checked by the existing
    declaration rules. A declaration that already has Data, or a live module, must agree with
    these facts. *output_bins* is the selected target array's bin count, or ``None`` when the
    array is absent (the task evaluator reports that).
    """
    data = _DataFacts(species, tuple(track_ids), input_length)
    results: list[RuleResult] = []
    declaration = None
    if not state.live:
        declaration = _bound_declaration(_declared(state), data, results)
    values = {name: state.value(name) if declaration is None else _resolve(declaration, name) for name in PROPERTIES}
    deferred: UnknownCause = "deferred" if not state.live and _declared(state).checkpoint is not None else "undeclared"
    results.append(_compare_input_length(values["input_length"], input_length, state, deferred))
    minimum = _minimum_input_length(state, declaration)
    if minimum is not None:
        results.append(_compare_minimum(minimum, input_length, state))
    results.append(_compare_targets(values["target_names"], data, deferred))
    if output_bins is not None:
        results.append(_compare_output_bins(values["output_bins"], output_bins, deferred))
    if declaration is not None:
        facts = model_facts(_preview(declaration))
    elif state.live:
        facts = model_facts(state.preview(), module_type=type(state.module()))
    else:
        facts = model_facts(state.preview())
    return BoundModel(state, declaration, values, facts, tuple(results))


def _declared(state: _ModelState) -> _Declaration:
    declaration = state.declaration
    assert declaration is not None, state.describe()
    return declaration


def _bound_declaration(declaration: _Declaration, data: _DataFacts, results: list[RuleResult]) -> _Declaration | None:
    """Return *declaration* bound to *data*, or ``None`` with a ``binding.model`` failure."""
    if declaration.track_ids is not None:
        # Declared with Data already: that Data's identity must be this Data's.
        if declaration.track_ids == data.track_ids and declaration.data_length == data.input_length:
            return declaration
        results.append(
            RuleResult(
                "binding.model",
                "FAIL",
                f"{declaration.describe()} was declared with other Data (tracks "
                f"{list(declaration.track_ids)[:10]}, input_length={declaration.data_length}); this Data has "
                f"tracks {list(data.track_ids)[:10]} and input_length={data.input_length}",
                "declare the Model without data=, or with this training Data",
                data.species,
            )
        )
        return None
    if declaration.model_class is None and declaration.checkpoint is not None:
        # A checkpoint read back from YAML without an architecture config (see declaration_from_config):
        # nothing in it depends on the Data except the required length and tracks.
        return dataclasses.replace(
            declaration, length=data.input_length, data_length=data.input_length, track_ids=data.track_ids
        )
    checkpoint = declaration.checkpoint
    try:
        bound = _declare(
            declaration.name,
            data=data,
            checkpoint=None if checkpoint is None else _checkpoint_argument(checkpoint),
            checkpoint_source="auto" if checkpoint is None else checkpoint.source,
            head=None if declaration.head is None else copy.deepcopy(dict(declaration.head)),
            output_tracks=None if declaration.output_tracks is None else list(declaration.output_tracks),
            context=declaration.context,
            config_params={key: copy.deepcopy(declaration.model_config[key]) for key in declaration.explicit},
        )
    except (TypeError, ValueError, FileNotFoundError) as exc:
        results.append(
            RuleResult(
                "binding.model",
                "FAIL",
                str(exc),
                "change the Model declaration or the Data so they agree",
                data.species,
            )
        )
        return None
    if checkpoint is not None:
        if bound.checkpoint is None or bound.checkpoint.config() != checkpoint.config():
            _fail(
                ValueError,
                f"{declaration.describe()}: its checkpoint {checkpoint.config()} classifies differently now "
                f"({None if bound.checkpoint is None else bound.checkpoint.config()}); declare the Model again.",
            )
        bound = dataclasses.replace(bound, checkpoint=checkpoint)
    return bound


def _checkpoint_argument(checkpoint: _Checkpoint) -> str | Path | Mapping[str, Any]:
    """Return the ``checkpoint=`` argument that classifies to *checkpoint* again, offline."""
    if checkpoint.kind == "mapping":
        return copy.deepcopy(dict(cast(Mapping[str, Any], checkpoint.reference)))
    if checkpoint.kind == "local":
        return Path(cast(str, checkpoint.reference))
    return cast(str, checkpoint.reference)


def _minimum_input_length(state: _ModelState, declaration: _Declaration | None) -> int | None:
    """Return the minimum input length of the network the Data feeds, if known.

    A head at the backbone's output reads the whole backbone, so the backbone's minimum
    applies. A head at a cut point reads only the layers up to that point, so the cut
    point's own declared minimum applies instead (AlphaGenome's 2,048 bp floor belongs to
    its transformer, not to the encoder an MPRA head is attached to).
    A checkpoint's architecture is known only after loading; its saved length is checked then.
    """
    if state.live:
        module = state.module()
        while isinstance(module, BaseAdapter):
            if isinstance(module, AttachedHeadModel):
                constraints = module.cut_point.constraints
                return None if constraints is None else constraints.min_input_length
            module = module.base_model
        return module.min_input_length if type(module).constraints is not None else None
    if declaration is None or declaration.checkpoint is not None or declaration.model_class is None:
        return None
    constraints = declaration.model_class.geometry_constraints(declaration.model_config)
    return None if constraints is None else constraints.min_input_length


def _compare_minimum(minimum: int, input_length: int, state: _ModelState) -> RuleResult:
    rule = "binding.min_input_length"
    if input_length < minimum:
        return RuleResult(
            rule,
            "FAIL",
            f"{state.describe()} needs input_length >= {minimum} bp, its receptive field; Data.input_length is "
            f"{input_length}",
            f"use Data of at least {minimum} bp, or configure the model for shorter inputs",
        )
    return RuleResult(rule, "PASS", f"input_length={input_length} >= the model's minimum {minimum} bp")


def _unknown(rule: str, value: _Value, cause: UnknownCause) -> RuleResult:
    fix = "it is checked when the checkpoint is loaded" if cause == "deferred" else "declare it on the Model"
    return RuleResult(rule, "UNKNOWN", str(value.reason), fix, cause=cause)


def _compare_input_length(value: _Value, expected: int, state: _ModelState, cause: UnknownCause) -> RuleResult:
    rule = "binding.input_length"
    if value.reason is not None:
        return _unknown(rule, value, cause)
    if value.value != expected:
        fixed = "the live module" if state.live else f"the Model ({value.source})"
        return RuleResult(
            rule,
            "FAIL",
            f"{fixed} has input_length={value.value}; Data.input_length is {expected}",
            "use Data of the model's length, or a Model whose length the Data may fill",
        )
    return RuleResult(rule, "PASS", f"input_length={expected} ({value.source})")


def _compare_targets(value: _Value, data: _DataFacts, cause: UnknownCause) -> RuleResult:
    rule = "binding.target_names"
    if value.reason is not None:
        return _unknown(rule, value, cause)
    names = value.value
    if isinstance(names, Mapping):
        if data.species not in names:
            return RuleResult(
                rule,
                "FAIL",
                f"the model has targets for species {sorted(names)}, not {data.species!r}",
                "select a species the model predicts",
                data.species,
            )
        names = names[data.species]
    names = tuple(names)
    if names == data.track_ids:
        reason = f"{len(names)} target names match the selected tracks in order ({value.source})"
        return RuleResult(rule, "PASS", reason, species=data.species)
    if sorted(names) == sorted(data.track_ids):
        reason = (
            f"the model's target names {list(names)[:10]} are the selected tracks in a different order "
            f"{list(data.track_ids)[:10]}; output channels are matched by position"
        )
    else:
        reason = (
            f"the model's target names {list(names)[:10]} (count={len(names)}) differ from the selected tracks "
            f"{list(data.track_ids)[:10]} (count={len(data.track_ids)})"
        )
    return RuleResult(
        rule, "FAIL", reason, "select the model's tracks in its order, or configure a head for the new tracks"
    )


def _compare_output_bins(value: _Value, expected: int, cause: UnknownCause) -> RuleResult:
    rule = "binding.output_bins"
    if value.reason is not None:
        return _unknown(rule, value, cause)
    if value.value != expected:
        return RuleResult(
            rule,
            "FAIL",
            f"the model predicts {value.value} output bins; the target array has {expected}",
            "choose a model or head whose output bins match the target array",
        )
    return RuleResult(rule, "PASS", f"output_bins={expected} ({value.source})")


# ---------------------------------------------------------------------------
# CLI training config layout
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
    """The bound model in the CLI layout, as composed (``nodes``) and as written to YAML.

    ``nodes`` holds ``model`` and/or ``finetuning`` (``pretrained_model`` and ``adapter``) as
    the CLI composes them. The YAML writes ``written`` instead and lets Hydra compose the rest
    from ``defaults`` (the model config, and a ``checkpoint/`` config reference), so external
    configs replay through the captured search path. ``reason`` says why this model has no
    such description; then the nodes are placeholders and nothing may be written.
    ``runnable`` is ``False`` when the core training path cannot run the nodes even with the
    built module supplied (an untrained architecture with a head); ``reason`` then says so.
    """

    nodes: dict[str, Any]
    written: dict[str, Any]
    defaults: tuple[dict[str, str], ...]
    reason: str | None = None
    runnable: bool = True


def model_config(bound: BoundModel, context: _ConfigContext) -> ModelConfig:
    """Describe *bound* in the CLI layout, as the training config's search *context* replays it.

    Names the YAML looks up on *context* (the model config, a ``checkpoint/`` config) must
    resolve there as they did under the Model's own captured directories. A checkpoint config
    that resolves differently is written inline instead; a model config that does makes the
    model unexportable. Nothing is built, loaded or hashed.
    """
    state = bound.state
    declaration = bound.declaration
    if state.origin == "module":
        return ModelConfig(
            {"finetuning": {"pretrained_model": None}},
            {},
            (),
            f"{state.describe()} borrows an unpersisted live module, which no training config describes; "
            "save it as a checkpoint and use Model.from_checkpoint(...).",
        )
    if state.origin == "checkpoint":
        record = cast(Mapping[str, Any], state.config()["checkpoint"])
        checkpoint = _Checkpoint(record["kind"], record["reference"], record["kind"], state.context)
        return _finetuning(checkpoint, None, None, context)
    reason = None
    if declaration is None:
        # A built declaration describes its live module; an unbuilt one failed to bind.
        declaration = _declared(state)
        reason = None if state.live else "the Model could not be bound to the Data; see the binding checks."
    if reason is None and not _resolves_same(_MODEL_DEFAULT, declaration.name, declaration.context, context):
        reason = (
            f"{declaration.describe()} uses model config {declaration.name!r} from its own config_dirs "
            f"{list(declaration.context.dirs)}, which the Training config_dirs {list(context.dirs)} resolve "
            "differently or not at all; give Training config_dirs under which that name is the same config."
        )
    if declaration.checkpoint is not None and declaration.model_class is None:
        # A whole checkpoint read back from YAML: described as Model.from_checkpoint is.
        return _finetuning(declaration.checkpoint, None, reason, context)
    if declaration.checkpoint is None:
        if declaration.head is not None:
            return ModelConfig(
                {"model": None},
                {},
                (),
                f"{declaration.describe()} attaches a head to an untrained architecture, which the CLI training "
                "config cannot describe or run yet. Use a model config whose architecture emits the task's "
                "outputs itself (for DilatedCNN logits, output_activation: null), or start from a checkpoint: "
                "Model(<config>, checkpoint=..., head=...).",
                runnable=False,
            )
        node = _literal(declaration.model_config)
        defaults = ({_MODEL_DEFAULT: declaration.name},)
        return ModelConfig({"model": node}, {"model": copy.deepcopy(node)}, defaults, reason)
    geometry = _literal({key: declaration.model_config[key] for key in sorted(declaration.explicit)})
    described = _finetuning(declaration.checkpoint, declaration.head, None, context)
    nodes = {"model": _literal(declaration.model_config), **described.nodes}
    written = {"model": geometry, **described.written}
    if declaration.output_tracks is not None:
        # Kept learned outputs, reapplied to the source checkpoint by every build and reload.
        selection = {"output_tracks": escape_config_literals(list(declaration.output_tracks))}
        nodes["finetuning"] = {**nodes["finetuning"], **selection}
        written["finetuning"] = {**written.get("finetuning", {}), **copy.deepcopy(selection)}
    return ModelConfig(nodes, written, ({_MODEL_DEFAULT: declaration.name}, *described.defaults), reason)


def _literal(node: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of resolved *node* escaped so config resolution reads its strings literally."""
    return cast(dict[str, Any], escape_config_literals(copy.deepcopy(dict(node))))


def _resolves_same(group: str, name: str, captured: _ConfigContext, context: _ConfigContext) -> bool:
    """Whether ``group/name`` composes to the same config under *context* as under *captured*."""
    if captured == context:
        return True
    if name not in _group_options(group, context):
        return False
    if group == _MODEL_DEFAULT:
        return OmegaConf.to_container(_compose_group(group, name, captured)) == OmegaConf.to_container(
            _compose_group(group, name, context)
        )
    return OmegaConf.to_container(_compose_node(group, name, captured)) == OmegaConf.to_container(
        _compose_node(group, name, context)
    )


def _finetuning(
    checkpoint: _Checkpoint, head: Mapping[str, Any] | None, reason: str | None, context: _ConfigContext
) -> ModelConfig:
    """Describe a checkpoint (and head) as the CLI's ``finetuning`` node, replayed on *context*."""
    adapter = {} if head is None else {"adapter": _literal(head)}
    if checkpoint.kind == "config":
        name = cast(str, checkpoint.reference)
        composed = _compose_node("checkpoint", name, checkpoint.context)
        if not _resolves_same("checkpoint", name, checkpoint.context, context):
            # Keep the loader the Model resolved; the training search path would find another one.
            inline = {"pretrained_model": _literal(cast(dict, OmegaConf.to_container(composed, resolve=True)))}
            node = {**inline, **adapter}
            return ModelConfig({"finetuning": node}, {"finetuning": copy.deepcopy(node)}, (), reason)
        node = cast(dict, OmegaConf.to_container(composed))
        return ModelConfig(
            {"finetuning": {"pretrained_model": node, **adapter}},
            {"finetuning": copy.deepcopy(adapter)},
            ({_CHECKPOINT_DEFAULT: name},),
            reason,
        )
    if checkpoint.kind == "mapping":
        descriptor = _literal(cast(Mapping[str, Any], checkpoint.reference))
    else:
        source = checkpoint.kind if checkpoint.kind in _EXACT_KINDS else checkpoint.source
        descriptor = _literal(
            {"_target_": LOAD_MODEL_TARGET, "name": checkpoint.reference, "checkpoint_source": source}
        )
    node = {"pretrained_model": descriptor, **adapter}
    return ModelConfig({"finetuning": node}, {"finetuning": copy.deepcopy(node)}, (), reason)


def replay_reason(state: _ModelState, seed: int) -> str | None:
    """Return why YAML with run *seed* cannot reproduce the model's current weights, or ``None``.

    Reads every weight of a built or loaded module once (:meth:`_ModelState.replay`). A built
    declaration replays only when it was built under the run seed, since the CLI initializes
    with the run seed.
    """
    replay = state.replay()
    if replay.recipe is None:
        return replay.reason
    built_seed = replay.recipe.get("seed")
    if state.origin == "declaration" and built_seed is not None and built_seed != seed:
        return (
            f"{state.describe()} was initialized under seed {built_seed}, but the training config initializes "
            f"under the run seed {seed}; train with seed={built_seed}, or save the weights as a checkpoint."
        )
    return None


# ---------------------------------------------------------------------------
# Reading the layout back (YAML replay)
# ---------------------------------------------------------------------------
def declaration_from_config(
    *,
    model_name: str | None,
    model: Mapping[str, Any] | None,
    finetuning: Mapping[str, Any] | None,
    checkpoint_name: str | None,
    context: _ConfigContext,
) -> _Declaration:
    """Declare the model a training config describes, as written by :func:`model_config`.

    *model_name* and *checkpoint_name* come from the config's defaults; *model* and
    *finetuning* are its written nodes with interpolations resolved. Nothing is built or loaded.
    """
    pretrained = None if finetuning is None else finetuning.get("pretrained_model")
    head = None if finetuning is None else finetuning.get("adapter")
    output_tracks = None if finetuning is None else finetuning.get("output_tracks")
    if checkpoint_name is not None:
        checkpoint: str | Path | Mapping[str, Any] | None = checkpoint_name
        source = "config"
    elif pretrained is None:
        checkpoint, source = None, "auto"
    elif isinstance(pretrained, Mapping) and _is_load_model(pretrained):
        checkpoint, source = pretrained["name"], pretrained["checkpoint_source"]
    elif isinstance(pretrained, Mapping):
        checkpoint, source = dict(pretrained), "auto"
    else:
        _fail(ValueError, f"finetuning.pretrained_model must be a loader mapping, got {pretrained!r}.")
    if model_name is None:
        if checkpoint is None or head is not None or output_tracks is not None or model:
            _fail(
                ValueError,
                "The training config names no model config; only a checkpoint loaded as a whole "
                "(Model.from_checkpoint) is described without one.",
            )
        kind = "mapping" if isinstance(checkpoint, Mapping) else source
        reference = checkpoint if isinstance(checkpoint, Mapping) else str(checkpoint)
        # Like Model.from_checkpoint, the checkpoint decides the architecture; it loads at the run.
        return _Declaration(
            name="from_checkpoint",
            context=context,
            model_config={},
            model_class=None,
            explicit=frozenset(),
            checkpoint=_Checkpoint(cast(Any, kind), reference, cast(Any, source), context),
            head=None,
            length=None,
            data_length=None,
            track_ids=None,
        )
    params = {key: value for key, value in (model or {}).items() if not str(key).startswith("_")}
    if checkpoint is not None:
        extra = sorted(set(params) - set(GEOMETRY_KEYS))
        if extra:
            _fail(
                ValueError, f"A finetuning config's model node holds only geometry {list(GEOMETRY_KEYS)}; got {extra}."
            )
    declaration = _declare(
        model_name,
        data=None,
        checkpoint=checkpoint,
        checkpoint_source=cast(Any, source),
        head=head,
        output_tracks=output_tracks,
        context=context,
        config_params=params,
    )
    written_target = (model or {}).get("_target_")
    if written_target is not None and written_target != declaration.model_config.get("_target_"):
        _fail(
            ValueError,
            f"The training config's model _target_ {written_target!r} differs from model config {model_name!r} "
            f"({declaration.model_config.get('_target_')!r}); the config was not written for this search path.",
        )
    return declaration


def _is_load_model(descriptor: Mapping[str, Any]) -> bool:
    return set(descriptor) == {"_target_", "name", "checkpoint_source"} and descriptor["_target_"] == LOAD_MODEL_TARGET
