"""Compose a generation run from explicit arguments.

The settings block a run is recorded with lives in :mod:`regrex.generating._settings`,
which the generator writes from either path; this module only composes the run.

The Python API supplies its own oracle and starting sequence, so nothing is
inherited from a ``generator/`` preset: a preset the caller never named would
otherwise decide scientific settings such as ``sparsity_mode`` for them. Method
defaults are composed separately from ``generator/method/``. Named objectives and losses go through the same config locator the CLI uses.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Any, Literal

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from regrex._config import _compose_config, _ConfigContext, _group_options
from regrex.generating._methods import method_adapter
from regrex.generating._settings import (
    _SPARSITY_FOR_OFF_TARGET,
    OFF_TARGET_ALL,
    OFF_TARGET_NONE,
    SETTINGS_KEY,
    _fail,
)
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


_GENERATION_CONFIG = "config_generate"


#: Where each preset group is attached in the generation config. A group can only
#: be overridden at a path its defaults list already declares, so these are the
#: CLI's own paths rather than a guess from the group name.
_PRESET_TARGETS = {
    "generation_objective": "generator.generation_objective",
    "loss": "generator.method_params.input_loss",
    "fill": "fill",
}


def resolve_preset(group: str, name: str, *, context: _ConfigContext | None = None) -> Any:
    """Instantiate one named option of a config *group*.

    Uses the generation config's own composition, so a Python caller and the CLI
    resolve ``generation_objective=composite_specificity`` identically.

    Raises:
        ValueError: If *group* has no declared path, or *name* is not one of its
            options, listing what is.
    """
    target = _PRESET_TARGETS.get(group)
    if target is None:
        message = f"No generation config path is declared for preset group {group!r}."
        logger.error(message)
        raise ValueError(message)

    options = _group_options(group, context)
    if name not in options:
        message = f"Unknown {group} preset {name!r}. Available: {', '.join(sorted(options)) or 'none'}."
        logger.error(message)
        raise ValueError(message)

    # A group already at its own package is overridden by name alone; Hydra rejects
    # the redundant `group@group=` spelling rather than ignoring it.
    override = f"{group}={name}" if target == group else f"{group}@{target}={name}"
    cfg = _compose_config(_GENERATION_CONFIG, [override], context)
    node = OmegaConf.select(cfg, target)
    if node is None:
        message = f"Composing {group}={name!r} produced nothing at {target}."
        logger.error(message)
        raise ValueError(message)
    return hydra.utils.instantiate(node)


def resolve_objective(
    objective: str | object | None,
    *,
    context: _ConfigContext | None = None,
) -> object | None:
    """Return the generation objective, resolving a preset name."""
    if objective is None or not isinstance(objective, str):
        return objective
    return resolve_preset("generation_objective", objective, context=context)


def resolve_loss(loss: str | object | None, *, context: _ConfigContext | None = None) -> object | None:
    """Return a Ledidi loss, resolving a ``loss/`` preset name."""
    if loss is None or not isinstance(loss, str):
        return loss
    return resolve_preset("loss", loss, context=context)


def build_target_config(
    *,
    on_target: Sequence[str],
    off_target: Sequence[str] | Literal["all", "none"],
    track_names: Sequence[str],
    species: str,
    fill: Any,
    reduce: str = "mean",
    padding_mode: str = "random",
) -> dict[str, Any]:
    """Build the oracle's target configuration from explicitly named tracks.

    ``"all"`` makes every other oracle track compete; ``"none"`` selects only
    on-targets. An explicit list selects exactly those competitors. Unlisted
    outputs are excluded from the objective and its prediction axis.

    Raises:
        ValueError: Unknown, repeated or overlapping on/off-target names.
    """
    known = list(track_names)
    unique_on = list(dict.fromkeys(on_target))
    if not unique_on:
        _fail("on_target must name at least one track.")
    if len(unique_on) != len(list(on_target)):
        _fail(f"on_target repeats a track: {list(on_target)}.")
    _require_known(unique_on, known, "on_target")

    if isinstance(off_target, str):
        if off_target not in _SPARSITY_FOR_OFF_TARGET:
            _fail(
                f"off_target must be {OFF_TARGET_ALL!r}, {OFF_TARGET_NONE!r} or the list of competing "
                f"tracks, got {off_target!r}."
            )
        sparsity_mode = _SPARSITY_FOR_OFF_TARGET[off_target]
    else:
        listed = _named_competitors(on_target, off_target, known)
        sparsity_mode = _SPARSITY_FOR_OFF_TARGET[OFF_TARGET_ALL]

    return {
        **({"off_target_names": listed} if not isinstance(off_target, str) else {}),
        "target_names": unique_on,
        "sparsity_mode": sparsity_mode,
        "fuzzy_match": False,
        "species": species,
        "reduce": reduce,
        "padding_mode": padding_mode,
        "fill": fill,
    }


def _named_competitors(on_target: Sequence[str], off_target: Sequence[str], tracks: Sequence[str]) -> list[str]:
    """Validate an explicit competitor set without changing its order."""
    listed = list(off_target)
    _require_known(listed, tracks, "off_target")
    if len(listed) != len(set(listed)):
        _fail(f"off_target repeats a track: {listed}.")
    overlap = set(on_target) & set(listed)
    if overlap:
        _fail(f"on_target and off_target must be disjoint; overlapping tracks: {sorted(overlap)}.")
    return listed


def build_target_configs(
    *,
    on_target: Sequence[str],
    off_target: Sequence[str] | Literal["all", "none"],
    oracle_tracks: Sequence[Sequence[str]],
    species: str | None,
    fill: Any,
    reduce: str = "mean",
    padding_mode: str = "random",
) -> list[dict[str, Any]]:
    """Build one target configuration per oracle.

    Several oracles have their predictions concatenated, but each is configured
    against *its own* tracks, so a config cannot simply be repeated: a name one
    oracle predicts may be absent from another, and asking for it there fails.
    Each oracle therefore receives the on-target names it actually predicts, in
    the order the caller gave them.

    Every oracle must predict at least one on-target track. The engine requires a
    non-empty ``target_names`` per oracle, and an oracle contributing only
    off-targets would otherwise be a silent scientific choice made here.

    A listed ``off_target`` is resolved once, against every track the oracles
    predict together, then narrowed to the names each oracle predicts.

    Raises:
        ValueError: An on-target or off-target name no oracle predicts, an
            repeated or overlapping competitors, or an oracle with no on-target
            track of its own.
    """
    per_oracle = [list(tracks) for tracks in oracle_tracks]
    if not per_oracle:
        _fail("At least one oracle is required to build a target configuration.")

    everything = [name for tracks in per_oracle for name in tracks]
    _require_known(list(dict.fromkeys(on_target)), everything, "on_target")
    if not isinstance(off_target, str):
        off_target = _named_competitors(on_target, off_target, everything)

    configs = []
    for index, tracks in enumerate(per_oracle):
        mine = [name for name in dict.fromkeys(on_target) if name in set(tracks)]
        if not mine:
            _fail(
                f"Oracle {index} predicts none of the on-target tracks {list(on_target)}; it predicts "
                f"{tracks}. Every oracle needs at least one on-target track of its own, because each is "
                "configured against the tracks it predicts. Drop this oracle, or name a track it has."
            )
        configs.append(
            build_target_config(
                on_target=mine,
                off_target=off_target
                if isinstance(off_target, str)
                else [name for name in off_target if name in tracks],
                track_names=tracks,
                species=species,
                fill=fill,
                reduce=reduce,
                padding_mode=padding_mode,
            )
        )
    return configs


def build_method_params(
    *,
    method: str = "ledidi",
    design_window: tuple[int, int] | None,
    design_length: int,
    n_candidates: int | None,
    trajectory: int | None,
    input_loss: Any,
    output_loss: Any,
    extra: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build the selected method's parameters from the common design arguments.

    ``design_window`` is inclusive on both ends and names the region that may be
    edited; the method records its complement as the positions it freezes. Each
    method's adapter owns its defaults and refusals.

    Raises:
        ValueError: The method is unknown, the window is malformed or outside the
            design, or an argument the method does not take was supplied.
    """
    return method_adapter(method).compose_parameters(
        design_window=design_window,
        design_length=design_length,
        n_candidates=n_candidates,
        trajectory=trajectory,
        input_loss=input_loss,
        output_loss=output_loss,
        extra=extra,
    )


def _require_known(names: Sequence[str], known: Sequence[str], argument: str) -> None:
    unknown = [name for name in names if name not in set(known)]
    if unknown:
        _fail(f"{argument} names tracks the oracle does not predict: {unknown}. Available: {list(known)}.")


def generation_config(
    *,
    method: str = "ledidi",
    max_iter: int,
    device: str | None,
    max_edits: int | None = None,
    target_configs: Sequence[Mapping[str, Any]],
    method_params: Mapping[str, Any],
    objective: str | None,
    stated: Mapping[str, Any],
    on_target: Sequence[str],
    off_target: Sequence[str] | str,
    seed: int | None,
    output_dir: str,
    max_edit_fraction: float | None,
    model_context: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the replayable record of what this run was composed from.

    ``stated`` keeps the arguments as the caller gave them, for the pieces the
    composed values cannot be read back into: a loss preset becomes a live
    module, which a record stores as a type descriptor, and a design window
    becomes the complementary frozen mask. Recording what was said is what makes
    the settings replayable.

    ``model_context`` is the canonical settings block from :func:`composed_settings`,
    stored under :data:`SETTINGS_KEY` — the same place and the same shape a CLI run
    records, so one reader describes a run from either path.
    """
    from regrex.generating.edit_policy import validate_edit_budget

    # Validate mutual exclusion and integer type before optimization.
    validate_edit_budget(max_edits=max_edits, max_edit_fraction=max_edit_fraction)
    return {
        "method": method,
        "max_iter": max_iter,
        "device": device,
        "max_edits": max_edits,
        "seed": seed,
        "output_path": output_dir,
        "stated": {name: value for name, value in stated.items() if value is not None},
        "target_configs": [dict(config) for config in target_configs],
        "method_params": dict(method_params),
        "hard_edit_budget_fraction": max_edit_fraction,
        "composed_by": "regrex.experiments.Generation",
        SETTINGS_KEY: dict(model_context),
    }


def composed_preview(config: Mapping[str, Any]) -> DictConfig:
    """Return the composed configuration as a read-only config node.

    Canonicalised first, as the run record canonicalises it: a composed run
    holds live objects such as loss modules, which a config node rejects and
    whose ``repr`` would embed a memory address. A preview therefore shows the
    same descriptors the record will store, not something only it can read.
    """
    from regrex.generating._record import canonical_config

    node = OmegaConf.create(canonical_config(config))
    OmegaConf.set_readonly(node, True)
    return node


def validate_objective_scope(
    objective: Any, target_configs: Sequence[Mapping[str, Any]], oracle_tracks: Sequence[Sequence[str]]
) -> None:
    """Reject built-in objectives whose required competing outputs are absent."""
    from regrex.generating.objectives import MinGap, QuietOff

    has_off_targets = any(
        config["sparsity_mode"] != "ignore"
        and (
            set(config["off_target_names"])
            if "off_target_names" in config
            else set(tracks) - set(config["target_names"])
        )
        for config, tracks in zip(target_configs, oracle_tracks, strict=True)
    )
    if not has_off_targets and any(
        isinstance(component, (QuietOff, MinGap)) and component.weight > 0 for component in objective.components
    ):
        _fail("This objective requires off-target outputs. Select competing tracks or use an on-target-only objective.")


def validate_replay_queries(
    settings: Mapping[str, Any],
    targets: Sequence[Mapping[str, Any]],
    *,
    oracle_tracks: Sequence[Sequence[str]] | None = None,
) -> list[str]:
    """Validate replay scopes and return a global order preserving every local query."""
    queries = [oracle.get("settings", {}) for oracle in settings.get("oracles", [])] or list(targets)
    for query in queries:
        if query.get("reduce", "mean") != "mean" or query.get("padding_mode", "random") != "random":
            _fail("Recorded reduce/padding_mode cannot be represented by Generation. Replay this job through the CLI.")
    for field in ("fill", "species"):
        if queries and any(query.get(field) != queries[0].get(field) for query in queries[1:]):
            _fail(f"Per-oracle {field} settings cannot be represented by Generation. Replay this job through the CLI.")

    # Recorded on_target is a flattened union, not the caller's global order.
    # Local orders constrain that order: A,C and B,A require B,A,C, not A,C,B.
    # A topological ordering satisfies those constraints without changing any
    # oracle's targets; the scope checks below still verify inventory narrowing.
    global_on = settings.get("on_target") or targets[0].get("target_names") or []
    order = TopologicalSorter[str]({name: [] for name in global_on})
    for query in queries:
        names = query.get("target_names") or []
        for name in names:
            order.add(name)
        for before, after in zip(names, names[1:], strict=False):
            order.add(after, before)
    try:
        global_on = list(order.static_order())
    except CycleError:
        _fail(
            "Per-oracle target orders conflict and cannot be represented by Generation. Replay this job through the CLI."
        )

    if oracle_tracks is None:
        return global_on
    if len(queries) != len(oracle_tracks):
        _fail("Per-oracle query count differs from the supplied models. Replay this job through the CLI.")
    global_off = settings.get("off_target")
    records = settings.get("oracles", [])

    def selection(on: list[str], off: Any, inventory: Sequence[str]) -> tuple[list[str], list[int]]:
        if not set(on).issubset(inventory):
            _fail(
                "Per-oracle target/competitor scopes require names absent from the model. Replay this job through the CLI."
            )
        # An explicit subset follows model order; on-only queries follow declaration order.
        selected = (
            list(on)
            if off == "none"
            else list(inventory)
            if off == "all"
            else [name for name in inventory if name in set(on) | set(off or [])]
        )
        return selected, [selected.index(name) for name in on]

    for index, (query, tracks) in enumerate(zip(queries, oracle_tracks, strict=True)):
        local_on = list(query.get("target_names") or [])
        narrowed_on = [name for name in global_on if name in tracks]
        local_off = query.get("off_target", query.get("off_target_names", "none"))

        recorded_tracks = records[index].get("tracks", tracks) if records else tracks
        if "target_tracks" in query:
            # Executed records store original model indices separately from
            # positions within the selected prediction tensor.
            expected = (
                [recorded_tracks[position] for position in query["target_tracks"]],
                list(query["on_target_prediction_indices"]),
            )
        else:
            expected = selection(local_on, local_off, recorded_tracks)
        actual = selection(narrowed_on, global_off, tracks)
        if global_off is None or local_on != narrowed_on or expected != actual:
            _fail(
                f"Per-oracle target/competitor scopes differ at oracle {index} and cannot be represented "
                "by Generation's global on_target/off_target declaration. Replay this job through the CLI."
            )
    return global_on


def replayable_setting(label: str, value: Any, path: str | Path) -> Any:
    """Return a recorded setting as the value it was, or refuse to invent one.

    A record describes what it cannot store: a live loss module becomes a type
    descriptor and a tensor becomes a digest of its contents. Reading either back as
    the string it is spelled with handed the optimizer a name where it expected a
    module or a tensor, so the replay ran under settings the original run never used.
    """
    if isinstance(value, Mapping) and "_target_" in value:
        if "state" in value:
            _fail(
                f"{path} records {label} as a module carrying weights, which the record stores as digests "
                "rather than values; rebuilding it from the file would give the same class with different "
                "numbers. Pass it to Generation(...) yourself."
            )
        return hydra.utils.instantiate(OmegaConf.create(dict(value)))
    if isinstance(value, str) and value.startswith("<") and value.endswith(">"):
        _fail(
            f"{path} records {label} as {value}, which describes what the setting was rather than "
            "holding it: the run was given a live object or a tensor there, and a file cannot carry "
            "one. Pass it to Generation(...) yourself, or re-run the design with a preset name."
        )
    return value


def executed_module_recipe(descriptor: Mapping[str, Any], path: str | Path) -> dict[str, Any]:
    """Rebuild constructor settings only when they reproduce the executed module.

    Module descriptors also contain derived attributes (such as component names)
    and ModuleList children. They are evidence, not Hydra constructor recipes.
    Verifying the reconstructed structure prevents silently dropping semantics.
    """
    from regrex.generating._record import module_structure

    def recipe(value: Any) -> Any:
        if not isinstance(value, Mapping) or "_target_" not in value:
            return value
        if "state" in value:
            _fail(f"{path} records module weights as digests; supply the original module explicitly.")
        cls = hydra.utils.get_class(value["_target_"])
        if cls is torch.nn.ModuleList:
            return [recipe(value[str(index)]) for index in range(len(value) - 1)]
        parameters = inspect.signature(cls).parameters
        return {
            "_target_": value["_target_"],
            **{key: recipe(item) for key, item in value.items() if key in parameters and key != "self"},
        }

    config = recipe(descriptor)
    rebuilt = replayable_setting("executed module", config, path)
    if not isinstance(rebuilt, torch.nn.Module) or module_structure(rebuilt) != dict(descriptor):
        _fail(
            f"{path} cannot reconstruct the executed module from its recorded constructor settings; supply it explicitly."
        )
    return config


def replayable_objective(recorded: Any, path: str | Path) -> str | None:
    """Return the objective preset a settings file names, refusing a described one.

    A run composed with a live objective records what that objective computes, not
    a name that could rebuild it. Composing from such a file used to drop it
    silently, producing a run scored by nothing at all.

    Raises:
        ValueError: The file describes a live objective instead of naming a preset.
    """
    if recorded is None or isinstance(recorded, str):
        return recorded
    _fail(
        f"{path} records an objective that was given as a live object, so this file cannot compose "
        "the run it came from. Re-run the design with a generation_objective/ preset name, or build "
        "the objective yourself and pass it to Generation(...)."
    )
    raise AssertionError("unreachable")  # pragma: no cover - _fail always raises
