"""Compose a generation run from explicit arguments.

The settings block a run is recorded with lives in :mod:`regrex.generating._settings`,
which the generator writes from either path; this module only composes the run.

The Python API supplies its own oracle and starting sequence, so nothing is
inherited from a ``generator/`` preset: a preset the caller never named would
otherwise decide scientific settings such as ``sparsity_mode`` for them. Only
*named* presets are looked up here — the objective and the Ledidi losses — and
they go through the same config locator the CLI uses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import hydra
from omegaconf import DictConfig, OmegaConf

from regrex._config import _compose_config, _ConfigContext, _group_options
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
    "loss": "generator.ledidi_params.input_loss",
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

    ``off_target`` says what competes with the design, and must be stated rather
    than inherited. The engine treats *every* track that is visible to the
    objective and not on-target as an off-target, so only two outcomes exist:

    ``"all"``
        Every track the oracle predicts competes (``sparsity_mode="zero"``).
    ``"none"``
        Only the on-target tracks enter the objective (``sparsity_mode="ignore"``).

    A list is accepted and checked: it must name exactly the tracks that would in
    fact compete, which is every oracle track that is not on-target. Naming a
    subset is rejected rather than silently penalising the tracks left out.

    Raises:
        ValueError: If a named track is unknown to the oracle, if *on_target* is
            empty or repeats a track, or if a listed *off_target* is not exactly
            the competing set.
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
        listed = list(dict.fromkeys(off_target))
        _require_known(listed, known, "off_target")
        competing = [name for name in known if name not in set(unique_on)]
        if set(listed) != set(competing):
            _fail(
                "off_target must name exactly the tracks that compete, which is every oracle track that "
                f"is not on-target: {competing}. Got {listed}. The objective penalises all of them, so a "
                f"subset cannot be selected; pass {OFF_TARGET_NONE!r} to leave them out of the objective "
                f"entirely, or {OFF_TARGET_ALL!r} for the same effect as naming them."
            )
        sparsity_mode = _SPARSITY_FOR_OFF_TARGET[OFF_TARGET_NONE if not listed else OFF_TARGET_ALL]

    return {
        "target_names": unique_on,
        "sparsity_mode": sparsity_mode,
        "fuzzy_match": False,
        "species": species,
        "reduce": reduce,
        "padding_mode": padding_mode,
        "fill": fill,
    }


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
    predict together, and then applies to all of them: it is a statement about the
    run, not about one oracle.

    Raises:
        ValueError: An on-target or off-target name no oracle predicts, an
            ``off_target`` list that is not exactly the competing set, or an
            oracle with no on-target track of its own.
    """
    per_oracle = [list(tracks) for tracks in oracle_tracks]
    if not per_oracle:
        _fail("At least one oracle is required to build a target configuration.")

    everything = [name for tracks in per_oracle for name in tracks]
    _require_known(list(dict.fromkeys(on_target)), everything, "on_target")
    if not isinstance(off_target, str):
        _require_known(list(dict.fromkeys(off_target)), everything, "off_target")
        # The scope is one scientific statement about the whole run, so it is
        # checked once against every track the oracles predict and then becomes the
        # same policy for all of them. Narrowing it per oracle made an oracle whose
        # competitors were all named elsewhere ask for "ignore" while another asked
        # for "zero", and the engine refuses that mixture — although naming exactly
        # those tracks is what off_target="all" means, and that run succeeds.
        competing = [name for name in everything if name not in set(dict.fromkeys(on_target))]
        listed = list(dict.fromkeys(off_target))
        if set(listed) != set(competing):
            _fail(
                "off_target must name exactly the tracks that compete, which is every oracle track that "
                f"is not on-target: {competing}. Got {listed}. The objective penalises all of them, so a "
                f"subset cannot be selected; pass {OFF_TARGET_NONE!r} to leave them out of the objective "
                f"entirely, or {OFF_TARGET_ALL!r} for the same effect as naming them."
            )
        off_target = OFF_TARGET_NONE if not competing else OFF_TARGET_ALL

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
                off_target=off_target,
                track_names=tracks,
                species=species,
                fill=fill,
                reduce=reduce,
                padding_mode=padding_mode,
            )
        )
    return configs


def build_ledidi_params(
    *,
    design_window: tuple[int, int] | None,
    design_length: int,
    n_candidates: int | None,
    trajectory: int | None,
    input_loss: Any,
    output_loss: Any,
    device: str | None,
    extra: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build Ledidi's parameters, translating the API's names into its own.

    ``design_window`` is inclusive on both ends and names the region that may be
    edited, which is the opposite of Ledidi's ``input_mask``: that freezes the
    positions it lists, so the window is inverted here.

    Ledidi's own ``l`` defaults to a nonzero edit penalty, and RegRex does not
    use it: the generation configs ship ``l: 0`` and bound edits with
    ``hard_edit_budget_fraction`` and ``loss_balance`` instead. Inheriting
    Ledidi's default here would make the same settings design differently from
    Python than from the command line — in practice, make no edits at all — so
    the shipped value is the default and a caller may still set it.

    Raises:
        ValueError: If the window is malformed or outside the design.
    """
    params: dict[str, Any] = {"l": 0}
    params.update(extra or {})
    params["input_loss"] = input_loss
    params["output_loss"] = output_loss
    params["n_samples"] = n_candidates
    params["return_history"] = True
    if trajectory is not None:
        params["trajectory_interval"] = trajectory
    if device is not None:
        params["device"] = device

    if design_window is not None:
        params["input_mask"] = _frozen_positions(design_window, design_length)
    return params


def _frozen_positions(design_window: tuple[int, int], design_length: int) -> list[int]:
    """Return the positions outside *design_window*, which Ledidi must not edit."""
    if len(design_window) != 2:
        _fail(f"design_window must be (start, end), got {design_window!r}.")
    start, end = (int(value) for value in design_window)
    if start > end:
        _fail(f"design_window start {start} is after end {end}.")
    if start < 0 or end >= design_length:
        _fail(f"design_window {(start, end)} falls outside a design of {design_length} positions.")
    frozen = [position for position in range(design_length) if not start <= position <= end]
    if not frozen:
        logger.info("design_window covers the whole design, so no position is frozen.")
    return frozen


def _require_known(names: Sequence[str], known: Sequence[str], argument: str) -> None:
    unknown = [name for name in names if name not in set(known)]
    if unknown:
        _fail(f"{argument} names tracks the oracle does not predict: {unknown}. Available: {list(known)}.")


def generation_config(
    *,
    target_configs: Sequence[Mapping[str, Any]],
    ledidi_params: Mapping[str, Any],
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
    return {
        "seed": seed,
        "output_path": output_dir,
        "stated": {name: value for name, value in stated.items() if value is not None},
        "target_configs": [dict(config) for config in target_configs],
        "ledidi_params": dict(ledidi_params),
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
        config["sparsity_mode"] != "ignore" and set(tracks) - set(config["target_names"])
        for config, tracks in zip(target_configs, oracle_tracks, strict=True)
    )
    if not has_off_targets and any(
        isinstance(component, (QuietOff, MinGap)) and component.weight > 0 for component in objective.components
    ):
        _fail("This objective requires off-target outputs. Select competing tracks or use an on-target-only objective.")


def validate_replay_queries(settings: Mapping[str, Any], targets: Sequence[Mapping[str, Any]]) -> None:
    """Refuse CLI query settings the public constructor cannot express."""
    queries = [oracle.get("settings", {}) for oracle in settings.get("oracles", [])] or list(targets)
    for query in queries:
        if query.get("reduce", "mean") != "mean" or query.get("padding_mode", "random") != "random":
            _fail("Recorded reduce/padding_mode cannot be represented by Generation. Replay this job through the CLI.")
    for field in ("fill", "species"):
        if queries and any(query.get(field) != queries[0].get(field) for query in queries[1:]):
            _fail(f"Per-oracle {field} settings cannot be represented by Generation. Replay this job through the CLI.")
