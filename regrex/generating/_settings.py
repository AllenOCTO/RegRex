"""The one block both ways of starting a run record it with.

A run can be composed by Hydra on the command line or by the Python API, and the
two documents name nothing alike: the CLI states its targets as the keys of
``track_targets`` where the API states ``target_names``, and each spells the
oracle and the fill its own way. A reader cannot rely on either spelling, so both
paths write this block beside their own document and a record describes its run
whichever way it was started.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

#: Every track the oracle predicts and that is not on-target competes.
OFF_TARGET_ALL = "all"
#: Only the on-target tracks enter the objective at all.
OFF_TARGET_NONE = "none"

_SPARSITY_FOR_OFF_TARGET = {OFF_TARGET_ALL: "zero", OFF_TARGET_NONE: "ignore"}


def _fail(message: str) -> None:
    logger.error(message)
    raise ValueError(message)


def oracle_track_names(module: Any, species: str | None = None) -> list[str]:
    """The tracks one oracle predicts, in the order it predicts them."""
    declared = getattr(module, "target_names", None)
    if isinstance(declared, Mapping):
        if species is None:
            _fail(
                f"{type(module).__name__} predicts several species "
                f"({sorted(declared)}), so species must name the one to design against."
            )
        if species not in declared:
            _fail(f"{type(module).__name__} does not predict species {species!r}. Available: {sorted(declared)}.")
        declared = declared[species]
    if not isinstance(declared, Sequence) or isinstance(declared, str):
        _fail(f"{type(module).__name__} declares no target_names, so its tracks cannot be named.")
    return [str(name) for name in declared]


def oracle_contract(module: Any, species: str | None = None) -> dict[str, Any]:
    """What a reader has to agree with a run about before scoring its designs again.

    The window and bin size decide what the oracle is shown; the ordered track
    names decide what each prediction column means. A model that differs in any
    of them answers a different question, however similar its weights.
    """
    return {
        "input_length": getattr(module, "input_length", None),
        "bin_size": getattr(module, "bin_size", None),
        "tracks": oracle_track_names(module, species),
    }


def matching_oracle_indices(
    recorded: Sequence[Mapping[str, Any]], module: Any, species: str | None = None
) -> list[int]:
    """Which of a run's recorded oracles *module* could be, by contract.

    Equal contracts are disambiguated by recorded weights and structure. More
    than one remaining match is ambiguous even if the query settings agree:
    separately recorded random flanks can still differ.
    """
    matches = []
    for index, entry in enumerate(recorded):
        query_species = entry.get("settings", {}).get("species", species)
        available = getattr(module, "target_names", None)
        if isinstance(available, Mapping) and query_species not in available:
            continue
        actual = oracle_contract(module, query_species)
        if all(entry.get(key) == value for key, value in actual.items() if value is not None):
            matches.append(index)
    if len(matches) > 1:
        weights, structure = _oracle_fingerprint(module), _structure_fingerprint(module)
        matches = [
            index
            for index in matches
            if recorded[index].get("weights") == weights and recorded[index].get("structure") == structure
        ]
    return matches


def describe_contract_mismatch(recorded: Sequence[Mapping[str, Any]], module: Any, species: str | None = None) -> str:
    """Say which part of the oracle contract differs, so the caller can act on it."""
    actual = oracle_contract(module, species)
    lines = [
        f"  - oracle {index}: "
        + ", ".join(
            f"{key} {entry.get(key)!r} vs {value!r}" for key, value in actual.items() if entry.get(key) != value
        )
        for index, entry in enumerate(recorded)
    ]
    return "\n".join(lines)


#: Key of the canonical settings block inside a run record's ``config``.
#: Everything beside it is the document the run was composed from — Hydra's for a
#: CLI run, the stated arguments for a Python one — which the two paths spell
#: differently and a reader therefore cannot rely on.
SETTINGS_KEY = "generation"

_OFF_TARGET_FOR_SPARSITY = {sparsity: off for off, sparsity in _SPARSITY_FOR_OFF_TARGET.items()}


def oracle_settings(target_config: Mapping[str, Any]) -> dict[str, Any]:
    """How one oracle was queried, in the spelling a reader reproduces it from.

    The engine's own defaults are applied here rather than at the reading end, so
    a record states what the run did instead of what a later reader assumes.
    """
    return {
        "reduce": target_config.get("reduce", "mean"),
        "padding_mode": target_config.get("padding_mode", "random"),
        "species": target_config.get("species", "human"),
        "fill": target_config.get("fill"),
        "target_names": target_config.get("target_names"),
        "track_targets": target_config.get("track_targets"),
        "sparsity_mode": target_config.get("sparsity_mode", "ignore"),
        "off_target": target_config.get(
            "off_target_names",
            _OFF_TARGET_FOR_SPARSITY.get(
                target_config.get("sparsity_mode", "ignore"), target_config.get("sparsity_mode", "ignore")
            ),
        ),
    }


def stated_targets(target_configs: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str] | str | None]:
    """Which tracks a run designed for, and what competed with them.

    Threshold-free declarations name on-target tracks and a competing scope.
    Explicit CLI track/value targets are retained separately: a value of zero
    can request suppression, so their keys cannot be inferred as on-targets.
    """
    names: list[str] = []
    modes: set[str] = set()
    for config in target_configs:
        stated = config.get("target_names")
        if not isinstance(stated, Sequence) or isinstance(stated, str):
            stated = []
        for name in stated:
            if str(name) not in names:
                names.append(str(name))
        modes.add(config.get("sparsity_mode", "ignore"))
    if any(config.get("track_targets") for config in target_configs):
        return names, None
    if target_configs and all("off_target_names" in config for config in target_configs):
        competitors = list(dict.fromkeys(name for config in target_configs for name in config["off_target_names"]))
        return names, competitors
    if any("off_target_names" in config for config in target_configs):
        return names, None  # mixed per-oracle scopes have no single constructor spelling
    sparsity = next(iter(modes)) if len(modes) == 1 else "ignore" if not modes else None
    return names, None if sparsity is None else _OFF_TARGET_FOR_SPARSITY.get(sparsity, sparsity)


def composed_settings(
    *,
    method: str = "ledidi",
    models: Sequence[Any],
    target_configs: Sequence[Mapping[str, Any]],
    objective: Any = None,
    resolved_objective: Any = None,
    declarations: Sequence[Mapping[str, Any] | None] | None = None,
    sequences: Any = None,
    initialization: Any = None,
    index: int = 0,
    target_metadata: Sequence[Mapping[str, Any]] | None = None,
    content_mask: Any = None,
) -> dict[str, Any]:
    """Describe a generation run the one way both paths record it.

    A CLI run is composed by Hydra and a Python run by :class:`Generation`, and
    the two documents name nothing alike. This is the block they both write, so a
    record describes its run whichever way it was started: what the design was
    for, what competed with it, which oracles answered and how each was queried.

    The oracles are identified by the contract a reader has to agree with — window,
    bin size, ordered tracks — by a digest of the weights that actually ran, and by
    one of what they compute: two models can hold byte-identical weights and still
    answer differently, since a Sigmoid where the other has a Softplus has no
    parameters to tell them apart.

    ``sequences`` is the reference the design is measured against and
    ``initialization`` is what the optimizer actually started from. They differ in a
    staged run, and the candidates differ with them, so both are identified by content.
    """
    configs = [dict(config) for config in target_configs] + [{}] * (len(models) - len(target_configs))
    if target_metadata is not None:
        if len(target_metadata) != len(models):
            _fail("Prepared target metadata must have one entry per oracle.")
        for config, metadata in zip(configs, target_metadata, strict=True):
            config["sparsity_mode"] = metadata["sparsity_mode"]
    names, off_target = stated_targets(configs)
    per_oracle_settings = [oracle_settings(config) for config in configs]
    if target_metadata is not None:
        names = list(
            dict.fromkeys(
                str(name)
                for config, metadata in zip(configs, target_metadata, strict=True)
                if config.get("target_names") is not None
                for name in (metadata["track_names_resolved"] or [])
            )
        )
        for settings, metadata in zip(per_oracle_settings, target_metadata, strict=True):
            settings.update(
                target_names=metadata["track_names_resolved"],
                track_indices=metadata["track_indices"],
                target_tracks=metadata["selected_tracks"],
                on_target_prediction_indices=metadata["on_target_prediction_indices"],
            )
    declared = list(declarations or [None] * len(models))
    return {
        "method": method,
        "on_target": names,
        "track_targets": [config.get("track_targets") for config in target_configs],
        "off_target": off_target,
        "objective": _objective_name(objective),
        "resolved_objective": _objective_name(resolved_objective if resolved_objective is not None else objective),
        "oracles": [
            {
                "model_class": type(module).__name__,
                **oracle_contract(module, settings["species"]),
                "weights": _oracle_fingerprint(module),
                "structure": _structure_fingerprint(module),
                "checkpoint": declaration,
                "settings": settings,
            }
            for module, settings, declaration in zip(
                models,
                per_oracle_settings,
                declared + [None] * (len(models) - len(declared)),
                strict=True,
            )
        ],
        "input": _input_context(sequences, initialization, index, content_mask),
    }


def _objective_name(objective: Any) -> Any:
    """Describe the objective that ranked the candidates.

    Unexecuted previews may name a preset; executed records describe the resolved
    objective structure. A live objective is described by
    what it composes: two objectives of different classes, or the same
    class weighting its components differently, decide different candidates, and a
    name that cannot tell them apart merges two experiments into one identity.
    """
    if objective is None or isinstance(objective, str):
        return objective
    from regrex.generating._record import module_structure

    try:
        return module_structure(objective)
    except (AttributeError, TypeError):
        return f"{type(objective).__module__}.{type(objective).__qualname__}"


def _oracle_fingerprint(module: Any) -> str | None:
    """Digest the weights that ran, through the model layer's own hashing."""
    from regrex.models._model_state import state_fingerprint

    try:
        return state_fingerprint(module)
    except (AttributeError, TypeError):  # a module without a state dict cannot be fingerprinted
        return None


def _structure_fingerprint(module: Any) -> str | None:
    """Digest what the oracle computes, so equal weights do not merge two experiments."""
    from regrex.generating._record import structure_fingerprint

    try:
        return structure_fingerprint(module)
    except (AttributeError, TypeError):
        return None


def _input_context(sequences: Any, initialization: Any, index: int, content_mask: Any = None) -> dict[str, Any]:
    """Identify what the run started from, so two designs from different inputs differ.

    A staged run is measured against a reference and started from somewhere else.
    Recording only the reference made two runs that began from different sequences
    — and therefore produced different candidates — share one identity.
    """
    context: dict[str, Any] = {}
    reference = _sequence_identity(sequences, index)
    if reference:
        context.update(reference)
        context["reference"] = reference.get("sequence")
    started = _sequence_identity(initialization, index)
    context["initialization"] = started.get("sequence") if started else context.get("reference")
    if content_mask is None and sequences is not None and hasattr(sequences, "content_mask"):
        content_mask = sequences[index].content_mask[0]
    if content_mask is not None:
        import torch

        mask = torch.as_tensor(content_mask).detach().cpu()
        if mask.dtype != torch.bool or mask.shape != (context.get("input_length"),):
            _fail("The source content mask must be boolean with one entry per reference position.")
        # Half-open ranges preserve the authoritative mask independently of bases.
        edges = torch.diff(torch.cat([torch.tensor([False]), mask, torch.tensor([False])]).int()).nonzero().flatten()
        context["content_ranges"] = edges.reshape(-1, 2).tolist()
    return context


def _sequence_identity(sequences: Any, index: int) -> dict[str, Any]:
    """Digest one starting sequence, from a container or a one-hot batch."""
    if sequences is None:
        return {}
    import hashlib

    import torch

    if isinstance(sequences, torch.Tensor):
        data = sequences.detach().to("cpu").contiguous()
        return {
            "input_length": int(data.shape[-1]),
            "index": index,
            "sequence": hashlib.sha256(data.reshape(-1).view(torch.uint8).numpy()).hexdigest()[:16],
        }
    encoded = sequences.integer_encoded[index].detach().cpu().contiguous()
    names = getattr(sequences, "names", None) or [None] * len(sequences)
    return {
        "input_length": sequences.input_length,
        "index": index,
        "name": names[index],
        "sequence": hashlib.sha256(encoded.numpy().tobytes()).hexdigest()[:16],
    }
