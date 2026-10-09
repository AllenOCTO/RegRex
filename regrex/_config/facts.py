"""Metadata fact schemas for recipe evaluation, projected from existing metadata-only previews.

Facts are plain snapshots: the evaluator never sees a Data, Model, Hydra state or Trainer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, NotRequired, TypedDict

from .hydra import _config_error

OutputGeometry = Literal["scalar", "profile"]


class TargetFacts(TypedDict):
    """One target array of one species. ``kind`` is ``None`` when undeclared."""

    kind: str | None
    output_bins: int
    num_tracks: int
    class_order: NotRequired[list[str]]


class SpeciesFacts(TypedDict):
    """One selected species: its target arrays, ordered track IDs and strandedness (``None``: undeclared).

    A ``sequence_only`` species has no measured targets: ``targets`` is empty and
    ``track_ids`` and ``stranded`` are ``None`` because it has no track axis, which is
    distinct from an empty track selection.
    """

    sequence_only: bool
    targets: dict[str, TargetFacts]
    track_ids: tuple[str, ...] | None
    stranded: bool | None


DataFacts = Mapping[str, SpeciesFacts]
"""Species name to :class:`SpeciesFacts`."""


class ModelFacts(TypedDict):
    """The model's output geometry and architecture.

    ``architectures`` holds the class or factory paths that identify the architecture: a
    declared config ``_target_``, or every class path of a live module (so subclasses
    match their bases); empty when undeclared. ``deferred`` names the unknown facts that
    loading the declared checkpoint would fix.
    """

    output_geometry: OutputGeometry | None
    architectures: tuple[str, ...]
    deferred: frozenset[Literal["output_geometry", "architectures"]]


class AugmentFacts(TypedDict):
    """The augmentations a run selects."""

    reverse_complement: bool
    strand_pairing_verified: bool | None


def class_paths(cls: type) -> tuple[str, ...]:
    """Return the import paths of *cls* and its bases, most specific first, without ``object``."""
    return tuple(f"{base.__module__}.{base.__qualname__}" for base in cls.__mro__ if base is not object)


def data_facts(preview: Mapping[str, Any], track_ids: Mapping[str, Sequence[str]]) -> dict[str, SpeciesFacts]:
    """Project a ``Data.preview()`` mapping and per-species selected track IDs into data facts.

    *track_ids* has an entry for exactly the species with measured targets; a
    sequence-only species has no track axis to select from.
    """
    supervised = {species for species, entry in preview["species"].items() if not entry["sequence_only"]}
    if set(track_ids) != supervised:
        raise _config_error(
            ValueError,
            f"track_ids must cover exactly the species with measured targets {sorted(supervised)}, "
            f"got {sorted(track_ids)}.",
        )
    facts: dict[str, SpeciesFacts] = {}
    for species, entry in preview["species"].items():
        if entry["sequence_only"]:
            facts[species] = {"sequence_only": True, "targets": {}, "track_ids": None, "stranded": None}
            continue
        targets: dict[str, TargetFacts] = {}
        for name, target in entry["target_metadata"].items():
            targets[name] = {
                "kind": target["kind"],
                "output_bins": target["output_bins"],
                "num_tracks": target["num_tracks"],
            }
            if "class_order" in target:
                targets[name]["class_order"] = list(target["class_order"])
        facts[species] = {
            "sequence_only": False,
            "targets": targets,
            "track_ids": tuple(track_ids[species]),
            "stranded": entry["stranded"],
        }
    return facts


def model_facts(preview: Mapping[str, Any], *, module_type: type | None = None) -> ModelFacts:
    """Project a ``Model._preview()`` mapping into model facts.

    *module_type* is the class of the live module, when one exists; it identifies the
    architecture instead of the config. An unresolved value of an unloaded
    checkpoint-backed declaration is fixed by loading (``deferred``); otherwise it is
    undeclared.
    """
    record = preview["values"]["output_geometry"]
    if module_type is not None:
        architectures = class_paths(module_type)
    else:
        model_config = (preview.get("config") or {}).get("model")
        target = model_config.get("_target_") if isinstance(model_config, Mapping) else None
        architectures = (target,) if isinstance(target, str) else ()
    loads_checkpoint = preview.get("checkpoint") is not None and module_type is None
    deferred: set[Literal["output_geometry", "architectures"]] = set()
    if loads_checkpoint and record["source"] == "unresolved":
        deferred.add("output_geometry")
    if loads_checkpoint and not architectures:
        deferred.add("architectures")
    return {
        "output_geometry": None if record["source"] == "unresolved" else record["value"],
        "architectures": architectures,
        "deferred": frozenset(deferred),
    }
