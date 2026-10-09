"""Recipe requirement grammars and a pure compatibility evaluator over plain metadata facts.

Training tasks declare ``task.requires`` with three required sections::

    requires:
      data:                               # on targets[task.target_array], per selected species
        target_kind: [<kind>, ...]        # counts | continuous | binary | categorical
        output_bins: <int> | {min: <int>}
        num_tracks: {min: <int>}
        class_axis: tracks                # class_order equals the selected track IDs, in order
      model:
        output: scalar | profile
      augment:
        reverse_complement: false | {stranded: <bool> | [<bool>, ...]}

Inference recipes declare ``recipe.requires`` with ``data`` (no keys yet: measured targets
are never required) and ``model`` (optional ``target``: accepted architecture class or
factory paths). A key omitted inside a present section is unconstrained; unknown sections,
keys or values are declaration errors.

Evaluation takes the plain facts of :mod:`regrex._config.facts` and returns one
:class:`RuleResult` per in-scope rule. ``UNKNOWN`` carries a structured ``cause`` that
separates a missing declaration (``"undeclared"``) from a fact known only after loading a
checkpoint (``"deferred"``). ``UNKNOWN`` never means compatible. Checks that need values or
weights are execution obligations (:mod:`regrex._config.obligations`), never ``PASS``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .facts import AugmentFacts, DataFacts, ModelFacts, SpeciesFacts
from .hydra import _config_error

Outcome = Literal["PASS", "FAIL", "UNKNOWN"]
UnknownCause = Literal["undeclared", "deferred"]

TARGET_KINDS = ("counts", "continuous", "binary", "categorical")
OUTPUT_GEOMETRIES = ("scalar", "profile")
_TRAINING_SECTIONS = {
    "data": ("target_kind", "output_bins", "num_tracks", "class_axis"),
    "model": ("output",),
    "augment": ("reverse_complement",),
}
_INFERENCE_SECTIONS: dict[str, tuple[str, ...]] = {"data": (), "model": ("target",)}


@dataclass(frozen=True)
class RuleResult:
    """One evaluated rule: its path, outcome, reason and, unless it passed, the fix.

    ``species`` names the species for a per-species data rule. ``cause`` is set only
    for ``UNKNOWN``.
    """

    rule: str
    outcome: Outcome
    reason: str
    fix: str | None = None
    species: str | None = None
    cause: UnknownCause | None = None


def overall(results: Sequence[RuleResult]) -> Outcome:
    """Combine *results*: any ``FAIL`` wins, then any ``UNKNOWN``; otherwise ``PASS``."""
    outcomes = {result.outcome for result in results}
    return "FAIL" if "FAIL" in outcomes else "UNKNOWN" if "UNKNOWN" in outcomes else "PASS"


# ---------------------------------------------------------------------------
# Grammars
# ---------------------------------------------------------------------------
def _invalid(source: str, message: str, error: type[Exception] = ValueError) -> Exception:
    return _config_error(error, f"{source}: {message}")


def _sections(requires: object, sections: Mapping[str, tuple[str, ...]], where: str, source: str) -> None:
    if not isinstance(requires, Mapping):
        raise _invalid(source, f"{where} must be a mapping, got {requires!r}.", TypeError)
    if set(requires) != set(sections):
        raise _invalid(
            source,
            f"{where} must declare exactly the sections {sorted(sections)} (an empty section is unconstrained), "
            f"got {sorted(map(str, requires))}.",
        )
    for section, keys in sections.items():
        value = requires[section]
        if not isinstance(value, Mapping):
            raise _invalid(source, f"{where}.{section} must be a mapping, got {value!r}.", TypeError)
        unknown = sorted(set(map(str, value)) - set(keys))
        if unknown:
            raise _invalid(source, f"{where}.{section} has unknown keys {unknown}; valid keys are {list(keys)}.")


def _positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _bound(value: object, where: str, source: str, *, exact: bool) -> None:
    if exact and _positive_int(value):
        return
    if isinstance(value, Mapping) and set(value) == {"min"} and _positive_int(value["min"]):
        return
    form = "a positive integer or {min: <positive integer>}" if exact else "{min: <positive integer>}"
    raise _invalid(source, f"{where} must be {form}, got {value!r}.")


def validate_training_requires(requires: object, source: str) -> None:
    """Raise a declaration error unless *requires* follows the closed training grammar."""
    _sections(requires, _TRAINING_SECTIONS, "task.requires", source)
    assert isinstance(requires, Mapping)
    data, model, augment = requires["data"], requires["model"], requires["augment"]
    kinds = data.get("target_kind")
    if "target_kind" in data and (
        not isinstance(kinds, list | tuple)
        or not kinds
        or len(set(kinds)) != len(kinds)
        or not set(kinds) <= set(TARGET_KINDS)
    ):
        raise _invalid(
            source, f"task.requires.data.target_kind must be distinct values from {list(TARGET_KINDS)}, got {kinds!r}."
        )
    if "output_bins" in data:
        _bound(data["output_bins"], "task.requires.data.output_bins", source, exact=True)
    if "num_tracks" in data:
        _bound(data["num_tracks"], "task.requires.data.num_tracks", source, exact=False)
    if "class_axis" in data:
        if data["class_axis"] != "tracks":
            raise _invalid(source, f"task.requires.data.class_axis must be 'tracks', got {data['class_axis']!r}.")
        if kinds is None or list(kinds) != ["categorical"]:
            raise _invalid(source, "task.requires.data.class_axis requires target_kind: [categorical].")
    if "output" in model and model["output"] not in OUTPUT_GEOMETRIES:
        raise _invalid(
            source, f"task.requires.model.output must be one of {list(OUTPUT_GEOMETRIES)}, got {model['output']!r}."
        )
    if "reverse_complement" in augment:
        rc = augment["reverse_complement"]
        stranded = rc.get("stranded") if isinstance(rc, Mapping) and set(rc) == {"stranded"} else None
        allowed = stranded if isinstance(stranded, list | tuple) else [stranded]
        if rc is not False and not (allowed and all(isinstance(value, bool) for value in allowed)):
            raise _invalid(
                source,
                "task.requires.augment.reverse_complement must be false or {stranded: <bool> | [<bool>, ...]}, "
                f"got {rc!r}.",
            )


def validate_inference_requires(requires: object, source: str) -> None:
    """Raise a declaration error unless *requires* follows the closed inference grammar."""
    _sections(requires, _INFERENCE_SECTIONS, "recipe.requires", source)
    assert isinstance(requires, Mapping)
    targets = requires["model"].get("target")
    if "target" in requires["model"] and (
        not isinstance(targets, list | tuple) or not targets or not all(isinstance(t, str) and t for t in targets)
    ):
        raise _invalid(
            source, f"recipe.requires.model.target must list architecture class or factory paths, got {targets!r}."
        )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _undeclared_requirements(scope: str) -> RuleResult:
    return RuleResult(
        "requires",
        "UNKNOWN",
        f"the {scope} declares no requirements, so its compatibility is unknown, not unconstrained",
        "declare requires=... on the recipe, or select a preset that declares them",
        cause="undeclared",
    )


def _model_output(rule: str, expected: str, model: ModelFacts) -> RuleResult:
    geometry = model["output_geometry"]
    if geometry is None:
        if "output_geometry" in model["deferred"]:
            return RuleResult(
                rule,
                "UNKNOWN",
                "the model output geometry is fixed by its checkpoint and known after loading",
                "load the checkpoint explicitly with Model.from_checkpoint(...) to inspect it",
                cause="deferred",
            )
        return RuleResult(
            rule,
            "UNKNOWN",
            "the model architecture declares no output geometry (ModelConstraints)",
            "declare ModelConstraints.output_geometry on the architecture class",
            cause="undeclared",
        )
    if geometry != expected:
        return RuleResult(
            rule, "FAIL", f"the task needs a {expected} model, got {geometry}", f"choose a {expected} model"
        )
    return RuleResult(rule, "PASS", f"the model output is {geometry}")


def _data_rules(
    data: Mapping[str, Any], target_array: str, species_facts: SpeciesFacts, species: str
) -> Iterator[RuleResult]:
    def result(
        rule: str, outcome: Outcome, reason: str, fix: str | None = None, cause: UnknownCause | None = None
    ) -> RuleResult:
        return RuleResult(f"requires.data.{rule}", outcome, reason, fix, species, cause)

    targets = species_facts["targets"]
    if target_array not in targets:
        yield RuleResult(
            "task.target_array",
            "FAIL",
            f"target array {target_array!r} is absent; available: {sorted(targets)}",
            "select a species that stores it, or pass target_array=<available array>",
            species,
        )
        return
    entry = targets[target_array]
    kind = entry["kind"]
    backfill = (
        f"declare it with regrex.data.target_storage.publish_target_metadata(store, {species!r}, "
        f"{{{target_array!r}: {{'kind': ...}}}}), or Data.from_arrays(..., target_metadata=...)"
    )
    if "target_kind" in data:
        allowed = list(data["target_kind"])
        if kind is None:
            yield result(
                "target_kind", "UNKNOWN", f"the kind of {target_array!r} is undeclared", backfill, "undeclared"
            )
        elif kind not in allowed:
            yield result(
                "target_kind",
                "FAIL",
                f"{target_array!r} is {kind}; the task needs one of {allowed}",
                "choose a task for this target kind",
            )
        else:
            yield result("target_kind", "PASS", f"{target_array!r} is {kind}")
    if "output_bins" in data:
        bound, bins = data["output_bins"], entry["output_bins"]
        minimum = bound["min"] if isinstance(bound, Mapping) else None
        ok = bins >= minimum if minimum is not None else bins == bound
        expected = f"at least {minimum}" if minimum is not None else f"exactly {bound}"
        yield result(
            "output_bins",
            "PASS" if ok else "FAIL",
            f"{target_array!r} has {bins} output bins; the task needs {expected}",
            None if ok else "choose a task for this target geometry",
        )
    if "num_tracks" in data:
        minimum, count = data["num_tracks"]["min"], entry["num_tracks"]
        ok = count >= minimum
        yield result(
            "num_tracks",
            "PASS" if ok else "FAIL",
            f"{count} tracks are selected; the task needs at least {minimum}",
            None if ok else "select more tracks",
        )
    if "class_axis" in data and kind in (None, "categorical"):
        order, track_ids = entry.get("class_order"), species_facts["track_ids"]
        assert track_ids is not None, "a species with a target array has a track axis"
        if order is None:
            yield result(
                "class_axis", "UNKNOWN", f"the class_order of {target_array!r} is undeclared", backfill, "undeclared"
            )
        elif list(order) != list(track_ids):
            yield result(
                "class_axis",
                "FAIL",
                f"class_order {list(order)} differs from the selected track IDs {list(track_ids)}",
                "select every class track, in class_order",
            )
        else:
            yield result("class_axis", "PASS", "class_order equals the selected track IDs")


def _augment_rules(
    rc: object, augment: AugmentFacts, species_facts: SpeciesFacts, species: str
) -> Iterator[RuleResult]:
    rule = "requires.augment.reverse_complement"
    if not augment["reverse_complement"]:
        return
    if rc is False:
        yield RuleResult(
            rule,
            "FAIL",
            "the task forbids reverse-complement augmentation",
            "remove reverse-complement augmentation",
            species,
        )
        return
    assert isinstance(rc, Mapping)
    stranded_values = rc["stranded"] if isinstance(rc["stranded"], list | tuple) else [rc["stranded"]]
    stranded = species_facts["stranded"]
    if stranded is None:
        yield RuleResult(
            rule,
            "UNKNOWN",
            "strandedness is undeclared",
            "register a tracks variable with role 'strand'",
            species,
            "undeclared",
        )
    elif stranded not in stranded_values:
        state = "stranded" if stranded else "unstranded"
        yield RuleResult(
            rule,
            "FAIL",
            f"reverse complement is not allowed on {state} tracks",
            "remove reverse-complement augmentation",
            species,
        )
    elif stranded and augment["strand_pairing_verified"] is not True:
        verified = augment["strand_pairing_verified"]
        if verified is False:
            yield RuleResult(
                rule,
                "FAIL",
                "stranded tracks do not pair under reverse complement",
                "fix the strand pairing of the tracks",
                species,
            )
        else:
            yield RuleResult(
                rule,
                "UNKNOWN",
                "stranded reverse complement needs a verified strand pairing",
                "verify strand pairing before enabling reverse complement",
                species,
                "deferred",
            )
    else:
        yield RuleResult(rule, "PASS", "reverse complement is allowed for this strandedness", species=species)


def evaluate_training(
    requires: Mapping[str, Any] | None,
    *,
    target_array: str | None,
    data: DataFacts | None = None,
    model: ModelFacts | None = None,
    augment: AugmentFacts | None = None,
) -> tuple[RuleResult, ...]:
    """Evaluate a validated training ``requires`` against the supplied fact sides only.

    Data rules run per species, model rules once and augmentation rules (which need
    data facts) per species. A sequence-only species fails once, because supervised
    training needs measured targets; its other data and augmentation rules do not apply.
    Cross-object Model↔Data binding is not a task rule.
    """
    if augment is not None and data is None:
        raise _config_error(TypeError, "Augmentation rules need data facts for strandedness.")
    if requires is None:
        return (_undeclared_requirements("task"),)
    results: list[RuleResult] = []
    if data is not None:
        if target_array is None:
            results.append(
                RuleResult(
                    "task.target_array",
                    "UNKNOWN",
                    "the task selects no target array",
                    "declare target_array=<array name>",
                    cause="undeclared",
                )
            )
        for species, facts in data.items():
            if facts["sequence_only"]:
                results.append(
                    RuleResult(
                        "task.target_array",
                        "FAIL",
                        "the species is sequence-only: training needs measured targets, and it has no "
                        "target arrays or tracks",
                        "train on Data that stores measured targets for this species; sequence-only Data "
                        "suits inference recipes",
                        species,
                    )
                )
                continue
            if target_array is not None:
                results.extend(_data_rules(requires["data"], target_array, facts, species))
            if augment is not None and "reverse_complement" in requires["augment"]:
                results.extend(_augment_rules(requires["augment"]["reverse_complement"], augment, facts, species))
    if model is not None and "output" in requires["model"]:
        results.append(_model_output("requires.model.output", requires["model"]["output"], model))
    return tuple(results)


def evaluate_inference(
    requires: Mapping[str, Any] | None,
    *,
    data: DataFacts | None = None,
    model: ModelFacts | None = None,
) -> tuple[RuleResult, ...]:
    """Evaluate a validated inference ``recipe.requires``; measured targets are never needed."""
    if requires is None:
        return (_undeclared_requirements("inference recipe"),)
    results: list[RuleResult] = []
    if model is not None and "target" in requires["model"]:
        accepted, architectures = list(requires["model"]["target"]), model["architectures"]
        rule = "recipe.requires.model.target"
        if not architectures:
            cause: UnknownCause = "deferred" if "architectures" in model["deferred"] else "undeclared"
            results.append(
                RuleResult(
                    rule,
                    "UNKNOWN",
                    "the model declares no architecture",
                    "declare the model by a config with a model _target_, or load it",
                    cause=cause,
                )
            )
        elif not set(architectures) & set(accepted):
            results.append(
                RuleResult(
                    rule,
                    "FAIL",
                    f"the recipe needs one of the architectures {accepted}, got {architectures[0]}",
                    "choose a supported architecture",
                )
            )
        else:
            results.append(RuleResult(rule, "PASS", f"the model architecture is {architectures[0]}"))
    return tuple(results)


# ---------------------------------------------------------------------------
# Inference recipe contract
# ---------------------------------------------------------------------------
INFERENCE_FAMILY = "inference"
INFERENCE_OUTPUTS = ("predictions", "embeddings")
# D41: the backbone representation immediately before the output head, pooled once over
# the biological content positions marked by the content mask.
EMBEDDING_REPRESENTATIONS = ("pre_head",)
EMBEDDING_POOLINGS = ("mean",)
_RECIPE_KEYS = {
    "predictions": {"family", "output", "requires"},
    "embeddings": {"family", "output", "requires", "representation", "pooling"},
}


def validate_inference_recipe(recipe: object, options: Mapping[str, Any], source: str) -> None:
    """Raise unless the ``recipe`` capability metadata and the recipe *options* form a supported contract.

    ``predictions`` declares no representation or pooling. ``embeddings`` declares the
    ``pre_head`` representation, its supported ``pooling`` values, and *options* select one.
    """
    if not isinstance(recipe, Mapping) or recipe.get("family") != INFERENCE_FAMILY:
        raise _invalid(source, f"recipe must declare family: {INFERENCE_FAMILY}, got {recipe!r}.", TypeError)
    output = recipe.get("output")
    if output not in INFERENCE_OUTPUTS:
        raise _invalid(source, f"recipe.output must be one of {list(INFERENCE_OUTPUTS)}, got {output!r}.")
    keys = _RECIPE_KEYS[output]
    if set(recipe) != keys:
        raise _invalid(source, f"a {output} recipe declares exactly {sorted(keys)}, got {sorted(map(str, recipe))}.")
    validate_inference_requires(recipe["requires"], source)
    if output == "predictions":
        if "pooling" in options:
            raise _invalid(source, "a predictions recipe has no pooling option.", TypeError)
        return
    if recipe["representation"] not in EMBEDDING_REPRESENTATIONS:
        raise _invalid(
            source,
            f"recipe.representation must be one of {list(EMBEDDING_REPRESENTATIONS)}, got {recipe['representation']!r}.",
        )
    supported = recipe["pooling"]
    if not isinstance(supported, list | tuple) or not supported or not set(supported) <= set(EMBEDDING_POOLINGS):
        raise _invalid(source, f"recipe.pooling must list values from {list(EMBEDDING_POOLINGS)}, got {supported!r}.")
    if "target" not in recipe["requires"]["model"]:
        raise _invalid(source, "an embeddings recipe must name its architecture in recipe.requires.model.target.")
    pooling = options.get("pooling")
    if pooling not in supported:
        raise _invalid(
            source,
            f"unsupported pooling {pooling!r}; this recipe supports {list(supported)} over the content-mask "
            "positions of its representation.",
        )
