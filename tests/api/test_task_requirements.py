"""Requirement grammars and the pure evaluator over synthetic metadata facts (T20 §7 matrix)."""

from __future__ import annotations

import copy
import logging
from typing import Any

import pytest
import torch

from regrex import Task
from regrex._config.facts import data_facts, model_facts
from regrex._config.obligations import Obligation
from regrex._config.requirements import (
    evaluate_inference,
    evaluate_training,
    overall,
    validate_training_requires,
)
from regrex.losses import PoissonMultinomial
from regrex.models.dilated_cnn import DilatedCNN

DILATED_CNN = "regrex.models.dilated_cnn.create_dilated_cnn"

TASKS = (
    "peak_regression",
    "peak_regression_poisson",
    "profile_regression",
    "profile_regression_multinomial",
    "mpra_regression",
    "sequence_classification",
)
CLASSES = ("low", "mid", "high")


def _species(
    kind: str | None = "continuous",
    bins: int = 1,
    track_ids: tuple[str, ...] = tuple(f"t{i}" for i in range(60)),
    *,
    stranded: bool | None = False,
    class_order: tuple[str, ...] | None = None,
    array: str = "target",
) -> dict[str, Any]:
    entry: dict[str, Any] = {"kind": kind, "output_bins": bins, "num_tracks": len(track_ids)}
    if class_order is not None:
        entry["class_order"] = list(class_order)
    return {"sequence_only": False, "targets": {array: entry}, "track_ids": track_ids, "stranded": stranded}


def _model(geometry: str | None, *, deferred: bool = False) -> dict[str, Any]:
    return {
        "output_geometry": geometry,
        "architectures": (DILATED_CNN,),
        "deferred": frozenset({"output_geometry"} if deferred else ()),
    }


HUMAN = _species()
CATEGORICAL = _species("categorical", track_ids=CLASSES, class_order=CLASSES)
COUNTS_PROFILE = _species("counts", 896, ("plus", "minus"))
SCALAR_RECORD = {"value": "scalar", "source": "module", "reason": None}
RC = {"reverse_complement": True, "strand_pairing_verified": None}

# (data facts per species, model facts, augment facts, outcomes for TASKS in order)
MATRIX = {
    "A1": ({"human": HUMAN}, _model("scalar"), None, "PPFFPF"),
    "A2": ({"marmoset": _species(track_ids=tuple(f"m{i}" for i in range(55)))}, _model("scalar"), None, "PPFFPF"),
    "A3": ({"human": CATEGORICAL}, _model("scalar"), None, "FFFFFP"),
    "A4": (
        {"human": _species("categorical", track_ids=CLASSES, class_order=("high", "low", "mid"))},
        _model("scalar"),
        None,
        "FFFFFF",
    ),
    "A5": (
        {"human": _species("categorical", track_ids=("low", "high"), class_order=CLASSES)},
        _model("scalar"),
        None,
        "FFFFFF",
    ),
    "A6": (
        {"human": _species("categorical", track_ids=("label",), class_order=("a", "b"))},
        _model("scalar"),
        None,
        "FFFFFF",
    ),
    "A7": ({"human": _species("categorical", 2, CLASSES, class_order=CLASSES)}, _model("profile"), None, "FFFFFF"),
    "A8": ({"human": COUNTS_PROFILE}, _model("profile"), None, "FFPPFF"),
    "A9": ({"human": _species("counts")}, _model("scalar"), None, "PPFFFF"),
    "A10": ({"human": _species(bins=2)}, _model("profile"), None, "FFPPFF"),
    "A11": ({"human": HUMAN}, _model("profile"), None, "FFFFFF"),
    "A12": ({"human": _species(None, track_ids=CLASSES)}, _model("scalar"), None, "UUFFUU"),
    "A13": (
        {"human": _species("categorical", track_ids=CLASSES, class_order=CLASSES, array="target__class")},
        _model("scalar"),
        None,
        "FFFFFF",
    ),
    "A14": ({"human": HUMAN}, _model(None), None, "UUFFUF"),
    "A16": ({"human": _species(stranded=None)}, _model("scalar"), RC, "UUFFFF"),
    "A17": ({"human": {**COUNTS_PROFILE, "stranded": True}}, _model("profile"), RC, "FFUUFF"),
    "A18": ({"human": HUMAN}, _model("scalar"), RC, "PPFFFF"),
    "A21": ({"human": HUMAN, "marmoset": _species(None)}, _model("scalar"), None, "UUFFUF"),
}
OUTCOME = {"P": "PASS", "F": "FAIL", "U": "UNKNOWN"}


@pytest.fixture(scope="module")
def bundled() -> dict[str, dict[str, Any]]:
    """Each bundled task's requires, composed from its preset rather than restated here."""
    return {name: dict(Task(name).requires) for name in TASKS}


@pytest.mark.parametrize("case", MATRIX)
def test_acceptance_matrix(case: str, bundled: dict[str, dict[str, Any]]) -> None:
    data, model, augment, expected = MATRIX[case]
    actual = "".join(
        overall(evaluate_training(bundled[name], target_array="target", data=data, model=model, augment=augment))[0]
        for name in TASKS
    )
    assert actual == expected


def test_has_target_mask_is_never_a_discovery_fact(bundled: dict[str, dict[str, Any]]) -> None:
    """A19/A20/A23: a declared target mask capability does not change any outcome."""
    for facts in (HUMAN, COUNTS_PROFILE, CATEGORICAL):
        masked = {**facts, "has_target_mask": True}
        for name in TASKS:
            plain = evaluate_training(bundled[name], target_array="target", data={"s": facts})
            assert evaluate_training(bundled[name], target_array="target", data={"s": masked}) == plain


def test_reasons_name_the_mismatch(bundled: dict[str, dict[str, Any]]) -> None:
    def failures(name: str, data: dict[str, Any], model: dict[str, Any] | None = None) -> dict[str, str]:
        results = evaluate_training(bundled[name], target_array="target", data=data, model=model)
        return {result.rule: result.reason for result in results if result.outcome == "FAIL"}

    order = failures("sequence_classification", MATRIX["A4"][0])
    assert order.keys() == {"requires.data.class_axis"}
    assert "['high', 'low', 'mid']" in order["requires.data.class_axis"]
    assert "['low', 'mid', 'high']" in order["requires.data.class_axis"]
    assert failures("sequence_classification", MATRIX["A6"][0]).keys() == {
        "requires.data.num_tracks",
        "requires.data.class_axis",
    }
    assert failures("sequence_classification", {"human": HUMAN}).keys() == {"requires.data.target_kind"}
    assert failures("profile_regression", {"human": HUMAN}, _model("scalar")).keys() == {
        "requires.data.output_bins",
        "requires.model.output",
    }
    absent = failures("peak_regression", MATRIX["A13"][0])
    assert absent.keys() == {"task.target_array"}
    assert "available: ['target__class']" in absent["task.target_array"]


def test_unknown_causes_are_structured_not_parsed(bundled: dict[str, dict[str, Any]]) -> None:
    peak = bundled["peak_regression"]
    [kind] = [
        r for r in evaluate_training(peak, target_array="target", data={"h": _species(None)}) if r.rule.endswith("kind")
    ]
    assert (kind.outcome, kind.cause, kind.species) == ("UNKNOWN", "undeclared", "h")
    assert "publish_target_metadata" in (kind.fix or "")

    [undeclared] = evaluate_training(peak, target_array="target", model=_model(None))
    [deferred] = evaluate_training(peak, target_array="target", model=_model(None, deferred=True))
    assert (undeclared.cause, deferred.cause) == ("undeclared", "deferred")

    [pairing] = [
        r
        for r in evaluate_training(
            bundled["profile_regression"],
            target_array="target",
            data={"h": {**COUNTS_PROFILE, "stranded": True}},
            augment=RC,
        )
        if r.rule.startswith("requires.augment")
    ]
    assert (pairing.outcome, pairing.cause) == ("UNKNOWN", "deferred")
    verified = {"reverse_complement": True, "strand_pairing_verified": True}
    results = evaluate_training(
        bundled["profile_regression"],
        target_array="target",
        data={"h": {**COUNTS_PROFILE, "stranded": True}},
        augment=verified,
    )
    assert overall(results) == "PASS"

    [missing] = evaluate_training(None, target_array="target", data={"h": HUMAN}, model=_model("scalar"))
    assert (missing.rule, missing.outcome, missing.cause) == ("requires", "UNKNOWN", "undeclared")


def test_known_failure_outranks_unknown_and_unknown_is_never_compatible(bundled: dict[str, dict[str, Any]]) -> None:
    results = evaluate_training(
        bundled["profile_regression"], target_array="target", data={"h": _species(None)}, model=_model(None)
    )
    assert {r.outcome for r in results} == {"FAIL", "UNKNOWN"}
    assert overall(results) == "FAIL"
    assert overall(
        evaluate_training(bundled["peak_regression"], target_array="target", data={"h": _species(None)})
    ) == ("UNKNOWN")
    assert overall(()) == "PASS"


def test_queries_check_only_their_supplied_sides(bundled: dict[str, dict[str, Any]]) -> None:
    peak = bundled["peak_regression"]
    assert {r.rule for r in evaluate_training(peak, target_array="target", model=_model("profile"))} == {
        "requires.model.output"
    }
    data_only = evaluate_training(peak, target_array="target", data={"h": HUMAN})
    assert {r.rule for r in data_only} == {"requires.data.target_kind", "requires.data.output_bins"}
    assert evaluate_training(peak, target_array="target") == ()
    with pytest.raises(TypeError, match="need data facts"):
        evaluate_training(peak, target_array="target", augment=RC)


VALID = {"data": {}, "model": {}, "augment": {}}


@pytest.mark.parametrize(
    ("requires", "error", "match"),
    [
        (
            {"data": {"target_knd": ["counts"]}, "model": {}, "augment": {}},
            ValueError,
            "unknown keys \\['target_knd'\\]",
        ),
        ({**VALID, "data": {"output_bins": 0}}, ValueError, "output_bins must be a positive integer"),
        ({**VALID, "data": {"output_bins": True}}, ValueError, "output_bins must be"),
        ({**VALID, "data": {"output_bins": {"min": 0}}}, ValueError, "output_bins must be"),
        ({**VALID, "data": {"num_tracks": 2}}, ValueError, "num_tracks must be \\{min"),
        ({**VALID, "data": {"target_kind": ["bogus"]}}, ValueError, "target_kind must be distinct values"),
        ({**VALID, "data": {"target_kind": []}}, ValueError, "target_kind must be distinct values"),
        ({**VALID, "data": {"target_kind": ["counts"], "class_axis": "tracks"}}, ValueError, "class_axis requires"),
        ({**VALID, "data": {"target_kind": ["categorical"], "class_axis": "rows"}}, ValueError, "must be 'tracks'"),
        ({**VALID, "extra": {}}, ValueError, "exactly the sections"),
        ({"data": {}, "model": {}}, ValueError, "exactly the sections"),
        ({**VALID, "model": {"output": "vector"}}, ValueError, "output must be one of"),
        ({**VALID, "model": []}, TypeError, "model must be a mapping"),
        ({**VALID, "augment": {"reverse_complement": True}}, ValueError, "reverse_complement must be false"),
        ({**VALID, "augment": {"reverse_complement": {"stranded": []}}}, ValueError, "reverse_complement must be"),
        ({**VALID, "augment": {"reverse_complement": {}}}, ValueError, "reverse_complement must be"),
        ({**VALID, "augment": {"reverse_complement": {"stranded": "yes"}}}, ValueError, "reverse_complement must be"),
    ],
)
def test_training_grammar_is_closed(
    requires: dict[str, Any], error: type[Exception], match: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A22 plus the remaining forms of the closed grammar, at the validator and at declaration."""
    with caplog.at_level(logging.ERROR), pytest.raises(error, match=match) as raised:
        validate_training_requires(requires, "probe")
    assert str(raised.value) in caplog.messages
    with pytest.raises(error, match=match):
        Task("peak_regression", requires=requires)


def test_accepted_forms_validate(bundled: dict[str, dict[str, Any]]) -> None:
    for requires in (*bundled.values(), VALID, {**VALID, "augment": {"reverse_complement": {"stranded": [True]}}}):
        validate_training_requires(copy.deepcopy(requires), "probe")


def test_execution_obligations_stay_identifiable() -> None:
    def checks(name: str, **params: object) -> set[str]:
        return {obligation.check for obligation in Task(name, **params)._obligations()}

    poisson = {"targets.finite_nonnegative", "predictions.nonnegative", "targets.integer_counts"}
    for name in ("peak_regression_poisson", "profile_regression", "profile_regression_multinomial"):
        assert checks(name) == poisson
    assert checks("peak_regression") == {"targets.integer_counts"}
    assert checks("mpra_regression") == set()
    assert checks("sequence_classification") == {
        "targets.one_hot",
        "targets.class_order_labels",
        "target_mask.valid_scalar_bins",
    }
    # Obligations follow the configured loss, not the preset name.
    assert checks("peak_regression", loss="poisson") == poisson
    assert checks("peak_regression", loss=torch.nn.PoissonNLLLoss()) == poisson - {"predictions.nonnegative"}
    assert checks("peak_regression", loss=torch.nn.PoissonNLLLoss(log_input=False)) == poisson
    assert checks("peak_regression", loss=PoissonMultinomial()) == poisson
    assert all(isinstance(o, Obligation) and o.reason for o in Task("profile_regression")._obligations())


@pytest.mark.parametrize("log_input", [None, True, False])
@pytest.mark.parametrize("source", ["borrowed", "torch.nn.PoissonNLLLoss", "torch.nn.modules.loss.PoissonNLLLoss"])
def test_poisson_prediction_obligations_follow_input_space(source: str, log_input: bool | None) -> None:
    params = {} if log_input is None else {"log_input": log_input}
    loss = torch.nn.PoissonNLLLoss(**params)
    task = (
        Task("peak_regression_poisson", loss=loss)
        if source == "borrowed"
        else Task(loss={"_target_": source, **params}, metrics="scalar_regression")
    )

    checks = {obligation.check for obligation in task._obligations()}

    assert "targets.finite_nonnegative" in checks
    assert ("predictions.nonnegative" in checks) is (log_input is False)
    negative_prediction_loss = loss(torch.tensor([-1.0]), torch.tensor([1.0]))
    assert torch.isfinite(negative_prediction_loss).item() is (log_input is not False)


def test_borrowed_loss_subclasses_keep_their_base_obligations() -> None:
    class LabPoisson(torch.nn.PoissonNLLLoss):
        pass

    class LabMultinomial(PoissonMultinomial):
        pass

    def checks(loss: torch.nn.Module) -> set[str]:
        return {obligation.check for obligation in Task("peak_regression_poisson", loss=loss)._obligations()}

    assert checks(LabPoisson()) == {"targets.finite_nonnegative", "targets.integer_counts"}
    assert checks(LabPoisson(log_input=False)) == {
        "targets.finite_nonnegative",
        "predictions.nonnegative",
        "targets.integer_counts",
    }
    assert checks(LabMultinomial()) == checks(PoissonMultinomial())
    assert "predictions.nonnegative" in checks(LabMultinomial())


def test_unknown_poisson_input_space_keeps_the_prediction_check() -> None:
    """Only a log_input known to be exactly True drops the non-negative prediction check."""
    task = Task(loss={"_target_": "torch.nn.PoissonNLLLoss", "log_input": "${missing}"}, metrics="scalar_regression")
    assert "predictions.nonnegative" in {obligation.check for obligation in task._obligations()}


def test_one_hot_obligation_excludes_soft_label_distributions() -> None:
    soft_labels = torch.tensor([[0.5, 0.5, 0.0]])
    assert torch.all(soft_labels >= 0) and torch.all(soft_labels.sum(dim=-1) == 1)
    assert not torch.all((soft_labels == 0) | (soft_labels == 1))

    obligation = next(
        check for check in Task("sequence_classification")._obligations() if check.check == "targets.one_hot"
    )

    assert obligation == Obligation(
        "targets.one_hot",
        "requires.data.class_axis",
        "each target row contains only 0 or 1 and exactly one entry equals 1",
    )


def test_inference_rules_never_require_measured_targets() -> None:
    requires = {"data": {}, "model": {"target": [DILATED_CNN, "regrex.models.dilated_cnn.DilatedCNN"]}}
    sequence_only = {"h": {"sequence_only": True, "targets": {}, "track_ids": None, "stranded": None}}
    assert evaluate_inference({"data": {}, "model": {}}, data=sequence_only, model=_model(None)) == ()
    [rule] = evaluate_inference(requires, data=sequence_only, model=_model("scalar"))
    assert (rule.rule, rule.outcome) == ("recipe.requires.model.target", "PASS")
    other = {**_model("profile"), "architectures": ("regrex.models.enformer.create_enformer",)}
    assert overall(evaluate_inference(requires, model=other)) == "FAIL"
    unknown = {**_model("scalar"), "architectures": ()}
    assert [r.cause for r in evaluate_inference(requires, model=unknown)] == ["undeclared"]
    deferred = {**unknown, "deferred": frozenset({"architectures"})}
    assert [r.cause for r in evaluate_inference(requires, model=deferred)] == ["deferred"]

    # A live module matches through its class paths, so a DilatedCNN subclass passes.
    class LabDilatedCNN(DilatedCNN):
        pass

    live_preview = {"config": None, "checkpoint": None, "values": {"output_geometry": SCALAR_RECORD}}
    live = model_facts(live_preview, module_type=LabDilatedCNN)
    assert "regrex.models.dilated_cnn.DilatedCNN" in live["architectures"]
    assert overall(evaluate_inference(requires, model=live)) == "PASS"
    # The training evaluator fails the same target-free facts once, as sequence-only, even with
    # augmentation and no target array, and does not report strand as undeclared.
    for target_array in ("target", None):
        results = evaluate_training(
            Task("profile_regression").requires, target_array=target_array, data=sequence_only, augment=RC
        )
        failed = [(r.rule, r.species) for r in results if r.outcome == "FAIL"]
        assert failed == [("task.target_array", "h")]
        assert "sequence-only" in next(r.reason for r in results if r.outcome == "FAIL")
        assert not any(r.rule.startswith("requires.augment") for r in results)


def test_fact_projection_from_previews() -> None:
    preview = {
        "source": "store",
        "path": "x.zarr",
        "species": {
            "human": {
                "num_sequences": 3,
                "num_tracks": 2,
                "input_length": 8,
                "target_metadata": {
                    "target": {"kind": "counts", "output_bins": 4, "num_tracks": 2, "processing": {"x": 1}},
                    "target__class": {
                        "kind": "categorical",
                        "output_bins": 1,
                        "num_tracks": 2,
                        "class_order": ("a", "b"),
                    },
                },
                "split_options": (),
                "stranded": None,
                "has_target_mask": False,
                "undeclared": ("stranded",),
                "sequence_only": False,
            },
            "mouse": {"sequence_only": True, "num_tracks": None, "target_metadata": {}, "stranded": None},
        },
    }
    # Only the fact schema is projected; other descriptor keys such as processing are dropped.
    # A sequence-only species has no track axis, which differs from an empty selection.
    assert data_facts(preview, {"human": ["a", "b"]}) == {
        "mouse": {"sequence_only": True, "targets": {}, "track_ids": None, "stranded": None},
        "human": {
            "sequence_only": False,
            "targets": {
                "target": {"kind": "counts", "output_bins": 4, "num_tracks": 2},
                "target__class": {"kind": "categorical", "output_bins": 1, "num_tracks": 2, "class_order": ["a", "b"]},
            },
            "track_ids": ("a", "b"),
            "stranded": None,
        },
    }
    for track_ids in ({}, {"human": ["a"], "mouse": []}):
        with pytest.raises(ValueError, match=r"track_ids must cover exactly .*\['human'\]"):
            data_facts(preview, track_ids)
    unresolved = {"value": None, "source": "unresolved", "reason": "prose is never parsed"}
    model_preview = {
        "config": {"model": {}},
        "checkpoint": {"kind": "unprobed"},
        "values": {"output_geometry": unresolved},
    }
    assert model_facts(model_preview) == {
        "output_geometry": None,
        "architectures": (),
        "deferred": frozenset({"output_geometry", "architectures"}),
    }
    configured = {
        "config": {"model": {"_target_": "pkg.Net"}},
        "checkpoint": None,
        "values": {"output_geometry": {"value": "profile", "source": "constraints", "reason": None}},
    }
    assert model_facts(configured) == {
        "output_geometry": "profile",
        "architectures": ("pkg.Net",),
        "deferred": frozenset(),
    }
