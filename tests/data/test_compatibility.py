"""Operation-aware model/data compatibility checks.

Covers the policy differences between operations (scratch training derives its head,
resume/evaluation require exact ordered tracks, fine-tuning may replace the head),
geometry and central-crop semantics, explicit track mapping, and the unknown/legacy
paths that must warn rather than guess.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from regrex.data.compatibility import (
    CompatibilityIssue,
    Operation,
    Severity,
    check_compatibility,
    raise_for_issues,
    render_issues,
)
from regrex.data.target_view import TargetGeometry, TargetView

_INPUT_LENGTH = 128
_BIN_SIZE = 32
_OUTPUT_BINS = 2


@dataclass
class FakeModel:
    """Minimal stand-in exposing the BaseModel geometry properties the checker reads."""

    target_names: list[str] | dict[str, list[str]]
    input_length: int = _INPUT_LENGTH
    bin_size: int = _BIN_SIZE
    output_bins: int = _OUTPUT_BINS


def _view(
    species: str = "human",
    track_names: tuple[str, ...] = ("t0", "t1"),
    *,
    stored_target_bins: int = _OUTPUT_BINS,
    bin_size: int | None = _BIN_SIZE,
    input_length: int = _INPUT_LENGTH,
    authoritative: bool = True,
    effective_space: str | None = "coverage",
) -> TargetView:
    return TargetView(
        species=species,
        target_array="target",
        track_names=track_names,
        geometry=TargetGeometry(
            input_length=input_length,
            stored_target_bins=stored_target_bins,
            num_tracks=len(track_names),
            bin_size=bin_size,
        ),
        track_names_authoritative=authoritative,
        stored_space=effective_space,
        effective_space=effective_space,
    )


def _check(**kwargs) -> tuple[CompatibilityIssue, ...]:
    """``check_compatibility`` without the trained-view warning these cases do not exercise.

    Trained-view identity has its own suite (``test_trained_view_compatibility``); here the
    checkpoint's views are simply unknown, which always adds one warning.
    """
    issues = check_compatibility(**kwargs)
    return tuple(issue for issue in issues if issue.code != "trained_view_unknown")


def _codes(issues: tuple[CompatibilityIssue, ...]) -> set[str]:
    return {issue.code for issue in issues}


class TestOperationPolicy:
    def test_scratch_training_accepts_a_head_derived_from_the_data(self) -> None:
        """A derived head carries the data's own names, so nothing is required of it."""
        issues = _check(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view()},
            operation=Operation.TRAIN_SCRATCH,
        )
        assert issues == ()

    def test_scratch_training_rejects_explicitly_configured_name_mismatch(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["a", "b"]),
            views={"human": _view()},
            operation=Operation.TRAIN_SCRATCH,
        )
        issue = next(issue for issue in issues if issue.code == "track_names_mismatch")
        assert issue.severity is Severity.ERROR
        assert "model.target_names" in issue.fix

    def test_scratch_training_ordered_name_drift_is_rejected(self) -> None:
        """Same names in another order would mislabel every track."""
        issues = _check(
            model=FakeModel(target_names=["t1", "t0"]),
            views={"human": _view()},
            operation=Operation.TRAIN_SCRATCH,
        )
        assert _codes(issues) == {"track_names_mismatch"}

    def test_scratch_training_rejects_head_width_mismatch(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["a"]),
            views={"human": _view()},
            operation=Operation.TRAIN_SCRATCH,
        )
        assert "track_count_mismatch" in _codes(issues)

    @pytest.mark.parametrize("operation", [Operation.RESUME, Operation.EVALUATE])
    def test_existing_head_requires_exact_track_order(self, operation: Operation) -> None:
        issues = _check(
            model=FakeModel(target_names=["t1", "t0"]),
            views={"human": _view()},
            operation=operation,
        )
        mismatch = next(issue for issue in issues if issue.code == "track_order_mismatch")
        assert mismatch.severity is Severity.ERROR
        assert mismatch.fix

    def test_matching_head_produces_no_issues(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view()},
            operation=Operation.EVALUATE,
        )
        assert issues == ()

    def test_finetuning_with_replacement_head_adapts_tracks(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["pre0", "pre1", "pre2"]),
            views={"human": _view()},
            operation=Operation.FINETUNE,
            replaces_head=True,
        )
        assert _codes(issues) == {"track_identity_adapted"}
        assert all(issue.severity is Severity.WARNING for issue in issues)

    def test_finetuning_without_replacement_keeps_track_identity(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["t1", "t0"]),
            views={"human": _view()},
            operation=Operation.FINETUNE,
        )
        assert "track_order_mismatch" in _codes(issues)

    def test_inference_track_mismatch_is_a_warning(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["t1", "t0"]),
            views={"human": _view()},
            operation=Operation.INFER,
        )
        assert [issue.severity for issue in issues] == [Severity.WARNING]


class TestGeometry:
    def test_input_length_mismatch_is_an_error(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["t0", "t1"], input_length=64),
            views={"human": _view()},
            operation=Operation.EVALUATE,
        )
        issue = next(issue for issue in issues if issue.code == "input_length_mismatch")
        assert issue.severity is Severity.ERROR
        assert issue.expected == "64 bp" and issue.actual == f"{_INPUT_LENGTH} bp"

    def test_bin_size_mismatch_is_an_error_when_both_known(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["t0", "t1"], bin_size=16),
            views={"human": _view()},
            operation=Operation.EVALUATE,
        )
        assert "bin_size_mismatch" in _codes(issues)

    def test_unknown_bin_size_only_warns(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(bin_size=None)},
            operation=Operation.EVALUATE,
        )
        assert _codes(issues) == {"bin_size_unknown"}
        assert all(issue.severity is Severity.WARNING for issue in issues)

    def test_wider_stored_targets_are_a_valid_central_crop(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(stored_target_bins=_OUTPUT_BINS + 4)},
            operation=Operation.EVALUATE,
        )
        assert issues == ()

    def test_odd_crop_surplus_warns(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(stored_target_bins=_OUTPUT_BINS + 1)},
            operation=Operation.EVALUATE,
        )
        assert _codes(issues) == {"target_crop_off_center"}

    def test_insufficient_stored_bins_is_an_error(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["t0", "t1"], output_bins=8),
            views={"human": _view()},
            operation=Operation.EVALUATE,
        )
        issue = next(issue for issue in issues if issue.code == "target_bins_insufficient")
        assert issue.severity is Severity.ERROR


class TestTrackMapping:
    def test_explicit_subset_mapping_is_accepted(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["t1"]),
            views={"human": _view(track_names=("t0", "t1", "t2"))},
            operation=Operation.EVALUATE,
            track_mapping={"human": ["t1"]},
        )
        assert issues == ()

    def test_mapping_naming_absent_tracks_is_an_error(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["tX"]),
            views={"human": _view(track_names=("t0", "t1", "t2"))},
            operation=Operation.EVALUATE,
            track_mapping={"human": ["tX"]},
        )
        assert _codes(issues) == {"track_mapping_unresolved"}


class TestUnknownProvenance:
    def test_missing_view_warns_without_rejecting(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["t0"]),
            views=None,
            operation=Operation.EVALUATE,
        )
        assert _codes(issues) == {"target_view_unavailable"}
        assert issues[0].severity is Severity.WARNING

    def test_unlabelled_tracks_cannot_refute_track_order(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["a", "b"]),
            views={"human": _view(track_names=("celltype_0", "celltype_1"), authoritative=False)},
            operation=Operation.EVALUATE,
        )
        assert _codes(issues) == {"track_names_unknown"}
        assert issues[0].severity is Severity.WARNING

    def test_unknown_target_space_warns(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(effective_space=None)},
            operation=Operation.EVALUATE,
        )
        assert _codes(issues) == {"target_space_unknown"}


class TestRouting:
    def test_missing_species_head_is_an_error(self) -> None:
        issues = _check(
            model=FakeModel(target_names={"human": ["t0", "t1"]}),
            views={"human": _view(), "mouse": _view(species="mouse")},
            operation=Operation.EVALUATE,
        )
        assert "species_head_missing" in _codes(issues)

    def test_flat_head_with_several_species_is_ambiguous(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(), "mouse": _view(species="mouse")},
            operation=Operation.EVALUATE,
        )
        assert "head_routing_ambiguous" in _codes(issues)

    def test_per_species_heads_are_checked_independently(self) -> None:
        issues = _check(
            model=FakeModel(target_names={"human": ["t0", "t1"], "mouse": ["m1", "m0"]}),
            views={"human": _view(), "mouse": _view(species="mouse", track_names=("m0", "m1"))},
            operation=Operation.EVALUATE,
        )
        assert [(issue.species, issue.code) for issue in issues] == [("mouse", "track_order_mismatch")]

    def test_requested_species_without_a_view_warns(self) -> None:
        issues = _check(
            model=FakeModel(target_names={"human": ["t0", "t1"]}),
            views={"human": _view()},
            operation=Operation.EVALUATE,
            species=["human", "mouse"],
        )
        assert _codes(issues) == {"species_head_missing", "species_view_missing"}


class TestReporting:
    def test_render_reports_counts_and_lines(self) -> None:
        issues = _check(
            model=FakeModel(target_names=["t1", "t0"], input_length=64),
            views={"human": _view()},
            operation=Operation.EVALUATE,
        )
        report = render_issues(issues)
        assert report.startswith("compatibility: 2 errors, 0 warnings")
        assert "input_length_mismatch" in report and "Fix:" in report

    def test_raise_for_issues_raises_only_on_errors(self) -> None:
        warnings = (CompatibilityIssue(severity=Severity.WARNING, code="w", message="m"),)
        raise_for_issues(warnings, context="run")
        with pytest.raises(ValueError, match="incompatible"):
            raise_for_issues(
                (*warnings, CompatibilityIssue(severity=Severity.ERROR, code="e", message="bad")),
                context="run",
            )
