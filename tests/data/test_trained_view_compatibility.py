"""Trained-view compatibility policy.

Covers what a checkpoint's recorded target views add on top of the model/data checks:
resume requires the same scientific view, evaluation rejects known space or ordered-track
conflicts while allowing an explicit subset, fine-tuning with a replacement head adapts on
purpose, and every *unknown* provenance warns instead of guessing.
"""

from __future__ import annotations

from dataclasses import dataclass

from regrex.data.compatibility import (
    CompatibilityIssue,
    Operation,
    Severity,
    check_compatibility,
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
    target_array: str = "target",
    stored_target_bins: int = _OUTPUT_BINS,
    bin_size: int | None = _BIN_SIZE,
    input_length: int = _INPUT_LENGTH,
    authoritative: bool = True,
    effective_space: str | None = "coverage",
    pipeline_fingerprint: str | None = None,
    processing_fingerprint: str | None = None,
    materialization_fingerprint: str | None = None,
) -> TargetView:
    return TargetView(
        species=species,
        target_array=target_array,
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
        pipeline_fingerprint=pipeline_fingerprint,
        processing_fingerprint=processing_fingerprint if processing_fingerprint else pipeline_fingerprint,
        materialization_fingerprint=materialization_fingerprint,
    )


def _codes(issues: tuple[CompatibilityIssue, ...]) -> set[str]:
    return {issue.code for issue in issues}


def _errors(issues: tuple[CompatibilityIssue, ...]) -> set[str]:
    return {issue.code for issue in issues if issue.severity is Severity.ERROR}


class TestResumeRequiresTheSameView:
    def test_identical_views_resume_cleanly(self) -> None:
        """The same run continuing against the same data raises nothing."""
        view = _view()
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": view},
            operation=Operation.RESUME,
            trained_views={"human": view},
        )
        assert issues == ()

    def test_resume_rejects_a_different_effective_target_space(self) -> None:
        """Coverage now vs squashed then is a different learning problem, not a resume."""
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(effective_space="coverage")},
            operation=Operation.RESUME,
            trained_views={"human": _view(effective_space="squashed_scale")},
        )
        assert "trained_target_space_mismatch" in _errors(issues)

    def test_resume_rejects_a_different_known_processing_recipe(self) -> None:
        """Same declared space, different recipe: the values are scaled differently."""
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(pipeline_fingerprint="bbbb")},
            operation=Operation.RESUME,
            trained_views={"human": _view(pipeline_fingerprint="aaaa")},
        )
        assert "trained_pipeline_mismatch" in _errors(issues)

    def test_resume_rejects_reordered_tracks(self) -> None:
        issues = check_compatibility(
            model=FakeModel(target_names=["t1", "t0"]),
            views={"human": _view(track_names=("t1", "t0"))},
            operation=Operation.RESUME,
            trained_views={"human": _view(track_names=("t0", "t1"))},
        )
        assert "trained_track_order_mismatch" in _errors(issues)

    def test_resume_rejects_a_changed_stored_crop(self) -> None:
        """A wider stored target changes the crop, so it is not the same run."""
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(stored_target_bins=_OUTPUT_BINS + 2)},
            operation=Operation.RESUME,
            trained_views={"human": _view(stored_target_bins=_OUTPUT_BINS)},
        )
        assert "trained_geometry_mismatch" in _errors(issues)

    def test_resume_rejects_a_changed_input_window(self) -> None:
        trained = _view(input_length=_INPUT_LENGTH * 2)
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view()},
            operation=Operation.RESUME,
            trained_views={"human": trained},
        )
        assert "trained_geometry_mismatch" in _errors(issues)

    def test_resume_ignores_an_explicit_track_mapping(self) -> None:
        """A resume is the same run; a subset cannot make a different head the same one."""
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(track_names=("t0", "t2"))},
            operation=Operation.RESUME,
            trained_views={"human": _view(track_names=("t0", "t1"))},
            track_mapping={"human": ["t0", "t2"]},
        )
        assert "trained_track_order_mismatch" in _errors(issues)


class TestEvaluationAndInference:
    def test_evaluation_rejects_a_known_space_conflict(self) -> None:
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(effective_space="squashed_scale")},
            operation=Operation.EVALUATE,
            trained_views={"human": _view(effective_space="coverage")},
        )
        assert "trained_target_space_mismatch" in _errors(issues)

    def test_evaluation_rejects_a_known_track_order_conflict(self) -> None:
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(track_names=("t1", "t0"))},
            operation=Operation.EVALUATE,
            trained_views={"human": _view(track_names=("t0", "t1"))},
        )
        assert "trained_track_order_mismatch" in _errors(issues)

    def test_evaluation_allows_an_explicit_trained_track_subset(self) -> None:
        """Naming which trained tracks the entry scores is a deliberate, allowed statement."""
        issues = check_compatibility(
            model=FakeModel(target_names=["t0"]),
            views={"human": _view(track_names=("t0", "t1"))},
            operation=Operation.EVALUATE,
            trained_views={"human": _view(track_names=("t0", "t1"))},
            track_mapping={"human": ["t0"]},
        )
        assert _errors(issues) == set()

    def test_evaluation_rejects_a_mapping_of_never_trained_tracks(self) -> None:
        issues = check_compatibility(
            model=FakeModel(target_names=["t9"]),
            views={"human": _view(track_names=("t0", "t9"))},
            operation=Operation.EVALUATE,
            trained_views={"human": _view(track_names=("t0", "t1"))},
            track_mapping={"human": ["t9"]},
        )
        assert "trained_track_mapping_unresolved" in _errors(issues)

    def test_lazy_and_materialized_routes_of_the_same_science_only_warn(self) -> None:
        """Storage arrangement alone is not a scientific incompatibility."""
        trained = _view(
            target_array="targets",
            effective_space="squashed_scale",
            pipeline_fingerprint="recipe-1",
        )
        current = _view(
            target_array="targets_squashed",
            effective_space="squashed_scale",
            materialization_fingerprint="recipe-1",
        )
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": current},
            operation=Operation.EVALUATE,
            trained_views={"human": trained},
        )
        assert _errors(issues) == set()
        assert "trained_materialization_differs" in _codes(issues)

    def test_inference_only_warns_about_track_identity(self) -> None:
        """Predictions carry the model's own names, so labelling conflicts do not block."""
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(track_names=("t1", "t0"))},
            operation=Operation.INFER,
            trained_views={"human": _view(track_names=("t0", "t1"))},
        )
        assert _errors(issues) == set()
        assert "trained_track_order_mismatch" in _codes(issues)


class TestFinetuneAdaptation:
    def test_replacement_head_reports_rather_than_rejects(self) -> None:
        trained = _view(track_names=("t0", "t1"), effective_space="coverage")
        current = _view(track_names=("u0", "u1"), effective_space="squashed_scale")
        issues = check_compatibility(
            model=FakeModel(target_names=["u0", "u1"]),
            views={"human": current},
            operation=Operation.FINETUNE,
            replaces_head=True,
            trained_views={"human": trained},
        )
        assert _errors(issues) == set()
        assert {"trained_track_order_mismatch", "trained_target_space_mismatch"} <= _codes(issues)

    def test_finetune_without_head_replacement_still_rejects_a_space_conflict(self) -> None:
        """Keeping the trained head means keeping the space it predicts in."""
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(effective_space="squashed_scale")},
            operation=Operation.FINETUNE,
            replaces_head=False,
            trained_views={"human": _view(effective_space="coverage")},
        )
        assert "trained_target_space_mismatch" in _errors(issues)

    def test_resume_of_a_finetuned_checkpoint_uses_resume_semantics(self) -> None:
        """Whatever produced the checkpoint, continuing it is a resume."""
        trained = _view(track_names=("u0", "u1"))
        issues = check_compatibility(
            model=FakeModel(target_names=["u0", "u1"]),
            views={"human": trained},
            operation=Operation.RESUME,
            trained_views={"human": trained},
        )
        assert issues == ()


class TestMultiSpeciesRouting:
    def test_each_species_is_compared_against_its_own_trained_view(self) -> None:
        trained = {
            "human": _view("human", ("h0", "h1")),
            "mouse": _view("mouse", ("m0", "m1")),
        }
        current = {
            "human": _view("human", ("h0", "h1")),
            "mouse": _view("mouse", ("m1", "m0")),
        }
        issues = check_compatibility(
            model=FakeModel(target_names={"human": ["h0", "h1"], "mouse": ["m1", "m0"]}),
            views=current,
            operation=Operation.EVALUATE,
            trained_views=trained,
        )
        mismatches = [issue for issue in issues if issue.code == "trained_track_order_mismatch"]
        assert [issue.species for issue in mismatches] == ["mouse"]

    def test_a_species_the_checkpoint_never_saw_is_unknown_not_rejected(self) -> None:
        issues = check_compatibility(
            model=FakeModel(target_names={"human": ["t0", "t1"], "fly": ["t0", "t1"]}),
            views={"fly": _view("fly")},
            operation=Operation.EVALUATE,
            trained_views={"human": _view("human")},
        )
        assert _errors(issues) == set()
        assert "trained_view_unknown" in _codes(issues)


class TestUnknownProvenanceWarns:
    def test_a_legacy_checkpoint_warns_once_per_species(self) -> None:
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view()},
            operation=Operation.RESUME,
            trained_views=None,
        )
        assert _errors(issues) == set()
        assert _codes(issues) == {"trained_view_unknown"}

    def test_scratch_training_never_consults_trained_views(self) -> None:
        """There is no trained model yet, so there is nothing to be unknown about."""
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view()},
            operation=Operation.TRAIN_SCRATCH,
            trained_views=None,
        )
        assert issues == ()

    def test_an_unrecorded_space_on_either_side_warns(self) -> None:
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(effective_space=None)},
            operation=Operation.EVALUATE,
            trained_views={"human": _view(effective_space="coverage")},
        )
        assert _errors(issues) == set()
        assert "trained_target_space_unknown" in _codes(issues)

    def test_unlabelled_tracks_cannot_refute_trained_identity(self) -> None:
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(track_names=("celltype_0", "celltype_1"), authoritative=False)},
            operation=Operation.EVALUATE,
            trained_views={"human": _view(track_names=("t0", "t1"))},
        )
        assert _errors(issues) == set()
        assert "trained_track_names_unknown" in _codes(issues)


class TestEffectiveProcessingRecipe:
    """Scientific equivalence follows the recipe, not where it was applied."""

    def test_lazy_and_materialized_runs_of_the_same_recipe_are_compatible(self) -> None:
        trained = _view(
            target_array="targets",
            effective_space="squashed_scale",
            pipeline_fingerprint="recipe-1",
            processing_fingerprint="recipe-1",
        )
        current = _view(
            target_array="targets_squashed",
            effective_space="squashed_scale",
            processing_fingerprint="recipe-1",
            materialization_fingerprint="artifact-7",
        )
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": current},
            operation=Operation.EVALUATE,
            trained_views={"human": trained},
        )
        assert _errors(issues) == set()
        assert "trained_materialization_differs" in _codes(issues)

    def test_different_published_recipes_in_the_same_space_are_incompatible(self) -> None:
        """Two derived arrays can declare the same space and still hold different values."""
        trained = _view(
            target_array="targets_squashed_a",
            effective_space="squashed_scale",
            processing_fingerprint="recipe-1",
            materialization_fingerprint="artifact-a",
        )
        current = _view(
            target_array="targets_squashed_b",
            effective_space="squashed_scale",
            processing_fingerprint="recipe-2",
            materialization_fingerprint="artifact-b",
        )
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": current},
            operation=Operation.EVALUATE,
            trained_views={"human": trained},
        )
        assert "trained_pipeline_mismatch" in _errors(issues)

    def test_a_differing_storage_artifact_alone_only_warns(self) -> None:
        trained = _view(processing_fingerprint="recipe-1", materialization_fingerprint="artifact-a")
        current = _view(processing_fingerprint="recipe-1", materialization_fingerprint="artifact-b")
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": current},
            operation=Operation.RESUME,
            trained_views={"human": trained},
        )
        assert _errors(issues) == set()
        assert "trained_materialization_differs" in _codes(issues)


class TestInferenceConsumesSequencesOnly:
    """Inference feeds sequences and reads the model's own tracks; targets are not used."""

    def test_a_store_with_more_tracks_only_warns(self) -> None:
        issues = check_compatibility(
            model=FakeModel(target_names=["t0"]),
            views={"human": _view(track_names=("t0", "t1"))},
            operation=Operation.INFER,
            trained_views={"human": _view(track_names=("t0",))},
        )
        assert _errors(issues) == set()
        assert "track_count_mismatch" in _codes(issues)

    def test_target_binning_and_bin_count_conflicts_only_warn(self) -> None:
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(bin_size=_BIN_SIZE * 2, stored_target_bins=1)},
            operation=Operation.INFER,
            trained_views={"human": _view()},
        )
        assert _errors(issues) == set()
        assert {"bin_size_mismatch", "target_bins_insufficient"} <= _codes(issues)

    def test_the_input_window_is_still_enforced(self) -> None:
        """A window the model cannot consume still stops the run."""
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"]),
            views={"human": _view(input_length=_INPUT_LENGTH // 2)},
            operation=Operation.INFER,
            trained_views={"human": _view(input_length=_INPUT_LENGTH // 2)},
        )
        assert "input_length_mismatch" in _errors(issues)

    def test_a_trained_input_window_change_is_still_an_error(self) -> None:
        issues = check_compatibility(
            model=FakeModel(target_names=["t0", "t1"], input_length=_INPUT_LENGTH * 2),
            views={"human": _view(input_length=_INPUT_LENGTH * 2)},
            operation=Operation.INFER,
            trained_views={"human": _view(input_length=_INPUT_LENGTH)},
        )
        assert "trained_geometry_mismatch" in _errors(issues)
