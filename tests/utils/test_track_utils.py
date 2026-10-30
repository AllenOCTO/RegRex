"""Configuration track matching preserves exact and fuzzy resolution semantics."""

import pytest
import torch

from regrex.utils.track_utils import create_target_vector, resolve_track_names_to_indices
from tests.models.test_base_model import SimpleScalarModel


@pytest.mark.parametrize("fuzzy_match", [False, True])
def test_exact_mapping_preserves_specification_order_and_values(fuzzy_match):
    model = SimpleScalarModel()
    spec = {"track_2": 4.0, "track_0": -2.0}
    indices, values = resolve_track_names_to_indices(spec, model.target_names, fuzzy_match)
    assert indices == model.resolve_tracks(list(spec))[0] == [2, 0]
    assert values == [4.0, -2.0]


def test_exact_match_wins_over_other_substring_matches():
    names = ["DNASE:muscle extra", "DNASE:muscle"]
    assert resolve_track_names_to_indices({"DNASE:muscle": 4.0}, names) == ([1], [4.0])


def test_exact_duplicate_names_use_first_occurrence_consistently():
    model = SimpleScalarModel()
    model._target_names = ["same", "same"]
    assert model.resolve_tracks("same") == ([0], ["same"])
    assert resolve_track_names_to_indices({"same": 2.0}, model.target_names) == ([0], [2.0])


def test_fuzzy_matching_is_case_insensitive_substring_search():
    names = ["DNASE:muscle", "DNASE:prostate"]
    assert resolve_track_names_to_indices({"PROSTATE": 2.0, "musCLE": 4.0}, names) == ([1, 0], [2.0, 4.0])


def test_distinct_queries_may_resolve_to_same_index():
    assert resolve_track_names_to_indices({"muscle": 2.0, "DNASE:muscle": 4.0}, ["DNASE:muscle"]) == (
        [0, 0],
        [2.0, 4.0],
    )


@pytest.mark.parametrize("query", ["DNASE", "dnase", ""])
def test_fuzzy_ambiguity_lists_matches_and_requests_specific_name(query):
    with pytest.raises(ValueError, match="Ambiguous track name") as exc:
        resolve_track_names_to_indices({query: 1.0}, ["DNASE:muscle", "DNASE:prostate"])
    assert "DNASE:muscle" in str(exc.value)
    assert "DNASE:prostate" in str(exc.value)
    assert "more specific name" in str(exc.value)


@pytest.mark.parametrize("query", ["muscle", "DNASE:MUSCLE", "missing"])
def test_disabled_fuzzy_matching_requires_exact_name(query):
    with pytest.raises(ValueError, match="Could not resolve track name"):
        resolve_track_names_to_indices({query: 1.0}, ["DNASE:muscle"], fuzzy_match=False)


@pytest.mark.parametrize("names", [[], ["DNASE:muscle"]])
def test_unknown_names_remain_value_errors(names):
    with pytest.raises(ValueError, match="Could not resolve track name"):
        resolve_track_names_to_indices({"missing": 1.0}, names)


def test_empty_specification_remains_empty():
    assert resolve_track_names_to_indices({}, ["track"]) == ([], [])


@pytest.mark.parametrize("sparsity_mode", ["ignore", "zero"])
def test_target_vector_uses_resolved_indices_and_values(sparsity_mode):
    target, metadata = create_target_vector(
        {"prostate": 2.0, "DNASE:muscle": 4.0},
        ["DNASE:muscle", "unused", "DNASE:prostate"],
        sparsity_mode=sparsity_mode,
        default_value=-1.0,
    )
    expected = [2.0, 4.0] if sparsity_mode == "ignore" else [4.0, -1.0, 2.0]
    torch.testing.assert_close(target, torch.tensor(expected))
    assert metadata["track_indices"] == [2, 0]
    assert metadata["track_names_resolved"] == ["DNASE:prostate", "DNASE:muscle"]
