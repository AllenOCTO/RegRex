"""Model-owned species and track resolution contracts."""

from unittest.mock import patch

import pytest

from tests.models.test_base_model import SimpleScalarModel


class MultiSpeciesModel(SimpleScalarModel):
    """Track-only fixture with differently sized species heads."""

    @property
    def target_names(self) -> dict[str, list[str]]:
        return {"human": ["human_a", "shared", "human_c"], "mouse": ["shared", "mouse_b"]}


@pytest.mark.parametrize("species", [None, "human", "unused"])
def test_single_species_names_are_copied_and_species_is_ignored(species):
    model = SimpleScalarModel()
    names = model.track_names_for_species(species)
    assert names == model.target_names
    names.clear()
    assert len(model.target_names) == 3
    assert model.resolve_tracks("track_1", species) == ([1], ["track_1"])
    assert model.validate_track_indices([2, 0], species) == [2, 0]


@pytest.mark.parametrize(
    ("tracks", "indices", "names"),
    [
        ("track_1", [1], ["track_1"]),
        (2, [2], ["track_2"]),
        (["track_2", 0, "track_1"], [2, 0, 1], ["track_2", "track_0", "track_1"]),
        ((2, "track_0", 2, "track_2"), [2, 0, 2, 2], ["track_2", "track_0", "track_2", "track_2"]),
        ([], [], []),
    ],
)
def test_resolve_tracks_retains_requested_order_and_repeats(tracks, indices, names):
    assert SimpleScalarModel().resolve_tracks(tracks) == (indices, names)


def test_species_selects_name_mapping_and_track_bounds():
    model = MultiSpeciesModel()
    assert model.track_names_for_species("mouse") == ["shared", "mouse_b"]
    assert model.resolve_tracks(["shared", 0], "human") == ([1, 0], ["shared", "human_a"])
    assert model.resolve_tracks(["shared", 1], "mouse") == ([0, 1], ["shared", "mouse_b"])
    assert model.validate_track_indices([2], "human") == [2]
    with pytest.raises(IndexError, match="out of range"):
        model.validate_track_indices([2], "mouse")
    with pytest.raises(KeyError, match="Unknown track"):
        model.resolve_tracks("human_a", "mouse")


@pytest.mark.parametrize("species", [None, "unknown", "Human", 3, ["human"]])
@pytest.mark.parametrize("operation", ["names", "resolve", "validate"])
def test_invalid_species_is_logged_and_rejected_even_for_empty_selection(species, operation):
    model = MultiSpeciesModel()
    with patch("regrex.models.tracks.logger.error") as error_log:
        with pytest.raises(ValueError, match="species"):
            if operation == "names":
                model.track_names_for_species(species)
            elif operation == "resolve":
                model.resolve_tracks([], species)
            else:
                model.validate_track_indices([], species)
    error_log.assert_called_once()


@pytest.mark.parametrize("track", ["missing", "TRACK_1", "track"])
def test_model_name_resolution_is_exact_and_unknown_names_are_logged(track):
    with patch("regrex.models.tracks.logger.error") as error_log:
        with pytest.raises(KeyError, match="Unknown track"):
            SimpleScalarModel().resolve_tracks(track)
    error_log.assert_called_once()


@pytest.mark.parametrize("index", [True, False, 1.0, None, "1", object()])
def test_validate_indices_rejects_non_integers_and_logs(index):
    with patch("regrex.models.tracks.logger.error") as error_log:
        with pytest.raises(TypeError, match="integers"):
            SimpleScalarModel().validate_track_indices([index])
    error_log.assert_called_once()


@pytest.mark.parametrize("index", [True, False, 1.0, None])
def test_mixed_resolution_reuses_integer_validation(index):
    with pytest.raises(TypeError, match="integers"):
        SimpleScalarModel().resolve_tracks(["track_0", index])


@pytest.mark.parametrize("index", [-1, 3, 100])
@pytest.mark.parametrize("operation", ["resolve_tracks", "validate_track_indices"])
def test_out_of_range_indices_are_logged(index, operation):
    with patch("regrex.models.tracks.logger.error") as error_log:
        with pytest.raises(IndexError, match="out of range"):
            getattr(SimpleScalarModel(), operation)([index])
    error_log.assert_called_once()


def test_validate_indices_returns_fresh_list_without_selection_policy():
    model = SimpleScalarModel()
    indices = [2, 0, 2]
    result = model.validate_track_indices(indices)
    assert result == indices
    assert result is not indices
    assert model.validate_track_indices((0, 2)) == [0, 2]
    assert model.validate_track_indices([]) == []


@pytest.mark.parametrize("tracks", [None, 1.0, {0, 1}])
def test_resolver_does_not_infer_selection_for_invalid_input(tracks):
    with pytest.raises(TypeError, match="integers"):
        SimpleScalarModel().resolve_tracks(tracks)


@pytest.mark.parametrize("indices", [None, 1, "1"])
def test_validator_requires_sequence_of_integers(indices):
    with pytest.raises(TypeError, match="integers"):
        SimpleScalarModel().validate_track_indices(indices)
