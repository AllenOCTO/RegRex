"""Stored ``Data(path)`` opening, species selection and per-species metadata accessors."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import zarr

import regrex.data.dataset_store as dataset_store
from regrex import Data
from regrex.data.annotations import InvalidAnnotationError, MissingAnnotationError
from regrex.utils.sequence_encoding import NUM_BASES
from tests.data.store_helpers import make_store, publish_annotations


@pytest.fixture
def store(tmp_path: Path) -> str:
    return make_store(tmp_path / "data.zarr", species="human", n_sequences=4, input_length=8, track_ids=("t0", "t1"))


@pytest.fixture
def multi_species_store(tmp_path: Path) -> str:
    path = tmp_path / "data.zarr"
    make_store(path, species="human", n_sequences=4, track_ids=("t0", "t1"))
    return make_store(path, species="mouse", n_sequences=3, track_ids=("m0",), seed=1)


def test_open_single_species_store_exposes_metadata(store: str) -> None:
    data = Data(store)

    assert data.species == ("human",)
    assert data.tracks["track_id"].tolist() == ["t0", "t1"]
    stored_ids = np.asarray(zarr.open_group(store, mode="r")["human"]["id"][:]).tolist()
    assert data.sequences["id"].tolist() == stored_ids
    assert data.split_options == ("chromosome",)
    assert data.input_length == 8


def test_input_length_excludes_stored_shift_flank(store: str) -> None:
    zarr.open_group(store, mode="a")["human"]["seq"].attrs["shift_pad"] = 2

    assert Data(store).input_length == 4


def test_opening_and_metadata_accessors_read_no_values(store: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("metadata-only Data access read stored values")

    monkeypatch.setattr(dataset_store, "_read_annotation", fail)
    monkeypatch.setattr(dataset_store, "_stored_sequence_hashes", fail)
    monkeypatch.setattr(zarr.Array, "__getitem__", fail)

    data = Data(store)
    selected = data.select(species="human")
    assert selected.species == ("human",)
    assert selected.split_options == ("chromosome",)
    assert selected.input_length == 8


def test_store_without_registered_tracks_fails_at_open(tmp_path: Path) -> None:
    path = make_store(tmp_path / "data.zarr", species="human", n_sequences=4, annotations=False)
    sequences = pd.DataFrame(
        {
            "id": [f"human_{i}" for i in range(4)],
            "chromosome": [f"chr{i + 1}" for i in range(4)],
            "start": np.arange(4, dtype=np.int64) * 1000,
            "end": np.arange(4, dtype=np.int64) * 1000 + 8,
        }
    )
    publish_annotations(path, "human", sequences, track_ids=None)

    with pytest.raises(MissingAnnotationError, match=r"\[human\].*tracks annotation.*publish_frame"):
        Data(path)


def test_tracks_annotation_must_cover_target_tracks(store: str) -> None:
    group = zarr.open_group(store, mode="a")["human"]
    group.create_array("target", data=np.zeros((4, 2, 3), dtype=np.float32), overwrite=True)

    with pytest.raises(InvalidAnnotationError, match="registers 2 tracks but 'target' has 3"):
        Data(store)


def test_multi_species_access_requires_species_selection(multi_species_store: str) -> None:
    data = Data(multi_species_store)

    assert data.species == ("human", "mouse")
    for accessor in ("tracks", "sequences", "split_options", "input_length"):
        with pytest.raises(ValueError, match=rf"Data\.{accessor} is per-species.*select\(species="):
            getattr(data, accessor)

    mouse = data.select(species="mouse")
    assert mouse is not data
    assert mouse.species == ("mouse",)
    assert mouse.tracks["track_id"].tolist() == ["m0"]
    assert len(mouse.sequences) == 3
    assert data.species == ("human", "mouse")
    with pytest.raises(ValueError, match="per-species"):
        _ = data.tracks


def test_select_rejects_species_outside_the_view(multi_species_store: str) -> None:
    human = Data(multi_species_store).select(species="human")

    with pytest.raises(KeyError, match=r"'mouse' is not in this Data view.*\['human'\]"):
        human.select(species="mouse")
    with pytest.raises(KeyError, match="'rat'"):
        Data(multi_species_store).select(species="rat")


def test_returned_annotation_tables_are_owned_by_the_caller(store: str) -> None:
    data = Data(store)
    tracks = data.tracks
    tracks.loc[0, "track_id"] = "edited"

    assert data.tracks["track_id"].tolist() == ["t0", "t1"]


def test_sequences_access_verifies_stored_sequence_hashes(store: str) -> None:
    seq = zarr.open_group(store, mode="a")["human"]["seq"]
    seq[0] = (np.asarray(seq[0]) + 1) % NUM_BASES

    data = Data(store)
    with pytest.raises(InvalidAnnotationError, match="does not match stored seq"):
        _ = data.sequences


def test_constructor_requires_exactly_one_source(store: str) -> None:
    with pytest.raises(ValueError, match="not both"):
        Data(store, config="example")
    with pytest.raises(ValueError, match="needs a dataset store path"):
        Data()


@pytest.mark.parametrize("shift_pad", [-1, 4, 1.5, "2"])
def test_invalid_stored_shift_flank_fails_at_open(store: str, shift_pad: object) -> None:
    zarr.open_group(store, mode="a")["human"]["seq"].attrs["shift_pad"] = shift_pad

    with pytest.raises(InvalidAnnotationError, match=r"\[human\] 'seq' attr shift_pad"):
        Data(store)
