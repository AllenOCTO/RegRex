"""Stored ``Data(path)`` opening, selection, per-species metadata accessors and value reads."""

import logging
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pytest
import torch
import zarr
from zarr.core.array import AsyncArray

import regrex.data.dataset_store as dataset_store
import regrex.utils.memory as memory
from regrex import Data
from regrex.data.annotations import InvalidAnnotationError, MissingAnnotationError
from regrex.data.target_processing import TARGET_PROCESSING_SCHEMA_VERSION
from regrex.data.target_storage import (
    TARGET_MATERIALIZATIONS_ATTR,
    TARGET_PIPELINE_FINGERPRINT_ATTR,
    TargetMaterializationRecord,
    publish_target_metadata,
)
from regrex.utils.sequence_encoding import (
    N_INDEX,
    NUM_BASES,
    ONEHOT_N,
    ONEHOT_PAD,
    PADDING_INDEX,
    indices_to_seq,
    to_one_hot,
)
from tests.data.store_helpers import make_store, publish_annotations

# Unequal geometry and non-sorted IDs so alignment bugs cannot hide behind symmetric shapes.
SEQUENCE_IDS = ("s_c", "s_a", "s_e", "s_b", "s_d")
TRACK_IDS = ("t_z", "t_x", "t_y", "t_w")
OUTPUT_BINS = 3
FLANK = 2
INPUT_LENGTH = 7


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
    for accessor in ("tracks", "sequences", "target_metadata", "split_options", "input_length"):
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


def test_stored_target_metadata_reports_declarations_and_selected_tracks(store: str) -> None:
    group = zarr.open_group(store, mode="a")["human"]
    group.create_array("target__class", data=np.zeros((4, 5, 2), dtype=np.int8))
    publish_target_metadata(
        store,
        "human",
        {"target": {"kind": "counts"}, "target__class": {"kind": "categorical", "class_order": ["a", "b"]}},
    )
    data = Data(store)

    assert data.target_metadata == {
        "target": {"kind": "counts", "output_bins": 2, "num_tracks": 2},
        "target__class": {"kind": "categorical", "output_bins": 5, "num_tracks": 2, "class_order": ("a", "b")},
    }
    assert data.select(tracks=["t1"]).target_metadata["target"]["num_tracks"] == 1


def test_stored_target_metadata_names_undeclared_arrays(store: str, caplog: pytest.LogCaptureFixture) -> None:
    publish_target_metadata(store, "human", {"target": {"kind": "counts"}})
    zarr.open_group(store, mode="a")["human"].create_array("target__raw", data=np.zeros((4, 2, 2)))

    with caplog.at_level(logging.ERROR), pytest.raises(ValueError, match=r"\['target__raw'\] have no declared kind"):
        _ = Data(store).target_metadata
    assert "publish_target_metadata(store, 'human'" in caplog.text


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


def _value_store(path: Path, seq: np.ndarray | None = None, *, shift_pad: int = FLANK) -> str:
    """Store with 5 sequences, 4 tracks, 3 bins and a stored width of ``INPUT_LENGTH + 2 * shift_pad``."""
    width = INPUT_LENGTH + 2 * shift_pad
    sequences = pd.DataFrame(
        {
            "id": list(SEQUENCE_IDS),
            "chromosome": [f"chr{i + 1}" for i in range(len(SEQUENCE_IDS))],
            "start": np.arange(len(SEQUENCE_IDS), dtype=np.int64) * 1000,
            "end": np.arange(len(SEQUENCE_IDS), dtype=np.int64) * 1000 + width,
            "group": ["x", "y", "x", "y", "x"],
        }
    )
    store = make_store(
        path,
        input_length=width,
        output_bins=OUTPUT_BINS,
        track_ids=TRACK_IDS,
        sequences=sequences,
        annotations=False,
    )
    group = zarr.open_group(store, mode="a")["human"]
    if seq is not None:
        group.create_array("seq", data=seq, overwrite=True)
    group["seq"].attrs["shift_pad"] = shift_pad
    publish_annotations(store, "human", sequences, TRACK_IDS)
    return store


def _stored(store: str, name: str) -> np.ndarray:
    return np.asarray(zarr.open_group(store, mode="r")["human"][name][:])


@pytest.fixture
def value_store(tmp_path: Path) -> str:
    return _value_store(tmp_path / "values.zarr")


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[str, tuple[int, ...]]]]:
    """Record ``(array path, selected shape)`` for every Zarr value read."""
    recorded: list[tuple[str, tuple[int, ...]]] = []
    original = AsyncArray._get_selection

    async def record(self: AsyncArray, indexer: object, **kwargs: object) -> object:
        recorded.append((self.path, tuple(indexer.shape)))  # type: ignore[attr-defined]
        return await original(self, indexer, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(AsyncArray, "_get_selection", record)
    yield recorded


def test_select_by_ids_keeps_requested_order_and_leaves_source_unchanged(value_store: str) -> None:
    data = Data(value_store)
    track_request, sequence_request = ["t_w", "t_z"], ["s_d", "s_a", "s_e"]

    view = data.select(tracks=track_request, sequences=sequence_request)
    track_request.append("t_x")
    sequence_request.clear()

    assert view.tracks["track_id"].tolist() == ["t_w", "t_z"]
    assert view.tracks.index.tolist() == [3, 0]
    assert view.sequences["id"].tolist() == ["s_d", "s_a", "s_e"]
    assert view.sequences.index.tolist() == [4, 1, 2]
    assert data.tracks["track_id"].tolist() == list(TRACK_IDS)
    assert data.sequences["id"].tolist() == list(SEQUENCE_IDS)
    assert view.split_options == data.split_options
    assert view.input_length == INPUT_LENGTH


def test_chained_selection_narrows_and_never_reintroduces_removed_ids(value_store: str) -> None:
    view = Data(value_store).select(sequences=["s_d", "s_a", "s_e"], tracks=["t_y", "t_x"])

    narrowed = view.select(sequences="s_e").select(species="human", tracks=["t_x"])

    assert narrowed.sequences["id"].tolist() == ["s_e"]
    assert narrowed.tracks["track_id"].tolist() == ["t_x"]
    assert view.sequences["id"].tolist() == ["s_d", "s_a", "s_e"]
    with pytest.raises(KeyError, match=r"not in this Data view \(3 sequences\).*'s_c'"):
        view.select(sequences=["s_e", "s_c"])
    with pytest.raises(KeyError, match="'t_z'"):
        view.target(tracks=["t_z"])


def test_species_selection_applies_before_track_selection(multi_species_store: str) -> None:
    data = Data(multi_species_store)

    mouse = data.select(species="mouse", tracks=["m0"], sequences=["mouse_2", "mouse_0"])

    assert mouse.species == ("mouse",)
    assert mouse.sequences["id"].tolist() == ["mouse_2", "mouse_0"]
    with pytest.raises(KeyError, match="'t0'"):
        data.select(species="mouse", tracks=["t0"])
    with pytest.raises(ValueError, match=r"select\(tracks=\.\.\., sequences=\.\.\.\) is per-species"):
        data.select(tracks=["t0"])
    for read in (data.seq, data.target):
        with pytest.raises(ValueError, match="per-species"):
            read()


def test_boolean_series_from_annotations_selects_in_view_order(value_store: str) -> None:
    data = Data(value_store)
    sequences = data.sequences
    mask = sequences["group"] == "x"
    reordered = mask.iloc[::-1]

    view = data.select(sequences=reordered)
    again = view.select(sequences=view.sequences["id"] != "s_e")

    assert view.sequences["id"].tolist() == ["s_c", "s_e", "s_d"]
    assert view.sequences.index.tolist() == [0, 2, 4]
    assert again.sequences["id"].tolist() == ["s_c", "s_d"]
    assert reordered.index.tolist() == [4, 3, 2, 1, 0]
    pd.testing.assert_frame_equal(sequences, data.sequences)


def test_boolean_series_must_align_to_the_current_row_labels(value_store: str) -> None:
    data = Data(value_store)
    mask = data.tracks["track_id"].isin(["t_x", "t_w"])
    narrowed = data.select(tracks=mask)

    invalid = {
        "extra": mask,
        "missing": narrowed.tracks["track_id"].eq("t_x").iloc[1:],
        "id-labelled": pd.Series([True, False], index=["t_x", "t_w"]),
        "duplicate": pd.Series([True, False], index=[1, 1]),
        "missing value": pd.Series([True, pd.NA], index=[1, 3], dtype="boolean"),
    }
    for series in invalid.values():
        with pytest.raises(ValueError, match="boolean Series"):
            narrowed.select(tracks=series)

    with pytest.raises(TypeError, match="must be boolean; got dtype object"):
        data.select(tracks=pd.Series([True, False, True, False], dtype=object))
    with pytest.raises(TypeError, match="must be boolean; got dtype int64"):
        data.select(tracks=pd.Series([1, 0, 1, 0]))
    nullable = pd.Series([False, True, False, True], dtype="boolean")
    assert data.select(tracks=nullable).tracks["track_id"].tolist() == ["t_x", "t_w"]


def test_id_selectors_reject_row_numbers_duplicates_and_unknown_ids(value_store: str) -> None:
    data = Data(value_store)

    with pytest.raises(TypeError, match="Row numbers are not IDs"):
        data.select(sequences=[0, 1])  # type: ignore[list-item]
    with pytest.raises(ValueError, match=r"requested once; duplicated: \['t_x'\]"):
        data.select(tracks=["t_x", "t_w", "t_x"])
    with pytest.raises(KeyError, match="'s_missing'"):
        data.select(sequences=["s_a", "s_missing"])
    with pytest.raises(TypeError, match="takes sequence IDs"):
        data.seq(ids=data.sequences["group"] == "x")  # type: ignore[arg-type]


def test_seq_removes_stored_flanks_and_keeps_order(value_store: str) -> None:
    data = Data(value_store)
    stored = _stored(value_store, "seq")[:, FLANK : FLANK + INPUT_LENGTH].astype(np.int64)
    view = data.select(sequences=["s_d", "s_a", "s_e"])

    values = view.seq()
    further = view.seq(ids=["s_e", "s_d"])

    assert values.dtype == np.int64
    torch.testing.assert_close(torch.from_numpy(values), torch.from_numpy(stored[[4, 1, 2]]))
    torch.testing.assert_close(torch.from_numpy(further), torch.from_numpy(stored[[2, 4]]))
    torch.testing.assert_close(torch.from_numpy(data.seq()), torch.from_numpy(stored))
    assert view.seq(as_str=True) == [indices_to_seq(row) for row in stored[[4, 1, 2]]]
    values[:] = -1
    torch.testing.assert_close(torch.from_numpy(view.seq()), torch.from_numpy(stored[[4, 1, 2]]))
    with pytest.raises(KeyError, match="'s_c'"):
        view.seq(ids=["s_c"])


def test_seq_decodes_canonical_one_hot_n_and_padding(tmp_path: Path) -> None:
    indices = np.random.default_rng(3).integers(0, NUM_BASES, size=(len(SEQUENCE_IDS), INPUT_LENGTH + 2 * FLANK))
    indices[1, FLANK] = N_INDEX
    indices[1, FLANK + 1] = PADDING_INDEX
    one_hot = np.stack([to_one_hot(row) for row in indices])
    assert one_hot[1, FLANK].tolist() == ONEHOT_N
    assert one_hot[1, FLANK + 1].tolist() == ONEHOT_PAD
    store = _value_store(tmp_path / "onehot.zarr", seq=one_hot)

    values = Data(store).seq(ids=["s_a", "s_c"])

    expected = indices[[1, 0], FLANK : FLANK + INPUT_LENGTH]
    torch.testing.assert_close(torch.from_numpy(values), torch.from_numpy(expected))
    assert Data(store).seq(ids=["s_a"], as_str=True)[0][:2] == "N."


def test_seq_without_stored_flank_and_empty_selection(tmp_path: Path) -> None:
    store = _value_store(tmp_path / "no-flank.zarr", shift_pad=0)
    empty = Data(store).select(sequences=[])

    torch.testing.assert_close(
        torch.from_numpy(Data(store).seq()), torch.from_numpy(_stored(store, "seq").astype(np.int64))
    )
    assert empty.seq().shape == (0, INPUT_LENGTH)
    assert empty.seq(as_str=True) == []
    assert empty.sequences.columns.tolist() == Data(store).sequences.columns.tolist()


def test_target_reads_the_cartesian_row_by_track_selection(value_store: str) -> None:
    data = Data(value_store)
    stored = _stored(value_store, "target")
    view = data.select(sequences=["s_d", "s_a", "s_e"])

    values = view.target(tracks=["t_y", "t_z"])

    assert values.shape == (3, OUTPUT_BINS, 2)
    torch.testing.assert_close(torch.from_numpy(values), torch.from_numpy(stored[np.ix_([4, 1, 2], range(3), [2, 0])]))
    selected = data.select(tracks=["t_w"], sequences=data.sequences["group"] == "y")
    torch.testing.assert_close(
        torch.from_numpy(selected.target()), torch.from_numpy(stored[np.ix_([1, 3], range(3), [3])])
    )
    torch.testing.assert_close(torch.from_numpy(data.target()), torch.from_numpy(stored))
    values[:] = -1
    torch.testing.assert_close(torch.from_numpy(_stored(value_store, "target")), torch.from_numpy(stored))
    torch.testing.assert_close(
        torch.from_numpy(view.target(tracks=["t_y", "t_z"])[:, :, 0]), torch.from_numpy(stored[[4, 1, 2], :, 2])
    )


def test_target_reads_named_arrays_and_rejects_unknown_or_misaligned(value_store: str) -> None:
    group = zarr.open_group(value_store, mode="a")["human"]
    alternative = np.arange(len(SEQUENCE_IDS) * 5 * len(TRACK_IDS), dtype=np.float64).reshape(len(SEQUENCE_IDS), 5, -1)
    derived = group.create_array("target__alt", data=alternative)
    group.create_array("target__tracks_first", data=np.zeros((len(SEQUENCE_IDS), len(TRACK_IDS) + 1, OUTPUT_BINS)))
    group.create_array("target__flat", data=np.zeros((len(SEQUENCE_IDS), len(TRACK_IDS))))
    data = Data(value_store)

    # Without a materialization record, target__alt is a plain named target and reads as stored.
    np.testing.assert_array_equal(data.target(array="target__alt"), alternative)
    record = TargetMaterializationRecord(
        {
            "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
            "array_name": "target__alt",
            "source_array": "target",
            "source_sha256": "abc",
            "input_space": "source",
            "output_space": "affine",
            "pipeline_fingerprint": "fp123",
            "materialization_fingerprint": "mat123",
            "track_names": list(TRACK_IDS),
            "shape": list(alternative.shape),
            "dtype": str(alternative.dtype),
        }
    )
    derived.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = record.pipeline_fingerprint
    group.attrs[TARGET_MATERIALIZATIONS_ATTR] = {record.array_name: record.to_dict()}
    values = data.target(tracks=["t_x"], sequences=["s_b", "s_c"], array="target__alt")

    torch.testing.assert_close(torch.from_numpy(values), torch.from_numpy(alternative[np.ix_([3, 0], range(5), [1])]))
    with pytest.raises(KeyError, match=r"'target__missing' is not stored; available: \['target', 'target__alt'"):
        data.target(array="target__missing")
    for name in ("target__tracks_first", "target__flat"):
        with pytest.raises(ValueError, match=rf"{name}.*needs \(N=5, output_bins, C=4\)"):
            data.target(array=name)

    reversed_record = record.to_dict()
    reversed_record["track_names"] = list(reversed(TRACK_IDS))
    group.attrs[TARGET_MATERIALIZATIONS_ATTR] = {record.array_name: reversed_record}
    with pytest.raises(ValueError, match="track order.*tracks annotation track_id"):
        data.target(tracks=["t_x"], array="target__alt")


def test_target_keeps_rank_for_empty_selections(value_store: str) -> None:
    data = Data(value_store)

    assert data.target(tracks=[]).shape == (len(SEQUENCE_IDS), OUTPUT_BINS, 0)
    assert data.select(sequences=data.sequences["group"] == "z").target().shape == (0, OUTPUT_BINS, len(TRACK_IDS))
    assert data.select(tracks=[]).tracks.columns.tolist() == ["track_id"]


def test_opening_and_species_selection_read_no_values(
    value_store: str, reads: list[tuple[str, tuple[int, ...]]]
) -> None:
    data = Data(value_store).select(species="human")

    assert data.input_length == INPUT_LENGTH
    assert reads == []


def test_selection_reads_no_target_payload_and_value_reads_are_bounded(
    value_store: str, reads: list[tuple[str, tuple[int, ...]]]
) -> None:
    group = zarr.open_group(value_store, mode="a")["human"]
    group.create_array("target__alt", data=np.zeros((len(SEQUENCE_IDS), 2, len(TRACK_IDS))))
    view = Data(value_store).select(tracks=["t_y", "t_x"], sequences=["s_d", "s_a", "s_e"])
    _ = view.tracks, view.sequences

    assert not [path for path, _ in reads if path.startswith("human/target")]
    reads.clear()

    view.seq()
    view.target()

    assert reads == [("human/seq", (3, INPUT_LENGTH)), ("human/target", (3, OUTPUT_BINS, 2))]


def test_value_reads_that_do_not_fit_in_memory_fail_before_reading(
    value_store: str, reads: list[tuple[str, tuple[int, ...]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    view = Data(value_store).select(tracks=["t_y", "t_x"], sequences=["s_d", "s_a", "s_e"])
    _ = view.tracks, view.sequences
    # int8 storage read plus the int64 result: 3 x 7 x (1 + 8) bytes.
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: 3 * INPUT_LENGTH * 9 - 1)
    reads.clear()

    with pytest.raises(MemoryError, match=r"\[human\] reading 'seq' as 3 x 7 int64 needs about .*select fewer"):
        view.seq()
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: 3 * OUTPUT_BINS * 2 * 4 - 1)  # float32 target
    with pytest.raises(MemoryError, match=r"\[human\] reading 'target' as 3 x 3 x 2 float32 needs about"):
        view.target(array="target")
    assert reads == []

    monkeypatch.setattr(memory, "available_memory_bytes", lambda: 3 * INPUT_LENGTH * 9)
    assert view.seq().shape == (3, INPUT_LENGTH)


def test_track_selection_and_target_need_no_sequence_verification(
    value_store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("track-only selection verified stored sequences")

    monkeypatch.setattr(dataset_store, "_stored_sequence_hashes", fail)

    view = Data(value_store).select(tracks=["t_w"])

    assert view.target().shape == (len(SEQUENCE_IDS), OUTPUT_BINS, 1)
    assert view.seq().shape == (len(SEQUENCE_IDS), INPUT_LENGTH)


def test_sequence_selection_still_verifies_stored_dna(value_store: str) -> None:
    data = Data(value_store)
    seq = zarr.open_group(value_store, mode="a")["human"]["seq"]
    seq[2] = (np.asarray(seq[2]) + 1) % NUM_BASES

    with pytest.raises(InvalidAnnotationError, match="does not match stored seq"):
        data.select(sequences=["s_e"])
    with pytest.raises(InvalidAnnotationError, match="does not match stored seq"):
        data.seq(ids=["s_e"])


def test_derived_views_reuse_the_verified_source_annotation(value_store: str, monkeypatch: pytest.MonkeyPatch) -> None:
    data = Data(value_store)
    _ = data.sequences

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("derived view re-verified stored sequences")

    monkeypatch.setattr(dataset_store, "_stored_sequence_hashes", fail)
    view = data.select(sequences=["s_b", "s_c"])

    assert view.seq(ids=["s_c"]).shape == (1, INPUT_LENGTH)
    assert view.target(sequences=["s_b"]).shape == (1, OUTPUT_BINS, len(TRACK_IDS))


def test_isel_selects_positions_within_the_current_view(value_store: str) -> None:
    data = Data(value_store)
    view = data.select(sequences=["s_d", "s_a", "s_e"])  # stored row labels 4, 1, 2

    first = view.isel(sequences=[0])  # the first row shown, not stored row 0 ("s_c")

    assert first.sequences["id"].tolist() == ["s_d"]
    assert first.sequences.index.tolist() == [4]
    np.testing.assert_array_equal(first.seq(), view.seq()[[0]])
    reordered = data.isel(tracks=np.array([3, 1]), sequences=range(2))
    assert reordered.tracks["track_id"].tolist() == ["t_w", "t_x"]
    assert reordered.sequences["id"].tolist() == ["s_c", "s_a"]
    np.testing.assert_array_equal(reordered.target(), data.target()[:2][:, :, [3, 1]])
    assert data.isel(tracks=[]).target().shape == (len(SEQUENCE_IDS), OUTPUT_BINS, 0)
    assert data.sequences["id"].tolist() == list(SEQUENCE_IDS)


@pytest.mark.parametrize(
    ("positions", "error", "match"),
    [
        ([3], IndexError, r"zero-based within this view of 3 sequences; out of range: \[3\]"),
        ([-1], IndexError, r"out of range: \[-1\]"),
        ([0, 0], ValueError, r"requested once; duplicated: \[0\]"),
        (["s_a"], TypeError, r"positions must be integers; got str 's_a'\. Use data\.select"),
        ([True], TypeError, "positions must be integers; got bool"),
        ([0.0], TypeError, "positions must be integers; got float"),
        ("0", TypeError, "sequence of zero-based positions"),
        (pd.Series([0]), TypeError, r"Use data\.select\(sequences=\.\.\.\) for IDs or a boolean Series"),
    ],
)
def test_isel_rejects_invalid_positions(value_store: str, positions: object, error: type, match: str) -> None:
    view = Data(value_store).select(sequences=["s_d", "s_a", "s_e"])

    with pytest.raises(error, match=match):
        view.isel(sequences=positions)  # type: ignore[arg-type]


def test_isel_is_per_species(multi_species_store: str) -> None:
    with pytest.raises(ValueError, match=r"Data\.isel\(tracks=\.\.\., sequences=\.\.\.\) is per-species"):
        Data(multi_species_store).isel(tracks=[0])


@pytest.mark.parametrize("storage, bytes_per_base", [("int8", 9), ("int64", 8), ("float32", 42)])
def test_seq_memory_budget_matches_conversion_path(
    tmp_path: Path,
    reads: list[tuple[str, tuple[int, ...]]],
    monkeypatch: pytest.MonkeyPatch,
    storage: str,
    bytes_per_base: int,
) -> None:
    expected = np.array([[N_INDEX, PADDING_INDEX]], dtype=np.int64)
    values = np.array([[ONEHOT_N, ONEHOT_PAD]], dtype=storage) if storage == "float32" else expected.astype(storage)
    group = zarr.open_group(str(tmp_path / "seq.zarr"), mode="w")
    group.create_array("seq", data=values)
    needed = expected.size * bytes_per_base
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: needed - 1)
    reads.clear()
    with pytest.raises(MemoryError, match="select fewer sequences"):
        dataset_store.read_seq(group, slice(None), label="[human]")
    assert reads == []

    monkeypatch.setattr(memory, "available_memory_bytes", lambda: needed)
    actual = dataset_store.read_seq(group, slice(None), label="[human]")
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.int64


def test_positional_selection_scales_to_large_views() -> None:
    from regrex.api.data import _positional_labels

    frame = pd.DataFrame(index=pd.RangeIndex(100_000))
    start = perf_counter()
    selected = _positional_labels(frame, range(len(frame) - 1, -1, -1), axis="sequences", label="isel")
    elapsed = perf_counter() - start
    assert selected.equals(frame.index[::-1])
    # A generous ceiling for a linear scan; repeated list.count takes about a minute.
    assert elapsed < 10, f"Selecting 100,000 positions took {elapsed:.1f}s"


def test_select_duplicate_diagnostics_are_bounded(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    data = Data(make_store(tmp_path / "duplicates.zarr", n_sequences=8))
    ids = data.sequences["id"].tolist()
    caplog.clear()

    with pytest.raises(ValueError) as error:
        data.select(sequences=ids + ids)

    assert f"duplicated: {ids[:5]}" in str(error.value)
    assert str(error.value) in caplog.messages
    assert all(identifier not in caplog.text for identifier in ids[5:])
