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

import regrex.utils.memory as memory
from regrex import Data
from regrex.data.storage import annotation_storage, dataset_store, sequence_integrity, store_arrays
from regrex.data.storage.annotation_access import add_annotation_variable, add_split
from regrex.data.storage.annotations import InvalidAnnotationError, MissingAnnotationError
from regrex.data.storage.target_storage import (
    TARGET_MATERIALIZATIONS_ATTR,
    TARGET_METADATA_ATTR,
    TARGET_PIPELINE_FINGERPRINT_ATTR,
    TargetMaterializationRecord,
    publish_target_metadata,
)
from regrex.data.targets.target_processing import TARGET_PROCESSING_SCHEMA_VERSION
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

    monkeypatch.setattr(annotation_storage, "_read_annotation", fail)
    monkeypatch.setattr(sequence_integrity, "_iter_stored_sequence_hashes", fail)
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

    with (
        caplog.at_level(logging.ERROR),
        pytest.raises(ValueError, match=r"target kind is undeclared for \['target__raw'\]"),
    ):
        _ = Data(store).target_metadata
    assert "publish_target_metadata(store, 'human'" in caplog.text


def test_undeclared_stored_metadata_opens_previews_and_raises_on_access(
    store: str, caplog: pytest.LogCaptureFixture
) -> None:
    data = Data(store)

    human = data.preview()["species"]["human"]  # type: ignore[index]
    assert human["target_metadata"] == {"target": {"kind": None, "output_bins": 2, "num_tracks": 2}}
    assert human["stranded"] is None
    assert human["undeclared"] == ("target_metadata.target.kind", "stranded")
    with (
        caplog.at_level(logging.ERROR),
        pytest.raises(ValueError, match=r"\[human\] target kind is undeclared") as error,
    ):
        _ = data.target_metadata
    assert "['target']" in str(error.value) and "publish_target_metadata(store, 'human'" in str(error.value)
    assert str(error.value) in caplog.messages
    with pytest.raises(ValueError, match=r"\[human\] strandedness is undeclared.*add_annotation_variable"):
        _ = data.stranded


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

    monkeypatch.setattr(sequence_integrity, "_iter_stored_sequence_hashes", fail)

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

    monkeypatch.setattr(sequence_integrity, "_iter_stored_sequence_hashes", fail)
    view = data.select(sequences=["s_b", "s_c"])

    assert view.seq(ids=["s_c"]).shape == (1, INPUT_LENGTH)
    assert view.target(sequences=["s_b"]).shape == (1, OUTPUT_BINS, len(TRACK_IDS))


@pytest.mark.parametrize("declare_strand", [False, True])
def test_isel_preview_reads_no_sequence_annotations_or_payload(
    value_store: str,
    reads: list[tuple[str, tuple[int, ...]]],
    monkeypatch: pytest.MonkeyPatch,
    declare_strand: bool,
) -> None:
    if declare_strand:
        add_annotation_variable(
            value_store, "human", "tracks", "strand", ["+", ".", "-", "."], description="Strand.", role="strand"
        )
    reads.clear()

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("positional selection scanned stored DNA")

    monkeypatch.setattr(sequence_integrity, "_iter_stored_sequence_hashes", fail)
    if not declare_strand:
        monkeypatch.setattr(annotation_storage, "_read_annotation", fail)

    view = Data(value_store).isel(sequences=[4, 1, 2], tracks=[3, 1]).isel(sequences=[2, 0])
    assert reads == []
    human = view.preview()["species"]["human"]  # type: ignore[index]

    assert human["num_sequences"] == 2
    assert human["num_tracks"] == 2
    assert human["target_metadata"]["target"]["num_tracks"] == 2
    assert human["stranded"] is (False if declare_strand else None)
    if declare_strand:
        assert reads
        assert all(path.startswith("human/annotations/tracks/") for path, _ in reads), reads
    else:
        assert reads == []


def test_nested_isel_keeps_order_and_owns_positions(value_store: str) -> None:
    data = Data(value_store)
    requested = np.array([4, 1, 2])
    view = data.isel(sequences=requested, tracks=[3, 1, 2])
    requested[:] = 0
    nested = view.isel(sequences=[2, 0], tracks=[1, 0])
    unchanged = nested.isel()

    assert unchanged is not nested
    assert unchanged.config == nested.config
    assert nested.config["selection"]["sequences"] == [2, 4]  # type: ignore[index]
    assert nested.config["selection"]["tracks"] == [1, 3]  # type: ignore[index]
    assert nested.sequences["id"].tolist() == ["s_e", "s_d"]
    assert nested.sequences.index.tolist() == [2, 4]
    assert nested.tracks["track_id"].tolist() == ["t_x", "t_w"]
    np.testing.assert_array_equal(nested.seq(), data.seq()[[2, 4]])
    np.testing.assert_array_equal(nested.target(), data.target()[[2, 4]][:, :, [1, 3]])
    assert view.sequences["id"].tolist() == ["s_d", "s_a", "s_e"]
    assert view.tracks["track_id"].tolist() == ["t_w", "t_x", "t_y"]
    assert data.sequences["id"].tolist() == list(SEQUENCE_IDS)


def test_nested_empty_isel_keeps_empty_axes(value_store: str, reads: list[tuple[str, tuple[int, ...]]]) -> None:
    data = Data(value_store)
    empty = data.isel(sequences=[4, 1], tracks=[3, 1]).isel(sequences=[], tracks=[])
    nested = empty.isel(sequences=[], tracks=[])

    human = nested.preview()["species"]["human"]  # type: ignore[index]
    assert human["num_sequences"] == human["num_tracks"] == 0
    assert nested.config["selection"]["sequences"] == []  # type: ignore[index]
    assert nested.config["selection"]["tracks"] == []  # type: ignore[index]
    for axis in ("sequences", "tracks"):
        with pytest.raises(IndexError, match=rf"this view of 0 {axis}"):
            nested.isel(**{axis: [0]})
    assert reads == []
    assert nested.seq().shape == (0, INPUT_LENGTH)
    assert nested.seq(as_str=True) == []
    assert nested.target().shape == (0, OUTPUT_BINS, 0)
    assert nested.sequences.empty and nested.tracks.empty
    assert nested.sequences.columns.tolist() == data.sequences.columns.tolist()
    assert nested.tracks.columns.tolist() == data.tracks.columns.tolist()


def test_isel_defers_but_does_not_weaken_full_sequence_verification(value_store: str) -> None:
    seq = zarr.open_group(value_store, mode="a")["human"]["seq"]
    # Corruption outside the selection must still fail explicit annotation/ID access.
    seq[0] = (np.asarray(seq[0]) + 1) % NUM_BASES
    view = Data(value_store).isel(sequences=[4, 1])

    assert view.preview()["species"]["human"]["num_sequences"] == 2  # type: ignore[index]
    with pytest.raises(InvalidAnnotationError, match="does not match stored seq"):
        _ = view.sequences
    with pytest.raises(InvalidAnnotationError, match="does not match stored seq"):
        view.select(sequences=["s_d"])
    with pytest.raises(InvalidAnnotationError, match="does not match stored seq"):
        view.seq(ids=["s_d"])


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
def test_isel_rejects_invalid_positions(
    value_store: str,
    positions: object,
    error: type,
    match: str,
    reads: list[tuple[str, tuple[int, ...]]],
) -> None:
    view = Data(value_store).isel(sequences=[4, 1, 2])

    with pytest.raises(error, match=match):
        view.isel(sequences=positions)  # type: ignore[arg-type]
    assert reads == []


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
        store_arrays.read_seq(group, slice(None), label="[human]")
    assert reads == []

    monkeypatch.setattr(memory, "available_memory_bytes", lambda: needed)
    actual = store_arrays.read_seq(group, slice(None), label="[human]")
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.int64


def test_positional_selection_scales_to_large_views() -> None:
    from regrex.data.storage.data_view import check_positions

    count = 100_000
    start = perf_counter()
    selected = check_positions(
        range(count - 1, -1, -1), count, axis="sequences", label="isel", within="this view", hint="Use positions."
    )
    elapsed = perf_counter() - start
    np.testing.assert_array_equal(selected, np.arange(count - 1, -1, -1))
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


@pytest.fixture
def paper_store(tmp_path: Path) -> str:
    """Synthetic two-species store: human C=3 with all four geometry variables; marmoset C=2 without."""
    path = tmp_path / "paper.zarr"
    human_sequences = pd.DataFrame(
        {
            "id": ["h0", "h1", "h2"],
            "chromosome": ["chr1", "chr2", "chr3"],
            "start": [0, 0, 0],
            "end": [8, 8, 8],
            "left_pad": [0, 1, 0],
            "right_pad": [0, 0, 2],
            "tgt_n_left_invalid": [0, 1, 0],
            "tgt_n_right_invalid": [0, 0, 1],
        }
    )
    make_store(path, species="human", sequences=human_sequences, output_bins=4, track_ids=("D1", "D2", "t3"))
    make_store(path, species="marmoset", n_sequences=3, output_bins=4, track_ids=("D1", "D2"), seed=1)
    publish_target_metadata(path, "human", {"target": {"kind": "continuous"}})
    publish_target_metadata(path, "marmoset", {"target": {"kind": "continuous"}})
    add_annotation_variable(
        path, "human", "tracks", "strand", [".", ".", "."], description="Signal strand (. = unstranded)", role="strand"
    )
    return str(path)


def test_packet_example_declares_targets_strand_and_mask_per_species(paper_store: str) -> None:
    data = Data(paper_store)

    assert data.preview()["species"]["marmoset"]["undeclared"] == ("stranded",)  # type: ignore[index]
    human = data.select(species="human", tracks=["D1", "D2"])
    assert human.target_metadata == {"target": {"kind": "continuous", "output_bins": 4, "num_tracks": 2}}
    assert human.stranded is False
    assert human.has_target_mask is True
    marmoset = data.select(species="marmoset", tracks=["D1", "D2"])
    assert marmoset.target_metadata["target"]["num_tracks"] == 2
    assert data.select(species="human").target_metadata["target"]["num_tracks"] == 3
    assert marmoset.has_target_mask is False
    with pytest.raises(ValueError, match=r"\[marmoset\] strandedness is undeclared.*role='strand'"):
        _ = marmoset.stranded


def test_multi_species_metadata_access_requires_species_selection(paper_store: str) -> None:
    data = Data(paper_store)

    for accessor in ("target_metadata", "stranded", "has_target_mask"):
        with pytest.raises(ValueError, match=rf"Data\.{accessor} is per-species.*select\(species="):
            getattr(data, accessor)


def test_stranded_is_any_selected_stranded_track(paper_store: str) -> None:
    add_annotation_variable(
        paper_store, "human", "tracks", "strand", ["+", ".", "-"], description="Strand.", role="strand", overwrite=True
    )
    human = Data(paper_store).select(species="human")

    assert human.stranded is True
    assert human.select(tracks=["D2"]).stranded is False
    assert human.select(tracks=["D2", "t3"]).stranded is True
    assert human.select(tracks=human.tracks["track_id"] == "none").stranded is False  # zero tracks


def test_preview_spans_species_and_reads_only_the_tracks_annotation_with_a_strand_role(
    paper_store: str, reads: list[tuple[str, tuple[int, ...]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("preview verified stored sequences")

    monkeypatch.setattr(sequence_integrity, "_iter_stored_sequence_hashes", fail)
    data = Data(paper_store)
    reads.clear()

    preview = data.preview()

    assert preview["source"] == "store" and preview["path"] == paper_store
    assert preview["species"] == {
        "human": {
            "num_sequences": 3,
            "num_tracks": 3,
            "input_length": 8,
            "target_metadata": {"target": {"kind": "continuous", "output_bins": 4, "num_tracks": 3}},
            "split_options": ("chromosome",),
            "stranded": False,
            "has_target_mask": True,
            "undeclared": (),
            "split": None,
        },
        "marmoset": {
            "num_sequences": 3,
            "num_tracks": 2,
            "input_length": 8,
            "target_metadata": {"target": {"kind": "continuous", "output_bins": 4, "num_tracks": 2}},
            "split_options": ("chromosome",),
            "stranded": None,
            "has_target_mask": False,
            "undeclared": ("stranded",),
            "split": None,
        },
    }
    assert reads, "the declared human strand role needs the tracks annotation"
    assert all(path.startswith("human/annotations/tracks/") for path, _ in reads), reads


def test_preview_without_strand_roles_reads_no_values(
    paper_store: str, reads: list[tuple[str, tuple[int, ...]]]
) -> None:
    view = Data(paper_store).select(species="marmoset", tracks=["D2"])
    reads.clear()

    marmoset = view.preview()["species"]["marmoset"]  # type: ignore[index]

    assert marmoset["num_tracks"] == 1 and marmoset["target_metadata"]["target"]["num_tracks"] == 1
    assert (view.target_metadata["target"]["kind"], view.has_target_mask, view.split_options) == (
        "continuous",
        False,
        ("chromosome",),
    )
    assert reads == []


def _publish_derived(store: str) -> None:
    """Publish a derived ``target__log`` array with a materialization record on the human group."""
    group = zarr.open_group(store, mode="a")["human"]
    derived = group.create_array("target__log", data=np.zeros((3, 4, 3), dtype=np.float32))
    derived.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = "fp-log"
    group.attrs[TARGET_MATERIALIZATIONS_ATTR] = {
        "target__log": {
            "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
            "array_name": "target__log",
            "source_array": "target",
            "source_sha256": "abc",
            "input_space": "source",
            "output_space": "log1p",
            "pipeline_fingerprint": "fp-log",
            "materialization_fingerprint": "mat-log",
            "track_names": ["D1", "D2", "t3"],
            "shape": [3, 4, 3],
            "dtype": "float32",
        }
    }


def test_derived_arrays_stay_undeclared_and_report_recorded_processing(paper_store: str) -> None:
    _publish_derived(paper_store)
    human = Data(paper_store).select(species="human")

    assert human.preview()["species"]["human"]["undeclared"] == ("target_metadata.target__log.kind",)  # type: ignore[index]
    with pytest.raises(ValueError, match=r"undeclared for \['target__log'\]"):
        _ = human.target_metadata

    publish_target_metadata(paper_store, "human", {"target__log": {"kind": "continuous"}})
    targets = Data(paper_store).select(species="human", tracks=["t3"]).target_metadata
    assert targets == {
        "target": {"kind": "continuous", "output_bins": 4, "num_tracks": 1},
        "target__log": {
            "kind": "continuous",
            "output_bins": 4,
            "num_tracks": 1,
            "processing": {
                "source_array": "target",
                "input_space": "source",
                "output_space": "log1p",
                "pipeline_fingerprint": "fp-log",
            },
        },
    }


def test_categorical_class_order_is_reported_and_caller_owned(paper_store: str) -> None:
    publish_target_metadata(
        paper_store, "human", {"target": {"kind": "categorical", "class_order": ["low", "high"]}}, replace=True
    )
    human = Data(paper_store).select(species="human")

    targets = human.target_metadata
    assert targets["target"] == {
        "kind": "categorical",
        "output_bins": 4,
        "num_tracks": 3,
        "class_order": ("low", "high"),
    }
    targets["target"]["kind"] = "changed"  # type: ignore[index]
    assert human.target_metadata["target"]["kind"] == "categorical"


def test_invalid_declarations_fail_at_open_with_the_memory_message(paper_store: str) -> None:
    zarr.open_group(paper_store, mode="a")["human"].attrs[TARGET_METADATA_ATTR] = {"target": {"kind": "categorical"}}
    with pytest.raises(ValueError, match="categorical target 'target' requires class_order") as stored:
        Data(paper_store)
    with pytest.raises(ValueError, match="categorical target 'target' requires class_order") as memory:
        Data.from_arrays(
            np.zeros((1, 4), dtype=np.int8),
            np.zeros((1, 1, 1)),
            tracks=pd.DataFrame({"track_id": ["D1"]}),
            sequences=pd.DataFrame({"id": ["s0"]}),
            species="human",
            target_metadata={"target": {"kind": "categorical"}},  # type: ignore[typeddict-item]
        )
    assert paper_store in str(stored.value) and "[human]" in str(stored.value)
    suffix = "categorical target 'target' requires class_order, the declared class names in order."
    assert str(stored.value).endswith(suffix) and str(memory.value).endswith(suffix)


def test_invalid_strand_values_fail_at_tracks_verification(paper_store: str) -> None:
    root = zarr.open_group(paper_store, mode="a")
    entry = dataset_store.read_inventory(root).entry_for("human", "tracks")
    assert entry is not None
    root[entry.path]["strand"][:] = np.array(["forward", ".", "."], dtype=object)
    human = Data(paper_store).select(species="human")  # opening reads roles only

    with pytest.raises(InvalidAnnotationError, match=r"unknown strand value\(s\) \['forward'\]"):
        _ = human.stranded


def test_partial_geometry_fails_at_open(tmp_path: Path) -> None:
    sequences = pd.DataFrame(
        {
            "id": ["a", "b"],
            "chromosome": ["chr1", "chr1"],
            "start": [0, 8],
            "end": [8, 16],
            "tgt_n_left_invalid": [0, 0],
        }
    )
    path = make_store(tmp_path / "partial.zarr", sequences=sequences)

    with pytest.raises(InvalidAnnotationError, match="incomplete target-invalidity metadata"):
        Data(path)


def test_split_options_follow_declared_split_roles_only(paper_store: str) -> None:
    add_annotation_variable(paper_store, "marmoset", "sequences", "fold", ["train", "val", "test"], description="Fold.")
    assert Data(paper_store).select(species="marmoset").split_options == ("chromosome",)
    add_split(paper_store, "marmoset", "fold", ["train", "val", "test"], description="Fold.", overwrite=True)
    assert Data(paper_store).select(species="marmoset").split_options == ("chromosome", "fold")
