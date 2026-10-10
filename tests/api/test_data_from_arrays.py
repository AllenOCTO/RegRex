"""In-memory ``Data.from_arrays`` construction, ownership, selection and value reads."""

import copy
import gc
import logging
import pickle
from collections.abc import Callable
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import pytest
import torch
import zarr

import regrex.utils.memory as memory
from regrex import Data
from regrex.data import annotations as ann
from regrex.data.annotation_access import add_annotation_variable, add_split, publish_frame
from regrex.data.annotations import InvalidAnnotationError
from regrex.data.dataset_store import SEQUENCE_HASH_VARIABLE
from regrex.data.target_storage import publish_target_metadata
from regrex.utils.sequence_encoding import N_INDEX, PADDING_INDEX
from tests.data.store_helpers import make_store

SPECIES = "human"
# Non-sorted IDs and unequal geometry so alignment bugs cannot hide behind symmetric shapes.
SEQUENCE_IDS = ["s_c", "s_a", "s_e", "s_b"]
TRACK_IDS = ["t_z", "t_x", "t_y"]
DNA = np.array(
    [
        [0, 1, 2, 3, 0],
        [N_INDEX, 3, 2, 1, 0],
        [PADDING_INDEX, 0, 0, 1, PADDING_INDEX],
        [3, 3, N_INDEX, 2, 2],
    ],
    dtype=np.int8,
)
DNA_STRINGS = ["ACGTA", "NTGCA", ".AAC.", "TTNGG"]
N_ROWS, INPUT_LENGTH = DNA.shape
N_TRACKS = len(TRACK_IDS)


def _target(output_bins: int, offset: float = 0.0) -> np.ndarray:
    size = N_ROWS * output_bins * N_TRACKS
    return (np.arange(size, dtype=np.float32).reshape(N_ROWS, output_bins, N_TRACKS) - size / 2) / 4 + offset


def _sequences() -> pd.DataFrame:
    # A non-default index: it must be ignored, not used as IDs or row labels.
    return pd.DataFrame(
        {
            "id": SEQUENCE_IDS,
            "chromosome": ["chr2", "chr1", "chr1", "chrX"],
            "start": [100, 0, 500, 40],
            "end": [105, 5, 505, 45],
            "fold": ["f1", "f0", "f1", "f0"],
            "split": ["train", "val", "test", "train"],
        },
        index=["w", "x", "y", "z"],
    )


def _tracks() -> pd.DataFrame:
    return pd.DataFrame({"track_id": TRACK_IDS, "assay": ["atac", "rna", "atac"]}, index=[10, 20, 30])


def _data(**overrides: object) -> Data:
    arguments: dict[str, object] = {
        "seq": DNA,
        "targets": _target(2),
        "tracks": _tracks(),
        "sequences": _sequences(),
        "species": SPECIES,
        "target_metadata": {"target": {"kind": "continuous"}},
    }
    arguments.update(overrides)
    return Data.from_arrays(**arguments)  # type: ignore[arg-type]


def _multi_target_data() -> Data:
    return _data(
        targets={"target": _target(2), "target__classes": np.array(_target(5) > 0, dtype=np.int64)},
        target_metadata={
            "target": {"kind": "counts"},
            "target__classes": {"kind": "categorical", "class_order": ["high", "low", "mid"]},
        },
    )


def test_single_target_exposes_metadata_annotations_and_exact_values() -> None:
    data = _data()

    assert data.species == (SPECIES,)
    assert data.input_length == INPUT_LENGTH
    pd.testing.assert_frame_equal(data.tracks, _tracks().reset_index(drop=True))
    # As for stored data, publication adds the per-row DNA hash.
    assert data.sequences[SEQUENCE_HASH_VARIABLE].str.len().eq(64).all()
    pd.testing.assert_frame_equal(
        data.sequences.drop(columns=SEQUENCE_HASH_VARIABLE), _sequences().reset_index(drop=True)
    )
    assert data.target_metadata == {"target": {"kind": "continuous", "output_bins": 2, "num_tracks": N_TRACKS}}

    seq = data.seq()
    assert seq.dtype == np.int64
    np.testing.assert_array_equal(seq, DNA.astype(np.int64))
    assert data.seq(as_str=True) == DNA_STRINGS
    target = data.target()
    assert target.dtype == np.float32
    np.testing.assert_array_equal(target, _target(2))


def test_multi_target_arrays_keep_their_own_bins_kind_and_class_order() -> None:
    data = _multi_target_data()

    assert data.target_metadata == {
        "target": {"kind": "counts", "output_bins": 2, "num_tracks": N_TRACKS},
        "target__classes": {
            "kind": "categorical",
            "output_bins": 5,
            "num_tracks": N_TRACKS,
            "class_order": ("high", "low", "mid"),
        },
    }
    classes = data.target(array="target__classes")
    # Values are returned as supplied: no one-hot or class-index interpretation.
    assert classes.dtype == np.int64
    np.testing.assert_array_equal(classes, np.array(_target(5) > 0, dtype=np.int64))
    np.testing.assert_array_equal(data.target(), _target(2))
    with pytest.raises(KeyError, match=r"'target__peaks' is not stored; available: \['target', 'target__classes'\]"):
        data.target(array="target__peaks")


def test_cpu_tensor_inputs_are_snapshotted_as_numpy() -> None:
    seq = torch.from_numpy(DNA.astype(np.int64))
    target = torch.from_numpy(_target(2)).requires_grad_()
    data = _data(seq=seq, targets=target)
    with torch.no_grad():
        seq[0, 0] = 3
        target[0, 0, 0] = 99.0

    np.testing.assert_array_equal(data.seq(), DNA.astype(np.int64))
    np.testing.assert_array_equal(data.target(), _target(2))
    assert isinstance(data.target(), np.ndarray)


def test_owner_example_selects_ids_and_tracks_and_reads_matching_values() -> None:
    data = _multi_target_data()

    view = data.select(sequences=["s_e", "s_c"], tracks=["t_y", "t_z"])

    assert view.sequences["id"].tolist() == ["s_e", "s_c"]
    assert view.sequences.index.tolist() == [2, 0]
    assert view.tracks["track_id"].tolist() == ["t_y", "t_z"]
    assert view.seq(as_str=True) == [DNA_STRINGS[2], DNA_STRINGS[0]]
    np.testing.assert_array_equal(view.target(), _target(2)[[2, 0]][:, :, [2, 0]])
    np.testing.assert_array_equal(
        view.target(array="target__classes"), np.array(_target(5) > 0, dtype=np.int64)[[2, 0]][:, :, [2, 0]]
    )
    assert {name: entry["num_tracks"] for name, entry in view.target_metadata.items()} == {
        "target": 2,
        "target__classes": 2,
    }
    # The source view is unchanged.
    assert data.sequences["id"].tolist() == SEQUENCE_IDS


def test_boolean_series_align_by_label_and_keep_view_order() -> None:
    data = _data()
    mask = (data.sequences["chromosome"] == "chr1").sample(frac=1.0, random_state=0)

    view = data.select(sequences=mask)

    assert view.sequences["id"].tolist() == ["s_a", "s_e"]
    np.testing.assert_array_equal(view.target(), _target(2)[[1, 2]])
    atac = data.select(tracks=data.tracks["assay"] == "atac")
    assert atac.tracks["track_id"].tolist() == ["t_z", "t_y"]
    np.testing.assert_array_equal(atac.target(sequences=["s_b"]), _target(2)[[3]][:, :, [0, 2]])


def test_chained_selection_narrows_and_never_widens() -> None:
    data = _data()
    first = data.select(sequences=["s_b", "s_a", "s_c"])

    second = first.select(sequences=first.sequences["id"] != "s_a")

    assert second.sequences["id"].tolist() == ["s_b", "s_c"]
    assert second.seq(as_str=True) == [DNA_STRINGS[3], DNA_STRINGS[0]]
    with pytest.raises(KeyError, match=r"not in this Data view \(2 sequences\).*s_e"):
        second.select(sequences=["s_e"])
    with pytest.raises(ValueError, match="exactly the row labels"):
        second.select(sequences=data.sequences["id"] == "s_b")
    assert data.select(species=SPECIES).sequences["id"].tolist() == SEQUENCE_IDS


@pytest.mark.parametrize(
    ("select", "error", "match"),
    [
        (lambda data: data.select(species="mouse"), KeyError, r"'mouse' is not in this Data view.*\['human'\]"),
        (lambda data: data.select(sequences=["s_a", "missing"]), KeyError, r"1 id value\(s\).*'missing'"),
        (lambda data: data.select(tracks=["t_x", "t_x"]), ValueError, "requested once"),
        (lambda data: data.select(sequences=[0]), TypeError, "Row numbers are not IDs"),
        (lambda data: data.select(sequences=data.sequences["start"]), TypeError, "must be boolean"),
        (
            lambda data: data.select(sequences=pd.Series([True, None, False, True], dtype="boolean")),
            ValueError,
            "missing values",
        ),
        (
            lambda data: data.select(tracks=pd.Series([True, False], index=[0, 1])),
            ValueError,
            r"1 missing.*0 extra",
        ),
        (lambda data: data.seq(ids=data.sequences["id"] == "s_a"), TypeError, "takes sequence IDs"),
    ],
)
def test_invalid_selections_fail_like_stored_data(
    select: Callable[[Data], object], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        select(_data())


def test_caller_inputs_mutated_after_construction_do_not_change_data() -> None:
    seq = DNA.copy()
    target = _target(2)
    tracks = _tracks()
    sequences = _sequences()
    class_order = ["high", "low"]
    metadata = {"target": {"kind": "categorical", "class_order": class_order}}
    data = _data(seq=seq, targets=target, tracks=tracks, sequences=sequences, target_metadata=metadata)
    view = data.select(sequences=["s_e", "s_a"])

    seq[:] = 0
    target[:] = 0
    tracks.loc[10, "track_id"] = "changed"
    sequences.loc["y", "id"] = "changed"
    sequences.drop(columns="fold", inplace=True)
    sequences.sort_values("start", inplace=True)
    class_order.append("mid")
    metadata["target"]["kind"] = "counts"

    for current, rows in ((data, slice(None)), (view, [2, 1])):
        np.testing.assert_array_equal(current.seq(), DNA.astype(np.int64)[rows])
        np.testing.assert_array_equal(current.target(), _target(2)[rows])
        assert current.target_metadata["target"]["kind"] == "categorical"
        assert current.target_metadata["target"]["class_order"] == ("high", "low")
    assert data.tracks["track_id"].tolist() == TRACK_IDS
    pd.testing.assert_frame_equal(
        data.sequences.drop(columns=SEQUENCE_HASH_VARIABLE), _sequences().reset_index(drop=True)
    )


def test_returned_values_annotations_and_metadata_are_caller_owned() -> None:
    data = _data()
    view = data.select(tracks=["t_x"])

    for current in (data, view):
        current.seq()[:] = 0
        current.target()[:] = 0
        tracks, sequences = current.tracks, current.sequences
        tracks.loc[:, "track_id"] = "changed"
        sequences.loc[:, "id"] = "changed"
        entry = current.target_metadata["target"]
        entry["kind"] = "counts"  # type: ignore[index]

    np.testing.assert_array_equal(data.seq(), DNA.astype(np.int64))
    np.testing.assert_array_equal(data.target(), _target(2))
    np.testing.assert_array_equal(view.target(), _target(2)[:, :, [1]])
    assert data.tracks["track_id"].tolist() == TRACK_IDS
    assert view.tracks["track_id"].tolist() == ["t_x"]
    assert data.sequences["id"].tolist() == SEQUENCE_IDS
    assert data.target_metadata["target"]["kind"] == view.target_metadata["target"]["kind"] == "continuous"


@pytest.mark.parametrize("axis", ["tracks", "sequences"])
@pytest.mark.parametrize("cell", [["original"], {"source": "original"}])
def test_annotation_columns_must_hold_stored_value_types(axis: str, cell: object) -> None:
    tables = {"tracks": _tracks(), "sequences": _sequences()}
    tables[axis]["labels"] = [cell for _ in range(len(tables[axis]))]

    with pytest.raises(InvalidAnnotationError, match=rf"\[human\] {axis} annotation 'labels': string values"):
        _data(**tables)


def test_construction_and_reads_write_nothing_and_generate_no_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    data = _data()
    data.select(sequences=["s_a"]).seq()
    data.target(tracks=["t_y"])
    data.preview()

    # Split and fold columns stay plain annotations; no split role is inferred from their names.
    assert data.sequences[["fold", "split"]].to_dict("list") == {
        "fold": ["f1", "f0", "f1", "f0"],
        "split": ["train", "val", "test", "train"],
    }
    assert data.split_options == ("chromosome",)
    for operation in (data.load, lambda: data.to_zarr(tmp_path / "out.zarr")):
        with pytest.raises(NotImplementedError, match="contract-only scaffolding"):
            operation()
    assert not list(tmp_path.iterdir())


def test_packet_example_declares_split_and_strand_roles_without_coordinates() -> None:
    data = Data.from_arrays(
        DNA,
        {"target": _target(2)[:, :, :2]},
        tracks=pd.DataFrame({"track_id": ["D1", "D2"], "strand": [".", "."]}),
        sequences=pd.DataFrame(
            {"id": SEQUENCE_IDS, "fold": ["train", "train", "val", "test"], "note": ["a", "b", "c", "d"]}
        ),
        species=SPECIES,
        target_metadata={"target": {"kind": "continuous"}},
        sequence_roles={"fold": "split"},
        track_roles={"strand": "strand"},
    )

    assert data.split_options == ("fold",)
    assert data.stranded is False
    assert data.has_target_mask is False
    assert data.preview() == {
        "source": "memory",
        "path": None,
        "species": {
            SPECIES: {
                "num_sequences": N_ROWS,
                "num_tracks": 2,
                "input_length": INPUT_LENGTH,
                "target_metadata": {"target": {"kind": "continuous", "output_bins": 2, "num_tracks": 2}},
                "split_options": ("fold",),
                "stranded": False,
                "has_target_mask": False,
                "undeclared": (),
                "split": None,
            }
        },
    }
    # Roles are owned with the snapshot; returned tables stay plain pandas.
    assert data.tracks.attrs == {} and list(data.tracks.columns) == ["track_id", "strand"]


def test_memory_strandedness_follows_declared_tracks_and_selection() -> None:
    tracks = _tracks().assign(strand=["-", ".", "."])
    data = _data(tracks=tracks, track_roles={"strand": "strand"})

    assert data.stranded is True
    assert data.select(tracks=["t_x", "t_y"]).stranded is False
    assert data.select(tracks=data.tracks["track_id"] == "none").stranded is False
    undeclared = _data()
    assert undeclared.preview()["species"][SPECIES]["undeclared"] == ("stranded",)  # type: ignore[index]
    with pytest.raises(ValueError, match=r"\[human\] strandedness is undeclared.*track_roles"):
        _ = undeclared.stranded


@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    [
        ({"sequence_roles": None}, TypeError, "sequence_roles must map sequences column names.*got NoneType"),
        ({"track_roles": None}, TypeError, "track_roles must map tracks column names.*got NoneType"),
        ({"sequence_roles": {"fold": "split"}}, InvalidAnnotationError, r"unknown split value\(s\) \['f0', 'f1'\]"),
        ({"sequence_roles": {"id": "split"}}, ValueError, "cannot declare 'id'"),
        ({"sequence_roles": {"chromosome": "split"}}, ValueError, "cannot declare 'chromosome'.*coordinate"),
        ({"sequence_roles": {"missing": "split"}}, ValueError, "'missing', which is not a sequences column"),
        ({"sequence_roles": {"split": "strand"}}, ValueError, r"sequence_roles\['split'\] must be 'split'"),
        ({"track_roles": {"assay": "strand"}}, InvalidAnnotationError, r"unknown strand value\(s\) \['atac', 'rna'\]"),
        ({"track_roles": {"track_id": "strand"}}, ValueError, "cannot declare 'track_id'"),
        ({"track_roles": {"assay": "split"}}, ValueError, r"track_roles\['assay'\] must be 'strand'"),
        (
            {"tracks": _tracks().rename(columns={"assay": 0}), "track_roles": {"0": "strand"}},
            ValueError,
            "'0', which is not a tracks column",
        ),
    ],
)
def test_role_declarations_reuse_stored_rules(overrides: dict[str, object], error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        _data(**overrides)


def test_at_most_one_tracks_column_declares_strand() -> None:
    tracks = _tracks().assign(strand=[".", ".", "."], orientation=["+", "-", "."])

    with pytest.raises(InvalidAnnotationError, match="at most one variable may declare role 'strand'"):
        _data(tracks=tracks, track_roles={"strand": "strand", "orientation": "strand"})


@pytest.mark.parametrize(
    "name", ["left_pad", "right_pad", "wide_left_pad", "wide_right_pad", "tgt_n_left_invalid", "tgt_n_right_invalid"]
)
def test_loader_reserved_geometry_names_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match=rf"\['{name}'\] use names reserved for stored loader geometry"):
        _data(sequences=_sequences().assign(**{name: 0}))


def _stored_twin(tmp_path: Path) -> str:
    """The ``_data`` fixture published as a store with the same declared roles and target metadata."""
    sequences = _sequences().reset_index(drop=True)
    store = make_store(
        tmp_path / "twin.zarr",
        species=SPECIES,
        sequences=sequences[["id", "chromosome", "start", "end"]],
        input_length=INPUT_LENGTH,
        output_bins=2,
        track_ids=TRACK_IDS,
    )
    add_split(store, SPECIES, "split", sequences["split"], description="Split.")
    add_annotation_variable(store, SPECIES, "tracks", "strand", ["+", ".", "."], description="Strand.", role="strand")
    publish_target_metadata(store, SPECIES, {"target": {"kind": "continuous"}})
    return store


@pytest.mark.parametrize("tracks", [None, ["t_y", "t_x"], ["t_x"], []])
def test_stored_and_memory_metadata_agree_under_track_selection(tmp_path: Path, tracks: list[str] | None) -> None:
    memory = _data(
        tracks=_tracks().assign(strand=["+", ".", "."]),
        sequence_roles={"split": "split"},
        track_roles={"strand": "strand"},
    )
    stored = Data(_stored_twin(tmp_path))
    if tracks is not None:
        memory, stored = memory.select(tracks=tracks), stored.select(tracks=tracks)

    assert memory.target_metadata == stored.target_metadata
    assert memory.split_options == stored.split_options == ("chromosome", "split")
    assert memory.stranded == stored.stranded == ("t_z" in (tracks if tracks is not None else TRACK_IDS))
    assert memory.has_target_mask == stored.has_target_mask
    assert memory.preview()["species"] == stored.preview()["species"]


@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    [
        ({"seq": DNA.astype(np.float32)}, TypeError, "canonical integer DNA.*float32"),
        ({"seq": DNA.astype(bool)}, TypeError, "got dtype bool"),
        ({"seq": np.eye(4, dtype=np.int8)[DNA.clip(0, 3)]}, ValueError, r"shape \(N, L\).*\(4, 5, 4\)"),
        ({"seq": DNA[:, :0]}, ValueError, "L > 0"),
        ({"seq": np.where(DNA == 2, 5, DNA)}, ValueError, r"seq\[0, 2\] = 5 is not a canonical index"),
        ({"seq": DNA.tolist()}, TypeError, "NumPy array or torch.Tensor; got list"),
        ({"sequences": _sequences().iloc[:3]}, ValueError, "3 sequence IDs for seq with N=4 rows"),
        ({"targets": _target(2)[:, :, :2]}, ValueError, "3 tracks but 'target' has 2"),
        ({"targets": _target(2)[:3]}, ValueError, r"shape \(3, 2, 3\).*N=4"),
        ({"targets": _target(2)[:, 0, :]}, ValueError, r"never remapped or broadcast"),
        ({"targets": _target(2).transpose(0, 2, 1)}, ValueError, "3 tracks but 'target' has 2"),
        ({"targets": _target(2) > 0}, TypeError, "integer or float; got dtype bool"),
        ({"targets": {}, "target_metadata": {}}, ValueError, r"'target' \(required\).*got \[\]"),
        (
            {"targets": {"target__x": _target(2)}, "target_metadata": {"target__x": {"kind": "counts"}}},
            ValueError,
            r"'target' \(required\).*got \['target__x'\]",
        ),
        (
            {"targets": {"peaks": _target(2)}, "target_metadata": {"peaks": {"kind": "counts"}}},
            ValueError,
            r"named 'target' \(required\) or 'target__<name>'; got \['peaks'\]",
        ),
        ({"tracks": _tracks().drop(columns="track_id")}, InvalidAnnotationError, "missing the ID column 'track_id'"),
        ({"tracks": _tracks().set_index("track_id")}, InvalidAnnotationError, "missing the ID column 'track_id'"),
        ({"tracks": _tracks().to_dict()}, TypeError, "tracks must be a pandas DataFrame"),
        ({"sequences": _sequences().assign(id=["a", "b", "a", "c"])}, InvalidAnnotationError, "must be unique"),
        ({"sequences": _sequences().assign(id=["a", None, "b", "c"])}, InvalidAnnotationError, "cannot be missing"),
        ({"sequences": _sequences().assign(id=[1, 2, 3, 4])}, InvalidAnnotationError, "non-string"),
        ({"species": ""}, ValueError, "non-empty species label"),
        ({"target_metadata": {}}, ValueError, r"missing \['target'\], unexpected \[\]"),
        (
            {"target_metadata": {"target": {"kind": "counts"}, "target__x": {"kind": "counts"}}},
            ValueError,
            r"missing \[\], unexpected \['target__x'\]",
        ),
        ({"target_metadata": {"target": {}}}, ValueError, "needs kind in.*got None. Kind is declared"),
        ({"target_metadata": {"target": {"kind": "signal"}}}, ValueError, "got 'signal'"),
        ({"target_metadata": {"target": "continuous"}}, TypeError, "must be a mapping"),
        (
            {"target_metadata": {"target": {"kind": "counts", "units": "reads"}}},
            ValueError,
            r"unknown key\(s\) \['units'\]",
        ),
        ({"target_metadata": {"target": {"kind": "categorical"}}}, ValueError, "requires class_order"),
        (
            {"target_metadata": {"target": {"kind": "binary", "class_order": ["no", "yes"]}}},
            ValueError,
            "class_order applies only to categorical",
        ),
        (
            {"target_metadata": {"target": {"kind": "categorical", "class_order": "abc"}}},
            TypeError,
            "sequence of class names",
        ),
        (
            {"target_metadata": {"target": {"kind": "categorical", "class_order": ["a", "a"]}}},
            ValueError,
            "repeats a class name",
        ),
        (
            {"target_metadata": {"target": {"kind": "categorical", "class_order": []}}},
            ValueError,
            "non-empty class-name strings",
        ),
        ({"duplicate_sequence_policy": "warn"}, ValueError, "must be one of.*got 'warn'"),
    ],
)
def test_invalid_inputs_fail_with_actionable_context(
    overrides: dict[str, object], error: type[Exception], match: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR), pytest.raises(error, match=match) as raised:
        _data(**overrides)
    assert str(raised.value) in caplog.messages


# Duplicate DNA: rows 0 and 1 are equal. Each case is checked against stored publication.
_EQUAL_DNA = np.array([[0, 1, 2, 3], [0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.int8)
_IDS = ["r0", "r1", "r2"]


def _loci(starts: list[object], **columns: list[object]) -> pd.DataFrame:
    frame = {"id": _IDS, "chromosome": ["chr1"] * 3, "start": starts, "end": [100, 200, 300]}
    frame.update(columns)
    return pd.DataFrame(frame)


@pytest.mark.parametrize(
    ("sequences", "policy", "match"),
    [
        (pd.DataFrame({"id": _IDS}), "auto", r"\['r0', 'r1'\] under policy='auto' without complete genomic"),
        (_loci([10, 110, 210]), "auto", None),
        (_loci([10, 10, 210], end=[100, 100, 300]), "auto", r"\['r0', 'r1'\] at the same genomic coordinate"),
        (_loci([10, 110, 210]).drop(columns="end"), "auto", r"all-or-none; missing \['end'\]"),
        (_loci([10.0, np.nan, 210.0]), "auto", "'start': must be int"),
        (_loci([10, 250, 210]), "auto", "end > start; row 1 holds start=250, end=200"),
        (_loci([10, 110, 210], chromosome=["chr1", " ", "chr1"]), "auto", "chromosome must be non-empty"),
        (pd.DataFrame({"id": _IDS}), "allow", None),
        (_loci([10, 110, 210]), "reject", r"\['r0', 'r1'\] under policy='reject'"),
    ],
)
def test_duplicate_policy_matches_stored_publication(
    tmp_path: Path, sequences: pd.DataFrame, policy: str, match: str | None
) -> None:
    store = make_store(
        tmp_path / "data.zarr",
        species=SPECIES,
        sequences=sequences,
        input_length=4,
        track_ids=("t0",),
        annotations=False,
    )
    zarr.open_group(store, mode="a")[SPECIES]["seq"][:] = _EQUAL_DNA

    def build() -> Data:
        return Data.from_arrays(
            _EQUAL_DNA,
            np.zeros((3, 1, 1), dtype=np.float32),
            tracks=pd.DataFrame({"track_id": ["t0"]}),
            sequences=sequences,
            species=SPECIES,
            target_metadata={"target": {"kind": "continuous"}},
            duplicate_sequence_policy=policy,  # type: ignore[arg-type]
        )

    def publish() -> None:
        publish_frame(
            store,
            SPECIES,
            "sequences",
            sequences,
            description="Synthetic windows.",
            produced_by="test",
            duplicate_sequence_policy=policy,  # type: ignore[arg-type]
        )

    if match is None:
        assert build().sequences["id"].tolist() == _IDS
        publish()
        return
    outcomes = []
    for operation in (build, publish):
        with pytest.raises(InvalidAnnotationError, match=match) as error:
            operation()
        outcomes.append(str(error.value).split(": ", 1)[1])
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize(
    ("sequences", "match"),
    [
        (pd.DataFrame({"name": _IDS}), "missing the ID column 'id'"),
        (pd.DataFrame([["r0", "a"], ["r1", "b"], ["r2", "c"]], columns=["id", "id"]), "duplicate column name"),
        (pd.DataFrame({"id": pd.Categorical(_IDS)}), "categorical id values"),
        (pd.DataFrame({"id": ["r0", "r0", "r2"]}), "must be unique"),
        (pd.DataFrame({"id": ["r0", np.nan, "r2"]}), "cannot be missing or non-string"),
    ],
)
def test_sequence_id_rules_match_stored_annotation_rules(sequences: pd.DataFrame, match: str) -> None:
    outcomes = []
    for operation in (
        lambda: Data.from_arrays(
            _EQUAL_DNA,
            np.zeros((3, 1, 1), dtype=np.float32),
            tracks=pd.DataFrame({"track_id": ["t0"]}),
            sequences=sequences,
            species=SPECIES,
            target_metadata={"target": {"kind": "continuous"}},
            duplicate_sequence_policy="allow",
        ),
        lambda: ann.from_frame(sequences, ann.SEQUENCES, label="[human] sequences", description="Windows."),
    ):
        with pytest.raises(InvalidAnnotationError, match=match) as error:
            operation()
        outcomes.append(str(error.value).split(": ", 1)[1])
    assert outcomes[0] == outcomes[1]


def _memory_stores() -> set[str]:
    return {key.split("/")[1] for key in fsspec.filesystem("memory").store if key.startswith("/regrex-")}


def test_in_memory_data_cannot_be_pickled_but_copies_share_the_store() -> None:
    data = _data()
    view = data.select(sequences=["s_a"])

    for current in (data, view):
        with pytest.raises(TypeError, match=r"cannot be pickled .*'spawn'; build a stored dataset"):
            pickle.dumps(current)
    copied = copy.deepcopy(view)
    np.testing.assert_array_equal(copied.seq(), view.seq())


def test_store_lives_while_any_view_holds_it_and_is_removed_after() -> None:
    before = _memory_stores()
    data = _data()
    view = data.select(tracks=["t_x"])
    created = _memory_stores() - before
    assert len(created) == 1

    del data
    gc.collect()
    assert created <= _memory_stores()
    np.testing.assert_array_equal(view.target(), _target(2)[:, :, [1]])

    del view
    gc.collect()
    assert not created & _memory_stores()


def test_rejected_inputs_leave_no_store_behind() -> None:
    before = _memory_stores()

    with pytest.raises(InvalidAnnotationError, match="must be unique"):
        _data(sequences=_sequences().assign(id=["a", "b", "a", "c"]))
    with pytest.raises(ValueError, match="3 tracks but 'target' has 2"):
        _data(targets=_target(2)[:, :, :2])
    gc.collect()
    assert _memory_stores() == before


def test_inputs_that_do_not_fit_in_memory_fail_before_writing(monkeypatch: pytest.MonkeyPatch) -> None:
    before = _memory_stores()
    needed = DNA.nbytes + _target(2).nbytes
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: needed - 1)

    with pytest.raises(MemoryError, match=r"\[human\] Data\.from_arrays storing 4 sequences .*pass fewer rows"):
        _data()
    assert _memory_stores() == before

    monkeypatch.setattr(memory, "available_memory_bytes", lambda: needed)
    assert _data().input_length == INPUT_LENGTH
