"""Explicit sequence-only Data: stored and in-memory construction, views, replay and absent-target errors."""

import gc
from collections.abc import Callable
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
import zarr
from zarr.core.array import AsyncArray

import regrex.data.dataset_store as dataset_store
import regrex.utils.memory as memory
from regrex import Data
from regrex.data.annotation_access import add_split
from regrex.data.annotations import InvalidAnnotationError
from regrex.data.sequence_data import SequenceData
from regrex.utils.sequence_encoding import N_INDEX, PADDING_INDEX
from tests.data.store_helpers import make_sequence_only_store, make_store

SPECIES = "human"
IDS = ["s_c", "s_a", "s_e", "s_b"]
# Padding and N stay distinct, rows are non-sorted, and no coordinates exist.
DNA = np.array(
    [
        [0, 1, 2, 3, 0],
        [N_INDEX, 3, 2, 1, 0],
        [PADDING_INDEX, 0, 0, 1, PADDING_INDEX],
        [3, 3, N_INDEX, 2, 2],
    ],
    dtype=np.int8,
)
STRINGS = ["ACGTA", "NTGCA", ".AAC.", "TTNGG"]
SPLIT = ["train", "val", "test", "train"]


def _sequences() -> pd.DataFrame:
    return pd.DataFrame({"id": IDS, "split": SPLIT})


def _memory(**kwargs: object) -> Data:
    return Data.from_arrays(DNA, sequences=_sequences(), species=SPECIES, sequence_roles={"split": "split"}, **kwargs)


def _stored(tmp_path: Path, name: str = "seq") -> Data:
    store = make_sequence_only_store(tmp_path / f"{name}.zarr", SPECIES, seq=DNA, sequences=_sequences())
    return Data(store)


def _memory_stores() -> set[str]:
    gc.collect()  # Views left over from earlier tests would otherwise count as leaks.
    return set(fsspec.filesystem("memory").ls("/", detail=False))


@pytest.fixture
def forbid_values(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Return a switch that makes any stored value or annotation read fail."""

    def install() -> None:
        def fail(*args: object, **kwargs: object) -> None:
            raise AssertionError("metadata-only Data operation read stored values")

        monkeypatch.setattr(dataset_store, "_read_annotation", fail)
        monkeypatch.setattr(dataset_store, "_stored_sequence_hashes", fail)
        monkeypatch.setattr(AsyncArray, "_get_selection", fail)

    return install


# Construction


def test_stored_and_in_memory_sequence_only_data_agree(tmp_path: Path) -> None:
    for data in (_memory(), _stored(tmp_path)):
        assert data.species == (SPECIES,)
        assert data.input_length == DNA.shape[1]
        assert data.sequences["id"].tolist() == IDS
        np.testing.assert_array_equal(data.seq(), DNA)
        assert data.seq(as_str=True) == STRINGS
        np.testing.assert_array_equal(data.seq(["s_b", "s_c"]), DNA[[3, 0]])
        assert data.seq(["s_e"], as_str=True) == [".AAC."]
    stored, in_memory = _stored(tmp_path, "again").sequences, _memory().sequences
    # The same DNA hashes the same way in both, and neither invents coordinates.
    pd.testing.assert_series_equal(stored["seq_sha256"], in_memory["seq_sha256"])
    assert not {"chromosome", "start", "end"} & set(stored.columns)


def test_caller_arrays_and_tables_are_not_changed_or_retained() -> None:
    dna, table = DNA.copy(), _sequences()
    data = Data.from_arrays(dna, sequences=table, species=SPECIES)
    dna[:] = 0
    table.loc[:, "id"] = "changed"

    np.testing.assert_array_equal(data.seq(), DNA)
    assert data.sequences["id"].tolist() == IDS
    assert data.seq().flags.writeable


def test_omitted_and_explicit_none_targets_mean_the_same_thing() -> None:
    omitted = Data.from_arrays(DNA, sequences=_sequences(), species=SPECIES)
    explicit = Data.from_arrays(DNA, None, sequences=_sequences(), species=SPECIES, tracks=None, target_metadata=None)

    assert omitted.preview() == explicit.preview()
    np.testing.assert_array_equal(omitted.seq(), explicit.seq())


def test_empty_or_partial_target_arguments_are_malformed_not_a_fallback() -> None:
    target = np.zeros((4, 2, 1), dtype=np.float32)
    tracks = pd.DataFrame({"track_id": ["t0"]})
    with pytest.raises(ValueError, match=r"target arrays are named 'target' \(required\)"):
        Data.from_arrays(DNA, {}, sequences=_sequences(), species=SPECIES, tracks=tracks, target_metadata={})
    with pytest.raises(ValueError, match=r"targets need \['tracks', 'target_metadata'\]"):
        Data.from_arrays(DNA, {}, sequences=_sequences(), species=SPECIES)
    with pytest.raises(ValueError, match=r"targets need \['tracks'\]"):
        Data.from_arrays(
            DNA, target, sequences=_sequences(), species=SPECIES, target_metadata={"target": {"kind": "continuous"}}
        )
    with pytest.raises(ValueError, match=r"targets need \['target_metadata'\]"):
        Data.from_arrays(DNA, target, sequences=_sequences(), species=SPECIES, tracks=tracks)


@pytest.mark.parametrize(
    ("extra", "named"),
    [
        ({"tracks": pd.DataFrame({"track_id": ["t0"]})}, "tracks"),
        ({"target_metadata": {"target": {"kind": "continuous"}}}, "target_metadata"),
        ({"target_metadata": {}}, "target_metadata"),
        ({"track_roles": {"strand": "strand"}}, "track_roles"),
        ({"track_roles": {}}, "track_roles"),
    ],
)
def test_target_only_arguments_without_targets_fail_clearly(extra: dict[str, object], named: str) -> None:
    before = _memory_stores()

    with pytest.raises(ValueError, match=rf"\['{named}'\] describe measured targets, but no targets were supplied"):
        Data.from_arrays(DNA, sequences=_sequences(), species=SPECIES, **extra)  # type: ignore[arg-type]
    gc.collect()
    assert _memory_stores() == before


def test_sequence_id_species_and_duplicate_rules_still_apply() -> None:
    before = _memory_stores()
    with pytest.raises(InvalidAnnotationError, match="must be unique"):
        Data.from_arrays(DNA, sequences=pd.DataFrame({"id": ["a", "b", "a", "c"]}), species=SPECIES)
    with pytest.raises(ValueError, match="needs a non-empty species label"):
        Data.from_arrays(DNA, sequences=_sequences(), species=" ")
    with pytest.raises(ValueError, match="4 sequence IDs for seq with N=2 rows"):
        Data.from_arrays(DNA[:2], sequences=_sequences(), species=SPECIES)
    with pytest.raises(TypeError, match="canonical integer DNA"):
        Data.from_arrays(DNA.astype(np.float32), sequences=_sequences(), species=SPECIES)
    # Equal DNA without coordinates is rejected by the default policy and allowed only explicitly.
    twin = np.vstack([DNA[0], DNA[0]])
    twin_ids = pd.DataFrame({"id": ["x", "y"]})
    with pytest.raises(InvalidAnnotationError, match="duplicate"):
        Data.from_arrays(twin, sequences=twin_ids, species=SPECIES)
    allowed = Data.from_arrays(twin, sequences=twin_ids, species=SPECIES, duplicate_sequence_policy="allow")
    np.testing.assert_array_equal(allowed.seq(), twin)
    located = pd.DataFrame({"id": ["x", "y"], "chromosome": ["chr1", "chr1"], "start": [0, 50], "end": [5, 55]})
    assert Data.from_arrays(twin, sequences=located, species=SPECIES).seq().shape == (2, 5)
    del allowed  # a live view keeps its store
    assert _memory_stores() == before


def test_memory_guard_and_cleanup_apply_without_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    before = _memory_stores()
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: DNA.nbytes - 1)

    with pytest.raises(MemoryError, match=r"\[human\] Data\.from_arrays storing 4 sequences and 0 target array"):
        Data.from_arrays(DNA, sequences=_sequences(), species=SPECIES)
    assert _memory_stores() == before

    monkeypatch.setattr(memory, "available_memory_bytes", lambda: DNA.nbytes)
    data = Data.from_arrays(DNA, sequences=_sequences(), species=SPECIES)
    created = _memory_stores() - before
    assert len(created) == 1
    del data
    gc.collect()
    assert _memory_stores() == before


# Metadata and absent-target errors


def test_preview_and_metadata_state_that_targets_are_absent(tmp_path: Path) -> None:
    for data in (_memory(), _stored(tmp_path)):
        facts = data.preview()["species"][SPECIES]  # type: ignore[index]
        assert facts == {
            "sequence_only": True,
            "num_sequences": 4,
            "num_tracks": None,
            "input_length": 5,
            "target_metadata": {},
            "split_options": ("split",),
            "stranded": None,
            "has_target_mask": False,
            "undeclared": (),
            "split": None,
        }
        assert data.target_metadata == {}
        assert data.has_target_mask is False


@pytest.mark.parametrize(
    "access",
    [
        lambda d: d.target(),
        lambda d: d.target(sequences=["s_a"]),
        lambda d: d.target(array="target__x"),
        lambda d: d.tracks,
        lambda d: d.stranded,
        lambda d: d.select(tracks=["t0"]),
        lambda d: d.isel(tracks=[0]),
        lambda d: d.isel(tracks=[]),
    ],
)
def test_track_and_target_access_names_the_absence(tmp_path: Path, access: Callable[[Data], object]) -> None:
    for data in (_memory(), _stored(tmp_path)):
        with pytest.raises(ValueError, match=r"needs measured targets, but \[human\] is sequence-only"):
            access(data)


def test_supervised_data_reports_present_targets_and_keeps_every_contract(tmp_path: Path) -> None:
    store = make_store(tmp_path / "sup.zarr", species=SPECIES, n_sequences=4, track_ids=("t0", "t1"))
    data = Data(store)
    facts = data.preview()["species"][SPECIES]  # type: ignore[index]

    assert facts["sequence_only"] is False
    assert facts["num_tracks"] == 2
    assert facts["target_metadata"]["target"]["output_bins"] == 2
    assert data.target().shape == (4, 2, 2)
    assert data.tracks["track_id"].tolist() == ["t0", "t1"]


# Selection, splits and replay


def test_selections_keep_order_and_empty_differs_from_all(tmp_path: Path) -> None:
    for data in (_memory(), _stored(tmp_path)):
        by_ids = data.select(sequences=["s_b", "s_c"])
        by_positions = data.isel(sequences=[3, 0])
        by_mask = data.select(sequences=data.sequences["id"].isin(["s_a", "s_b"]))
        empty = data.isel(sequences=[])

        assert by_ids.sequences["id"].tolist() == by_positions.sequences["id"].tolist() == ["s_b", "s_c"]
        np.testing.assert_array_equal(by_ids.seq(), DNA[[3, 0]])
        np.testing.assert_array_equal(by_mask.seq(), DNA[[1, 3]])
        assert empty.seq().shape == (0, 5)
        assert empty.seq(as_str=True) == []
        assert data.seq().shape == (4, 5)
        assert data.select(sequences=["s_a"]).select(sequences=["s_a"]).seq(as_str=True) == ["NTGCA"]


def test_species_selection_and_split_views_work_without_targets(tmp_path: Path) -> None:
    data = _memory()
    train = data.split("split")

    assert data.select(species=SPECIES).species == (SPECIES,)
    assert train.preview()["species"][SPECIES]["split"] == {"method": "annotation", "column": "split"}  # type: ignore[index]
    np.testing.assert_array_equal(train.isel(sequences=[2, 1]).seq(), DNA[[2, 1]])
    with pytest.raises(KeyError, match="not in this Data view"):
        data.select(species="mouse")


def _replay(data: Data, directory: Path) -> Data:
    (directory / "data").mkdir(parents=True)
    (directory / "data" / "saved.yaml").write_text(yaml.safe_dump(dict(data.config)))
    return Data(config="saved", config_dirs=[directory])


@pytest.mark.parametrize("explicit_path", [False, True])
@pytest.mark.parametrize("selection", [None, [2, 0], []])
def test_yaml_replay_keeps_source_rows_and_split_without_targets(
    tmp_path: Path, explicit_path: bool, selection: list[int] | None
) -> None:
    # '${.species}' stays a literal path; its substituted twin holds different DNA and must not be opened.
    literal = make_sequence_only_store(tmp_path / "lit${.species}.zarr", SPECIES, seq=DNA, sequences=_sequences())
    add_split(literal, SPECIES, "fold_0", SPLIT, description="Fold 0.")
    other = make_sequence_only_store(
        tmp_path / f"lit{SPECIES}.zarr", SPECIES, seq=DNA[::-1].copy(), sequences=_sequences()
    )
    view = (
        Data(config="single_species", zarr_root=literal, species=SPECIES, split_config=None)
        if explicit_path
        else Data(literal).select(species=SPECIES)
    )
    view = view.split("fold_0")
    if selection is not None:
        view = view.isel(sequences=selection)

    replayed = _replay(view, tmp_path / "saved")

    assert replayed.preview()["path"] == literal
    assert replayed.config == view.config
    assert replayed.preview()["species"][SPECIES]["split"] == {"method": "annotation", "column": "fold_0"}  # type: ignore[index]
    assert replayed.sequences["id"].tolist() == view.sequences["id"].tolist()
    np.testing.assert_array_equal(replayed.seq(), view.seq())
    if selection == []:
        assert replayed.seq().shape == (0, 5)
        assert replayed.config["selection"]["sequences"] == []  # type: ignore[index]
    else:
        assert not np.array_equal(replayed.seq(), Data(other).seq()[: len(view.seq())])
        assert ("selection" in replayed.config) == (selection is not None)


@pytest.mark.parametrize("key", ["split_config", "selection"])
def test_mandatory_optional_fields_need_explicit_values_without_targets(tmp_path: Path, key: str) -> None:
    store = make_sequence_only_store(tmp_path / "seq.zarr", SPECIES, seq=DNA, sequences=_sequences())
    expected = Data(store).select(species=SPECIES)
    expected = expected.isel(sequences=[2, 0]) if key == "selection" else expected.split("split")
    preset = tmp_path / "labs"
    (preset / "data").mkdir(parents=True)
    (preset / "data" / "mine.yaml").write_text(
        yaml.safe_dump({"zarr_root": store, "mode": "single-species", "species": SPECIES, key: "???"})
    )

    with pytest.raises(ValueError, match=f"no value for {key}; pass it explicitly"):
        Data(config="mine", config_dirs=[preset])
    view = Data(config="mine", config_dirs=[preset], **{key: expected.config[key]})

    assert view.config == expected.config
    assert view.sequences["id"].tolist() == expected.sequences["id"].tolist()
    np.testing.assert_array_equal(view.seq(), expected.seq())


def test_recorded_tracks_selection_cannot_be_replayed_on_sequence_only_data(tmp_path: Path) -> None:
    data = _stored(tmp_path)
    selection = {"zarr_root": data.config["zarr_root"], "species": SPECIES, "tracks": [0]}

    with pytest.raises(ValueError, match=r"\[human\] is sequence-only and has no tracks"):
        Data(config="single_species", zarr_root=data.config["zarr_root"], species=SPECIES, selection=selection)


def test_in_memory_sequence_only_view_has_no_replayable_config() -> None:
    with pytest.raises(ValueError, match="replayable only for a persistent store"):
        _memory().config  # noqa: B018


# Lazy opening and verification


def test_metadata_only_operations_read_no_values(tmp_path: Path, forbid_values: Callable[[], None]) -> None:
    store = make_sequence_only_store(tmp_path / "lazy.zarr", SPECIES, seq=DNA, sequences=_sequences())
    add_split(store, SPECIES, "fold_0", SPLIT, description="Fold 0.")
    forbid_values()

    data = Data(store)
    view = data.select(species=SPECIES).split("fold_0")
    config = view.config
    replayed = _replay(view, tmp_path / "saved")

    assert data.preview()["species"][SPECIES]["num_sequences"] == 4  # type: ignore[index]
    assert replayed.config == config
    assert data.input_length == 5
    assert data.target_metadata == {}


def test_supervised_store_that_lost_its_target_does_not_open_as_data(tmp_path: Path) -> None:
    store = make_store(tmp_path / "sup.zarr", species=SPECIES)
    del zarr.open_group(store, mode="a")[SPECIES]["target"]

    with pytest.raises(InvalidAnnotationError, match="Only a species declared sequence-only"):
        Data(store)


def test_explicit_sequence_reads_still_verify_stored_dna(tmp_path: Path) -> None:
    store = make_sequence_only_store(tmp_path / "bad.zarr", SPECIES, seq=DNA, sequences=_sequences())
    zarr.open_group(store, mode="a")[SPECIES]["seq"][0, 0] = 3  # row s_c no longer matches its hash

    data = Data(store)
    assert data.preview()["species"][SPECIES]["num_sequences"] == 4  # type: ignore[index]
    with pytest.raises(InvalidAnnotationError, match="seq_sha256|hash"):
        data.sequences  # noqa: B018
    with pytest.raises(InvalidAnnotationError, match="seq_sha256|hash"):
        data.select(sequences=["s_a"])


def test_mixed_species_store_describes_each_species_independently(tmp_path: Path) -> None:
    path = tmp_path / "mixed.zarr"
    make_store(path, species="human", n_sequences=4, track_ids=("t0", "t1"))
    make_sequence_only_store(path, species="mouse", seq=DNA[:3], sequences=pd.DataFrame({"id": IDS[:3]}))
    data = Data(str(path))

    species = data.preview()["species"]
    assert species["human"]["sequence_only"] is False and species["human"]["num_tracks"] == 2  # type: ignore[index]
    assert species["mouse"]["sequence_only"] is True and species["mouse"]["num_tracks"] is None  # type: ignore[index]
    with pytest.raises(ValueError, match="per-species"):
        data.seq()
    assert data.select(species="human").target().shape == (4, 2, 2)
    np.testing.assert_array_equal(data.select(species="mouse").seq(), DNA[:3])
    with pytest.raises(ValueError, match=r"\[mouse\] is sequence-only"):
        data.select(species="mouse").target()


# Sequence access contract for later inference


def test_selected_sequences_feed_the_existing_model_input_container(tmp_path: Path) -> None:
    for data in (_memory(), _stored(tmp_path)):
        view = data.select(sequences=["s_e", "s_a"])
        container = SequenceData.from_integer_encoded(
            torch.from_numpy(view.seq()),
            input_length=view.input_length,
            metadata_df=view.sequences.set_index("id"),
        )

        # IDs and order travel with the rows; padding and N keep their canonical meaning.
        assert container.names == ["s_e", "s_a"]
        np.testing.assert_array_equal(container.integer_encoded.numpy(), DNA[[2, 1]])
        torch.testing.assert_close(container.one_hot[0, 0], torch.full((4,), 0.25))
        torch.testing.assert_close(container.one_hot[1, 0], torch.zeros(4))
        assert container.padding_mask.tolist() == [[True, False, False, False, True], [False] * 5]
