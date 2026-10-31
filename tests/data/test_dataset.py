"""Tests for the self-describing dataset format in regrex.data.storage.dataset."""

import itertools
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
import zarr

from regrex.data.loading.zarr_dataset import SingleSpecieDataset
from regrex.data.storage.annotation_access import add_annotation_variable, add_split, set_annotation_variables
from regrex.data.storage.annotations import (
    GEOMETRY_VARIABLES,
    ROLE_ATTR,
    AnnotationVariable,
    InvalidAnnotationError,
    MissingAnnotationError,
    declared_target_invalidity,
)
from regrex.data.storage.dataset import open_dataset, resolve_store_path
from regrex.data.storage.dataset_store import (
    DATASET_SCHEMA_VERSION,
    SCHEMA_VERSION_ATTR,
    UnsupportedDatasetError,
    read_inventory,
    stamp_schema_version,
)
from regrex.data.storage.target_storage import TARGET_METADATA_ATTR, publish_target_metadata
from regrex.utils.sequence_encoding import NUM_BASES
from tests.data.store_helpers import make_store, publish_annotations

L, OUTPUT_BINS, C = 40, 4, 3
N_SAMPLES = {"human": 12, "mouse": 8}
SPLIT_CONFIG = {"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": ["chr2"], "test_chroms": []}
TRACK_IDS = [f"ct_{i}" for i in range(C)]


def _sequences(n: int) -> pd.DataFrame:
    chroms = ["chr1"] * (n // 2) + ["chr2"] * (n - n // 2)
    ids = [f"{chroms[i]}_{i}" for i in range(n)]
    return pd.DataFrame(
        {
            "id": ids,
            "chromosome": chroms,
            "start": np.arange(n) * L,
            "end": (np.arange(n) + 1) * L,
            "left_pad": np.zeros(n, dtype=int),
            "right_pad": np.zeros(n, dtype=int),
        }
    )


@pytest.fixture
def tiny_dataset(tmp_path):
    """Build a tiny canonical dataset with registered sequences/tracks annotations for two species."""
    store = tmp_path / "data.zarr"
    for sp, n in N_SAMPLES.items():
        make_store(
            store,
            species=sp,
            n_sequences=n,
            input_length=L,
            output_bins=OUTPUT_BINS,
            track_ids=TRACK_IDS,
            sequences=_sequences(n),
        )

    root = zarr.open_group(str(store), mode="a")
    root["human"].create_array(
        "target__cpm",
        data=np.abs(np.random.default_rng(0).standard_normal((N_SAMPLES["human"], OUTPUT_BINS, C))).astype(np.float32),
    )
    root.require_group("target_processing")
    set_annotation_variables(
        store,
        "human",
        "sequences",
        {
            "is_specific": AnnotationVariable(
                np.zeros(N_SAMPLES["human"], dtype=bool), description="Test specificity flag."
            )
        },
        produced_by="test",
    )
    return {"dataset_dir": tmp_path, "store": store}


def test_schema_version_written_and_read_back(tiny_dataset):
    ds = open_dataset(tiny_dataset["dataset_dir"])
    assert ds.schema_version == DATASET_SCHEMA_VERSION == 2


def test_stamp_schema_version_idempotent_on_fresh_and_current(tmp_path):
    """Stamping an unstamped store, then re-stamping at the current version, both succeed."""
    root = zarr.open_group(str(tmp_path / "d.zarr"), mode="w")
    stamp_schema_version(root)
    assert root.attrs[SCHEMA_VERSION_ATTR] == DATASET_SCHEMA_VERSION
    stamp_schema_version(root)  # re-run over an already-current store is a no-op
    assert root.attrs[SCHEMA_VERSION_ATTR] == DATASET_SCHEMA_VERSION


def test_stamp_schema_version_refuses_to_overwrite_different_version(tmp_path):
    """An append-mode rebuild must not silently relabel a store built at another version."""
    root = zarr.open_group(str(tmp_path / "d.zarr"), mode="w")
    other = DATASET_SCHEMA_VERSION + 1
    root.attrs[SCHEMA_VERSION_ATTR] = other
    with pytest.raises(UnsupportedDatasetError, match="refusing to write"):
        stamp_schema_version(root)
    assert root.attrs[SCHEMA_VERSION_ATTR] == other  # left untouched


def test_open_dataset_rejects_missing_schema_version(tmp_path):
    """A store built before the schema attr existed is refused, not silently read."""
    store = tmp_path / "legacy.zarr"
    root = zarr.open_group(str(store), mode="w")  # deliberately NOT stamped
    root.create_group("human")
    with pytest.raises(UnsupportedDatasetError, match="no schema version"):
        open_dataset(store)


def test_open_dataset_rejects_unsupported_schema_version(tmp_path):
    """A store stamped at a different schema version is refused with a conversion hint."""
    store = tmp_path / "future.zarr"
    root = zarr.open_group(str(store), mode="w")
    root.attrs[SCHEMA_VERSION_ATTR] = DATASET_SCHEMA_VERSION + 1
    with pytest.raises(UnsupportedDatasetError, match="schema version"):
        open_dataset(store)


def test_open_dataset_rejects_stray_regions_group(tmp_path):
    """A species carrying an unregistered 'annotations/regions' group is the pre-release layout."""
    store = tmp_path / "stray.zarr"
    make_store(store, species="human", n_sequences=4, annotations=False)
    root = zarr.open_group(str(store), mode="a")
    root["human"].require_group("annotations").require_group("regions")
    with pytest.raises(UnsupportedDatasetError, match="annotations/regions"):
        open_dataset(store)


def test_open_dataset_discovers_species_annotations_and_describe(tiny_dataset):
    ds = open_dataset(tiny_dataset["dataset_dir"])

    # 'target_processing' has no seq/target and is not a species.
    assert ds.species_names == ["human", "mouse"]

    human = next(s for s in ds.species if s.name == "human")
    assert human.n_samples == N_SAMPLES["human"]
    assert human.output_bins == OUTPUT_BINS
    assert human.n_tracks_data == C
    assert human.target_arrays == ("target", "target__cpm")
    assert human.n_tracks_anno == C
    assert {"chromosome", "start", "end", "left_pad", "right_pad", "is_specific"} <= set(human.sequence_variables)

    mouse = next(s for s in ds.species if s.name == "mouse")
    assert mouse.target_arrays == ("target",)
    assert mouse.n_tracks_anno == C
    assert "is_specific" not in mouse.sequence_variables

    text = ds.describe()
    for token in ("schema_version=2", "human", "mouse", "target__cpm", "n_tracks_anno=3"):
        assert token in text
    assert repr(ds) == text


def test_open_dataset_accepts_store_path_directly(tiny_dataset):
    """Passing the store path resolves identically to passing the dataset dir."""
    from_dir = open_dataset(tiny_dataset["dataset_dir"])
    from_store = open_dataset(tiny_dataset["store"])
    assert from_store.species_names == from_dir.species_names
    assert from_store.store_path == from_dir.store_path


def test_open_dataset_no_species_raises(tmp_path):
    store = tmp_path / "empty.zarr"
    root = zarr.open_group(str(store), mode="w")
    stamp_schema_version(root)
    root.require_group("target_processing")
    with pytest.raises(ValueError, match="No species groups"):
        open_dataset(store)


def test_open_dataset_accepts_channels_last_onehot_sequences(tmp_path):
    store = make_store(tmp_path / "onehot.zarr", annotations=False)
    group = zarr.open_group(store, mode="a")["human"]
    n_rows, input_length = group["seq"].shape
    publish_annotations(store, "human", _stored_ids(n_rows), track_ids=("t0", "t1"))
    group.create_array(
        "seq",
        data=np.zeros((n_rows, input_length, NUM_BASES), dtype=np.float32),
        overwrite=True,
    )

    assert open_dataset(store).species[0].n_samples == n_rows


@pytest.mark.parametrize("problem", ["missing_id", "target_rank", "id_rank", "seq_dtype", "onehot_dtype", "row_count"])
def test_open_dataset_rejects_invalid_core_arrays(tmp_path, problem):
    store = make_store(tmp_path / "invalid.zarr", annotations=False)
    group = zarr.open_group(store, mode="a")["human"]
    if problem == "missing_id":
        del group["id"]
        match = "'id' must be a Zarr array"
    elif problem == "target_rank":
        group.create_array("target", data=np.zeros((4, C), dtype=np.float32), overwrite=True)
        match = "'target' must have shape"
    elif problem == "id_rank":
        group.create_array("id", data=np.zeros((4, 1), dtype=np.int8), overwrite=True)
        match = "'id' must have shape"
    elif problem == "seq_dtype":
        group.create_array("seq", data=np.zeros((4, L), dtype=np.float32), overwrite=True)
        match = "'seq' must be integer"
    elif problem == "onehot_dtype":
        group.create_array("seq", data=np.zeros((4, L, NUM_BASES), dtype=np.uint8), overwrite=True)
        match = "floating-point one-hot"
    else:
        group["target"].resize((3, OUTPUT_BINS, C))
        match = "core arrays disagree on N"

    with pytest.raises(ValueError, match=match):
        open_dataset(store)


def test_resolve_store_path_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="No Zarr store"):
        resolve_store_path(tmp_path)
    zarr.open_group(str(tmp_path / "a.zarr"), mode="w")
    zarr.open_group(str(tmp_path / "b.zarr"), mode="w")
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_store_path(tmp_path)


def test_from_dataset_dir_matches_direct(tmp_path):
    """A sample loaded via from_dataset_dir equals the direct SingleSpecieDataset path."""
    n = N_SAMPLES["human"]
    store = tmp_path / "data.zarr"
    make_store(
        store,
        species="human",
        n_sequences=n,
        input_length=L,
        output_bins=OUTPUT_BINS,
        track_ids=TRACK_IDS,
        sequences=_sequences(n),
    )

    via_dir = SingleSpecieDataset.from_dataset_dir(tmp_path, species="human", split="train", split_config=SPLIT_CONFIG)
    direct = SingleSpecieDataset(zarr_root=store, split="train", species="human", split_config=SPLIT_CONFIG)
    assert len(via_dir) == len(direct) == N_SAMPLES["human"] // 2

    a, b = via_dir[0], direct[0]
    torch.testing.assert_close(a["seq"], b["seq"])
    torch.testing.assert_close(a["target"], b["target"])
    torch.testing.assert_close(a["content_mask"], b["content_mask"])


def test_open_dataset_lists_split_variables(tiny_dataset):
    """SpeciesInfo.split_variables names role-'split' sequence variables, and describe() shows them."""
    add_split(tiny_dataset["store"], "human", "split", ["train"] * N_SAMPLES["human"], description="Test split.")

    ds = open_dataset(tiny_dataset["dataset_dir"])
    human = next(s for s in ds.species if s.name == "human")
    assert human.split_variables == ("split",)

    mouse = next(s for s in ds.species if s.name == "mouse")
    assert mouse.split_variables == ()

    assert "split_options=['chromosome', 'split']" in ds.describe()


def test_open_dataset_reads_no_annotation_values(tiny_dataset, monkeypatch):
    """Surveying a dataset uses annotation metadata only."""
    import regrex.data.storage.dataset_store as dataset_store

    def fail(*args, **kwargs):
        raise AssertionError("open_dataset loaded annotation values")

    monkeypatch.setattr(dataset_store, "_read_annotation", fail)
    assert open_dataset(tiny_dataset["store"]).species


def test_split_options_list_chromosome_and_split_variables(tmp_path):
    from regrex.data.storage.annotations import split_info

    sequences = pd.DataFrame(
        {
            "id": ["a", "b"],
            "chromosome": ["chr1", "chr2"],
            "start": [0, 10],
            "end": [5, 15],
            "fold_0": ["train", "test"],
        }
    )
    with_coords = make_store(
        tmp_path / "c.zarr", n_sequences=2, sequences=sequences, variables={"fold_0": split_info("F0.")}
    )
    bare = make_store(tmp_path / "b.zarr", n_sequences=2, annotations=False)
    publish_annotations(bare, "human", _stored_ids(2), track_ids=("t0", "t1"))

    assert open_dataset(with_coords).species[0].split_options == ("chromosome", "fold_0")
    assert open_dataset(bare).species[0].split_options == ()
    assert "none (add a split to train)" in open_dataset(bare).describe()


def _geometry_store(tmp_path, names: tuple[str, ...]) -> str:
    """Single-species store whose sequence annotation holds the named geometry variables (all zero)."""
    sequences = pd.DataFrame(
        {
            "id": ["a", "b"],
            "chromosome": ["chr1", "chr1"],
            "start": [0, 8],
            "end": [8, 16],
            **{name: [0, 0] for name in names},
        }
    )
    return make_store(tmp_path / "geometry.zarr", sequences=sequences, input_length=8, output_bins=2)


def test_open_reports_undeclared_metadata_defaults(tmp_path) -> None:
    info = open_dataset(make_store(tmp_path / "plain.zarr")).species[0]

    assert dict(info.target_metadata) == {}
    assert info.strand_variable is None
    assert info.has_target_invalidity is False


def test_open_reads_declared_metadata_without_inheriting_it(tmp_path) -> None:
    store = make_store(tmp_path / "declared.zarr", track_ids=("t0", "t1"))
    publish_target_metadata(store, "human", {"target": {"kind": "counts"}})
    zarr.open_group(store, mode="a")["human"].create_array("target__log", data=np.zeros((4, 2, 2), dtype=np.float32))
    add_annotation_variable(store, "human", "tracks", "strand", ["+", "."], description="Strand.", role="strand")

    info = open_dataset(store).species[0]

    assert info.target_arrays == ("target", "target__log")
    assert dict(info.target_metadata) == {"target": {"kind": "counts"}}  # target__log stays undeclared
    assert info.strand_variable == "strand"


def test_declared_metadata_is_frozen_and_survives_pickling(tmp_path) -> None:
    store = make_store(tmp_path / "pickled.zarr")
    publish_target_metadata(store, "human", {"target": {"kind": "categorical", "class_order": ["a", "b"]}})
    dataset = open_dataset(store)

    restored = pickle.loads(pickle.dumps(dataset))

    assert restored.species == dataset.species
    info = restored.species[0]
    assert info.target_metadata == {"target": {"kind": "categorical", "class_order": ("a", "b")}}
    with pytest.raises(TypeError):
        info.target_metadata["target"]["kind"] = "counts"  # type: ignore[index]
    assert hash(info) == hash(dataset.species[0])


@pytest.mark.parametrize(
    ("attr", "error", "match"),
    [
        ({"target__x": {"kind": "counts"}}, ValueError, r"\[human\] regrex_target_metadata declares \['target__x'\]"),
        ({"target": {"kind": "categorical"}}, ValueError, "categorical target 'target' requires class_order"),
        ({"target": {"kind": "counts", "unit": "reads"}}, ValueError, "unknown key"),
        (None, TypeError, "regrex_target_metadata must map target array names.*got NoneType"),
    ],
)
def test_invalid_target_metadata_fails_at_open_naming_store_and_species(
    tmp_path, attr: object, error: type, match: str
) -> None:
    store = make_store(tmp_path / "invalid.zarr")
    zarr.open_group(store, mode="a")["human"].attrs[TARGET_METADATA_ATTR] = attr

    with pytest.raises(error, match=match) as raised:
        open_dataset(store)
    assert store in str(raised.value)


def _set_role(store: str, axis: str, variable: str, role: str) -> None:
    """Write a role attr directly, bypassing the validating publisher."""
    root = zarr.open_group(store, mode="a")
    entry = read_inventory(root).entry_for("human", axis)  # type: ignore[arg-type]
    assert entry is not None
    root[entry.path][variable].attrs[ROLE_ATTR] = role


def test_repeated_or_misplaced_strand_roles_fail_at_open(tmp_path) -> None:
    store = make_store(tmp_path / "strands.zarr", track_ids=("t0", "t1"))
    for name in ("strand", "orientation"):
        add_annotation_variable(store, "human", "tracks", name, [".", "."], description=f"{name}.")
    _set_role(store, "tracks", "strand", "strand")
    assert open_dataset(store).species[0].strand_variable == "strand"
    _set_role(store, "tracks", "orientation", "strand")
    with pytest.raises(InvalidAnnotationError, match="at most one variable may declare role 'strand'"):
        open_dataset(store)

    sequences = make_store(tmp_path / "sequence_strand.zarr")
    _set_role(sequences, "sequences", "chromosome", "strand")
    with pytest.raises(InvalidAnnotationError, match="applies only to tracks"):
        open_dataset(sequences)


@pytest.mark.parametrize(
    "names",
    [
        names
        for size in range(len(GEOMETRY_VARIABLES) + 1)
        for names in itertools.combinations(GEOMETRY_VARIABLES, size)
    ],
)
def test_geometry_name_rule_matches_the_unchanged_loader(tmp_path, names: tuple[str, ...]) -> None:
    """``open_dataset``, the shared name rule and the loader accept, reject and flag the same sets."""
    store = _geometry_store(tmp_path, names)
    config = {"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": [], "test_chroms": []}

    def outcome(build) -> object:
        try:
            return build()
        except InvalidAnnotationError:
            return InvalidAnnotationError

    loader = outcome(
        lambda: (
            SingleSpecieDataset(
                zarr_root=store, split="train", species="human", split_config=config
            )._has_target_invalidity
        )
    )
    rule = outcome(lambda: declared_target_invalidity(names, label="test"))
    opened = outcome(lambda: open_dataset(store).species[0].has_target_invalidity)

    assert rule == loader == opened


def _stored_ids(n: int) -> pd.DataFrame:
    """Sequence IDs as make_store writes them, without coordinates."""
    return pd.DataFrame({"id": [f"human_{i}" for i in range(n)]})


def test_open_requires_a_registered_tracks_annotation(tmp_path) -> None:
    path = make_store(tmp_path / "data.zarr", species="human", n_sequences=4, annotations=False)
    publish_annotations(path, "human", _stored_ids(4), track_ids=None)
    with pytest.raises(
        MissingAnnotationError, match=r"\[human\] requires a registered tracks annotation.*publish_frame"
    ):
        open_dataset(path)
