"""Tests for the self-describing dataset format in regrex.data.dataset."""

import numpy as np
import pandas as pd
import pytest
import torch
import zarr

from regrex.data.annotation_access import add_split, set_annotation_variables
from regrex.data.annotations import AnnotationVariable
from regrex.data.dataset import open_dataset, resolve_store_path
from regrex.data.dataset_store import (
    DATASET_SCHEMA_VERSION,
    SCHEMA_VERSION_ATTR,
    UnsupportedDatasetError,
    stamp_schema_version,
)
from regrex.data.zarr_dataset import SingleSpecieDataset
from regrex.utils.sequence_encoding import NUM_BASES
from tests.data.store_helpers import make_store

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
    import regrex.data.dataset_store as dataset_store

    def fail(*args, **kwargs):
        raise AssertionError("open_dataset loaded annotation values")

    monkeypatch.setattr(dataset_store, "_read_annotation", fail)
    assert open_dataset(tiny_dataset["store"]).species


def test_split_options_list_chromosome_and_split_variables(tmp_path):
    from regrex.data.annotations import split_info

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

    assert open_dataset(with_coords).species[0].split_options == ("chromosome", "fold_0")
    assert open_dataset(bare).species[0].split_options == ()
    assert "none (add a split to train)" in open_dataset(bare).describe()
