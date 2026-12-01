"""
Tests for datasets in regrex.data.loading.zarr_dataset
"""

import numpy as np
import pandas as pd
import pytest
import torch
import zarr
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from regrex.data.loading.augmentations import ReverseComplement, StochasticShift
from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.data.loading.zarr_dataset import (
    MultiSpecieEpochSampler,
    MultiSpecieRandomDataset,
    SingleSpecieDataset,
    SingleSpecieStepSampler,
    build_celltype_union_mapping,
    collate_multispecies_random,
)
from regrex.data.storage.annotation_access import publish_frame
from regrex.data.storage.annotations import InvalidAnnotationError, MissingAnnotationError
from regrex.data.storage.dataset_store import read_inventory, stamp_schema_version
from regrex.data.storage.store_arrays import SelectedTrackReader
from regrex.data.storage.target_storage import (
    TARGET_MATERIALIZATIONS_ATTR,
    TARGET_PIPELINE_FINGERPRINT_ATTR,
    TargetMaterializationData,
    TargetMaterializationRecord,
)
from regrex.data.targets.target_processing import TARGET_PROCESSING_SCHEMA_VERSION
from regrex.data.targets.target_transforms import SoftClipParams
from regrex.utils.sequence_encoding import NUM_BASES, PADDING_INDEX
from tests.data.store_helpers import make_store, publish_annotations


def _selection_store(tmp_path, tracks=("plus", "minus", "other", "atac")):
    sequences = pd.DataFrame(
        {
            "id": [f"s{i}" for i in range(6)],
            "split": ["train", "train", "val", "train", "test", "val"],
            "is_specific": [True, False, True, True, True, True],
            "left_pad": [1, 0, 0, 0, 0, 0],
            "right_pad": [0] * 6,
            "wide_left_pad": [3, 0, 0, 0, 0, 0],
            "wide_right_pad": [0] * 6,
            "tgt_n_left_invalid": [1, 0, 0, 0, 0, 0],
            "tgt_n_right_invalid": [0] * 6,
        }
    )
    store = make_store(
        tmp_path / "selected.zarr",
        input_length=12,
        output_bins=4,
        track_ids=tracks,
        sequences=sequences,
        annotations=False,
    )
    group = zarr.open_group(store, mode="a")["human"]
    group["seq"].attrs["shift_pad"] = 2
    group["target"].attrs.update({"bin_size": 2, "target_mode": "central_window", "track_strand_pair": [1, 0, 2, 3]})
    params = SoftClipParams.from_targets_df(
        pd.DataFrame(
            {
                "identifier": list(tracks),
                "sum_stat": ["sum"] * 4,
                "clip": [100, 200, 300, 400],
                "clip_soft": [10, 20, 30, 40],
                "scale": [1, 2, 3, 4],
            }
        )
    )
    group["target"].attrs.update(params.to_zarr_attrs())
    publish_annotations(store, "human", sequences, tracks)
    return store, sequences


def _selection_module(store, **kwargs):
    return ZarrDataModule(
        store,
        "single-species",
        "human",
        {"method": "annotation"},
        num_workers=0,
        batch_size=2,
        pin_memory=False,
        **kwargs,
    )


@pytest.mark.parametrize("augmented", [False, True])
def test_selection_batches_equal_stored_subset(tmp_path, augmented, monkeypatch):
    """Subset reads, masks, metadata and seeded augmentations match an independently stored copy."""
    full, sequences = _selection_store(tmp_path)
    indices = [3, 1, 0]
    names = ["atac", "minus", "plus"]
    subset = make_store(
        tmp_path / "subset.zarr",
        input_length=12,
        output_bins=4,
        track_ids=names,
        sequences=sequences,
        annotations=False,
    )
    source = zarr.open_group(full, mode="r")["human"]
    dest = zarr.open_group(subset, mode="a")["human"]
    dest["seq"][:] = source["seq"][:]
    dest["seq"].attrs.update(dict(source["seq"].attrs))
    dest["target"][:] = source["target"].oindex[:, :, indices]
    dest["target"].attrs.update({"bin_size": 2, "target_mode": "central_window", "track_strand_pair": [0, 2, 1]})
    params = SoftClipParams.from_zarr_attrs(
        {**source["target"].attrs, "celltype_names": ["plus", "minus", "other", "atac"]}
    )
    dest["target"].attrs.update(params.select(indices).to_zarr_attrs())
    publish_annotations(subset, "human", sequences, names)
    augmentations = [{"reverse_complement": {"p": 0.5}}, {"stochastic_shift": {"max_shift": 2}}] if augmented else []
    selected = _selection_module(
        full,
        selection={"zarr_root": full, "species": "human", "tracks": indices},
        augmentations=augmentations,
    )
    copied = _selection_module(subset, augmentations=augmentations)
    for module in (selected, copied):
        assert module.model_metadata() == (names, 8)
        module.setup("train")
        assert module.train_dataset.celltype_names == names
        actual_params = module.train_dataset.target_transform_params()
        assert actual_params.track_names == tuple(names)
        torch.testing.assert_close(actual_params.scale, params.select(indices).scale)

    # Observe the actual Zarr reads: only the selected columns are returned.
    reads = []
    original = zarr.Array.get_orthogonal_selection

    def record_read(array, selection, *args, **kwargs):
        values = original(array, selection, *args, **kwargs)
        if array.path == "human/target" and array.shape[-1] == 4:
            reads.append((selection, values.shape))
        return values

    monkeypatch.setattr(zarr.Array, "get_orthogonal_selection", record_read)
    torch.manual_seed(31)
    expected = list(copied.train_dataloader())
    torch.manual_seed(31)
    actual = list(selected.train_dataloader())
    for batch, reference in zip(actual, expected, strict=True):
        for key in ("seq", "target", "target_mask", "content_mask", "index", "shift", "reverse_complemented"):
            torch.testing.assert_close(batch[key], reference[key], rtol=0, atol=0)
    assert len(reads) == 3
    for selection, shape in reads:
        np.testing.assert_array_equal(selection[2], indices)
        assert shape == (4, len(indices))


def test_selected_track_reads_single_chunk_endpoints_without_full_width_result(tmp_path, monkeypatch):
    values = np.arange(2 * 5 * 10, dtype=np.float32).reshape(2, 5, 10)
    target = zarr.create_array(tmp_path / "target.zarr", shape=values.shape, dtype=values.dtype, chunks=(1, 5, 10))
    target[:] = values
    reads = []
    original = zarr.Array.get_orthogonal_selection

    def record_read(array, selection, *args, **kwargs):
        result = original(array, selection, *args, **kwargs)
        reads.append(result.shape)
        return result

    monkeypatch.setattr(zarr.Array, "get_orthogonal_selection", record_read)
    tracks = [9, 0]
    np.testing.assert_array_equal(SelectedTrackReader(target, tracks)(1), values[1][:, tracks])
    assert reads == [(5, len(tracks))]


@pytest.mark.parametrize("sharded", [False, True])
def test_selected_track_reads_decode_only_chunks_holding_selected_tracks(tmp_path, sharded):
    values = np.arange(3 * 5 * 10, dtype=np.float32).reshape(3, 5, 10)
    layout = {"shards": (1, 5, 10), "chunks": (1, 5, 2)} if sharded else {"chunks": (1, 5, 2)}
    target = zarr.create_array(tmp_path / "target.zarr", shape=values.shape, dtype=values.dtype, **layout)
    target[:] = values
    tracks = [7, 2, 3, 6]
    read = SelectedTrackReader(target, tracks)
    # Track chunks 1 and 3 hold the selection; chunk 2 between them is never decoded.
    assert read.slices == (slice(2, 4), slice(6, 8))
    np.testing.assert_array_equal(read(1), values[1][:, tracks])


@pytest.mark.parametrize(("tracks", "error"), [([], ValueError), ([1, 1], ValueError), ([10], IndexError)])
def test_selected_track_reader_rejects_bad_positions(tmp_path, tracks, error):
    target = zarr.create_array(tmp_path / "target.zarr", shape=(1, 5, 10), dtype="f4", chunks=(1, 5, 2))
    with pytest.raises(error):
        SelectedTrackReader(target, tracks)


def test_sequence_selection_precedes_specificity_and_preserves_view_order(tmp_path):
    store, _ = _selection_store(tmp_path)
    module = _selection_module(
        store,
        selection={"zarr_root": store, "species": "human", "sequences": [5, 3, 1, 2, 0, 4]},
    )
    module.split_config["specificity_filter"] = {"enabled": True, "apply_to": ["train", "val", "test"]}
    module.setup()
    assert module.train_dataset.indices == [3, 0]
    assert module.val_dataset.indices == [5, 2]
    assert module.test_dataset.indices == [4]
    assert [module.train_dataset[i]["index"] for i in range(2)] == [3, 0]


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"tracks": []}, ValueError, "must not be empty"),
        ({"sequences": []}, ValueError, "must not be empty"),
        ({"tracks": [1, 1]}, ValueError, "duplicated"),
        ({"tracks": [4]}, IndexError, "out of range"),
        ({"tracks": [True]}, TypeError, "must be integers"),
        ({"tracks": None}, TypeError, "cannot be null"),
        ({"species": "mouse"}, ValueError, "species"),
        ({"zarr_root": "/another/store.zarr"}, ValueError, "belong to store"),
        ({"unexpected": []}, ValueError, "selection accepts"),
    ],
)
def test_bad_loader_selection_fails_before_reading(tmp_path, change, error, message):
    store, _ = _selection_store(tmp_path)
    selection = {"zarr_root": store, "species": "human", "tracks": [3, 0, 1]} | change
    module = _selection_module(store, selection=selection)
    with pytest.raises(error, match=message):
        module.model_metadata()
    with pytest.raises(error, match=message):
        module.setup("train")
    assert module.train_dataset is None


def test_selection_with_no_training_rows_fails(tmp_path):
    store, _ = _selection_store(tmp_path)
    module = _selection_module(store, selection={"zarr_root": store, "species": "human", "sequences": [2, 5]})
    with pytest.raises(ValueError, match="no training rows after splitting"):
        module.setup("train")


@pytest.mark.parametrize("indices", [[0], [3, 1]])
def test_selection_with_incomplete_strand_pairs_rejects_rc(tmp_path, indices):
    store, _ = _selection_store(tmp_path)
    kwargs = {"selection": {"zarr_root": store, "species": "human", "tracks": indices}}
    module = _selection_module(store, augmentations=[{"reverse_complement": {"p": 1}}], **kwargs)
    with pytest.raises(ValueError, match="both tracks of every strand pair"):
        module.setup("train")
    disabled = _selection_module(store, augmentations=[{"reverse_complement": {"p": 0}}], **kwargs)
    disabled.setup("train")
    assert disabled.train_dataset[0]["target"].shape == (4, len(indices))


def test_multispecies_selection_aligns_union_and_masks(tmp_path):
    store = make_store(tmp_path / "ds.zarr", track_ids=["shared", "human-only"])
    make_store(store, species="mouse", track_ids=["mouse-only", "shared"])
    selection = {"zarr_root": store, "species": "human", "tracks": [1]}
    mapping = build_celltype_union_mapping(store, ["human", "mouse"], selection=selection)
    assert mapping["celltype_list"] == ["human-only", "mouse-only", "shared"]
    assert mapping["specie_celltypes"] == {"human": ["human-only"], "mouse": ["mouse-only", "shared"]}
    np.testing.assert_array_equal(mapping["specie_masks"]["human"], [1, 0, 0])
    np.testing.assert_array_equal(mapping["specie_masks"]["mouse"], [0, 1, 1])
    module = ZarrDataModule(
        store,
        "multi-species",
        ["human", "mouse"],
        {"method": "chromosome", "train_chroms": ["chr1", "chr2"], "val_chroms": ["chr3"], "test_chroms": ["chr4"]},
        selection=selection,
        num_workers=0,
        batch_size=2,
    )
    assert module.model_metadata()[0] == mapping["specie_celltypes"]
    module.setup("train")
    bundle = next(iter(module.train_dataloader()))
    assert bundle["human"]["target"].shape == (2, 2, 1)
    assert bundle["mouse"]["target"].shape == (2, 2, 2)
    with pytest.raises(ValueError, match="does not match"):
        build_celltype_union_mapping(store, ["mouse"], selection=selection)


def test_derived_selection_checks_stored_order_before_subsetting(tmp_path):
    store, _ = _selection_store(tmp_path)
    group = zarr.open_group(store, mode="a")["human"]
    derived = group.create_array("target__scaled", data=group["target"][:] * 2)
    record = TargetMaterializationRecord(
        {
            "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
            "array_name": "target__scaled",
            "source_array": "target",
            "source_sha256": "abc",
            "input_space": "source",
            "output_space": "scaled",
            "pipeline_fingerprint": "pipeline",
            "materialization_fingerprint": "materialized",
            "track_names": ["plus", "minus", "other", "atac"],
            "shape": list(derived.shape),
            "dtype": str(derived.dtype),
        }
    )
    group.attrs[TARGET_MATERIALIZATIONS_ATTR] = {"target__scaled": record.to_dict()}
    derived.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = record.pipeline_fingerprint
    selected = _selection_module(
        store,
        target_array="target__scaled",
        selection={"zarr_root": store, "species": "human", "tracks": [3, 1, 0]},
        augmentations=[{"reverse_complement": {"p": 1}}],
    )
    selected.setup("train")
    expected = torch.tensor(derived.oindex[0, :, [3, 0, 1]]).flip(0)
    torch.testing.assert_close(selected.train_dataset[0]["target"], expected)
    bad = record.to_dict()
    bad["track_names"] = ["minus", "plus", "other", "atac"]
    group.attrs[TARGET_MATERIALIZATIONS_ATTR] = {"target__scaled": bad}
    with pytest.raises(ValueError, match="track order.*disagrees"):
        selected.setup("train")


def test_track_union_rejects_tampered_ids(tmp_path):
    store = make_store(tmp_path / "ds.zarr")
    root = zarr.open_group(store, mode="a")
    entry = read_inventory(root).entry_for("human", "tracks")
    root[entry.path]["track"][0] = "x0"
    with pytest.raises(InvalidAnnotationError, match="content changed"):
        build_celltype_union_mapping(store, ["human"])


@pytest.mark.parametrize("input_length, output_bins", [(2048, 7), (1920, 8), (2176, 8), (2048, 1)])
def test_reverse_complement_rejects_asymmetric_target_span(tmp_path, input_length, output_bins):
    store = make_store(tmp_path / "ds.zarr", input_length=input_length, output_bins=output_bins)
    group = zarr.open_group(store, mode="a")["human"]
    group["target"].attrs.update({"bin_size": 128, "target_mode": "central_window"})
    kwargs = {
        "zarr_root": store,
        "species": "human",
        "split": "train",
        "split_config": {"method": "chromosome", "train_chroms": ["chr1"]},
    }
    # Without RC (or when disabled), the asymmetric forward crop is valid.
    assert len(SingleSpecieDataset(**kwargs)) > 0
    assert len(SingleSpecieDataset(**kwargs, augmentations=[ReverseComplement(p=0)])) > 0
    with pytest.raises(ValueError, match="asymmetric.*target.*span"):
        SingleSpecieDataset(**kwargs, augmentations=[ReverseComplement(p=1)])


def test_reverse_complement_without_bin_size_metadata_warns(tmp_path, caplog):
    """A store without target geometry attrs cannot be checked; the assumption is logged, not silent."""
    store = make_store(tmp_path / "ds.zarr", input_length=2048, output_bins=8)
    kwargs = {
        "zarr_root": store,
        "species": "human",
        "split": "train",
        "split_config": {"method": "chromosome", "train_chroms": ["chr1"]},
    }
    with caplog.at_level("WARNING"):
        SingleSpecieDataset(**kwargs, augmentations=[ReverseComplement(p=1)])
    assert "cannot verify that the target span is symmetric" in caplog.text


def test_reverse_complement_preserves_symmetric_target_positions(tmp_path):
    store = make_store(tmp_path / "ds.zarr", input_length=2048, output_bins=8)
    group = zarr.open_group(store, mode="a")["human"]
    group["target"].attrs.update({"bin_size": 128, "target_mode": "central_window"})
    # Target values label the original input bins, independently of nucleotide values.
    group["target"][0] = np.arange(4, 12, dtype=np.float32)[:, None]
    sample = SingleSpecieDataset(
        zarr_root=store,
        species="human",
        split="train",
        split_config={"method": "chromosome", "train_chroms": ["chr1"]},
        augmentations=[ReverseComplement(p=1)],
    )[0]
    expected = torch.arange(16).flip(0)[4:12].float()
    torch.testing.assert_close(sample["target"][:, 0], expected)


def test_track_union_preserves_order_and_species_masks(tmp_path):
    store = make_store(tmp_path / "ds.zarr", track_ids=["shared", "human-only"])
    make_store(store, species="mouse", track_ids=["mouse-only", "shared"])
    mapping = build_celltype_union_mapping(store, ["human", "mouse"])
    assert mapping["celltype_list"] == ["human-only", "mouse-only", "shared"]
    assert mapping["specie_celltypes"]["mouse"] == ["mouse-only", "shared"]
    np.testing.assert_array_equal(mapping["specie_masks"]["human"], [1, 0, 1])
    np.testing.assert_array_equal(mapping["specie_masks"]["mouse"], [0, 1, 1])


def test_track_union_rejects_species_without_tracks_annotation(tmp_path):
    store = make_store(tmp_path / "ds.zarr", annotations=False)
    make_store(store, species="mouse", annotations=False)

    with pytest.raises(MissingAnnotationError, match="verified tracks annotation"):
        build_celltype_union_mapping(store, ["human", "mouse"])


def _publish(zarr_root, species: str, coords_df: pd.DataFrame, track_ids) -> None:
    """Publish sequences + tracks annotations for a species already holding seq/target/id."""
    publish_annotations(str(zarr_root), species, coords_df, track_ids)


@pytest.fixture
def toy_zarr_data(tmp_path):
    """
    Create a minimal toy zarr dataset with 3 species for testing.

    Returns:
        dict with keys: zarr_root, species_list, split_config, dataset_info
    """
    zarr_root = tmp_path / "test.zarr"

    # Create zarr store
    root = zarr.open_group(str(zarr_root), mode="w")
    stamp_schema_version(root)

    # Dataset parameters
    species_list = ["human", "mouse", "rat"]
    L = 1000  # sequence length (shorter for testing)
    T = 8  # number of bins
    C = 5  # number of cell types

    # Number of samples per species (different sizes to test handling)
    n_samples = {
        "human": 100,
        "mouse": 80,
        "rat": 60,
    }

    # Create data for each species
    for species, n in n_samples.items():
        grp = root.create_group(species)

        # Sequences (uint8 indices)
        grp.create_array("seq", data=np.random.randint(0, 5, size=(n, L), dtype=np.uint8))

        # Targets (float32), have to be positive
        grp.create_array("target", data=np.abs(np.random.randn(n, T, C)).astype(np.float32))
        track_ids = [f"celltype_{i}" for i in range(C)]

        # Similarity (2 other species)
        n_other = len(species_list) - 1
        similarity_data = np.random.uniform(0, 100, size=(n, n_other)).astype(np.float32)
        sim_arr = grp.create_array("similarity", data=similarity_data)
        other_species = [s for s in species_list if s != species]
        sim_arr.attrs["target_species"] = other_species

        # Create coords file for chromosome-based splitting
        # Assign chromosomes to create 60/20/20 split
        n_train = int(0.6 * n)
        n_val = int(0.2 * n)

        chroms = ["chr1"] * n_train + ["chr2"] * n_val + ["chr3"] * (n - n_train - n_val)
        ids = [f"{chroms[i]}_{i * 1000}_{(i + 1) * 1000}" for i in range(n)]
        grp.create_array("id", data=np.array(ids))
        coords_df = pd.DataFrame(
            {
                "id": ids,
                "chromosome": chroms,
                "start": np.arange(n) * 1000,
                "end": (np.arange(n) + 1) * 1000,
                "left_pad": np.zeros(n, dtype=int),
                "right_pad": np.zeros(n, dtype=int),
            }
        )
        _publish(zarr_root, species, coords_df, track_ids)

    # Create split config for chromosome-based splits
    split_config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": ["chr2"],
        "test_chroms": ["chr3"],
    }

    return {
        "zarr_root": zarr_root,
        "split_config": split_config,
        "species_list": species_list,
        "n_samples": n_samples,
        "L": L,
        "T": T,
        "C": C,
    }


def test_single_specie_dataset_basic(toy_zarr_data):
    """Test basic SingleSpecieDataset functionality."""
    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=toy_zarr_data["split_config"],
        split="train",
        species="human",
    )

    # Check length (train split = chr1, which is 60% of 100 = 60)
    expected_len = int(0.6 * toy_zarr_data["n_samples"]["human"])
    assert len(dataset) == expected_len

    # Check sample structure
    sample = dataset[0]
    assert "seq" in sample
    assert "target" in sample
    assert "similarity" in sample
    assert "index" in sample

    # Check shapes
    assert sample["seq"].shape == (toy_zarr_data["L"],)
    assert sample["target"].shape == (toy_zarr_data["T"], toy_zarr_data["C"])
    assert sample["similarity"].shape == (2,)  # 2 other species

    # Check types
    assert sample["seq"].dtype == torch.int64
    assert sample["target"].dtype == torch.float32

    # Check reverse_complemented key exists
    assert "reverse_complemented" in sample
    assert isinstance(sample["reverse_complemented"], bool)


def test_reverse_complement_index_mode(toy_zarr_data):
    """Test reverse complement augmentation with index-encoded sequences (uint8)."""
    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=toy_zarr_data["split_config"],
        split="train",
        species="human",
        augmentations=["reverse_complement"],
    )

    # Collect samples until we see both augmented and non-augmented
    torch.manual_seed(42)
    seen_rc = False
    seen_normal = False
    for _ in range(100):
        sample = dataset[0]
        if sample["reverse_complemented"]:
            seen_rc = True
        else:
            seen_normal = True
        if seen_rc and seen_normal:
            break

    assert seen_rc, "Expected at least one reverse-complemented sample"
    assert seen_normal, "Expected at least one non-augmented sample"


def test_reverse_complement_index_mode_correctness(toy_zarr_data):
    """Test that reverse complement on index-encoded seqs flips and complements only standard bases."""
    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=toy_zarr_data["split_config"],
        split="train",
        species="human",
        augmentations=["reverse_complement"],
    )

    # Get the raw sequence and target for the first sample
    zarr_idx = dataset.indices[0]
    raw_seq = torch.from_numpy(dataset.sequences[zarr_idx].astype(np.int64))
    raw_target = torch.from_numpy(dataset.targets[zarr_idx])

    # Force reverse complement by controlling the RNG
    found = False
    for _ in range(200):
        sample = dataset[0]
        if sample["reverse_complemented"]:
            # Correct RC: reverse first, then complement only standard bases (0-3).
            # N (4) and padding (-1) must be preserved as-is.
            seq_flipped = raw_seq.flip(0)
            is_standard = (seq_flipped >= 0) & (seq_flipped <= 3)
            expected_seq = torch.where(is_standard, 3 - seq_flipped, seq_flipped)
            expected_target = raw_target.flip(0)
            assert torch.equal(sample["seq"], expected_seq), "Index-mode RC seq mismatch"
            assert torch.equal(sample["target"], expected_target), "RC target mismatch"
            found = True
            break

    assert found, "Never got a reverse-complemented sample"


def test_reverse_complement_index_mode_preserves_n_and_padding(tmp_path):
    """RC must leave N (index=4) and padding (index=-1) positions unchanged."""
    zarr_root = tmp_path / "ns.zarr"

    root = zarr.open_group(str(zarr_root), mode="w")
    stamp_schema_version(root)
    _, T, C, n = 10, 4, 2, 20
    grp = root.create_group("human")

    # Build a deterministic sequence: A C G T N A C G T N (indices 0 1 2 3 4 0 1 2 3 4)
    seq_template = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=np.int8)
    seqs = np.tile(seq_template, (n, 1))
    grp.create_array("seq", data=seqs)
    grp.create_array("target", data=np.ones((n, T, C), dtype=np.float32))
    track_ids = [f"ct_{i}" for i in range(C)]

    chroms = ["chr1"] * 12 + ["chr2"] * 4 + ["chr3"] * 4
    ids = [f"{chroms[i]}_{i * 1000}_{(i + 1) * 1000}" for i in range(n)]
    grp.create_array("id", data=np.array(ids))
    coords_df = pd.DataFrame(
        {
            "id": ids,
            "chromosome": chroms,
            "start": np.arange(n) * 1000,
            "end": (np.arange(n) + 1) * 1000,
            "left_pad": np.zeros(n, dtype=int),
            "right_pad": np.zeros(n, dtype=int),
        }
    )
    _publish(zarr_root, "human", coords_df, track_ids)

    split_config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": ["chr2"],
        "test_chroms": ["chr3"],
    }

    dataset = SingleSpecieDataset(
        zarr_root=zarr_root,
        split_config=split_config,
        split="train",
        species="human",
        augmentations=["reverse_complement"],
    )

    # Expected RC: reverse [0,1,2,3,4,0,1,2,3,4] → [4,3,2,1,0,4,3,2,1,0]
    # then complement standard bases (0-3) only:  [4,0,1,2,3,4,0,1,2,3]
    # N (4) stays 4, not -1
    expected_rc = torch.tensor([4, 0, 1, 2, 3, 4, 0, 1, 2, 3], dtype=torch.int64)

    found = False
    for _ in range(200):
        sample = dataset[0]
        if sample["reverse_complemented"]:
            assert torch.equal(sample["seq"], expected_rc), (
                f"RC with N mismatch. Got {sample['seq']}, expected {expected_rc}"
            )
            # N positions must remain 4 (not become -1/padding)
            assert (sample["seq"] != -1).all(), "Padding index (-1) appeared in N position after RC"
            found = True
            break

    assert found, "Never got a reverse-complemented sample in N-preservation test"


def test_reverse_complement_onehot_mode(toy_zarr_data, tmp_path):
    """Test reverse complement augmentation with one-hot encoded sequences (float32)."""
    zarr_root = tmp_path / "onehot.zarr"

    root = zarr.open_group(str(zarr_root), mode="w")
    stamp_schema_version(root)
    L, T, C, n = 100, 8, 5, 40
    grp = root.create_group("human")

    # Create one-hot encoded sequences (L, NUM_BASES) per sample
    seqs = np.zeros((n, L, NUM_BASES), dtype=np.float32)
    for i in range(n):
        indices = np.random.randint(0, NUM_BASES, size=L)
        seqs[i, np.arange(L), indices] = 1.0
    grp.create_array("seq", data=seqs)
    grp.create_array("target", data=np.abs(np.random.randn(n, T, C)).astype(np.float32))
    track_ids = [f"ct_{i}" for i in range(C)]

    n_train = int(0.6 * n)
    n_val = int(0.2 * n)
    chroms = ["chr1"] * n_train + ["chr2"] * n_val + ["chr3"] * (n - n_train - n_val)
    ids = [f"{chroms[i]}_{i * 1000}_{(i + 1) * 1000}" for i in range(n)]
    grp.create_array("id", data=np.array(ids))
    coords_df = pd.DataFrame(
        {
            "id": ids,
            "chromosome": chroms,
            "start": np.arange(n) * 1000,
            "end": (np.arange(n) + 1) * 1000,
            "left_pad": np.zeros(n, dtype=int),
            "right_pad": np.zeros(n, dtype=int),
        }
    )
    _publish(zarr_root, "human", coords_df, track_ids)

    split_config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": ["chr2"],
        "test_chroms": ["chr3"],
    }

    dataset = SingleSpecieDataset(
        zarr_root=zarr_root,
        split_config=split_config,
        split="train",
        species="human",
        augmentations=["reverse_complement"],
    )

    # Get raw data
    zarr_idx = dataset.indices[0]
    raw_seq = torch.from_numpy(dataset.sequences[zarr_idx])
    raw_target = torch.from_numpy(dataset.targets[zarr_idx])

    found = False
    for _ in range(200):
        sample = dataset[0]
        if sample["reverse_complemented"]:
            expected_seq = raw_seq.flip(0).flip(1)
            expected_target = raw_target.flip(0)
            assert torch.equal(sample["seq"], expected_seq), "One-hot RC seq mismatch"
            assert torch.equal(sample["target"], expected_target), "One-hot RC target mismatch"
            assert sample["seq"].shape == raw_seq.shape, "Shape should be preserved"
            found = True
            break

    assert found, "Never got a reverse-complemented sample in one-hot mode"


def test_reverse_complement_disabled_for_val_test(toy_zarr_data):
    """Reverse complement is gated by `augmentations` (default none), not by split."""
    for split in ["val", "test"]:
        dataset = SingleSpecieDataset(
            zarr_root=toy_zarr_data["zarr_root"],
            split_config=toy_zarr_data["split_config"],
            split=split,
            species="human",
        )

        for i in range(min(10, len(dataset))):
            sample = dataset[i]
            assert sample["reverse_complemented"] is False, f"reverse_complemented should be False for {split} split"


@pytest.fixture
def shift_zarr_data(tmp_path):
    """Toy zarr dataset with a shift_pad-widened stored sequence for stochastic-shift tests."""
    zarr_root = tmp_path / "shift.zarr"

    root = zarr.open_group(str(zarr_root), mode="w")
    stamp_schema_version(root)
    shift_pad = 5
    L = 20  # model input length
    L_wide = L + 2 * shift_pad
    T, C, n = 4, 2, 10

    grp = root.create_group("human")
    seq_arr = grp.create_array("seq", data=np.random.randint(0, NUM_BASES, size=(n, L_wide), dtype=np.uint8))
    seq_arr.attrs["shift_pad"] = shift_pad
    grp.create_array("target", data=np.abs(np.random.randn(n, T, C)).astype(np.float32))
    track_ids = [f"ct_{i}" for i in range(C)]

    chroms = ["chr1"] * n
    ids = [f"{chroms[i]}_{i * 1000}_{(i + 1) * 1000}" for i in range(n)]
    grp.create_array("id", data=np.array(ids))
    coords_df = pd.DataFrame(
        {
            "id": ids,
            "chromosome": chroms,
            "start": np.arange(n) * 1000,
            "end": (np.arange(n) + 1) * 1000,
            "left_pad": np.zeros(n, dtype=int),
            "right_pad": np.zeros(n, dtype=int),
            "wide_left_pad": np.zeros(n, dtype=int),
            "wide_right_pad": np.zeros(n, dtype=int),
        }
    )
    _publish(zarr_root, "human", coords_df, track_ids)

    split_config = {"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": [], "test_chroms": []}
    return {"zarr_root": zarr_root, "split_config": split_config, "shift_pad": shift_pad, "L": L}


def _padded_shift_store(
    tmp_path, *, shift_pad: int, wide_pads: tuple[int, int] | None, central_pads=None, include_central: bool = True
):
    """One-row store whose stored row is ``'.'`` padding at both ends, with position-labelled bases between.

    Row layout (L=8, shift_pad=3, L_wide=14): fill at [0, 4) and [12, 14); bases 0..7 (A,C,G,T cycling)
    occupy [4, 12). The central model-input window [3, 11) therefore starts with one fill base.
    """
    zarr_root = tmp_path / "padded.zarr"
    root = zarr.open_group(str(zarr_root), mode="w")
    stamp_schema_version(root)
    L_wide = 8 + 2 * shift_pad
    wide_left, wide_right = 4, 2
    row = np.full(L_wide, PADDING_INDEX, dtype=np.int8)
    row[wide_left : L_wide - wide_right] = np.arange(L_wide - wide_left - wide_right) % NUM_BASES
    grp = root.create_group("human")
    seq_arr = grp.create_array("seq", data=row[None, :])
    seq_arr.attrs["shift_pad"] = shift_pad
    grp.create_array("target", data=np.ones((1, 4, 1), dtype=np.float32))
    grp.create_array("id", data=np.array(["chr1_0_8"]))
    if central_pads is None:
        central_pads = (max(wide_left - shift_pad, 0), max(wide_right - shift_pad, 0))
    coords = {"id": ["chr1_0_8"], "chromosome": ["chr1"], "start": [0], "end": [8]}
    if include_central:
        coords["left_pad"], coords["right_pad"] = [central_pads[0]], [central_pads[1]]
    if wide_pads is not None:
        coords["wide_left_pad"], coords["wide_right_pad"] = [wide_pads[0]], [wide_pads[1]]
    _publish(zarr_root, "human", pd.DataFrame(coords), ["ct_0"])
    return zarr_root, row


class TestStoredFlankPadding:
    """Fill inside the shift_pad flanks is masked for every served crop; missing geometry is an error."""

    split_config = {"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": [], "test_chroms": []}

    @pytest.mark.parametrize("shift", range(-3, 4))
    def test_every_shift_masks_exactly_the_fill(self, tmp_path, monkeypatch, shift):
        """Each offset the shift can draw crops seq and content_mask identically; forced, not sampled."""
        zarr_root, row = _padded_shift_store(tmp_path, shift_pad=3, wide_pads=(4, 2))
        augmentation = StochasticShift(max_shift=3)
        dataset = SingleSpecieDataset(zarr_root, "train", "human", self.split_config, augmentations=[augmentation])
        monkeypatch.setattr(augmentation, "_sample_shift", lambda: shift)
        sample = dataset[0]
        assert sample["shift"] == shift
        start = 3 + shift
        expected_seq = torch.from_numpy(row[start : start + 8].astype(np.int64))
        assert torch.equal(sample["seq"], expected_seq)
        # The mask is derived from stored padding geometry; the fixture's fill happens to be
        # PADDING_INDEX, which is the oracle for its position here.
        assert torch.equal(sample["content_mask"], expected_seq != PADDING_INDEX)

    def test_sampled_shifts_stay_within_max_shift(self, tmp_path):
        zarr_root, _ = _padded_shift_store(tmp_path, shift_pad=3, wide_pads=(4, 2))
        dataset = SingleSpecieDataset(
            zarr_root, "train", "human", self.split_config, augmentations=[StochasticShift(max_shift=3)]
        )
        torch.manual_seed(0)
        assert {dataset[0]["shift"] for _ in range(40)} <= set(range(-3, 4))

    def test_center_crop_masks_the_fill_the_central_window_sees(self, tmp_path):
        zarr_root, row = _padded_shift_store(tmp_path, shift_pad=3, wide_pads=(4, 2))
        dataset = SingleSpecieDataset(
            zarr_root, "val", "human", self.split_config | {"val_chroms": ["chr1"], "train_chroms": []}
        )
        sample = dataset[0]
        assert sample["content_mask"].tolist() == [False] + [True] * 7
        assert torch.equal(sample["seq"], torch.from_numpy(row[3:11].astype(np.int64)))

    def test_reverse_complement_flips_mask_with_sequence(self, tmp_path):
        zarr_root, row = _padded_shift_store(tmp_path, shift_pad=3, wide_pads=(4, 2))
        dataset = SingleSpecieDataset(
            zarr_root,
            "train",
            "human",
            self.split_config,
            augmentations=[StochasticShift(max_shift=3, p_no_shift=1.0), ReverseComplement(p=1.0)],
        )
        sample = dataset[0]
        assert sample["reverse_complemented"] is True
        assert sample["content_mask"].tolist() == [True] * 7 + [False]
        assert sample["seq"][-1].item() == PADDING_INDEX

    def test_missing_stored_padding_with_flank_is_rejected(self, tmp_path):
        zarr_root, _ = _padded_shift_store(tmp_path, shift_pad=3, wide_pads=None)
        with pytest.raises(InvalidAnnotationError, match="lacks 'wide_left_pad'/'wide_right_pad'"):
            SingleSpecieDataset(zarr_root, "train", "human", self.split_config)

    def test_missing_all_padding_with_flank_is_rejected(self, tmp_path):
        zarr_root, _ = _padded_shift_store(tmp_path, shift_pad=3, wide_pads=None, include_central=False)
        with pytest.raises(InvalidAnnotationError, match="has no padding metadata"):
            SingleSpecieDataset(zarr_root, "train", "human", self.split_config)

    def test_stored_padding_without_central_padding_is_rejected(self, tmp_path):
        zarr_root, _ = _padded_shift_store(tmp_path, shift_pad=3, wide_pads=(4, 2), include_central=False)
        with pytest.raises(InvalidAnnotationError, match="requires 'left_pad'/'right_pad'"):
            SingleSpecieDataset(zarr_root, "train", "human", self.split_config)

    def test_without_flank_central_padding_is_enough(self, tmp_path):
        zarr_root, row = _padded_shift_store(tmp_path, shift_pad=0, wide_pads=None)
        dataset = SingleSpecieDataset(zarr_root, "train", "human", self.split_config)
        sample = dataset[0]
        assert torch.equal(sample["content_mask"], torch.from_numpy(row != PADDING_INDEX))

    def test_inconsistent_stored_padding_is_rejected(self, tmp_path):
        zarr_root, _ = _padded_shift_store(tmp_path, shift_pad=3, wide_pads=(4, 2), central_pads=(0, 0))
        with pytest.raises(InvalidAnnotationError, match="disagrees with the central padding"):
            SingleSpecieDataset(zarr_root, "train", "human", self.split_config)

    def test_stored_padding_wider_than_the_row_is_rejected(self, tmp_path):
        zarr_root, _ = _padded_shift_store(tmp_path, shift_pad=3, wide_pads=(10, 5))
        with pytest.raises(InvalidAnnotationError, match="exceeds the stored width"):
            SingleSpecieDataset(zarr_root, "train", "human", self.split_config)


def test_no_augmentations_is_centered_crop_noop(shift_zarr_data):
    """With no augmentations configured, the dataset always serves the centered crop with shift=0."""
    dataset = SingleSpecieDataset(
        zarr_root=shift_zarr_data["zarr_root"],
        split_config=shift_zarr_data["split_config"],
        split="train",
        species="human",
    )
    zarr_idx = dataset.indices[0]
    stored = dataset.sequences[zarr_idx].astype(np.int64)
    shift_pad, length = shift_zarr_data["shift_pad"], shift_zarr_data["L"]
    expected = torch.from_numpy(stored[shift_pad : shift_pad + length])

    sample = dataset[0]
    assert sample["shift"] == 0
    assert sample["seq"].shape == (length,)
    assert sample["seq"].dtype == torch.int64
    torch.testing.assert_close(sample["seq"], expected)


def test_stochastic_shift_crops_at_sampled_shift(shift_zarr_data):
    """With a StochasticShift augmentation, the served seq is exactly stored_seq[shift_pad+shift : ...+L]."""
    dataset = SingleSpecieDataset(
        zarr_root=shift_zarr_data["zarr_root"],
        split_config=shift_zarr_data["split_config"],
        split="train",
        species="human",
        augmentations=[StochasticShift(max_shift=shift_zarr_data["shift_pad"])],
    )
    zarr_idx = dataset.indices[0]
    stored = dataset.sequences[zarr_idx].astype(np.int64)
    shift_pad, length = shift_zarr_data["shift_pad"], shift_zarr_data["L"]

    torch.manual_seed(0)
    found_nonzero_shift = False
    for _ in range(50):
        sample = dataset[0]
        assert sample["seq"].shape == (length,)
        start = shift_pad + sample["shift"]
        expected = torch.from_numpy(stored[start : start + length])
        torch.testing.assert_close(sample["seq"], expected)
        if sample["shift"] != 0:
            found_nonzero_shift = True

    assert found_nonzero_shift, "Expected at least one nonzero shift over many draws"


def test_max_shift_exceeds_shift_pad_raises(shift_zarr_data):
    """Dataset cannot shift beyond the stored flank."""
    with pytest.raises(ValueError, match="exceeds stored shift_pad"):
        SingleSpecieDataset(
            zarr_root=shift_zarr_data["zarr_root"],
            split_config=shift_zarr_data["split_config"],
            split="train",
            species="human",
            augmentations=[StochasticShift(max_shift=shift_zarr_data["shift_pad"] + 1)],
        )


def test_negative_max_shift_raises(shift_zarr_data):
    """max_shift < 0 is invalid regardless of stored shift_pad."""
    with pytest.raises(ValueError, match="max_shift=-1 must be >= 0"):
        SingleSpecieDataset(
            zarr_root=shift_zarr_data["zarr_root"],
            split_config=shift_zarr_data["split_config"],
            split="train",
            species="human",
            augmentations=[StochasticShift(max_shift=-1)],
        )


@pytest.mark.parametrize("shift_pad", ["5", 1.5, -1, 15])
def test_invalid_stored_shift_pad_raises(shift_zarr_data, shift_pad):
    """The loader validates the stored flank with the same rule as dataset opening."""
    seq = zarr.open_group(str(shift_zarr_data["zarr_root"]), mode="a")["human"]["seq"]
    seq.attrs["shift_pad"] = shift_pad
    with pytest.raises(InvalidAnnotationError, match=r"\[human\] 'seq' attr shift_pad"):
        SingleSpecieDataset(
            zarr_root=shift_zarr_data["zarr_root"],
            split_config=shift_zarr_data["split_config"],
            split="train",
            species="human",
        )


@pytest.mark.parametrize("p_no_shift", [-0.1, 1.1])
def test_p_no_shift_out_of_range_raises(shift_zarr_data, p_no_shift):
    """p_no_shift must be a probability in [0, 1]."""
    with pytest.raises(ValueError, match=r"p_no_shift=.* must be in \[0, 1\]"):
        SingleSpecieDataset(
            zarr_root=shift_zarr_data["zarr_root"],
            split_config=shift_zarr_data["split_config"],
            split="train",
            species="human",
            augmentations=[StochasticShift(max_shift=shift_zarr_data["shift_pad"], p_no_shift=p_no_shift)],
        )


def test_shift_pad_zero_disables_shift_with_warning(toy_zarr_data, caplog):
    """StochasticShift on a zero-shift_pad zarr store warns and disables shift, rather than raising."""
    stochastic_shift = StochasticShift(max_shift=3)
    with caplog.at_level("WARNING"):
        dataset = SingleSpecieDataset(
            zarr_root=toy_zarr_data["zarr_root"],
            split_config=toy_zarr_data["split_config"],
            split="train",
            species="human",
            augmentations=[stochastic_shift],
        )
    assert "disabling shift augmentation" in caplog.text
    assert stochastic_shift.max_shift == 0

    sample = dataset[0]
    assert sample["shift"] == 0


def test_independent_datasets_can_have_different_max_shift(shift_zarr_data):
    """Each dataset's StochasticShift owns its own max_shift; no cross-instance coordination needed."""
    dataset_a = SingleSpecieDataset(
        zarr_root=shift_zarr_data["zarr_root"],
        split_config=shift_zarr_data["split_config"],
        split="train",
        species="human",
        augmentations=[StochasticShift(max_shift=1)],
    )
    dataset_b = SingleSpecieDataset(
        zarr_root=shift_zarr_data["zarr_root"],
        split_config=shift_zarr_data["split_config"],
        split="train",
        species="human",
        augmentations=[StochasticShift(max_shift=shift_zarr_data["shift_pad"])],
    )
    assert dataset_a.augmentations[0].max_shift == 1
    assert dataset_b.augmentations[0].max_shift == shift_zarr_data["shift_pad"]


def test_target_unchanged_by_shift(shift_zarr_data):
    """Cropping the sequence at a nonzero shift must not alter the target."""
    dataset = SingleSpecieDataset(
        zarr_root=shift_zarr_data["zarr_root"],
        split_config=shift_zarr_data["split_config"],
        split="train",
        species="human",
        augmentations=[StochasticShift(max_shift=shift_zarr_data["shift_pad"])],
    )
    zarr_idx = dataset.indices[0]
    raw_target = torch.from_numpy(dataset.targets[zarr_idx])

    torch.manual_seed(1)
    for _ in range(20):
        sample = dataset[0]
        torch.testing.assert_close(sample["target"], raw_target)


def test_stochastic_shift_and_reverse_complement_compose(shift_zarr_data):
    """Both augmentations can be enabled together; shift crops first, then RC operates on the crop."""
    dataset = SingleSpecieDataset(
        zarr_root=shift_zarr_data["zarr_root"],
        split_config=shift_zarr_data["split_config"],
        split="train",
        species="human",
        augmentations=[StochasticShift(max_shift=shift_zarr_data["shift_pad"]), ReverseComplement(p=1.0)],
    )
    length = shift_zarr_data["L"]

    sample = dataset[0]
    assert sample["seq"].shape == (length,)
    assert sample["reverse_complemented"] is True


def test_empty_chrom_list_returns_empty_dataset(toy_zarr_data):
    """Explicitly empty chromosome list yields a zero-length dataset (no error)."""
    split_config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": [],
        "test_chroms": ["chr3"],
    }
    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=split_config,
        split="val",
        species="human",
    )
    assert len(dataset) == 0


def test_auto_train_chroms_uses_complement(toy_zarr_data):
    """'auto' train_chroms takes every chromosome not in val/test."""
    explicit_config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": ["chr2"],
        "test_chroms": ["chr3"],
    }
    complement_config = {
        "method": "chromosome",
        "train_chroms": "auto",
        "val_chroms": ["chr2"],
        "test_chroms": ["chr3"],
    }
    explicit = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=explicit_config,
        split="train",
        species="human",
    )
    complement = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=complement_config,
        split="train",
        species="human",
    )
    assert complement.indices == explicit.indices
    assert len(complement) == len(explicit)


def test_auto_train_chroms_excludes_omegaconf_listconfig_reserved_chroms(toy_zarr_data):
    """Hydra/OmegaConf list-like values must reserve val/test chromosomes for auto train."""
    split_config = OmegaConf.create(
        {
            "method": "chromosome",
            "train_chroms": "auto",
            "val_chroms": ["chr2"],
            "test_chroms": ["chr3"],
        }
    )

    assert type(split_config["val_chroms"]).__name__ == "ListConfig"

    train_dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=split_config,
        split="train",
        species="human",
    )
    val_dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=split_config,
        split="val",
        species="human",
    )
    test_dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=split_config,
        split="test",
        species="human",
    )

    train_indices = set(train_dataset.indices)
    val_indices = set(val_dataset.indices)
    test_indices = set(test_dataset.indices)
    assert train_indices.isdisjoint(val_indices)
    assert train_indices.isdisjoint(test_indices)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("val_chroms", "chr2"),
        ("test_chroms", 42),
    ],
)
def test_auto_train_chroms_rejects_invalid_reserved_values(toy_zarr_data, key, value):
    """Invalid val/test values must fail fast for auto train chromosome selection."""
    split_config = {"method": "chromosome", "train_chroms": "auto", key: value}

    with pytest.raises(ValueError, match=rf"'{key}' must be a collection of chromosome names"):
        SingleSpecieDataset(
            zarr_root=toy_zarr_data["zarr_root"],
            split_config=split_config,
            split="train",
            species="human",
        )


def test_auto_train_chroms_raises_when_all_reserved(toy_zarr_data):
    """'auto' train with val/test covering all chromosomes leaves nothing for train."""
    split_config = {
        "method": "chromosome",
        "train_chroms": "auto",
        "val_chroms": ["chr1", "chr2"],
        "test_chroms": ["chr3"],
    }
    with pytest.raises(ValueError, match="no chromosomes left for train"):
        SingleSpecieDataset(
            zarr_root=toy_zarr_data["zarr_root"],
            split_config=split_config,
            split="train",
            species="human",
        )


def test_auto_train_chroms_only_one_of_val_test_defined(toy_zarr_data):
    """'auto' train works when only one of val_chroms/test_chroms is defined."""
    # Only test defined (val_chroms key omitted entirely); train = all but chr3.
    split_config = {
        "method": "chromosome",
        "train_chroms": "auto",
        "test_chroms": ["chr3"],
    }
    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=split_config,
        split="train",
        species="human",
    )
    assert len(dataset) > 0


def test_auto_train_chroms_no_val_test_uses_all(toy_zarr_data):
    """'auto' train with no val/test reserves nothing and uses every chromosome."""
    split_config = {
        "method": "chromosome",
        "train_chroms": "auto",
    }
    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=split_config,
        split="train",
        species="human",
    )
    assert len(dataset) > 0


def test_auto_rejected_for_val_test(toy_zarr_data):
    """'auto' is train-only; using it for val/test is an error."""
    for split in ["val", "test"]:
        split_config = {
            "method": "chromosome",
            "train_chroms": ["chr1"],
            f"{split}_chroms": "auto",
        }
        with pytest.raises(ValueError, match="only valid for train_chroms"):
            SingleSpecieDataset(
                zarr_root=toy_zarr_data["zarr_root"],
                split_config=split_config,
                split=split,
                species="human",
            )


def test_empty_train_chroms_returns_nothing(toy_zarr_data):
    """An explicit empty train_chroms means no windows (unambiguous, any split)."""
    split_config = {
        "method": "chromosome",
        "train_chroms": [],
        "val_chroms": ["chr2"],
        "test_chroms": ["chr3"],
    }
    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=split_config,
        split="train",
        species="human",
    )
    assert len(dataset) == 0


def test_unknown_chrom_list_still_raises(toy_zarr_data):
    """A non-empty chrom list that matches nothing is still an error (likely typo)."""
    split_config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": ["chr99"],
        "test_chroms": ["chr3"],
    }
    with pytest.raises(ValueError, match="No windows found"):
        SingleSpecieDataset(
            zarr_root=toy_zarr_data["zarr_root"],
            split_config=split_config,
            split="val",
            species="human",
        )


def test_single_specie_dataloader_no_shuffle(toy_zarr_data):
    """Test single-species dataloader without shuffling."""
    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=toy_zarr_data["split_config"],
        split="val",
        species="mouse",
    )

    loader = DataLoader(
        dataset,
        batch_size=8,
        num_workers=0,
        shuffle=False,
    )

    loader_second = DataLoader(
        dataset,
        batch_size=8,
        num_workers=0,
        shuffle=False,
    )

    # make sure both loaders yield the same order
    for batch1, batch2 in zip(loader, loader_second, strict=False):
        assert torch.equal(batch1["seq"], batch2["seq"]), "Expected same sequences in same order"
        assert torch.equal(batch1["target"], batch2["target"]), "Expected same targets in same order"

    # Check metadata
    assert dataset.species == "mouse", "Dataset species should be 'mouse'"
    assert dataset.has_similarity, "Dataset should have similarity"
    assert len(dataset.similarity_species) == 2, "Should have 2 similarity species"

    # Get first batch
    batch = next(iter(loader))

    # Check batch structure
    assert "seq" in batch, "Batch should contain 'seq'"
    assert "target" in batch, "Batch should contain 'target'"
    # assert "mask" in batch, "Batch should contain 'mask'"
    # assert "species" in batch, "Batch should contain 'species'"

    # Check batch shapes
    assert batch["seq"].shape == (8, toy_zarr_data["L"])
    assert batch["target"].shape == (8, toy_zarr_data["T"], toy_zarr_data["C"])
    # assert batch["mask"].shape == (8, toy_zarr_data["T"], toy_zarr_data["C"])
    # assert len(batch["species"]) == 8
    # species key removed


def test_single_specie_dataloader_with_shuffle(toy_zarr_data):
    """Test that shuffling produces different orders."""
    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=toy_zarr_data["split_config"],
        split="train",
        species="human",
    )

    loader1 = DataLoader(
        dataset,
        batch_size=8,
        num_workers=0,
        shuffle=True,
    )

    loader2 = DataLoader(
        dataset,
        batch_size=8,
        num_workers=0,
        shuffle=True,
    )

    # Get first batches
    batch1 = next(iter(loader1))
    batch2 = next(iter(loader2))

    # Indices should be different (with high probability)
    indices1 = batch1["index"]
    indices2 = batch2["index"]

    # At least some indices should differ
    assert not all(i1 == i2 for i1, i2 in zip(indices1, indices2, strict=False))


def test_single_specie_ddp_simulation(toy_zarr_data):
    """Simulate DDP with 2 GPUs and verify no overlap."""
    from torch.utils.data.distributed import DistributedSampler

    batch_size = 4
    world_size = 2

    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=toy_zarr_data["split_config"],
        split="train",
        species="human",
    )

    # Create distributed samplers for each rank
    sampler_rank0 = DistributedSampler(dataset, num_replicas=world_size, rank=0, shuffle=False)
    sampler_rank1 = DistributedSampler(dataset, num_replicas=world_size, rank=1, shuffle=False)

    # Create loaders for each rank
    loader_rank0 = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler_rank0,
        num_workers=0,
    )

    loader_rank1 = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler_rank1,
        num_workers=0,
    )

    # Collect indices from first batch of each loader
    batch_rank0 = next(iter(loader_rank0))
    batch_rank1 = next(iter(loader_rank1))

    indices_rank0 = set(batch_rank0["index"].tolist())
    indices_rank1 = set(batch_rank1["index"].tolist())

    # Check no overlap
    assert len(indices_rank0 & indices_rank1) == 0, "DDP ranks should have no overlapping samples"

    # Check each rank gets batch_size samples
    assert len(indices_rank0) == batch_size
    assert len(indices_rank1) == batch_size


def _multispecies(toy_zarr_data, split="train", species_list=None):
    return MultiSpecieRandomDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=toy_zarr_data["split_config"],
        split=split,
        species_list=species_list or toy_zarr_data["species_list"],
    )


def _human_rows_per_epoch(loader, sampler, epochs):
    rows = []
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        rows.append(frozenset(i for batch in loader for i in batch["human"]["index"]))
    return rows


def test_multispecie_integer_indices_cover_every_row(toy_zarr_data):
    """Integer indexing (val/test/evaluation) visits every row of every species once."""
    dataset = _multispecies(toy_zarr_data)
    sizes = dataset.dataset_sizes
    assert len(dataset) == max(sizes.values())
    assert set(dataset[len(dataset) - 1]) == {s for s, n in sizes.items() if n == len(dataset)}

    loader = DataLoader(dataset, batch_size=7, shuffle=False, collate_fn=collate_multispecies_random)
    seen: dict[str, list] = {species: [] for species in sizes}
    for batch in loader:
        for species, species_batch in batch.items():
            assert species_batch["seq"].shape[0] == len(species_batch["index"])
            seen[species].extend(species_batch["index"])
    for species, rows in seen.items():
        assert len(rows) == len(set(rows)) == sizes[species]


def test_multispecie_sampler_draws_bundles(toy_zarr_data):
    """Each training item bundles one row from every species."""
    dataset = _multispecies(toy_zarr_data)
    sampler = MultiSpecieEpochSampler(dataset.dataset_sizes, seed=42)
    assert len(sampler) == min(dataset.dataset_sizes.values())

    loader = DataLoader(dataset, batch_size=4, sampler=sampler, collate_fn=collate_multispecies_random)
    bundled_batch = next(iter(loader))
    assert set(bundled_batch) == set(toy_zarr_data["species_list"])
    for species in toy_zarr_data["species_list"]:
        assert bundled_batch[species]["seq"].shape == (4, toy_zarr_data["L"])
        assert bundled_batch[species]["target"].shape == (4, toy_zarr_data["T"], toy_zarr_data["C"])


def test_single_species_steps_load_one_species_batches_covering_every_row(toy_zarr_data):
    """Through real workers, each batch holds one species and an epoch reads every training row once."""
    dataset = _multispecies(toy_zarr_data)
    sampler = SingleSpecieStepSampler(dataset.dataset_sizes, batch_size=8, seed=42)
    loader = DataLoader(
        dataset,
        batch_size=None,
        sampler=sampler,
        num_workers=2,
        persistent_workers=True,
        collate_fn=collate_multispecies_random,
    )
    for epoch in range(2):
        sampler.set_epoch(epoch)
        seen: dict[str, list] = {species: [] for species in dataset.dataset_sizes}
        steps = 0
        for batch in loader:
            ((species, species_batch),) = batch.items()
            assert species_batch["seq"].shape == (len(species_batch["index"]), toy_zarr_data["L"])
            seen[species].extend(species_batch["index"])
            steps += 1
        assert steps == len(loader) == sum(-(-n // 8) for n in dataset.dataset_sizes.values())
        for species, rows in seen.items():
            assert len(rows) == len(set(rows)) == dataset.dataset_sizes[species]


def test_multispecie_sampler_depends_on_seed_and_epoch():
    sizes = {"human": 60, "mouse": 36}
    first = list(MultiSpecieEpochSampler(sizes, seed=42))
    assert first == list(MultiSpecieEpochSampler(sizes, seed=42))
    assert first != list(MultiSpecieEpochSampler(sizes, seed=99))

    sampler = MultiSpecieEpochSampler(sizes, seed=42)
    sampler.set_epoch(1)
    assert list(sampler) != first
    assert len({item["human"] for item in first}) == 36  # without replacement


def test_multispecie_persistent_workers_see_new_subset_each_epoch(toy_zarr_data):
    """Regression: persistent DataLoader workers must not freeze the larger species' subset."""
    dataset = _multispecies(toy_zarr_data, species_list=["human", "rat"])
    sampler = MultiSpecieEpochSampler(dataset.dataset_sizes, seed=42)
    loader = DataLoader(
        dataset,
        batch_size=4,
        sampler=sampler,
        num_workers=2,
        persistent_workers=True,
        collate_fn=collate_multispecies_random,
    )

    rows = _human_rows_per_epoch(loader, sampler, epochs=3)

    assert len(set(rows)) == 3
    assert all(len(epoch_rows) == dataset.dataset_sizes["rat"] for epoch_rows in rows)
    assert len(frozenset().union(*rows)) > dataset.dataset_sizes["rat"]


def test_multispecie_lightning_ddp_wrapper_splits_one_draw(toy_zarr_data):
    """Lightning's DDP wrapper forwards the epoch; ranks split the same draw without overlap."""
    from lightning.fabric.utilities.distributed import DistributedSamplerWrapper

    dataset = _multispecies(toy_zarr_data)
    ranks = [
        DistributedSamplerWrapper(
            MultiSpecieEpochSampler(dataset.dataset_sizes, seed=42), num_replicas=2, rank=rank, shuffle=False
        )
        for rank in range(2)
    ]
    for epoch in range(2):
        items = []
        for wrapper in ranks:
            wrapper.set_epoch(epoch)
            items.append(list(wrapper))
        reference = MultiSpecieEpochSampler(dataset.dataset_sizes, seed=42)
        reference.set_epoch(epoch)
        drawn = list(reference)
        for species in dataset.dataset_sizes:
            rank_rows = [{item[species] for item in rank_items} for rank_items in items]
            assert not rank_rows[0] & rank_rows[1]
            assert rank_rows[0] | rank_rows[1] == {item[species] for item in drawn}


def test_multispecie_sampler_oversamples_small_species(toy_zarr_data):
    """An explicit samples_per_specie above a species' size samples it with replacement."""
    dataset = _multispecies(toy_zarr_data)
    sampler = MultiSpecieEpochSampler(dataset.dataset_sizes, seed=42, samples_per_specie=50)

    items = list(sampler)

    assert len(items) == len(sampler) == 50
    assert all(set(item) == set(toy_zarr_data["species_list"]) for item in items)
    assert all(0 <= item["rat"] < dataset.dataset_sizes["rat"] for item in items)
    assert set(dataset[items[0]]) == set(toy_zarr_data["species_list"])


def test_collate_multispecies_random_partial_bundles():
    """Bundles missing a species collate into a shorter batch for that species."""

    def sample(i):
        return {"seq": torch.randint(0, 5, (100,)), "target": torch.randn(8, 5), "index": i}

    batch_list = [{"human": sample(i), "mouse": sample(i)} for i in range(2)] + [{"human": sample(2)}]

    bundled_batch = collate_multispecies_random(batch_list)

    assert bundled_batch["human"]["seq"].shape == (3, 100)
    assert bundled_batch["mouse"]["target"].shape == (2, 8, 5)
    assert bundled_batch["mouse"]["index"] == [0, 1]


def test_collate_multispecies_random(toy_zarr_data):
    """Test custom collate function directly."""
    # Create fake batch list (what __getitem__ returns)
    batch_list = []
    for i in range(4):
        bundled_sample = {
            "human": {
                "seq": torch.randint(0, 5, (100,)),
                "target": torch.randn(8, 5),
                "mask": torch.ones(8, 5),
                "index": i,
                "species": "human",
            },
            "mouse": {
                "seq": torch.randint(0, 5, (100,)),
                "target": torch.randn(8, 5),
                "mask": torch.ones(8, 5),
                "index": i + 100,
                "species": "mouse",
            },
        }
        batch_list.append(bundled_sample)

    # Collate
    bundled_batch = collate_multispecies_random(batch_list)

    # Check structure
    assert "human" in bundled_batch
    assert "mouse" in bundled_batch

    # Check shapes (batch dimension should be 4)
    assert bundled_batch["human"]["seq"].shape == (4, 100)
    assert bundled_batch["human"]["target"].shape == (4, 8, 5)
    assert bundled_batch["mouse"]["seq"].shape == (4, 100)

    # Check indices are lists
    assert isinstance(bundled_batch["human"]["index"], list)
    assert len(bundled_batch["human"]["index"]) == 4


# ---------------------------------------------------------------------------
# content_mask and target_mask in dataset items
# ---------------------------------------------------------------------------


@pytest.fixture
def padded_zarr_data(tmp_path):
    """Zarr dataset with one padded window (left_pad=100) and one unpadded window."""
    zarr_root = tmp_path / "pad_test.zarr"

    root = zarr.open_group(str(zarr_root), mode="w")
    stamp_schema_version(root)
    L, T, C = 1000, 8, 3
    N = 2

    grp = root.create_group("human")
    seq_arr = grp.create_array("seq", data=np.random.randint(0, 5, size=(N, L), dtype=np.int8))
    seq_arr.attrs["shift_pad"] = 0
    grp.create_array("target", data=np.abs(np.random.randn(N, T, C)).astype(np.float32))
    track_ids = [f"ct{i}" for i in range(C)]

    ids = ["chr1_0_1000", "chr1_5000_6000"]
    grp.create_array("id", data=np.array(ids))
    coords_df = pd.DataFrame(
        {
            "id": ids,
            "chromosome": ["chr1", "chr1"],
            "start": [0, 5000],
            "end": [1000, 6000],
            # First window: 100 bp left pad, 0 right pad
            "left_pad": [100, 0],
            "right_pad": [0, 0],
            # Target invalidity: 1 left-invalid bin for the padded window
            "tgt_n_left_invalid": [1, 0],
            "tgt_n_right_invalid": [0, 0],
        }
    )
    _publish(zarr_root, "human", coords_df, track_ids)

    return {"zarr_root": zarr_root, "L": L, "T": T, "C": C}


def test_dataset_returns_content_mask(padded_zarr_data):
    """SingleSpecieDataset.__getitem__ must return content_mask of shape (L,)."""
    ds = SingleSpecieDataset(
        zarr_root=padded_zarr_data["zarr_root"],
        split="train",
        species="human",
        split_config={"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": [], "test_chroms": []},
    )
    sample = ds[0]
    assert "content_mask" in sample
    assert sample["content_mask"].shape == (padded_zarr_data["L"],)
    assert sample["content_mask"].dtype == torch.bool


def test_padded_window_content_mask_has_false_prefix(padded_zarr_data):
    """Padded window (left_pad=100) must have 100 False values at the start of content_mask."""
    ds = SingleSpecieDataset(
        zarr_root=padded_zarr_data["zarr_root"],
        split="train",
        species="human",
        split_config={"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": [], "test_chroms": []},
    )
    # Index 0 in the dataset corresponds to zarr row 0 (left_pad=100)
    sample = ds[0]
    assert sample["content_mask"][:100].all() == False, "First 100 positions should be padding (False)"  # noqa: E712
    assert sample["content_mask"][100:].all(), "Remaining positions should be real (True)"


def test_unpadded_window_content_mask_all_true(padded_zarr_data):
    """Unpadded window must have all-True content_mask."""
    ds = SingleSpecieDataset(
        zarr_root=padded_zarr_data["zarr_root"],
        split="train",
        species="human",
        split_config={"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": [], "test_chroms": []},
    )
    # Index 1 → zarr row 1 (no padding)
    sample = ds[1]
    assert sample["content_mask"].all(), "Unpadded window should have all-True content_mask"


def test_dataset_returns_target_mask(padded_zarr_data):
    """SingleSpecieDataset.__getitem__ must return target_mask of shape (T,)."""
    ds = SingleSpecieDataset(
        zarr_root=padded_zarr_data["zarr_root"],
        split="train",
        species="human",
        split_config={"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": [], "test_chroms": []},
    )
    sample = ds[0]
    assert "target_mask" in sample
    assert sample["target_mask"].shape == (padded_zarr_data["T"],)
    assert sample["target_mask"].dtype == torch.bool
    # 1 left-invalid bin
    assert not sample["target_mask"][0], "Bin 0 should be invalid (tgt_n_left_invalid=1)"
    assert sample["target_mask"][1:].all(), "Bins 1+ should be valid"


def test_dataset_without_padding_columns_omits_target_mask(tmp_path):
    """A sequence annotation without padding variables cannot provide an explicit target mask."""
    zarr_root = tmp_path / "legacy.zarr"

    root = zarr.open_group(str(zarr_root), mode="w")
    stamp_schema_version(root)
    L, T, C = 100, 4, 2
    grp = root.create_group("human")
    seq_arr = grp.create_array("seq", data=np.random.randint(0, 5, size=(2, L), dtype=np.int8))
    seq_arr.attrs["shift_pad"] = 0
    grp.create_array("target", data=np.abs(np.random.randn(2, T, C)).astype(np.float32))

    # No left_pad / right_pad variables
    ids = ["chr1_0_100", "chr1_100_200"]
    grp.create_array("id", data=np.array(ids))
    coords_df = pd.DataFrame({"id": ids, "chromosome": ["chr1", "chr1"], "start": [0, 100], "end": [100, 200]})
    _publish(zarr_root, "human", coords_df, ["ct0", "ct1"])

    ds = SingleSpecieDataset(
        zarr_root=zarr_root,
        split="train",
        species="human",
        split_config={"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": [], "test_chroms": []},
    )
    sample = ds[0]
    assert "content_mask" in sample
    assert sample["content_mask"].all(), "Legacy dataset: all-valid fallback"
    assert "target_mask" not in sample


def test_legacy_target_invalidity_falls_back_to_content_mask(tmp_path, caplog):
    """Legacy padding columns still produce content_mask without overriding target validity."""
    zarr_root = tmp_path / "legacy_target_mask.zarr"

    root = zarr.open_group(str(zarr_root), mode="w")
    stamp_schema_version(root)
    grp = root.create_group("human")
    seq_arr = grp.create_array("seq", data=np.zeros((1, 512), dtype=np.int8))
    seq_arr.attrs["shift_pad"] = 0
    grp.create_array("target", data=np.ones((1, 4, 2), dtype=np.float32))
    grp.create_array("id", data=np.array(["chr1_0_512"]))
    coords_df = pd.DataFrame(
        {
            "id": ["chr1_0_512"],
            "chromosome": ["chr1"],
            "start": [0],
            "end": [512],
            "left_pad": [256],
            "right_pad": [0],
        }
    )
    _publish(zarr_root, "human", coords_df, ["ct0", "ct1"])

    ds = SingleSpecieDataset(
        zarr_root=zarr_root,
        split="train",
        species="human",
        split_config={"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": [], "test_chroms": []},
    )
    sample = ds[0]

    assert not sample["content_mask"][:256].any()
    assert sample["content_mask"][256:].all()
    assert "target_mask" not in sample
    assert "target-invalidity variable(s)" in caplog.text


def _runtime_metadata_store(tmp_path, **metadata):
    sequences = pd.DataFrame(
        {
            "id": ["a", "b"],
            "chromosome": ["chr1", "chr1"],
            "start": [0, 8],
            "end": [8, 16],
            **metadata,
        }
    )
    store = tmp_path / "runtime_metadata.zarr"
    make_store(store, sequences=sequences, input_length=8, output_bins=2)
    return store


def _open_runtime_metadata_store(store, *, specificity_filter: bool = False):
    config = {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": [],
        "test_chroms": [],
    }
    if specificity_filter:
        config["specificity_filter"] = {"enabled": True}
    return SingleSpecieDataset(zarr_root=store, split="train", species="human", split_config=config)


def test_specificity_filter_rejects_string_booleans(tmp_path):
    store = _runtime_metadata_store(tmp_path, is_specific=["False", "False"])
    with pytest.raises(InvalidAnnotationError, match="must contain boolean values"):
        _open_runtime_metadata_store(store, specificity_filter=True)


_NO_CENTRAL_PADDING = {"left_pad": [0, 0], "right_pad": [0, 0]}


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({"left_pad": [0, 0]}, "incomplete padding metadata"),
        ({"wide_left_pad": [0, 0]}, "incomplete stored-window padding metadata"),
        ({"wide_right_pad": [0, 0]}, "incomplete stored-window padding metadata"),
        ({**_NO_CENTRAL_PADDING, "wide_left_pad": [-1, 0], "wide_right_pad": [0, 0]}, "must be nonnegative"),
        ({**_NO_CENTRAL_PADDING, "wide_left_pad": [0.5, 0.0], "wide_right_pad": [0, 0]}, "must contain integers"),
        ({**_NO_CENTRAL_PADDING, "wide_left_pad": [True, False], "wide_right_pad": [0, 0]}, "must contain integers"),
        ({**_NO_CENTRAL_PADDING, "wide_left_pad": [9, 0], "wide_right_pad": [0, 0]}, "exceeds its bound"),
        ({**_NO_CENTRAL_PADDING, "wide_left_pad": [5, 0], "wide_right_pad": [4, 0]}, "exceeds the stored width"),
        (
            {**_NO_CENTRAL_PADDING, "wide_left_pad": [1, 0], "wide_right_pad": [0, 0]},
            "disagrees with the central padding",
        ),
        ({"left_pad": [0.5, 0.0], "right_pad": [0.0, 0.0]}, "must contain integers"),
        ({"left_pad": [True, False], "right_pad": [False, False]}, "must contain integers"),
        ({"left_pad": [-1, 0], "right_pad": [0, 0]}, "must be nonnegative"),
        ({"left_pad": [5, 0], "right_pad": [4, 0]}, "exceeds input_length"),
        (
            {"left_pad": [0, 0], "right_pad": [0, 0], "tgt_n_left_invalid": [1, 0]},
            "incomplete target-invalidity metadata",
        ),
        (
            {"tgt_n_left_invalid": [1, 0], "tgt_n_right_invalid": [0, 0]},
            "requires both 'left_pad' and 'right_pad'",
        ),
        (
            {
                "left_pad": [0, 0],
                "right_pad": [0, 0],
                "tgt_n_left_invalid": [1.5, 0.0],
                "tgt_n_right_invalid": [0.0, 0.0],
            },
            "must contain integers",
        ),
        (
            {
                "left_pad": [0, 0],
                "right_pad": [0, 0],
                "tgt_n_left_invalid": [2, 0],
                "tgt_n_right_invalid": [1, 0],
            },
            "exceeds target bins",
        ),
    ],
)
def test_runtime_count_metadata_fails_closed(tmp_path, metadata, message):
    store = _runtime_metadata_store(tmp_path, **metadata)
    with pytest.raises(InvalidAnnotationError, match=message):
        _open_runtime_metadata_store(store)


@pytest.mark.parametrize(
    "augmentations",
    [
        None,
        [{"stochastic_shift": {"max_shift": 0}}],
        [{"stochastic_shift": {"max_shift": 2, "p_no_shift": 1}}],
        [StochasticShift(max_shift=2)],
    ],
)
def test_shift_pad_flank_requires_wide_padding_for_every_cropper(tmp_path, augmentations):
    """Nominal padding cannot describe fill inside a shift_pad flank, so even a centred crop needs wide padding."""
    store = _runtime_metadata_store(tmp_path, left_pad=[1, 0], right_pad=[0, 1])
    zarr.open_group(store, mode="a")["human"]["seq"].attrs["shift_pad"] = 2
    with pytest.raises(InvalidAnnotationError, match="lacks 'wide_left_pad'/'wide_right_pad'"):
        SingleSpecieDataset(
            zarr_root=store,
            split="train",
            species="human",
            split_config={"method": "chromosome", "train_chroms": ["chr1"]},
            augmentations=augmentations,
        )


def test_sequences_row_count_must_match_zarr(tmp_path):
    """Publishing a sequence annotation with fewer rows than the zarr arrays must be rejected."""
    zarr_root = tmp_path / "mismatched_sequences.zarr"
    root = zarr.open_group(str(zarr_root), mode="w")
    stamp_schema_version(root)
    grp = root.create_group("human")
    grp.create_array("seq", data=np.zeros((2, 100), dtype=np.int8))
    grp.create_array("target", data=np.ones((2, 4, 1), dtype=np.float32))
    grp.create_array("id", data=np.array(["chr1_0_100", "chr1_100_200"]))
    coords_df = pd.DataFrame(
        {
            "id": ["chr1_0_100"],
            "chromosome": ["chr1"],
            "start": [0],
            "end": [100],
            "left_pad": [0],
            "right_pad": [0],
        }
    )

    with pytest.raises(InvalidAnnotationError, match="1 sequences but core arrays have 2 rows"):
        publish_frame(
            str(zarr_root),
            "human",
            "sequences",
            coords_df,
            description="Test sequence annotation.",
            variables={"left_pad": "Test variable left_pad.", "right_pad": "Test variable right_pad."},
            produced_by="test fixture",
        )


def test_single_specie_dataset_selects_published_target_array(toy_zarr_data) -> None:
    """A configured published target view is loaded without replacing source data."""
    root = zarr.open_group(str(toy_zarr_data["zarr_root"]), mode="a")
    group = root["human"]
    source = group["target"]
    source_values = np.asarray(source[:]).copy()
    derived_values = source_values + 5.0
    derived = group.create_array("target_derived", data=derived_values, chunks=source.chunks)
    fingerprint = "test-pipeline-fingerprint"
    derived.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = fingerprint
    data: TargetMaterializationData = {
        "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
        "array_name": "target_derived",
        "source_array": "target",
        "source_sha256": "test-source-hash",
        "input_space": "source",
        "output_space": "derived",
        "pipeline_fingerprint": fingerprint,
        "materialization_fingerprint": "test-materialization-hash",
        "track_names": [f"celltype_{i}" for i in range(toy_zarr_data["C"])],
        "shape": list(derived_values.shape),
        "dtype": str(derived_values.dtype),
    }
    record = TargetMaterializationRecord(data)
    group.attrs[TARGET_MATERIALIZATIONS_ATTR] = {"target_derived": record.to_dict()}

    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        split_config=toy_zarr_data["split_config"],
        split="train",
        species="human",
        target_array="target_derived",
    )

    zarr_index = dataset.indices[0]
    torch.testing.assert_close(dataset[0]["target"], torch.from_numpy(derived_values[zarr_index]))
    np.testing.assert_array_equal(group["target"][:], source_values)


class TestTargetTransformParams:
    """The dataset exposes the target-space params recorded on the store, if any."""

    def _dataset(self, toy_zarr_data):
        return SingleSpecieDataset(
            zarr_root=toy_zarr_data["zarr_root"],
            split="train",
            species="human",
            split_config=toy_zarr_data["split_config"],
        )

    def test_returns_none_when_the_store_records_none(self, toy_zarr_data):
        assert self._dataset(toy_zarr_data).target_transform_params() is None

    def test_returns_params_aligned_to_celltype_names(self, toy_zarr_data):
        target = zarr.open_group(str(toy_zarr_data["zarr_root"]), mode="a")["human"]["target"]
        n = toy_zarr_data["C"]
        target.attrs["track_clip"] = [128.0] * n
        target.attrs["track_clip_soft"] = [32.0] * n
        target.attrs["track_scale"] = [2.0] * n
        target.attrs["track_sum_stat"] = ["mean"] * n

        params = self._dataset(toy_zarr_data).target_transform_params()

        assert params.track_names == tuple(f"celltype_{i}" for i in range(n))
        assert params.sum_stat == ("mean",) * n


# ---------------------------------------------------------------------------
# Split by sequence-annotation column, tracks-annotation labels, and annotation verification
# ---------------------------------------------------------------------------


def _annotation_store(tmp_path, name: str = "annot.zarr"):
    """A tiny single-species store with two split schemes on the sequence annotation."""
    sequences = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "chromosome": ["chr1"] * 4,
            "start": [0, 100, 200, 300],
            "end": [100, 200, 300, 400],
            "split": ["train", "train", "val", "test"],
            "fold_0": ["val", "train", "train", "test"],
            "fold_1": ["train", "unassigned", "val", "test"],
            "typo": ["train", "validation", "val", "test"],
        }
    )
    store = tmp_path / name
    make_store(store, species="human", n_sequences=4, sequences=sequences)
    return store


def test_split_by_annotation_uses_default_split_column(tmp_path):
    """split_config.method='annotation' with no `column` reads the 'split' variable."""
    store = _annotation_store(tmp_path)
    dataset = SingleSpecieDataset(
        zarr_root=store, split="train", species="human", split_config={"method": "annotation"}
    )
    assert set(dataset.indices) == {0, 1}


def test_annotation_verification_does_not_mutate_global_numpy_rng(tmp_path):
    store = _annotation_store(tmp_path)
    np.random.seed(1234)
    before = np.random.get_state()

    SingleSpecieDataset(zarr_root=store, split="train", species="human", split_config={"method": "annotation"})

    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_split_by_annotation_selects_named_column(tmp_path):
    """Naming a different sequence-annotation variable selects that split scheme instead."""
    store = _annotation_store(tmp_path)
    dataset = SingleSpecieDataset(
        zarr_root=store,
        split="train",
        species="human",
        split_config={"method": "annotation", "column": "fold_0"},
    )
    assert set(dataset.indices) == {1, 2}


def test_split_by_annotation_unknown_column_raises(tmp_path):
    """An unknown split column names the available split-role sequence-annotation variables."""
    store = _annotation_store(tmp_path)
    with pytest.raises(ValueError, match="no split variable 'nonexistent'"):
        SingleSpecieDataset(
            zarr_root=store,
            split="train",
            species="human",
            split_config={"method": "annotation", "column": "nonexistent"},
        )


def test_split_by_annotation_excludes_unassigned_sequences(tmp_path):
    """Sequences marked unassigned belong to no split."""
    store = _annotation_store(tmp_path)
    config = {"method": "annotation", "column": "fold_1"}
    selected = [
        set(SingleSpecieDataset(zarr_root=store, split=split, species="human", split_config=config).indices)
        for split in ("train", "val", "test")
    ]
    assert selected == [{0}, {2}, {3}]


def test_split_by_annotation_column_without_split_role_raises(tmp_path):
    """A column present on the sequence annotation but not tagged role 'split' cannot be selected.

    Values under a split-role column are guaranteed valid by the annotation's own write-time
    validation (see `regrex.data.storage.annotations`), so this is the only unknown-split-value defense
    left in `SingleSpecieDataset`: rejecting a column that was never given the role at all.
    """
    store = _annotation_store(tmp_path)
    with pytest.raises(ValueError, match="no split variable 'typo'"):
        SingleSpecieDataset(
            zarr_root=store, split="train", species="human", split_config={"method": "annotation", "column": "typo"}
        )


def test_celltype_names_come_from_tracks_annotation(tmp_path):
    """The dataset's celltype_names are the tracks annotation's track_id, in row order."""
    store = tmp_path / "tracks.zarr"
    make_store(store, species="human", n_sequences=4, track_ids=["tA", "tB", "tC"])
    dataset = SingleSpecieDataset(
        zarr_root=store,
        split="train",
        species="human",
        split_config={"method": "chromosome", "train_chroms": "auto", "val_chroms": [], "test_chroms": []},
    )
    assert dataset.celltype_names == ["tA", "tB", "tC"]


# ---------------------------------------------------------------------------
# Sequences are optional; tracks are required
# ---------------------------------------------------------------------------

_CHROMOSOME_TRAIN_ONLY = {"method": "chromosome", "train_chroms": "auto", "val_chroms": [], "test_chroms": []}


def test_method_chromosome_without_coordinates_raises(tmp_path):
    """A sequence annotation with only a split variable (no coordinates) cannot back method='chromosome'."""
    store = tmp_path / "split_only.zarr"
    sequences = pd.DataFrame({"id": ["a", "b", "c", "d"], "split": ["train", "train", "val", "test"]})
    make_store(store, species="human", n_sequences=4, sequences=sequences)
    with pytest.raises(ValueError, match="needs a sequence annotation with coordinates"):
        SingleSpecieDataset(zarr_root=store, split="train", species="human", split_config=_CHROMOSOME_TRAIN_ONLY)


def test_method_annotation_with_split_only_sequences_works(tmp_path):
    """A sequence annotation carrying only a split variable (no coordinates) is enough for method='annotation'."""
    store = tmp_path / "split_only.zarr"
    sequences = pd.DataFrame({"id": ["a", "b", "c", "d"], "split": ["train", "train", "val", "test"]})
    make_store(store, species="human", n_sequences=4, sequences=sequences)
    dataset = SingleSpecieDataset(
        zarr_root=store, split="train", species="human", split_config={"method": "annotation"}
    )
    assert set(dataset.indices) == {0, 1}


def test_method_annotation_without_any_annotation_raises(tmp_path):
    """A dataset with only seq/target/id (no sequence annotation at all) cannot be split by annotation."""
    store = tmp_path / "no_annotations.zarr"
    make_store(store, species="human", n_sequences=4, annotations=False)
    publish_frame(
        str(store),
        "human",
        "tracks",
        pd.DataFrame({"track_id": ["t0", "t1"]}),
        description="Test tracks annotation.",
        produced_by="test fixture",
    )
    with pytest.raises(ValueError, match="needs a sequence annotation"):
        SingleSpecieDataset(zarr_root=store, split="train", species="human", split_config={"method": "annotation"})


def test_method_chromosome_without_any_annotation_raises(tmp_path):
    """A dataset with only seq/target/id (no sequence annotation at all) cannot be split by chromosome."""
    store = tmp_path / "no_annotations.zarr"
    make_store(store, species="human", n_sequences=4, annotations=False)
    publish_frame(
        str(store),
        "human",
        "tracks",
        pd.DataFrame({"track_id": ["t0", "t1"]}),
        description="Test tracks annotation.",
        produced_by="test fixture",
    )
    with pytest.raises(ValueError, match="needs a sequence annotation with coordinates"):
        SingleSpecieDataset(zarr_root=store, split="train", species="human", split_config=_CHROMOSOME_TRAIN_ONLY)


def _store_without_tracks(tmp_path, name: str, n_tracks: int = 3):
    """A store with a registered sequence annotation (with coordinates) but no tracks annotation.

    This fixture covers the loader's required-tracks contract without conflating it with the
    independent sequence-annotation requirements of individual split methods.
    """
    store = tmp_path / name
    root = zarr.open_group(str(store), mode="w")
    stamp_schema_version(root)
    grp = root.create_group("human")
    grp.create_array("seq", data=np.zeros((2, 8), dtype=np.int8))
    grp.create_array("target", data=np.ones((2, 2, n_tracks), dtype=np.float32))
    ids = ["chr1_0_8", "chr1_8_16"]
    grp.create_array("id", data=np.array(ids))
    coords_df = pd.DataFrame({"id": ids, "chromosome": ["chr1", "chr1"], "start": [0, 8], "end": [8, 16]})
    publish_frame(
        str(store), "human", "sequences", coords_df, description="Test sequence annotation.", produced_by="test fixture"
    )
    return store


def test_tracks_annotation_is_required_even_without_verification(tmp_path):
    """A loader never substitutes track names when the registered annotation is absent."""
    store = _store_without_tracks(tmp_path, "no_tracks.zarr", n_tracks=3)
    with pytest.raises(MissingAnnotationError, match=r"\[human\].*axis='tracks'.*track_id"):
        SingleSpecieDataset(
            zarr_root=store,
            split="train",
            species="human",
            split_config={"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": [], "test_chroms": []},
            verify_annotations=False,
        )


def test_annotation_identity_always_includes_required_tracks(tmp_path):
    """annotation_identity includes the required tracks annotation and registered sequences."""
    store = make_store(tmp_path / "tracks_identity.zarr")
    dataset = SingleSpecieDataset(
        zarr_root=store,
        split="train",
        species="human",
        split_config={"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": [], "test_chroms": []},
    )
    identity = dataset.annotation_identity
    assert "sequences" in identity
    assert "tracks" in identity


def test_verify_annotations_true_catches_tampered_value(tmp_path):
    """verify_annotations=True re-checks the registered digest; False trusts the store as-is."""
    store = tmp_path / "tampered.zarr"
    make_store(store, species="human", n_sequences=4)

    root = zarr.open_group(str(store), mode="r")
    entry = read_inventory(root).entry_for("human", "sequences")
    assert entry is not None

    # Tamper with the registered generation directly, bypassing publish()/set_annotation_variables().
    group = zarr.open_group(str(store), mode="a")
    group[entry.path]["chromosome"][0] = "chrTampered"

    split_config = {"method": "chromosome", "train_chroms": "auto", "val_chroms": [], "test_chroms": []}
    with pytest.raises(InvalidAnnotationError, match="content changed"):
        SingleSpecieDataset(
            zarr_root=store, split="train", species="human", split_config=split_config, verify_annotations=True
        )

    # With verification disabled, only presence is checked -- the tampered value is not caught.
    dataset = SingleSpecieDataset(
        zarr_root=store, split="train", species="human", split_config=split_config, verify_annotations=False
    )
    assert len(dataset) == 4


def test_verify_annotations_false_still_validates_core_arrays(tmp_path):
    store = tmp_path / "invalid_core.zarr"
    make_store(store, species="human", n_sequences=4)
    group = zarr.open_group(str(store), mode="a")["human"]
    group.create_array("seq", data=np.zeros((4, 16), dtype=np.float32), overwrite=True)

    split_config = {"method": "chromosome", "train_chroms": "auto", "val_chroms": [], "test_chroms": []}
    with pytest.raises(InvalidAnnotationError, match="'seq' must be integer"):
        SingleSpecieDataset(
            zarr_root=store,
            split="train",
            species="human",
            split_config=split_config,
            verify_annotations=False,
        )
