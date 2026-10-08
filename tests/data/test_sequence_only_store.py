"""Sequence-only species: the stored declaration, its validation, and the strict supervised boundary."""

import numpy as np
import pandas as pd
import pytest
import torch
import zarr

from regrex.data.annotation_access import add_annotation_variable, publish_frame
from regrex.data.annotations import InvalidAnnotationError
from regrex.data.dataset import open_dataset
from regrex.data.dataset_store import (
    SEQUENCE_ONLY_ATTR,
    TARGET_MATERIALIZATIONS_ATTR,
    TARGET_METADATA_ATTR,
    read_inventory,
    validate_core_arrays,
    validate_species_arrays,
    write_species_arrays,
)
from regrex.data.lightning_datamodule import ZarrDataModule
from regrex.data.zarr_dataset import SingleSpecieDataset
from tests.data.store_helpers import make_sequence_only_store, make_store


def _group(store: str, species: str = "human") -> zarr.Group:
    return zarr.open_group(store, mode="a")[species]  # type: ignore[return-value]


def test_declared_store_opens_with_explicit_absent_target_facts(tmp_path) -> None:
    store = make_sequence_only_store(tmp_path / "s.zarr", seq=np.array([[0, 1, 2, 3], [4, -1, 0, 1]], dtype=np.int8))

    (info,) = open_dataset(store).species

    assert info.sequence_only
    assert (info.n_samples, info.input_length) == (2, 4)
    assert info.output_bins is None
    assert info.n_tracks_data is None
    assert info.n_tracks_anno is None
    assert info.target_arrays == ()
    assert dict(info.target_metadata) == {}
    assert not info.has_target_invalidity
    assert "sequence-only" in repr(open_dataset(store))
    assert _group(store).attrs[SEQUENCE_ONLY_ATTR] is True


def test_supervised_store_that_lost_its_target_still_fails(tmp_path) -> None:
    store = make_store(tmp_path / "s.zarr")
    del _group(store)["target"]

    with pytest.raises(
        InvalidAnnotationError,
        match=r"'target' must be a Zarr array; found missing\. Only a species declared sequence-only",
    ):
        open_dataset(store)
    # The declaration cannot rescue it either: the tracks annotation of the lost target is still registered.
    _group(store).attrs[SEQUENCE_ONLY_ATTR] = True
    with pytest.raises(InvalidAnnotationError, match="declared sequence-only but registers a tracks annotation"):
        open_dataset(store)


def test_orphan_target_variant_without_the_primary_target_fails(tmp_path) -> None:
    store = make_store(tmp_path / "s.zarr")
    group = _group(store)
    group.create_array("target__extra", data=np.asarray(group["target"][:]))
    del group["target"]

    with pytest.raises(InvalidAnnotationError, match="'target' must be a Zarr array"):
        open_dataset(store)


@pytest.mark.parametrize("value", [False, "true", 1, None])
def test_declaration_must_be_the_boolean_true(tmp_path, value: object) -> None:
    store = make_sequence_only_store(tmp_path / "s.zarr")
    _group(store).attrs[SEQUENCE_ONLY_ATTR] = value

    with pytest.raises(InvalidAnnotationError, match=f"{SEQUENCE_ONLY_ATTR} must be true"):
        open_dataset(store)


def test_declaration_contradicting_target_content_is_invalid(tmp_path) -> None:
    supervised = make_store(tmp_path / "sup.zarr")
    _group(supervised).attrs[SEQUENCE_ONLY_ATTR] = True
    with pytest.raises(InvalidAnnotationError, match=r"declared sequence-only .* holds target content \['target'\]"):
        open_dataset(supervised)

    orphan = make_sequence_only_store(tmp_path / "orphan.zarr")
    _group(orphan).create_array("target__x", data=np.zeros((4, 2, 1), dtype=np.float32))
    with pytest.raises(InvalidAnnotationError, match=r"holds target content \['target__x'\]"):
        open_dataset(orphan)

    for attr in (TARGET_METADATA_ATTR, TARGET_MATERIALIZATIONS_ATTR):
        stale = make_sequence_only_store(tmp_path / f"{attr}.zarr")
        _group(stale).attrs[attr] = {}
        with pytest.raises(InvalidAnnotationError, match=f"holds target content \\['{attr}'\\]"):
            open_dataset(stale)


def test_declared_species_cannot_register_a_tracks_annotation(tmp_path) -> None:
    store = make_sequence_only_store(tmp_path / "s.zarr")
    tracks = pd.DataFrame({"track_id": ["t0"]})

    with pytest.raises(InvalidAnnotationError, match="declared sequence-only .* no tracks to annotate"):
        publish_frame(store, "human", "tracks", tracks, description="Tracks.", produced_by="tests")
    assert read_inventory(zarr.open_group(store, mode="r")).entry_for("human", "tracks") is None
    assert open_dataset(store).species[0].sequence_only


def test_hand_edited_store_registering_tracks_without_targets_is_rejected(tmp_path) -> None:
    # Declared without targets, but the tracks annotation published for the removed target is still registered.
    store = make_store(tmp_path / "s.zarr")
    group = _group(store)
    del group["target"]
    group.attrs[SEQUENCE_ONLY_ATTR] = True

    with pytest.raises(InvalidAnnotationError, match="declared sequence-only but registers a tracks annotation"):
        open_dataset(store)


def test_declaration_without_core_arrays_is_an_error_not_a_skipped_group(tmp_path) -> None:
    store = make_store(tmp_path / "s.zarr", species="human")
    zarr.open_group(store, mode="a").require_group("mouse").attrs[SEQUENCE_ONLY_ATTR] = True

    with pytest.raises(InvalidAnnotationError, match=r"\[mouse\] 'seq' must be a Zarr array; found missing"):
        open_dataset(store)


def test_writer_distinguishes_none_from_empty_targets(tmp_path) -> None:
    seq = np.zeros((2, 4), dtype=np.int8)
    path = tmp_path / "w.zarr"

    with pytest.raises(ValueError, match="target arrays are named 'target' \\(required\\)"):
        write_species_arrays(path, "human", seq=seq, targets={}, ids=["a", "b"])
    assert "human" not in zarr.open_group(str(path), mode="a")

    write_species_arrays(path, "human", seq=seq, targets=None, ids=["a", "b"])
    group = _group(str(path))
    assert sorted(group.array_keys()) == ["id", "seq"]
    core = validate_core_arrays(group, label="[human]")
    assert (core.n_samples, core.target_shape, core.sequence_only) == (2, None, True)
    with pytest.raises(InvalidAnnotationError, match="cannot be used for supervised training"):
        validate_species_arrays(group, label="[human]")
    supervised = validate_core_arrays(_group(make_store(tmp_path / "sup.zarr", output_bins=3)), label="[human]")
    assert (supervised.target_shape, supervised.sequence_only) == ((4, 3, 2), False)


@pytest.mark.parametrize("break_it", ["ids_shape", "row_count", "seq_dtype"])
def test_declared_species_keeps_core_array_validation(tmp_path, break_it: str) -> None:
    store = make_sequence_only_store(tmp_path / "s.zarr")
    group = _group(store)
    if break_it == "row_count":
        group.create_array("id", shape=(2,), dtype=str, overwrite=True)
    elif break_it == "ids_shape":
        group.create_array("id", shape=(4, 1), dtype=str, overwrite=True)
    else:
        group.create_array("seq", data=np.zeros((4, 8), dtype=np.str_), overwrite=True)

    with pytest.raises(InvalidAnnotationError, match=r"'id' must have shape|disagree on N|'seq' must be integer"):
        open_dataset(store)


def test_mixed_species_store_keeps_each_species_contract(tmp_path) -> None:
    path = tmp_path / "mixed.zarr"
    make_store(path, species="human", n_sequences=4, track_ids=("t0", "t1"))
    make_sequence_only_store(path, species="mouse")

    human, mouse = open_dataset(str(path)).species

    assert (human.sequence_only, human.n_tracks_data, human.output_bins) == (False, 2, 2)
    assert (mouse.sequence_only, mouse.n_tracks_data, mouse.output_bins) == (True, None, None)
    # The supervised species still requires its tracks annotation: relaxing mouse did not relax human.
    del _group(str(path), "human")["target"]
    with pytest.raises(InvalidAnnotationError, match=r"\[human\] 'target' must be a Zarr array"):
        open_dataset(str(path))


def test_training_boundary_rejects_sequence_only_before_any_batching(tmp_path) -> None:
    store = make_sequence_only_store(
        tmp_path / "s.zarr", sequences=pd.DataFrame({"id": list("abcd"), "split": ["train"] * 4})
    )

    with pytest.raises(InvalidAnnotationError, match=r"\[human\] is declared sequence-only .* supervised training"):
        SingleSpecieDataset(zarr_root=store, species="human", split="train", split_config={"method": "annotation"})
    module = ZarrDataModule(
        zarr_root=store, mode="single-species", species="human", split_config={"method": "annotation"}, num_workers=0
    )
    with pytest.raises(InvalidAnnotationError, match="declared sequence-only"):
        module.setup()
    assert module.train_dataset is None


def test_supervised_data_through_the_same_loader_boundary_is_unchanged(tmp_path) -> None:
    sequences = pd.DataFrame({"id": list("abcd"), "split": ["train", "train", "val", "train"]})
    store = make_store(tmp_path / "s.zarr", sequences=sequences, output_bins=3, track_ids=("t0", "t1"))
    stored = np.asarray(_group(store)["target"][:])
    module = ZarrDataModule(
        zarr_root=store, mode="single-species", species="human", split_config={"method": "annotation"}, num_workers=0
    )

    module.setup()
    dataset = module.train_dataset
    assert dataset is not None

    # Rows 0, 1, 3 are train, in stored order; targets keep their (output_bins, C) axes and dtype.
    assert len(dataset) == 3
    for position, row in enumerate([0, 1, 3]):
        sample = dataset[position]
        np.testing.assert_array_equal(sample["target"].numpy(), stored[row])
        assert sample["target"].dtype == torch.float32
        # Without geometry variables, the content mask is all-valid and no target mask is emitted.
        assert sample["content_mask"].all()
        assert "target_mask" not in sample
    assert next(iter(module.train_dataloader()))["target"].shape == (3, 3, 2)


def test_declared_species_rejects_target_invalidity_but_keeps_padding(tmp_path) -> None:
    store = make_sequence_only_store(tmp_path / "s.zarr")
    for name in ("left_pad", "right_pad"):
        add_annotation_variable(store, "human", "sequences", name, [0, 1, 0, 2], description=f"{name}.")
    assert not open_dataset(store).species[0].has_target_invalidity

    with pytest.raises(InvalidAnnotationError, match=r"target-invalidity variables \['tgt_n_left_invalid'\]"):
        add_annotation_variable(store, "human", "sequences", "tgt_n_left_invalid", [0] * 4, description="Bins.")
    assert open_dataset(store).species[0].sequence_variables == ("left_pad", "right_pad", "seq_sha256")

    # A store edited outside the publication path is rejected when opened.
    supervised = make_store(tmp_path / "sup.zarr", n_sequences=4)
    for name in ("left_pad", "right_pad", "tgt_n_left_invalid", "tgt_n_right_invalid"):
        add_annotation_variable(supervised, "human", "sequences", name, [0] * 4, description=f"{name}.")
    root = zarr.open_group(supervised, mode="a")
    root.attrs["regrex_annotations"] = {
        "entries": [e for e in root.attrs["regrex_annotations"]["entries"] if e["axis"] != "tracks"]
    }
    group = _group(supervised)
    del group["target"]
    group.attrs[SEQUENCE_ONLY_ATTR] = True
    with pytest.raises(InvalidAnnotationError, match="declares target-invalidity variables"):
        open_dataset(supervised)
