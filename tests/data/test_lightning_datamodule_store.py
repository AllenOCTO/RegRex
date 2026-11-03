"""ZarrDataModule against real stores: path handling is left to the dataset layer."""

import pandas as pd
import pytest

from regrex.data.loading.lightning_datamodule import ZarrDataModule
from tests.data.store_helpers import make_store


@pytest.mark.parametrize("mode", ["single-species", "multi-species"])
@pytest.mark.parametrize("assignments", [["train"] * 4, ["train", "train", "val", "val"], ["train", "test"] * 2])
@pytest.mark.parametrize("specificity_filter", [False, True])
def test_absent_evaluation_splits_are_skipped(tmp_path, mode, assignments, specificity_filter):
    store = tmp_path / "ds.zarr"
    species = ["human"] if mode == "single-species" else ["human", "mouse"]
    for name in species:
        make_store(
            store,
            species=name,
            sequences=pd.DataFrame({"id": ["a", "b", "c", "d"], "split": assignments, "is_specific": [True] * 4}),
        )
    dm = ZarrDataModule(
        zarr_root=store,
        mode=mode,
        species=species,
        split_config={"method": "annotation", "specificity_filter": {"enabled": specificity_filter}},
        num_workers=0,
    )
    dm.setup()
    assert len(dm.train_dataset) == assignments.count("train")
    for split, dataset in [("val", dm.val_dataset), ("test", dm.test_dataset)]:
        if split not in assignments:
            assert dataset is None
        else:
            assert len(dataset) == assignments.count(split)


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_specificity_filter_still_rejects_removing_all_assigned_rows(tmp_path, split):
    from regrex.data.loading.zarr_dataset import SingleSpecieDataset

    store = make_store(
        tmp_path / "ds.zarr",
        sequences=pd.DataFrame({"id": ["a", "b", "c", "d"], "split": [split] * 4, "is_specific": [False] * 4}),
    )
    with pytest.raises(ValueError, match="specificity_filter removed all 4"):
        SingleSpecieDataset(
            zarr_root=store,
            species="human",
            split=split,
            split_config={"method": "annotation", "specificity_filter": {"enabled": True}},
        )


def test_missing_train_split_still_fails(tmp_path):
    store = make_store(tmp_path / "ds.zarr", sequences=pd.DataFrame({"id": ["a", "b", "c", "d"], "split": ["val"] * 4}))
    dm = ZarrDataModule(zarr_root=store, mode="single-species", species="human", split_config={"method": "annotation"})
    with pytest.raises(ValueError, match="no windows found for split='train'"):
        dm.setup("train")


def test_partial_empty_multispecies_split_fails_instead_of_dropping_rows(tmp_path):
    store = tmp_path / "ds.zarr"
    for name, assignments in [("human", ["train"] * 4), ("mouse", ["train", "val"] * 2)]:
        make_store(store, species=name, sequences=pd.DataFrame({"id": ["a", "b", "c", "d"], "split": assignments}))
    dm = ZarrDataModule(
        zarr_root=store, mode="multi-species", species=["human", "mouse"], split_config={"method": "annotation"}
    )
    with pytest.raises(ValueError, match="cannot bundle.*human.*mouse"):
        dm.setup("train")


def _split_sequences(n: int = 6):
    import pandas as pd

    return pd.DataFrame(
        {"id": [f"human_{i}" for i in range(n)], "split": ["train", "train", "val", "test"] + ["train"] * (n - 4)}
    )


def test_data_can_appear_between_construction_and_setup(tmp_path):
    """Construction does no filesystem discovery; setup() finds data created afterwards."""
    from tests.data.store_helpers import make_store

    dataset_dir = tmp_path / "later"
    dm = ZarrDataModule(
        zarr_root=dataset_dir, mode="single-species", species="human", split_config={"method": "annotation"}
    )
    assert dm.zarr_root == dataset_dir

    dataset_dir.mkdir()
    make_store(dataset_dir / "data.zarr", n_sequences=6, sequences=_split_sequences())
    dm.setup("train")
    assert len(dm.train_dataset) == 4 and len(dm.val_dataset) == 1


def test_remote_url_is_kept_as_configured():
    url = "gs://bucket/dataset/data.zarr"
    dm = ZarrDataModule(zarr_root=url, mode="single-species", species="human", split_config={"method": "annotation"})
    assert dm.zarr_root == url


def test_missing_data_fails_in_setup_with_the_path(tmp_path):
    dm = ZarrDataModule(
        zarr_root=tmp_path / "absent", mode="single-species", species="human", split_config={"method": "annotation"}
    )
    with pytest.raises(FileNotFoundError, match="absent"):
        dm.setup("train")


@pytest.mark.parametrize("mode", ["single-species", "multi-species"])
def test_input_length_is_the_training_window(tmp_path, mode):
    store = tmp_path / "ds.zarr"
    species = ["human"] if mode == "single-species" else ["human", "mouse"]
    for name in species:
        make_store(store, species=name, n_sequences=6, input_length=12, sequences=_split_sequences())
    dm = ZarrDataModule(zarr_root=store, mode=mode, species=species, split_config={"method": "annotation"})
    with pytest.raises(RuntimeError, match="after setup"):
        _ = dm.input_length
    dm.setup("train")
    assert dm.input_length == 12


def test_multispecies_input_lengths_must_agree(tmp_path):
    store = tmp_path / "ds.zarr"
    for name, length in [("human", 12), ("mouse", 16)]:
        make_store(store, species=name, n_sequences=6, input_length=length, sequences=_split_sequences())
    dm = ZarrDataModule(
        zarr_root=store, mode="multi-species", species=["human", "mouse"], split_config={"method": "annotation"}
    )
    dm.setup("train")
    with pytest.raises(ValueError, match="different input lengths"):
        _ = dm.input_length
