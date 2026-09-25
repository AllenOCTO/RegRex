"""ZarrDataModule against real stores: path handling is left to the dataset layer."""

import pytest

from regrex.data.lightning_datamodule import ZarrDataModule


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
