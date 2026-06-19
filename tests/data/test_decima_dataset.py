"""Tests for DecimaDataset and DecimaDataModule."""

import numpy as np
import pandas as pd
import pytest
import torch
import zarr
from torch.utils.data import DataLoader

from enhancerdesigner.data.zarr_dataset import DecimaDataset

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def decima_zarr(tmp_path):
    """Minimal Decima zarr store with 20 genes across 3 chromosomes."""
    zarr_root = tmp_path / "decima.zarr"
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    n_genes = 20
    input_length = 512  # small for testing
    n_pseudobulks = 10

    store = zarr.open(str(zarr_root), mode="w")
    rng = np.random.default_rng(0)

    store.create_array("seq", data=rng.integers(0, 4, size=(n_genes, input_length), dtype=np.int8))
    masks = np.zeros((n_genes, input_length), dtype=np.int8)
    masks[:, 100:200] = 1  # dummy gene body
    store.create_array("gene_mask", data=masks)
    store.create_array("target", data=rng.random((n_genes, n_pseudobulks), dtype=np.float32))
    store.attrs["pseudobulk_names"] = [f"pb_{i}" for i in range(n_pseudobulks)]
    store.attrs["input_length"] = input_length
    store.attrs["augment_shift"] = 0

    # Gene coordinate table: assign genes to chroms for splitting
    chroms = ["chr1"] * 8 + ["chr8"] * 6 + ["chr9"] * 6
    coords = pd.DataFrame({"gene_id": [f"ENSG{i:05d}" for i in range(n_genes)], "chrom": chroms})
    coords.to_parquet(tables_dir / "gene_coords.parquet", index=True)

    return zarr_root, tmp_path


@pytest.fixture()
def split_config(tmp_path):
    return {
        "method": "chromosome",
        "train_chroms": ["chr1"],
        "val_chroms": ["chr8"],
        "test_chroms": ["chr9"],
        "tables_dir": str(tmp_path / "tables"),
    }


# ---------------------------------------------------------------------------
# DecimaDataset
# ---------------------------------------------------------------------------


class TestDecimaDataset:
    def test_train_length(self, decima_zarr, split_config):
        zarr_root, _ = decima_zarr
        ds = DecimaDataset(zarr_root, "train", split_config)
        assert len(ds) == 8  # chr1 has 8 genes

    def test_val_length(self, decima_zarr, split_config):
        zarr_root, _ = decima_zarr
        ds = DecimaDataset(zarr_root, "val", split_config)
        assert len(ds) == 6

    def test_test_length(self, decima_zarr, split_config):
        zarr_root, _ = decima_zarr
        ds = DecimaDataset(zarr_root, "test", split_config)
        assert len(ds) == 6

    def test_item_keys(self, decima_zarr, split_config):
        zarr_root, _ = decima_zarr
        ds = DecimaDataset(zarr_root, "train", split_config)
        item = ds[0]
        assert set(item.keys()) == {"seq", "gene_mask", "target", "index"}

    def test_seq_dtype(self, decima_zarr, split_config):
        zarr_root, _ = decima_zarr
        ds = DecimaDataset(zarr_root, "train", split_config)
        assert ds[0]["seq"].dtype == torch.int64

    def test_gene_mask_dtype(self, decima_zarr, split_config):
        zarr_root, _ = decima_zarr
        ds = DecimaDataset(zarr_root, "train", split_config)
        assert ds[0]["gene_mask"].dtype == torch.float32

    def test_target_shape(self, decima_zarr, split_config):
        """Target should be (1, n_pseudobulks) — BaseModel output convention."""
        zarr_root, _ = decima_zarr
        ds = DecimaDataset(zarr_root, "train", split_config)
        target = ds[0]["target"]
        assert target.shape == (1, 10)

    def test_seq_shape(self, decima_zarr, split_config):
        zarr_root, _ = decima_zarr
        ds = DecimaDataset(zarr_root, "train", split_config)
        assert ds[0]["seq"].shape == (512,)

    def test_gene_mask_binary(self, decima_zarr, split_config):
        zarr_root, _ = decima_zarr
        ds = DecimaDataset(zarr_root, "train", split_config)
        mask = ds[0]["gene_mask"]
        assert set(mask.unique().tolist()).issubset({0.0, 1.0})

    def test_celltype_names(self, decima_zarr, split_config):
        zarr_root, _ = decima_zarr
        ds = DecimaDataset(zarr_root, "train", split_config)
        assert ds.celltype_names == [f"pb_{i}" for i in range(10)]

    def test_unknown_method_raises(self, decima_zarr, split_config):
        zarr_root, _ = decima_zarr
        bad_cfg = {**split_config, "method": "orthology"}
        with pytest.raises(ValueError, match="method='chromosome'"):
            DecimaDataset(zarr_root, "train", bad_cfg)

    def test_missing_chrom_raises(self, decima_zarr, split_config):
        zarr_root, _ = decima_zarr
        bad_cfg = {**split_config, "train_chroms": ["chr99"]}
        with pytest.raises(ValueError, match="No genes found"):
            DecimaDataset(zarr_root, "train", bad_cfg)

    def test_dataloader_batches(self, decima_zarr, split_config):
        zarr_root, _ = decima_zarr
        ds = DecimaDataset(zarr_root, "train", split_config)
        loader = DataLoader(ds, batch_size=4)
        batch = next(iter(loader))
        assert batch["seq"].shape == (4, 512)
        assert batch["gene_mask"].shape == (4, 512)
        assert batch["target"].shape == (4, 1, 10)

    def test_augment_shift_crops_sequence(self, decima_zarr, split_config):
        """With augment_shift the stored sequence is longer; training crops it."""
        zarr_root, tmp_path = decima_zarr
        n_genes = 20
        input_length = 512
        n_pseudobulks = 10
        shift = 16
        total_len = input_length + 2 * shift

        # Write a new zarr with extended sequences
        zarr_root_aug = tmp_path / "decima_aug.zarr"
        store = zarr.open(str(zarr_root_aug), mode="w")
        rng = np.random.default_rng(1)
        store.create_array("seq", data=rng.integers(0, 4, size=(n_genes, total_len), dtype=np.int8))
        masks = np.zeros((n_genes, total_len), dtype=np.int8)
        masks[:, shift + 100 : shift + 200] = 1
        store.create_array("gene_mask", data=masks)
        store.create_array("target", data=rng.random((n_genes, n_pseudobulks), dtype=np.float32))
        store.attrs["pseudobulk_names"] = [f"pb_{i}" for i in range(n_pseudobulks)]
        store.attrs["input_length"] = input_length
        store.attrs["augment_shift"] = shift

        aug_cfg = {**split_config}
        ds = DecimaDataset(zarr_root_aug, "train", aug_cfg, augment_shift=shift)
        item = ds[0]
        assert item["seq"].shape == (input_length,)
        assert item["gene_mask"].shape == (input_length,)

    def test_no_augment_shift_on_val(self, decima_zarr, split_config):
        """Validation dataset never applies shift augmentation."""
        zarr_root, _ = decima_zarr
        ds = DecimaDataset(zarr_root, "val", split_config, augment_shift=0)
        item = ds[0]
        assert item["seq"].shape == (512,)
