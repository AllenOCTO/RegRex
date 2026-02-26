"""Tests for synthetic test dataset creation utilities."""

from pathlib import Path

import pandas as pd
import zarr

from enhancerdesigner.data.synthetic_test_data import create_synthetic_single_species_dataset


def test_create_synthetic_dataset_with_multibin_targets(tmp_path: Path):
    dataset_dir = tmp_path / "enformer_like"
    species = "Homo_sapiens"

    result = create_synthetic_single_species_dataset(
        dataset_dir=dataset_dir,
        species=species,
        sequence_length=128,
        output_bins=7,
        n_targets=2,
        n_regions_per_split=3,
        split_chroms={"train": ["chr20"], "val": ["chr21"], "test": ["chr22"]},
        seed=7,
    )

    assert result["n_samples"] == 9

    root = zarr.open(str(dataset_dir / "dataset.zarr"), mode="r")
    group = root[species]

    assert group["seq"].shape == (9, 128)
    assert group["target"].shape == (9, 7, 2)
    assert group["id"].shape == (9,)
    assert list(group.attrs["celltype_names"]) == ["target_0", "target_1"]

    coords = pd.read_parquet(dataset_dir / "tables" / f"{species}_coords.parquet")
    assert len(coords) == 9
    assert set(coords["chrom"]) == {"chr20", "chr21", "chr22"}
    assert set(coords["split"]) == {"train", "val", "test"}
    assert (coords["left_pad"] == 0).all()
    assert (coords["right_pad"] == 0).all()


def test_create_synthetic_dataset_with_scalar_targets(tmp_path: Path):
    dataset_dir = tmp_path / "dilated_like"
    species = "Homo_sapiens"

    create_synthetic_single_species_dataset(
        dataset_dir=dataset_dir,
        species=species,
        sequence_length=64,
        output_bins=1,
        n_targets=2,
        n_regions_per_split=2,
        split_chroms={"train": ["chr20"], "val": ["chr21"], "test": ["chr22"]},
        seed=11,
    )

    root = zarr.open(str(dataset_dir / "dataset.zarr"), mode="r")
    group = root[species]

    assert group["seq"].shape == (6, 64)
    assert group["target"].shape == (6, 1, 2)

    split_cfg = (dataset_dir / "split_config.yaml").read_text(encoding="utf-8")
    assert "method: chromosome" in split_cfg
    assert "train_chroms: [chr20]" in split_cfg
    assert "val_chroms: [chr21]" in split_cfg
    assert "test_chroms: [chr22]" in split_cfg
