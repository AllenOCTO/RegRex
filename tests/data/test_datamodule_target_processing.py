"""ZarrDataModule builds per-species target pipelines from config in setup.

Covers the null no-op (no pipelines, no store access) and the per-species build path,
including the output-space validation the datamodule performs.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import zarr

from regrex.data.lightning_datamodule import ZarrDataModule

_SPLIT_CONFIG = {"method": "chromosome", "train_chroms": "auto", "val_chroms": ["chr8"], "test_chroms": []}


def _borzoi_spec(output_space: str = "squashed") -> dict:
    return {
        "output_space": output_space,
        "transforms": [
            {
                "name": "borzoi_squashed_scale",
                "params": {"sum_stat": "mean", "clip_soft": 8.0, "scale": 1.0, "clip": 64.0},
            }
        ],
    }


def _write_store(tmp_path: Path, celltypes: dict[str, list[str]]) -> Path:
    root = zarr.open_group(str(tmp_path / "store"), mode="w")
    for species, names in celltypes.items():
        group = root.create_group(species)
        group.attrs["celltype_names"] = names
    return tmp_path / "store"


def test_null_target_processing_builds_no_pipelines(tmp_path: Path) -> None:
    """target_processing=null yields an empty pipeline map without touching the store."""
    dm = ZarrDataModule(
        zarr_root=tmp_path / "does_not_exist",  # never opened on the null path
        mode="single-species",
        species="human",
        split_config=_SPLIT_CONFIG,
        target_processing=None,
    )
    dm._build_target_pipelines()
    assert dm.target_pipelines == {}


def test_per_species_pipelines_built_and_validated(tmp_path: Path) -> None:
    """Each configured species gets a pipeline aligned to its stored track order."""
    store = _write_store(tmp_path, {"human": ["h0", "h1"], "mouse": ["m0", "m1", "m2"]})
    dm = ZarrDataModule(
        zarr_root=store,
        mode="multi-species",
        species=["human", "mouse"],
        split_config=_SPLIT_CONFIG,
        target_processing={"human": _borzoi_spec(), "mouse": _borzoi_spec()},
    )

    dm._build_target_pipelines()

    assert set(dm.target_pipelines) == {"human", "mouse"}
    assert dm.target_pipelines["human"].track_names == ("h0", "h1")
    assert dm.target_pipelines["mouse"].track_names == ("m0", "m1", "m2")
    assert dm.target_pipelines["human"].output_space == "squashed"
    # Idempotent: a second call does not rebuild or duplicate.
    fingerprint = dm.target_pipelines["human"].fingerprint
    dm._build_target_pipelines()
    assert dm.target_pipelines["human"].fingerprint == fingerprint


def test_output_space_mismatch_fails_at_setup(tmp_path: Path) -> None:
    """A configured output space that the pipeline does not produce raises loudly."""
    store = _write_store(tmp_path, {"human": ["h0", "h1"]})
    dm = ZarrDataModule(
        zarr_root=store,
        mode="single-species",
        species="human",
        split_config=_SPLIT_CONFIG,
        target_processing={"human": _borzoi_spec(output_space="coverage")},
    )
    with pytest.raises(ValueError, match="output space"):
        dm._build_target_pipelines()


def test_unknown_species_in_target_processing_fails(tmp_path: Path) -> None:
    """A target_processing key outside the configured species is rejected."""
    store = _write_store(tmp_path, {"human": ["h0", "h1"]})
    dm = ZarrDataModule(
        zarr_root=store,
        mode="single-species",
        species="human",
        split_config=_SPLIT_CONFIG,
        target_processing={"rat": _borzoi_spec()},
    )
    with pytest.raises(ValueError, match="not in configured species"):
        dm._build_target_pipelines()
