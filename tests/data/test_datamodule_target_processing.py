"""ZarrDataModule builds per-species target pipelines from config in setup.

Covers the null no-op (no pipelines, no store access), the per-species build path, the
output-space validation the datamodule performs, and that track names come from the
*selected* target array rather than a hardcoded ``"target"``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import zarr

from regrex.data.lightning_datamodule import ZarrDataModule
from regrex.data.target_processing import TARGET_PROCESSING_SCHEMA_VERSION
from regrex.data.target_storage import TARGET_MATERIALIZATIONS_ATTR, TARGET_PIPELINE_FINGERPRINT_ATTR
from regrex.data.target_transforms import SQUASHED_SCALE_ZARR_ATTRS
from regrex.utils.sequence_encoding import NUM_BASES

_SPLIT_CONFIG = {
    "method": "chromosome",
    "train_chroms": ["chr1"],
    "val_chroms": [],
    "test_chroms": ["chr1"],
}

_N_ROWS, _LENGTH, _BINS = 4, 32, 2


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
    """Write a minimal loadable store: one seq/target array and coords table per species."""
    zarr_root = tmp_path / "store.zarr"
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(zarr_root), mode="w")
    rng = np.random.default_rng(0)
    for species, names in celltypes.items():
        group = root.create_group(species)
        group.create_array("seq", data=rng.integers(0, NUM_BASES, size=(_N_ROWS, _LENGTH), dtype=np.uint8))
        group.create_array("target", data=np.abs(rng.standard_normal((_N_ROWS, _BINS, len(names)))).astype(np.float32))
        group.attrs["celltype_names"] = names
        pd.DataFrame(
            {
                "chrom": ["chr1"] * _N_ROWS,
                "start": np.arange(_N_ROWS) * _LENGTH,
                "end": (np.arange(_N_ROWS) + 1) * _LENGTH,
                "id": [f"chr1_{i}" for i in range(_N_ROWS)],
                "left_pad": np.zeros(_N_ROWS, dtype=int),
                "right_pad": np.zeros(_N_ROWS, dtype=int),
            }
        ).to_parquet(tables_dir / f"{species}_coords.parquet", index=False)
    return zarr_root


def _publish_derived_array(
    zarr_root: Path,
    species: str,
    array_name: str,
    track_names: list[str],
    *,
    output_space: str,
) -> None:
    """Publish a derived target array with a registry record naming its output space."""
    root = zarr.open_group(str(zarr_root), mode="a")
    group = root[species]
    values = np.abs(np.random.default_rng(1).standard_normal((_N_ROWS, _BINS, len(track_names)))).astype(np.float32)
    derived = group.create_array(array_name, data=values)
    derived.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = "fp"
    derived.attrs["celltype_names"] = track_names
    group.attrs[TARGET_MATERIALIZATIONS_ATTR] = {
        array_name: {
            "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
            "array_name": array_name,
            "source_array": "target",
            "source_sha256": "0" * 64,
            "input_space": "coverage",
            "output_space": output_space,
            "pipeline_fingerprint": "fp",
            "materialization_fingerprint": "mf",
            "track_names": track_names,
            "shape": list(values.shape),
            "dtype": str(values.dtype),
        }
    }


def _record_applied_borzoi_attrs(
    zarr_root: Path,
    species: str,
    n_tracks: int,
    keys: tuple[str, ...] = SQUASHED_SCALE_ZARR_ATTRS,
) -> None:
    """Mirror ``tfr_to_zarr``: record on the source array the params it already applied."""
    root = zarr.open_group(str(zarr_root), mode="a")
    target = root[species]["target"]
    for key in keys:
        target.attrs[key] = ["mean"] * n_tracks if key.endswith("sum_stat") else [1.0] * n_tracks


def _datamodule(zarr_root, species, target_processing, target_array: str = "target") -> ZarrDataModule:
    return ZarrDataModule(
        zarr_root=zarr_root,
        mode="single-species" if isinstance(species, str) else "multi-species",
        species=species,
        split_config=_SPLIT_CONFIG,
        target_array=target_array,
        target_processing=target_processing,
    )


def test_null_target_processing_builds_no_pipelines(tmp_path: Path) -> None:
    """target_processing=null yields an empty pipeline map without touching the store."""
    dm = _datamodule(tmp_path / "does_not_exist", "human", None)
    dm._build_target_pipelines()
    assert dm.target_pipelines == {}


def test_per_species_pipelines_built_and_validated(tmp_path: Path) -> None:
    """Each configured species gets a pipeline aligned to its stored track order."""
    store = _write_store(tmp_path, {"human": ["h0", "h1"], "mouse": ["m0", "m1", "m2"]})
    dm = _datamodule(store, ["human", "mouse"], {"human": _borzoi_spec(), "mouse": _borzoi_spec()})

    dm.setup(stage=None)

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
    dm = _datamodule(store, "human", {"human": _borzoi_spec(output_space="coverage")})
    with pytest.raises(ValueError, match="output space"):
        dm.setup(stage="test")


def test_unknown_species_in_target_processing_fails(tmp_path: Path) -> None:
    """A target_processing key outside the configured species is rejected."""
    store = _write_store(tmp_path, {"human": ["h0", "h1"]})
    dm = _datamodule(store, "human", {"rat": _borzoi_spec()})
    with pytest.raises(ValueError, match="not in configured species"):
        dm.setup(stage="test")


def test_track_names_come_from_the_selected_target_array(tmp_path: Path) -> None:
    """A derived array's own track order is used, not the source 'target' array's."""
    store = _write_store(tmp_path, {"human": ["h0", "h1"]})
    _publish_derived_array(store, "human", "target_coverage", ["h1", "h0"], output_space="coverage")
    # Drop the group-level names so the array-level names are the only source, proving the
    # selected array (not a hardcoded "target") supplies the order.
    root = zarr.open_group(str(store), mode="a")
    group_attrs = dict(root["human"].attrs)
    del group_attrs["celltype_names"]
    root["human"].attrs.put(group_attrs)

    dm = _datamodule(store, "human", {"human": _borzoi_spec()}, target_array="target_coverage")
    dm.setup(stage="test")

    assert dm.target_pipelines["human"].track_names == ("h1", "h0")


def test_double_processing_is_rejected(tmp_path: Path) -> None:
    """A stored array already in the pipeline's output space must not be processed again."""
    store = _write_store(tmp_path, {"human": ["h0", "h1"]})
    _publish_derived_array(store, "human", "target_squashed", ["h0", "h1"], output_space="squashed")

    dm = _datamodule(store, "human", {"human": _borzoi_spec()}, target_array="target_squashed")
    with pytest.raises(ValueError, match="would process them twice"):
        dm.setup(stage="test")


def test_stored_space_mismatch_is_rejected(tmp_path: Path) -> None:
    """A stored space the runtime pipeline does not consume is rejected, not guessed."""
    store = _write_store(tmp_path, {"human": ["h0", "h1"]})
    _publish_derived_array(store, "human", "target_logp", ["h0", "h1"], output_space="log1p")

    dm = _datamodule(store, "human", {"human": _borzoi_spec()}, target_array="target_logp")
    with pytest.raises(ValueError, match="but the runtime pipeline consumes"):
        dm.setup(stage="test")


def test_legacy_borzoi_source_array_rejects_double_processing(tmp_path: Path) -> None:
    """A TFRecord-derived store records the soft-clip params it already applied.

    Its ``target`` array holds squashed values, so configuring a ``coverage -> squashed``
    runtime pipeline against it must be rejected rather than squashing them a second time.
    """
    store = _write_store(tmp_path, {"human": ["h0", "h1"]})
    _record_applied_borzoi_attrs(store, "human", n_tracks=2)

    dm = _datamodule(store, "human", {"human": _borzoi_spec()})
    with pytest.raises(ValueError, match="would process them twice"):
        dm.setup(stage="test")


def test_legacy_borzoi_source_array_with_partial_attrs_still_rejects(tmp_path: Path) -> None:
    """Incomplete transform metadata is still evidence the store was squashed, not coverage."""
    store = _write_store(tmp_path, {"human": ["h0", "h1"]})
    _record_applied_borzoi_attrs(store, "human", n_tracks=2, keys=SQUASHED_SCALE_ZARR_ATTRS[:1])

    dm = _datamodule(store, "human", {"human": _borzoi_spec()})
    with pytest.raises(ValueError, match="would process them twice"):
        dm.setup(stage="test")


def test_unknown_legacy_stored_space_warns_and_proceeds(tmp_path: Path, caplog) -> None:
    """A 'target' array with no transform attrs records no space; it is warned about, never guessed."""
    store = _write_store(tmp_path, {"human": ["h0", "h1"]})
    dm = _datamodule(store, "human", {"human": _borzoi_spec()})

    with caplog.at_level("WARNING"):
        dm.setup(stage="test")

    assert "records no target output space" in caplog.text
    assert dm.target_pipelines["human"].output_space == "squashed"


def test_setup_accepts_a_dataset_directory_root(tmp_path: Path) -> None:
    """A dataset-directory ``zarr_root`` resolves to its store, so pipelines still build."""
    store = _write_store(tmp_path, {"human": ["h0", "h1"]})
    dm = _datamodule(tmp_path, "human", {"human": _borzoi_spec()})

    dm.setup(stage=None)

    assert set(dm.target_pipelines) == {"human"}
    assert dm.train_dataset is not None
    assert str(dm.train_dataset.zarr_root) == str(store)
