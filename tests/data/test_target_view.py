"""Resolved per-species target views.

Covers resolution from a Zarr datamodule (selected array, track authority, geometry,
spaces, fingerprints), multi-species exposure, serialization round-trip and fingerprint
stability, and the non-Zarr fallback that resolves to ``None``.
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
from regrex.data.target_view import (
    IDENTITY_FIDELITY,
    TARGET_VIEW_SCHEMA_VERSION,
    TargetGeometry,
    TargetView,
    effective_processing_fingerprint,
    resolve_target_views,
)
from regrex.utils.sequence_encoding import NUM_BASES

_SPLIT_CONFIG = {
    "method": "chromosome",
    "train_chroms": ["chr1"],
    "val_chroms": [],
    "test_chroms": ["chr1"],
}

_N_ROWS, _LENGTH, _BINS, _BIN_SIZE = 4, 32, 2, 16


def _write_store(
    tmp_path: Path,
    celltypes: dict[str, list[str] | None],
    *,
    bin_size: int | None = _BIN_SIZE,
) -> Path:
    """Write a minimal loadable store; ``None`` celltypes means a store without labels."""
    zarr_root = tmp_path / "store.zarr"
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(zarr_root), mode="w")
    rng = np.random.default_rng(0)
    for species, names in celltypes.items():
        n_tracks = 2 if names is None else len(names)
        group = root.create_group(species)
        group.create_array("seq", data=rng.integers(0, NUM_BASES, size=(_N_ROWS, _LENGTH), dtype=np.uint8))
        target = group.create_array(
            "target",
            data=np.abs(rng.standard_normal((_N_ROWS, _BINS, n_tracks))).astype(np.float32),
        )
        if bin_size is not None:
            target.attrs["bin_size"] = bin_size
        if names is not None:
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


def _publish_derived_array(zarr_root: Path, species: str, array_name: str, track_names: list[str]) -> None:
    """Publish a derived target array whose registry record names its space and fingerprints."""
    root = zarr.open_group(str(zarr_root), mode="a")
    group = root[species]
    values = np.abs(np.random.default_rng(1).standard_normal((_N_ROWS, _BINS, len(track_names)))).astype(np.float32)
    derived = group.create_array(array_name, data=values)
    derived.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = "fp"
    derived.attrs["celltype_names"] = track_names
    derived.attrs["bin_size"] = _BIN_SIZE
    group.attrs[TARGET_MATERIALIZATIONS_ATTR] = {
        array_name: {
            "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
            "array_name": array_name,
            "source_array": "target",
            "source_sha256": "0" * 64,
            "input_space": "coverage",
            "output_space": "squashed",
            "pipeline_fingerprint": "fp",
            "materialization_fingerprint": "mf",
            "track_names": track_names,
            "shape": list(values.shape),
            "dtype": str(values.dtype),
        }
    }


def _datamodule(zarr_root: Path, species, target_processing=None, target_array: str = "target") -> ZarrDataModule:
    dm = ZarrDataModule(
        zarr_root=zarr_root,
        mode="single-species" if isinstance(species, str) else "multi-species",
        species=species,
        split_config=_SPLIT_CONFIG,
        target_array=target_array,
        target_processing=target_processing,
    )
    dm.setup(stage="train")
    return dm


def _borzoi_spec(n_tracks: int) -> dict:
    return {
        "output_space": "squashed",
        "transforms": [
            {
                "name": "borzoi_squashed_scale",
                "params": {"sum_stat": "mean", "clip_soft": 8.0, "scale": 1.0, "clip": 64.0},
            }
        ],
    }


class TestResolution:
    def test_source_array_view_records_geometry_and_tracks(self, tmp_path: Path) -> None:
        store = _write_store(tmp_path, {"human": ["h0", "h1"]})
        views = resolve_target_views(_datamodule(store, "human"))

        assert views is not None
        view = views["human"]
        assert view.species == "human"
        assert view.target_array == "target"
        assert view.track_names == ("h0", "h1")
        assert view.track_names_authoritative
        assert view.geometry == TargetGeometry(
            input_length=_LENGTH,
            stored_target_bins=_BINS,
            num_tracks=2,
            bin_size=_BIN_SIZE,
        )
        assert view.stored_space is None
        assert view.effective_space is None
        assert view.pipeline_fingerprint is None
        assert view.inverse_fidelity == IDENTITY_FIDELITY

    def test_store_without_track_metadata_is_non_authoritative(self, tmp_path: Path) -> None:
        store = _write_store(tmp_path, {"human": None})
        views = resolve_target_views(_datamodule(store, "human"))

        assert views is not None
        view = views["human"]
        assert view.track_names == ("celltype_0", "celltype_1")
        assert not view.track_names_authoritative

    def test_explicitly_stored_positional_looking_names_stay_authoritative(self, tmp_path: Path) -> None:
        """Authority comes from the metadata's presence, not from how the names read."""
        store = _write_store(tmp_path, {"human": ["celltype_0", "celltype_1"]})
        views = resolve_target_views(_datamodule(store, "human"))

        assert views is not None
        view = views["human"]
        assert view.track_names == ("celltype_0", "celltype_1")
        assert view.track_names_authoritative

    def test_track_names_recorded_on_the_selected_array_are_authoritative(self, tmp_path: Path) -> None:
        store = _write_store(tmp_path, {"human": None})
        root = zarr.open_group(str(store), mode="a")
        root["human"]["target"].attrs["celltype_names"] = ["h0", "h1"]
        views = resolve_target_views(_datamodule(store, "human"))

        assert views is not None
        assert views["human"].track_names == ("h0", "h1")
        assert views["human"].track_names_authoritative

    def test_selected_derived_array_carries_its_space_and_fingerprint(self, tmp_path: Path) -> None:
        store = _write_store(tmp_path, {"human": ["h0", "h1"]})
        _publish_derived_array(store, "human", "target_squashed", ["h0", "h1"])
        views = resolve_target_views(_datamodule(store, "human", target_array="target_squashed"))

        assert views is not None
        view = views["human"]
        assert view.target_array == "target_squashed"
        assert view.stored_space == "squashed"
        assert view.effective_space == "squashed"
        assert view.materialization_fingerprint == "mf"

    def test_runtime_pipeline_sets_effective_space_and_fidelity(self, tmp_path: Path) -> None:
        store = _write_store(tmp_path, {"human": ["h0", "h1"]})
        dm = _datamodule(store, "human", {"human": _borzoi_spec(2)})
        views = resolve_target_views(dm)

        assert views is not None
        view = views["human"]
        pipeline = dm.target_pipelines["human"]
        assert view.effective_space == "squashed"
        assert view.pipeline_fingerprint == pipeline.fingerprint
        assert view.inverse_fidelity == pipeline.records[0].inverse_kind

    def test_view_resolution_rejects_a_pipeline_that_would_double_process(self, tmp_path: Path) -> None:
        store = _write_store(tmp_path, {"human": ["h0", "h1"]})
        root = zarr.open_group(str(store), mode="a")
        for key in SQUASHED_SCALE_ZARR_ATTRS:
            root["human"]["target"].attrs[key] = ["mean"] * 2 if key.endswith("sum_stat") else [1.0] * 2
        dm = _datamodule(store, "human")
        dm.target_pipelines["human"] = _datamodule(
            _write_store(tmp_path / "other", {"human": ["h0", "h1"]}),
            "human",
            {"human": _borzoi_spec(2)},
        ).target_pipelines["human"]

        with pytest.raises(ValueError, match="process them twice"):
            resolve_target_views(dm)

    def test_multi_species_exposes_one_view_per_species(self, tmp_path: Path) -> None:
        store = _write_store(tmp_path, {"human": ["h0", "h1"], "mouse": ["m0", "m1", "m2"]})
        views = resolve_target_views(_datamodule(store, ["human", "mouse"]))

        assert views is not None
        assert set(views) == {"human", "mouse"}
        assert views["mouse"].track_names == ("m0", "m1", "m2")
        assert views["mouse"].geometry.num_tracks == 3

    def test_missing_bin_size_stays_unknown(self, tmp_path: Path) -> None:
        store = _write_store(tmp_path, {"human": ["h0", "h1"]}, bin_size=None)
        views = resolve_target_views(_datamodule(store, "human"))

        assert views is not None
        assert views["human"].geometry.bin_size is None

    def test_non_zarr_datamodule_resolves_to_none(self) -> None:
        assert resolve_target_views(object()) is None


class TestSerialization:
    @pytest.fixture()
    def view(self) -> TargetView:
        return TargetView(
            species="human",
            target_array="target_squashed",
            track_names=("h0", "h1"),
            geometry=TargetGeometry(input_length=128, stored_target_bins=8, num_tracks=2, bin_size=32),
            stored_space="coverage",
            effective_space="squashed",
            pipeline_fingerprint="a" * 64,
            materialization_fingerprint="mf",
            inverse_fidelity="exact",
        )

    def test_round_trip_preserves_the_view(self, view: TargetView) -> None:
        assert TargetView.from_dict(view.to_dict()) == view

    def test_record_separates_geometry_from_target_space(self, view: TargetView) -> None:
        record = view.to_dict()
        assert record["schema_version"] == TARGET_VIEW_SCHEMA_VERSION
        assert set(record["geometry"]) == {
            "input_length",
            "stored_target_bins",
            "num_tracks",
            "bin_size",
            "shift_pad",
        }
        assert set(record["target_space"]) == {
            "stored",
            "effective",
            "pipeline_fingerprint",
            "processing_fingerprint",
            "materialization_fingerprint",
            "inverse_fidelity",
        }

    def test_fingerprint_is_stable_and_content_addressed(self, view: TargetView) -> None:
        assert view.fingerprint == TargetView.from_dict(view.to_dict()).fingerprint
        changed = TargetView.from_dict({**view.to_dict(), "track_names": ["h1", "h0"]})
        assert changed.fingerprint != view.fingerprint

    def test_unsupported_schema_version_is_rejected(self, view: TargetView) -> None:
        with pytest.raises(ValueError, match="schema_version"):
            TargetView.from_dict({**view.to_dict(), "schema_version": TARGET_VIEW_SCHEMA_VERSION + 1})

    def test_track_names_must_match_declared_track_count(self) -> None:
        with pytest.raises(ValueError, match="declares C="):
            TargetView(
                species="human",
                target_array="target",
                track_names=("h0",),
                geometry=TargetGeometry(input_length=128, stored_target_bins=8, num_tracks=2),
            )


class TestEffectiveProcessingFingerprint:
    """The recipe behind the values, wherever it was applied."""

    class _Pipeline:
        fingerprint = "runtime-1"

    class _Record:
        pipeline_fingerprint = "published-1"
        materialization_fingerprint = "artifact-1"

    def test_raw_stored_targets_have_no_recipe(self) -> None:
        assert effective_processing_fingerprint(None, None) is None

    def test_the_lazy_route_reports_the_runtime_pipeline(self) -> None:
        assert effective_processing_fingerprint(self._Pipeline(), None) == "runtime-1"

    def test_a_materialized_array_reports_the_recipe_it_was_published_with(self) -> None:
        """Not the storage artifact: the artifact says nothing about the values' meaning."""
        assert effective_processing_fingerprint(None, self._Record()) == "published-1"

    def test_runtime_processing_on_a_materialized_array_composes_both(self) -> None:
        assert effective_processing_fingerprint(self._Pipeline(), self._Record()) == "published-1+runtime-1"
