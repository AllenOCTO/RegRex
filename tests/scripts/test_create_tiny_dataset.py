"""Tests for scripts/create_tiny_dataset.py."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import zarr

from regrex.data.storage.annotation_access import publish_frame
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import PROVENANCE_ATTR, InvalidAnnotationError, split_info
from regrex.data.storage.dataset_store import UnsupportedDatasetError, read_inventory, stamp_schema_version
from regrex.utils.sequence_encoding import NUM_BASES

_SCRIPT = Path(__file__).parents[2] / "scripts" / "create_tiny_dataset.py"
_spec = importlib.util.spec_from_file_location("create_tiny_dataset", _SCRIPT)
create_tiny_dataset = importlib.util.module_from_spec(_spec)
sys.modules["create_tiny_dataset"] = create_tiny_dataset
_spec.loader.exec_module(create_tiny_dataset)

SPECIES = "human"
N, L, OUTPUT_BINS, C = 6, 16, 2, 3
TRACK_IDS = [f"ct_{i}" for i in range(C)]


def _snapshot(path: Path) -> dict[Path, bytes]:
    return {item.relative_to(path): item.read_bytes() for item in path.rglob("*") if item.is_file()}


def _assert_no_staging_store(output_path: Path) -> None:
    assert not list(output_path.glob(".dataset.zarr.*.tmp"))


def _build_input(input_path: Path) -> zarr.Group:
    """A dataset directory with seq/target/id arrays but no annotations yet."""
    input_path.mkdir(parents=True, exist_ok=True)
    store = input_path / "dataset.zarr"
    rng = np.random.default_rng(0)
    root = zarr.open_group(str(store), mode="w")
    stamp_schema_version(root)
    group = root.create_group(SPECIES)
    group.create_array("seq", data=rng.integers(0, NUM_BASES, size=(N, L), dtype=np.uint8))
    group.create_array("target", data=rng.random((N, OUTPUT_BINS, C)).astype(np.float32))
    group.create_array("id", data=np.array([f"w{i}" for i in range(N)], dtype="U8"))
    return group


def _coords_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "chromosome": ["chr1"] * N,
            "start": np.arange(N),
            "end": np.arange(N) + 1,
            "id": [f"w{i}" for i in range(N)],
            "split": ["train"] * N,
        }
    )


def test_unsupported_source_leaves_existing_destination_untouched(tmp_path):
    source = tmp_path / "in"
    zarr.open_group(str(source / "dataset.zarr"), mode="w", zarr_format=2)
    output = tmp_path / "out"
    _build_input(output)
    before = {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    with pytest.raises(UnsupportedDatasetError, match="Zarr format 3; found format 2"):
        create_tiny_dataset.create_tiny_multispecie_zarr(
            input_path=source, output_path=output, species_list=[SPECIES], n_samples=2
        )
    assert {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("problem", ["missing_id", "target_rank", "row_count"])
def test_invalid_core_source_leaves_existing_destination_untouched(tmp_path, problem):
    source = tmp_path / "in"
    group = _build_input(source)
    if problem == "missing_id":
        del group["id"]
    elif problem == "target_rank":
        group.create_array("target", data=np.zeros((N, C), dtype=np.float32), overwrite=True)
    else:
        group["target"].resize((N - 1, OUTPUT_BINS, C))
    output = tmp_path / "out"
    _build_input(output)
    before = _snapshot(output)

    with pytest.raises(InvalidAnnotationError):
        create_tiny_dataset.create_tiny_multispecie_zarr(source, output, [SPECIES], n_samples=2)

    assert _snapshot(output) == before
    _assert_no_staging_store(output)


def test_corrupt_source_annotation_leaves_existing_destination_untouched(tmp_path):
    source = tmp_path / "in"
    _build_input(source)
    source_store = source / "dataset.zarr"
    _publish_source_annotations(source_store)
    root = zarr.open_group(source_store, mode="a")
    entry = read_inventory(root).entry_for(SPECIES, "sequences")
    assert entry is not None
    root[entry.path]["split"][0] = "test"
    output = tmp_path / "out"
    _build_input(output)
    before = _snapshot(output)

    with pytest.raises(InvalidAnnotationError, match="content changed"):
        create_tiny_dataset.create_tiny_multispecie_zarr(source, output, [SPECIES], n_samples=2)

    assert _snapshot(output) == before
    _assert_no_staging_store(output)


def test_unknown_species_leaves_existing_destination_untouched(tmp_path):
    source = tmp_path / "in"
    _build_input(source)
    output = tmp_path / "out"
    _build_input(output)
    before = _snapshot(output)

    with pytest.raises(ValueError, match="not found in the source store"):
        create_tiny_dataset.create_tiny_multispecie_zarr(source, output, ["mouse"], n_samples=2)

    assert _snapshot(output) == before
    _assert_no_staging_store(output)


def test_mid_copy_failure_leaves_existing_destination_untouched(tmp_path, monkeypatch):
    source = tmp_path / "in"
    _build_input(source)
    _publish_source_annotations(source / "dataset.zarr")
    output = tmp_path / "out"
    _build_input(output)
    before = _snapshot(output)

    def fail_publish(*args, **kwargs):
        raise OSError("simulated annotation publication failure")

    monkeypatch.setattr(create_tiny_dataset, "publish", fail_publish)
    with pytest.raises(OSError, match="simulated annotation publication failure"):
        create_tiny_dataset.create_tiny_multispecie_zarr(source, output, [SPECIES], n_samples=2)

    assert _snapshot(output) == before
    _assert_no_staging_store(output)


def _publish_source_annotations(store: Path) -> None:
    """Publish the sequences/tracks annotations a source dataset would already carry."""
    publish_frame(
        store,
        SPECIES,
        "sequences",
        _coords_frame(),
        description="Test sequences.",
        variables={"split": split_info("Test split.")},
        produced_by="test",
        provenance={"fixture": {"source": "sequences"}},
    )
    publish_frame(
        store,
        SPECIES,
        "tracks",
        pd.DataFrame({"track_id": TRACK_IDS}),
        description="Test tracks.",
        produced_by="test",
        provenance={"fixture": {"source": "tracks"}},
    )


def test_tiny_copy_publishes_sequences_and_tracks(tmp_path):
    """The tiny copy's sequences/tracks annotations are registered and content-correct."""
    _build_input(tmp_path / "in")
    store = tmp_path / "in" / "dataset.zarr"
    _publish_source_annotations(store)
    source_sequences = resolve(store, SPECIES, "sequences")
    source_tracks = resolve(store, SPECIES, "tracks")
    output_path = tmp_path / "out"

    create_tiny_dataset.create_tiny_multispecie_zarr(
        input_path=tmp_path / "in", output_path=output_path, species_list=[SPECIES], n_samples=2, seed=0
    )

    out_store = str(output_path / "dataset.zarr")
    inventory = read_inventory(zarr.open_group(out_store, mode="r"))
    sequences_entry = inventory.entry_for(SPECIES, "sequences")
    tracks_entry = inventory.entry_for(SPECIES, "tracks")
    assert sequences_entry is not None and tracks_entry is not None
    assert sequences_entry.n_rows == 2  # n_samples=2 requested
    assert tracks_entry.n_rows == C  # tracks are copied in full, not subsetted

    sequences = resolve(out_store, SPECIES, "sequences").dataset()
    tracks = resolve(out_store, SPECIES, "tracks").dataset()
    sequence_provenance = sequences.attrs[PROVENANCE_ATTR]
    track_provenance = tracks.attrs[PROVENANCE_ATTR]
    assert sequence_provenance["subsetted_from"]["annotation"] == {
        "identity": source_sequences.identity(),
        "provenance": {"fixture": {"source": "sequences"}},
    }
    assert track_provenance["subsetted_from"]["annotation"] == {
        "identity": source_tracks.identity(),
        "provenance": {"fixture": {"source": "tracks"}},
    }
    selected_ids = resolve(out_store, SPECIES, "sequences").read()["id"].tolist()
    selected = [{"position": int(value[1:]), "id": value} for value in selected_ids]
    payload = json.dumps(selected, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    expected_digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    expected_sampling = {"seed": 0, "n_samples": 2, "selected_rows_sha256": expected_digest}
    assert sequence_provenance["sampling"] == expected_sampling
    assert track_provenance["sampling"] == expected_sampling


def test_missing_sequences_annotation_is_skipped(tmp_path):
    """Annotations are optional: a source without one is still copied, sampled uniformly."""
    _build_input(tmp_path / "in")
    output_path = tmp_path / "out"

    create_tiny_dataset.create_tiny_multispecie_zarr(
        input_path=tmp_path / "in", output_path=output_path, species_list=[SPECIES], n_samples=2, seed=0
    )

    out_store = str(output_path / "dataset.zarr")
    dest_group = zarr.open_group(out_store, mode="r")[SPECIES]
    assert dest_group["seq"].shape[0] == 2
    inventory = read_inventory(zarr.open_group(out_store, mode="r"))
    assert inventory.entry_for(SPECIES, "sequences") is None
    assert inventory.entry_for(SPECIES, "tracks") is None


def test_fraction_sampling_control_is_recorded(tmp_path):
    _build_input(tmp_path / "in")
    store = tmp_path / "in" / "dataset.zarr"
    _publish_source_annotations(store)
    output_path = tmp_path / "out"

    create_tiny_dataset.create_tiny_multispecie_zarr(
        input_path=tmp_path / "in", output_path=output_path, species_list=[SPECIES], fraction=0.5, seed=7
    )

    provenance = resolve(output_path / "dataset.zarr", SPECIES, "sequences").dataset().attrs[PROVENANCE_ATTR]
    assert provenance["sampling"]["fraction"] == 0.5
    assert provenance["sampling"]["seed"] == 7
    assert "n_samples" not in provenance["sampling"]


def test_descriptions_and_split_role_are_preserved(tmp_path):
    """Subsetting via isel + publish() (not a rebuilt DataFrame) keeps every annotation's
    description/role/attrs intact."""
    _build_input(tmp_path / "in")
    store = tmp_path / "in" / "dataset.zarr"
    _publish_source_annotations(store)
    output_path = tmp_path / "out"

    create_tiny_dataset.create_tiny_multispecie_zarr(
        input_path=tmp_path / "in", output_path=output_path, species_list=[SPECIES], n_samples=2, seed=0
    )

    out_store = str(output_path / "dataset.zarr")
    sequences_ds = resolve(out_store, SPECIES, "sequences").dataset()
    assert sequences_ds.attrs["description"] == "Test sequences."
    assert sequences_ds["split"].attrs["description"] == "Test split."
    assert sequences_ds["split"].attrs["role"] == "split"
    tracks_ds = resolve(out_store, SPECIES, "tracks").dataset()
    assert tracks_ds.attrs["description"] == "Test tracks."


def test_legacy_track_attrs_are_not_copied(tmp_path):
    """celltype_names/n_celltypes/descriptions attrs are stripped from the tiny copy."""
    group = _build_input(tmp_path / "in")
    group.attrs["celltype_names"] = TRACK_IDS
    group.attrs["n_celltypes"] = C
    group["target"].attrs["celltype_names"] = TRACK_IDS
    group["target"].attrs["descriptions"] = TRACK_IDS
    store = tmp_path / "in" / "dataset.zarr"
    _publish_source_annotations(store)
    output_path = tmp_path / "out"

    create_tiny_dataset.create_tiny_multispecie_zarr(
        input_path=tmp_path / "in", output_path=output_path, species_list=[SPECIES], n_samples=2, seed=0
    )

    dest_group = zarr.open_group(str(output_path / "dataset.zarr"), mode="r")[SPECIES]
    assert "celltype_names" not in dest_group.attrs
    assert "n_celltypes" not in dest_group.attrs
    assert "celltype_names" not in dest_group["target"].attrs
    assert "descriptions" not in dest_group["target"].attrs
