"""``Data.to_zarr``: persist a selected view as a new store without preparing, splitting or renumbering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import zarr

import regrex
from regrex import Data
from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.data.loading.zarr_dataset import SingleSpecieDataset
from regrex.data.preparation.splitters import ColumnSplitter
from regrex.data.preparation.table_export import prepare_table_store
from regrex.data.preparation.table_preparation import CategoricalTarget
from regrex.data.storage import store_assembly
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import PROVENANCE_ATTR
from regrex.data.storage.target_storage import publish_target_metadata
from tests.data.store_helpers import make_store
from tests.data.test_table_export import LENGTH, SPECIES, messy_table, regression_dm, stored_masks


@pytest.fixture
def constructs(tmp_path: Path) -> Path:
    """A configured export with padded, cropped and normalized rows: geometry, split and source rows to preserve."""
    messy_table(tmp_path / "messy.tsv")
    report = regression_dm(tmp_path / "messy.tsv").to_store(
        tmp_path / "constructs.zarr", preparation="configured", duplicate_sequence_policy="allow", id_column="row_id"
    )
    return report.store_path


def _identity(store: str | Path, axis: str) -> dict[str, object]:
    return resolve(store, SPECIES, axis).entry.identity()


def _continuous_store(path: Path, **kwargs: object) -> str:
    """A synthetic stored species with a declared continuous target."""
    store = make_store(path, species="human", **kwargs)  # type: ignore[arg-type]
    publish_target_metadata(store, "human", {"target": {"kind": "continuous"}})
    return store


def test_isel_view_persists_rows_in_view_order_with_geometry_and_metadata(constructs: Path, tmp_path: Path) -> None:
    data = Data(constructs).split("partition")
    before = (_identity(constructs, "sequences"), _identity(constructs, "tracks"))
    subset = data.isel(sequences=[5, 0, 2])  # reordered: a padded row, an intact row, a cropped row

    saved = subset.to_zarr(tmp_path / "selected.zarr")

    assert saved._dataset.store_path.endswith("selected.zarr") and saved.species == (SPECIES,)
    assert saved.config["split_config"] == {"method": "annotation", "column": "partition"}  # the view's split is kept
    reopened = regrex.Data(tmp_path / "selected.zarr")
    for view in (saved, reopened):
        frame = view.sequences
        assert frame["id"].tolist() == ["r08", "r00", "r02"]
        assert frame["source_row"].tolist() == [8, 0, 2] and frame["partition"].tolist() == ["train", "train", "val"]
        assert frame["partition_source"].tolist() == ["train", "train", "VAL"]
        assert frame[["left_pad", "right_pad"]].to_numpy().tolist() == [[4, 4], [0, 0], [0, 0]]
        assert view.has_target_mask and view.split_options == ("partition",)
        np.testing.assert_array_equal(view.seq(), data.seq()[[5, 0, 2]])
        np.testing.assert_array_equal(view.target(), data.target()[[5, 0, 2]])
        pd.testing.assert_frame_equal(view.tracks, data.tracks)
        assert view.target_metadata == data.target_metadata
    pd.testing.assert_frame_equal(reopened.sequences, subset.sequences.reset_index(drop=True))
    np.testing.assert_array_equal(stored_masks(reopened), stored_masks(data)[[5, 0, 2]])

    # The source is untouched and the new store serves its own masks through the stored loader.
    assert (_identity(constructs, "sequences"), _identity(constructs, "tracks")) == before
    assert Data(constructs).sequences["id"].tolist() == ["r00", "r01", "r02", "r05", "r07", "r08"]
    loader = ZarrDataModule(**dict(saved.config), batch_size=2, num_workers=0, pin_memory=False)
    loader.setup("train")
    batch = next(iter(loader.val_dataloader()))
    assert batch["seq"].shape == (1, LENGTH) and bool(batch["content_mask"].all())  # the cropped row is all content
    provenance = resolve(tmp_path / "selected.zarr", SPECIES, "sequences").dataset().attrs[PROVENANCE_ATTR]
    assert provenance["selection"] == {
        "sequences": {"selected": 3, "of": 6, "reordered": True},
        "tracks": {"selected": 2, "of": 2, "reordered": False},
    }
    assert provenance["derived_from"]["species"] == SPECIES and provenance["derived_from"]["n_sequences"] == 6
    assert provenance["derived_from"]["sequences_sha256"] == before[0]["sha256"]
    assert provenance["source_provenance"]["sequence"]["policy"] == "configured"


def test_whole_view_without_a_split_choice_copies_everything(constructs: Path, tmp_path: Path) -> None:
    data = Data(constructs)
    saved = data.to_zarr(tmp_path / "copy.zarr")
    assert saved._split is None and saved.split_options == ("partition",)
    pd.testing.assert_frame_equal(saved.sequences, data.sequences)
    np.testing.assert_array_equal(saved.seq(), data.seq())
    np.testing.assert_array_equal(saved.target(), data.target())
    provenance = resolve(tmp_path / "copy.zarr", SPECIES, "sequences").dataset().attrs[PROVENANCE_ATTR]
    assert provenance["selection"]["sequences"] == {"selected": 6, "of": 6, "reordered": False}


def test_track_selection_persists_the_selected_columns_in_order(tmp_path: Path) -> None:
    store = _continuous_store(tmp_path / "signals.zarr", n_sequences=5, track_ids=("t0", "t1", "t2"))
    data = Data(store).select(tracks=["t2", "t0"], sequences=["human_3", "human_1"])
    saved = data.to_zarr(tmp_path / "narrow.zarr")
    source = Data(store)
    assert saved.tracks["track_id"].tolist() == ["t2", "t0"] and saved.sequences["id"].tolist() == [
        "human_3",
        "human_1",
    ]
    np.testing.assert_array_equal(saved.target(), source.target()[[3, 1]][:, :, [2, 0]])
    np.testing.assert_array_equal(saved.seq(), source.seq()[[3, 1]])
    assert saved.target_metadata["target"]["num_tracks"] == 2
    assert saved.sequences["chromosome"].tolist() == ["chr4", "chr2"]  # coordinates travel with their roles
    assert saved.split_options == ("chromosome",)


@pytest.mark.parametrize(
    "length,target_length,width,alignment,expected_coordinates",
    [
        (2048, 896, 128, "bin_grid", [2048, 512, 1408, 128]),
        (2048, 896, 128, "bp_centered", [2048, 576, 1472, 128]),
        (2114, 500, 500, "bp_centered", [2114, 807, 1307, 500]),
    ],
)
def test_track_reorder_export_reopen_preserves_coordinate_contract(
    tmp_path, length, target_length, width, alignment, expected_coordinates
):
    store = _continuous_store(
        tmp_path / "geometry.zarr",
        input_length=length,
        output_bins=target_length // width,
        n_sequences=3,
        track_ids=("a", "b", "c"),
    )
    group = zarr.open_group(store, mode="a")["human"]
    attrs = {
        "sequence_length": length,
        "target_length": target_length,
        "bin_size": width,
        "target_alignment": alignment,
        "target_mode": "central_window",
    }
    group["target"].attrs.update({**attrs, "celltype_names": ["a", "b", "c"]})
    values = np.arange(np.prod(group["target"].shape), dtype=np.float32).reshape(group["target"].shape)
    group["target"][:] = values
    selected = Data(store).select(tracks=["c", "a"], sequences=["human_2", "human_0"])
    destination = tmp_path / "reordered.zarr"
    saved = selected.to_zarr(destination)
    for data in (selected, saved, Data(destination)):
        np.testing.assert_array_equal(data.target(), values[[2, 0]][:, :, [2, 0]])
        assert data.tracks["track_id"].tolist() == ["c", "a"]
    exported = zarr.open_group(destination, mode="r")["human"]["target"]
    assert {key: exported.attrs[key] for key in attrs} == attrs
    assert exported.attrs["celltype_names"] == ["c", "a"]
    dataset = SingleSpecieDataset(
        destination, "train", "human", {"method": "chromosome", "train_chroms": ["chr1", "chr3"]}
    )
    torch.testing.assert_close(dataset[0]["target_coordinates"], torch.tensor(expected_coordinates))
    torch.testing.assert_close(dataset[0]["target"], torch.from_numpy(values[2][:, [2, 0]]))


def test_in_memory_data_persists_to_disk(tmp_path: Path) -> None:
    seq = np.array([[0, 1, 2, 3], [3, 2, 1, 0], [4, 4, 0, 1]], dtype=np.int8)
    target = np.arange(6, dtype=np.float32).reshape(3, 1, 2)
    data = Data.from_arrays(
        seq,
        target,
        tracks=pd.DataFrame({"track_id": ["a", "b"]}),
        sequences=pd.DataFrame({"id": ["s0", "s1", "s2"], "part": ["train", "val", "test"]}),
        species="synthetic",
        target_metadata={"target": {"kind": "continuous"}},
        sequence_roles={"part": "split"},
    )
    saved = data.split("part").select(sequences=["s2", "s0"]).to_zarr(tmp_path / "memory.zarr")
    reopened = Data(tmp_path / "memory.zarr")
    assert reopened.sequences["id"].tolist() == ["s2", "s0"] and reopened.split_options == ("part",)
    np.testing.assert_array_equal(reopened.seq(), seq[[2, 0]])
    np.testing.assert_array_equal(reopened.target(), target[[2, 0]])
    assert saved.config["split_config"] == {"method": "annotation", "column": "part"}


def test_categorical_target_rejects_narrowed_tracks_but_persists_row_selections(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "dna": ["".join(rng.choice(list("ACGT"), LENGTH)) for _ in range(6)],
            "grade": ["high", "low", "mid"] * 2,
            "partition": ["train", "train", "train", "val", "val", "test"],
        }
    )
    frame.to_csv(tmp_path / "labels.tsv", sep="\t", index=False)
    report = prepare_table_store(
        tmp_path / "labels.tsv",
        tmp_path / "labels.zarr",
        species=SPECIES,
        sequence_column="dna",
        sequence_length=LENGTH,
        target=CategoricalTarget("grade", ["high", "mid", "low"]),
        splitter=ColumnSplitter("partition"),
        duplicate_sequence_policy="reject",
    )
    data = Data(report.store_path)
    with pytest.raises(ValueError, match="categorical and its class_order describes all 3 one-hot columns"):
        data.select(tracks=["high", "low"]).to_zarr(tmp_path / "narrow.zarr")
    with pytest.raises(ValueError, match="narrowed or reordered tracks"):
        data.select(tracks=["low", "mid", "high"]).to_zarr(tmp_path / "reordered.zarr")
    assert not (tmp_path / "narrow.zarr").exists() and not (tmp_path / "reordered.zarr").exists()
    saved = data.select(tracks=["high", "mid", "low"]).isel(sequences=[1, 5]).to_zarr(tmp_path / "rows.zarr")
    assert list(saved.target_metadata["target"]["class_order"]) == ["high", "mid", "low"]
    assert saved.sequences["partition"].tolist() == ["train", "test"]  # rows 1 ("low") and 5 ("mid")
    np.testing.assert_array_equal(saved.target()[:, 0, :], [[0, 0, 1], [0, 1, 0]])


def test_unsupported_views_fail_before_anything_is_written(tmp_path: Path) -> None:
    store = _continuous_store(tmp_path / "two.zarr", n_sequences=3)
    make_store(tmp_path / "two.zarr", species="mouse", n_sequences=2, track_ids=("m0",), seed=1)
    with pytest.raises(ValueError, match=r"Data.to_zarr is per-species.*select one first"):
        Data(store).to_zarr(tmp_path / "multi.zarr")

    derived = _continuous_store(tmp_path / "derived.zarr", n_sequences=3)
    group = zarr.open_group(derived, mode="a")["human"]
    group.create_array("target__log", data=np.zeros((3, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match=r"derived target arrays \['target__log'\].*can carry only 'target'"):
        Data(derived).select(species="human").to_zarr(tmp_path / "from-derived.zarr")

    undeclared = make_store(tmp_path / "undeclared.zarr", species="human", n_sequences=3)
    with pytest.raises(ValueError, match="'target' kind of .* is undeclared"):
        Data(undeclared).to_zarr(tmp_path / "from-undeclared.zarr")

    with pytest.raises(ValueError, match="must be a local filesystem path"):
        Data(store).select(species="human").to_zarr("s3://bucket/view.zarr")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["derived.zarr", "two.zarr", "undeclared.zarr"]


def test_existing_destination_and_failed_writes_leave_the_destination_alone(
    constructs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = Data(constructs)
    (tmp_path / "taken.zarr").mkdir()
    with pytest.raises(FileExistsError, match="already exists; refusing to overwrite"):
        data.to_zarr(tmp_path / "taken.zarr")
    assert list((tmp_path / "taken.zarr").iterdir()) == []

    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(store_assembly, "write_species_dataset", explode)
    with pytest.raises(RuntimeError, match="disk full"):
        data.to_zarr(tmp_path / "failed.zarr")
    assert not (tmp_path / "failed.zarr").exists() and not list(tmp_path.glob(".failed.zarr.partial-*"))


def test_persisted_view_is_a_regular_store_for_the_table_datamodule_free_training_path(
    constructs: Path, tmp_path: Path
) -> None:
    """A persisted subset replays through the same config/loader path as any prepared store."""
    saved = (
        Data(constructs).split("partition").select(sequences=["r00", "r01", "r02", "r07"]).to_zarr(tmp_path / "v.zarr")
    )
    assert saved.config["split_config"] == {"method": "annotation", "column": "partition"}
    replayed = Data(tmp_path / "v.zarr").split("partition")
    assert replayed.sequences["partition"].tolist() == ["train", "train", "val", "val"]
    loader = ZarrDataModule(**dict(replayed.config), batch_size=4, num_workers=0, pin_memory=False)
    loader.setup("train")
    batch = next(iter(loader.train_dataloader()))
    assert batch["seq"].shape == (2, LENGTH) and batch["content_mask"].sum(dim=1).sort().values.tolist() == [7, 12]


def _shifted_store(path: Path) -> str:
    """A species whose stored rows carry a shift_pad=2 flank around an 8 bp model-input window."""
    from regrex.data.storage.annotations import split_info

    n, width, flank = 4, 12, 2
    sequences = pd.DataFrame(
        {
            "id": [f"w{i}" for i in range(n)],
            "split": ["train", "train", "val", "val"],
            "left_pad": [0, 1, 0, 2],
            "right_pad": [0, 0, 3, 0],
            "wide_left_pad": [0, 3, 0, 4],
            "wide_right_pad": [0, 0, 5, 0],
            "tgt_n_left_invalid": [0, 0, 0, 0],
            "tgt_n_right_invalid": [0, 0, 0, 0],
        }
    )
    store = make_store(
        path,
        species="human",
        input_length=width,
        output_bins=1,
        track_ids=("t0",),
        sequences=sequences,
        variables={"split": split_info("Hand-written split.")},
    )
    group = zarr.open_group(store, mode="a")["human"]
    group["seq"].attrs["shift_pad"] = flank
    group["target"].attrs["bin_size"] = 8
    group["target"].attrs["celltype_names"] = ["t0"]
    group["target"].attrs["custom_note"] = "kept only when every track is kept in order"
    publish_target_metadata(store, "human", {"target": {"kind": "continuous"}})
    return store


def _loader_batches(data: Data) -> dict[str, dict[str, torch.Tensor]]:
    loader = ZarrDataModule(**dict(data.config), batch_size=8, num_workers=0, pin_memory=False)
    loader.setup("train")
    out = {}
    for split in ("train", "val"):
        batch = next(iter(getattr(loader, f"{split}_dataloader")()))
        order = np.argsort(batch["index"].tolist())
        out[split] = {key: value[order] for key, value in batch.items() if isinstance(value, torch.Tensor)}
    return out


def test_shifted_window_geometry_survives_view_persistence(tmp_path: Path) -> None:
    source = Data(_shifted_store(tmp_path / "shifted.zarr")).split("split")
    assert source.input_length == 8 and source.seq().shape == (4, 8)
    view = source.isel(sequences=[3, 1, 2])  # reordered, mixed splits

    saved = view.to_zarr(tmp_path / "saved.zarr")
    reopened = Data(tmp_path / "saved.zarr").split("split")

    for persisted in (saved, reopened):
        assert persisted.input_length == 8 and persisted.seq().shape == (3, 8)
        np.testing.assert_array_equal(persisted.seq(), source.seq()[[3, 1, 2]])
        np.testing.assert_array_equal(persisted.target(), source.target()[[3, 1, 2]])
        pd.testing.assert_frame_equal(persisted.sequences, view.sequences.reset_index(drop=True))
        assert persisted.target_metadata == view.target_metadata
    group = zarr.open_group(str(tmp_path / "saved.zarr"), mode="r")["human"]
    assert group["seq"].attrs["shift_pad"] == 2 and group["seq"].shape == (3, 12)
    assert dict(group["target"].attrs) == {
        "bin_size": 8,
        "celltype_names": ["t0"],
        "custom_note": "kept only when every track is kept in order",
    }
    # Selecting every track in stored order is not a narrowing; a reordering or subset would be.
    assert source.select(tracks=["t0"]).to_zarr(tmp_path / "same-tracks.zarr").tracks["track_id"].tolist() == ["t0"]

    # The stored loader serves the same windows and masks for the same rows before and after.
    before, after = _loader_batches(source), _loader_batches(reopened)
    torch.testing.assert_close(after["train"]["seq"], before["train"]["seq"][[1]])  # saved row 1 is source row 1
    torch.testing.assert_close(after["train"]["content_mask"], before["train"]["content_mask"][[1]])
    # Saved val rows are positions 0 and 2 (source rows 3 and 2); source val rows are positions 2 and 3.
    torch.testing.assert_close(after["val"]["seq"], before["val"]["seq"][[1, 0]])
    torch.testing.assert_close(after["val"]["content_mask"], before["val"]["content_mask"][[1, 0]])
    expected_val_masks = torch.tensor(
        [[False] * 2 + [True] * 6, [True] * 5 + [False] * 3]
    )  # hand-specified from the pads
    torch.testing.assert_close(after["val"]["content_mask"], expected_val_masks)


def test_track_dependent_target_attrs_are_rejected_under_a_narrowed_selection(tmp_path: Path) -> None:
    store = _continuous_store(tmp_path / "attrs.zarr", n_sequences=3, track_ids=("a", "b"))
    group = zarr.open_group(store, mode="a")["human"]
    group["target"].attrs["celltype_names"] = ["a", "b"]
    group["target"].attrs["per_track_scale"] = [1.0, 2.0]
    with pytest.raises(ValueError, match=r"carries attrs \['per_track_scale'\] whose meaning under a narrowed"):
        Data(store).select(tracks=["b"]).to_zarr(tmp_path / "narrow.zarr")
    assert not (tmp_path / "narrow.zarr").exists()
    del group["target"].attrs["per_track_scale"]
    saved = Data(store).select(tracks=["b"]).to_zarr(tmp_path / "narrow.zarr")
    assert zarr.open_group(str(tmp_path / "narrow.zarr"), mode="r")["human"]["target"].attrs["celltype_names"] == ["b"]
    assert saved.tracks["track_id"].tolist() == ["b"]
