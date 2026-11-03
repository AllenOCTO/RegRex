"""Both consumers of configured preparation reproduce the hand-specified fixture values.

The datamodule's datasets and the exported store are each compared against
:mod:`tests.data.table_fixtures`, by stable row identity (source row / ID) and, for datasets, in the
splitter's order. Masks come from the real stored loader, not from recomputed geometry.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import regrex
from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.data.loading.sequence_regression import SequenceRegressionDataModule
from regrex.data.preparation.splitters import ColumnSplitter
from regrex.utils.sequence_encoding import seq_to_indices
from tests.data import table_fixtures as fx


@pytest.fixture
def table(tmp_path: Path) -> Path:
    fx.write_table(tmp_path / "constructs.tsv")
    return tmp_path / "constructs.tsv"


def datamodule(table: Path, splitter=None) -> SequenceRegressionDataModule:
    return SequenceRegressionDataModule(
        table, "dna", ["activity"], fx.INPUT_LENGTH, splitter or ColumnSplitter("partition"), species=fx.SPECIES, seed=5
    )


def expected_seq(rows: list[int]) -> torch.Tensor:
    return torch.as_tensor(np.stack([seq_to_indices(fx.STORED_SEQUENCES[i]) for i in rows]).astype(np.int64))


def items(dataset) -> list[dict]:
    return [dataset[i] for i in range(len(dataset))]


def test_datamodule_datasets_match_the_fixture(table: Path) -> None:
    dm = datamodule(table)
    dm.setup()
    expected_masks = torch.as_tensor(fx.masks())
    expected_targets = torch.tensor(fx.TARGETS, dtype=torch.float32)[:, None, None]
    for split, rows in fx.MEMBERSHIP.items():
        got = items(getattr(dm, f"{split}_dataset"))
        assert len(got) == len(rows)
        torch.testing.assert_close(torch.stack([item["seq"] for item in got]), expected_seq(rows))
        torch.testing.assert_close(torch.stack([item["content_mask"] for item in got]), expected_masks[rows])
        torch.testing.assert_close(torch.stack([item["target"] for item in got]), expected_targets[rows])
    assert dm.train_dataset.celltype_names == ["activity"]


def test_exported_store_matches_the_fixture(table: Path, tmp_path: Path) -> None:
    report = datamodule(table).to_store(
        tmp_path / "out.zarr", preparation="configured", duplicate_sequence_policy="allow", id_column="construct_id"
    )
    assert report.n_rows == 5 and report.n_source_rows == 8 and report.dropped_rows == fx.DROPPED
    assert report.padded_rows == 3 and report.cropped_rows == 1
    data = regrex.Data(report.store_path).split(report.split_column)
    frame = data.sequences
    assert frame["id"].tolist() == fx.IDS
    assert frame["source_row"].tolist() == fx.RETAINED_SOURCE_ROWS
    assert frame["partition"].tolist() == fx.SPLITS and frame["partition_source"].tolist() == fx.SPLIT_SOURCE
    assert list(zip(frame["left_pad"], frame["right_pad"], strict=True)) == fx.PADS
    assert frame["wide_left_pad"].tolist() == [p[0] for p in fx.PADS]
    assert (frame[["tgt_n_left_invalid", "tgt_n_right_invalid"]] == 0).all().all()
    assert data.seq(as_str=True) == fx.STORED_SEQUENCES
    np.testing.assert_allclose(data.target()[:, 0, 0], np.array(fx.TARGETS, dtype=np.float32))
    assert data.tracks["track_id"].tolist() == ["activity"]

    # The stored loader's masks, split by split, in stored order.
    loader = ZarrDataModule(**dict(data.config), batch_size=8, num_workers=0, pin_memory=False)
    loader.setup(None)  # train, val and test datasets
    for split, rows in fx.MEMBERSHIP.items():
        batch = next(iter(getattr(loader, f"{split}_dataloader")()))
        index = batch["index"].tolist()
        assert sorted(index) == rows  # train is shuffled; identity comes from the stored row
        order = np.argsort(index)
        torch.testing.assert_close(batch["content_mask"][order], torch.as_tensor(fx.masks())[rows])
        torch.testing.assert_close(batch["seq"][order], expected_seq(rows))
        assert bool(batch["target_mask"].all())


def test_custom_reordering_splitter_keeps_its_order_in_datasets_and_source_order_in_the_store(
    table: Path, tmp_path: Path
) -> None:
    dm = datamodule(table, fx.ReorderingSplitter())
    dm.setup()
    train = items(dm.train_dataset)
    expected = expected_seq([fx.RETAINED_SOURCE_ROWS.index(r) for r in fx.REORDERED_TRAIN_SOURCE_ROWS])
    torch.testing.assert_close(torch.stack([item["seq"] for item in train]), expected)
    assert [round(float(item["target"][0, 0]), 2) for item in train] == [-1.0, 1.5]
    assert dm.test_dataset is None and len(dm.val_dataset) == 1

    report = dm.to_store(tmp_path / "reordered.zarr", preparation="configured", duplicate_sequence_policy="allow")
    data = regrex.Data(report.store_path)
    assert data.sequences["source_row"].tolist() == fx.REORDERED_RETAINED_SOURCE_ROWS
    assert data.sequences["split"].tolist() == ["train", "val", "train"]
    assert data.seq(as_str=True) == fx.REORDERED_STORED_SEQUENCES
    assert report.dropped_rows == {"blank_sequence_or_target": 1, "unassigned_split": 4}


def test_prepared_ids_annotations_and_per_split_values_agree_with_the_store_under_a_custom_order(
    table: Path, tmp_path: Path
) -> None:
    """One prepared result, three readers: the datamodule's datasets (splitter order), the reopened
    store (source order) and the fixture's hand-specified values agree row for row, IDs and
    annotations included. Rows are matched through the stored ``source_row``; no loader API is used
    beyond the per-split datasets."""
    import dataclasses

    from regrex.data.preparation.table_preparation import AnnotationColumn, prepare_table
    from regrex.data.preparation.table_source import read_table

    dm = datamodule(table, fx.ReorderingSplitter())
    annotations = {"note": AnnotationColumn(description="User note")}
    report = dm.to_store(
        tmp_path / "reordered.zarr",
        preparation="configured",
        duplicate_sequence_policy="allow",
        id_column="construct_id",
        annotations=annotations,
    )
    dm.setup()
    specification = dataclasses.replace(dm._specification(), id_column="construct_id", annotations=annotations)
    prepared = prepare_table(read_table(table), specification, preparation="configured")
    data = regrex.Data(report.store_path).split(report.split_column)
    frame = data.sequences

    # Identity and annotations: prepared result == reopened store == fixture, in source order.
    retained = fx.REORDERED_RETAINED_SOURCE_ROWS
    assert frame["source_row"].tolist() == retained == prepared.source_rows.tolist()
    assert frame["id"].tolist() == prepared.ids.tolist() == [fx.ROWS[r][0] for r in retained]
    assert frame["note"].tolist() == prepared.annotations["note"].values.tolist() == [fx.ROWS[r][4] for r in retained]
    assert frame["split"].tolist() == prepared.splits.tolist() == ["train", "val", "train"]

    # Per split: dataset items keep the splitter's order; the store keeps source order.
    stored_seq = torch.as_tensor(data.seq()).to(torch.int64)
    stored_target = torch.as_tensor(data.target())
    fixture_masks = torch.as_tensor(fx.masks())
    expected_order = {"train": fx.REORDERED_TRAIN_SOURCE_ROWS, "val": [2]}
    for split, source_rows in expected_order.items():
        served = items(getattr(dm, f"{split}_dataset"))
        assert len(served) == len(source_rows)
        stored_rows = [retained.index(r) for r in source_rows]  # positions in the store, in dataset order
        fixture_rows = [fx.RETAINED_SOURCE_ROWS.index(r) for r in source_rows]
        seq = torch.stack([item["seq"] for item in served])
        torch.testing.assert_close(seq, stored_seq[stored_rows])
        torch.testing.assert_close(seq, expected_seq(fixture_rows))
        mask = torch.stack([item["content_mask"] for item in served])
        torch.testing.assert_close(mask, fixture_masks[fixture_rows])
        target = torch.stack([item["target"] for item in served])
        torch.testing.assert_close(target, stored_target[stored_rows])
        torch.testing.assert_close(target[:, 0, 0], torch.tensor([fx.TARGETS[i] for i in fixture_rows]))
        assert [frame["id"].iloc[i] for i in stored_rows] == [fx.ROWS[r][0] for r in source_rows]
    assert dm.test_dataset is None and "test" not in set(frame["split"])


def test_strict_rows_round_trip_exactly(tmp_path: Path) -> None:
    frame = fx.write_table(tmp_path / "strict.tsv", fx.STRICT_ROWS)
    dm = datamodule(tmp_path / "strict.tsv")
    report = dm.to_store(tmp_path / "strict.zarr", duplicate_sequence_policy="reject", id_column="construct_id")
    data = regrex.Data(report.store_path)
    assert data.seq(as_str=True) == frame["dna"].tolist()
    assert (data.sequences[["left_pad", "right_pad", "wide_left_pad", "wide_right_pad"]] == 0).all().all()
    assert data.sequences["partition"].tolist() == ["train", "val", "test"] and "partition_source" not in data.sequences
    dm.setup()
    torch.testing.assert_close(dm.val_dataset[0]["seq"], torch.as_tensor(seq_to_indices("GGGGCCCCNA").astype(np.int64)))
    assert bool(dm.val_dataset[0]["content_mask"].all())  # the biological N is content
    pd.testing.assert_frame_equal(
        data.sequences[["id", "source_row"]], pd.DataFrame({"id": ["c0", "c8", "c9"], "source_row": [0, 1, 2]})
    )


def test_setup_prepares_each_retained_row_once_and_builds_no_container(
    table: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The datasets are views of the prepared arrays: one crop/pad per retained row, no SequenceData."""
    import regrex.data.inputs.sequence_data as sequence_data
    import regrex.data.preparation.table_preparation as table_preparation

    calls = {"crop_pad": 0, "containers": 0}
    original = table_preparation.center_pad_or_crop

    def counting(*args, **kwargs):
        calls["crop_pad"] += 1
        return original(*args, **kwargs)

    def forbidden(self, *args, **kwargs):
        calls["containers"] += 1
        raise AssertionError("setup built a SequenceData container instead of serving prepared arrays")

    monkeypatch.setattr(table_preparation, "center_pad_or_crop", counting)
    monkeypatch.setattr(sequence_data.SequenceData, "__init__", forbidden)
    dm = datamodule(table)
    dm.setup()
    assert calls == {"crop_pad": len(fx.RETAINED_SOURCE_ROWS), "containers": 0}
    assert sum(len(getattr(dm, f"{s}_dataset")) for s in ("train", "val", "test")) == len(fx.RETAINED_SOURCE_ROWS)
