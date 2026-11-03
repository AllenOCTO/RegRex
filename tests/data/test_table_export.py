"""Strict and configured table export: datamodule ``to_store``, the standalone operation and their equivalence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import regrex
from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.data.loading.sequence_classification import SequenceClassificationDataModule
from regrex.data.loading.sequence_regression import SequenceRegressionDataModule
from regrex.data.preparation.mpra_preparation import prepare_mpra_store
from regrex.data.preparation.splitters import ColumnSplitter, KFoldSplitter
from regrex.data.preparation.table_export import SOURCE_ROW_VARIABLE, prepare_table_store
from regrex.data.preparation.table_preparation import ContinuousTargets
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import PROVENANCE_ATTR
from regrex.utils.sequence_encoding import N_INDEX
from tests.data.mpra_fixtures import write_lentimpra_table

SPECIES = "Homo_sapiens"
LENGTH = 12  # even; odd fill differences put the extra fill position on the right

MESSY_ROWS = [
    # source row, sequence as written, targets, split value, what the configured policy does with it
    ("ACGTACGTACGT", "1.0", "-2.5", "train"),  # 0: exact length, content everywhere
    ("ACG TACG", " 0.5", "0.25", "Train "),  # 1: whitespace removed -> 7 bp, padded 2 left / 3 right; split normalized
    ("ACGTNACGTACGTACG", "2.0", "1.0", "VAL"),  # 2: 16 bp cropped to [2, 14); the biological N stays content
    ("", "3.0", "1.0", "train"),  # 3: blank sequence -> dropped
    ("ACGTACGTAC", "", "1.0", "train"),  # 4: blank target -> dropped
    ("cgtacgtacgtta", "4.0", "2.0", "test"),  # 5: lowercase, 13 bp cropped to [0, 12)
    ("ACGTAC", "5.0", "3.0", "holdout"),  # 6: unknown split value -> left out, so it counts as neither padded nor kept
    ("GGGGCCCC", "6.0", "4.0", "val"),  # 7: 8 bp padded 2 / 2
    ("TTTT", "7.0", "5.0", "train"),  # 8: 4 bp padded 4 / 4
]
RETAINED = [0, 1, 2, 5, 7, 8]
EXPECTED_SPLITS = ["train", "train", "val", "test", "val", "train"]
EXPECTED_PADS = [(0, 0), (2, 3), (0, 0), (0, 0), (2, 2), (4, 4)]


def messy_table(path: Path) -> pd.DataFrame:
    frame = pd.DataFrame(MESSY_ROWS, columns=["seq", "a", "b", "partition"])
    frame.insert(0, "row_id", [f"r{i:02d}" for i in range(len(frame))])
    frame.to_csv(path, sep="\t", index=False)
    return frame


def regression_dm(path: Path, **overrides) -> SequenceRegressionDataModule:
    settings = {
        "table_path": path,
        "sequence_column": "seq",
        "target_columns": ["a", "b"],
        "input_length": LENGTH,
        "splitter": ColumnSplitter("partition"),
        "species": SPECIES,
        "seed": 3,
        "batch_size": 2,
        "drop_last": True,
    }
    return SequenceRegressionDataModule(**{**settings, **overrides})


def loader_items(dm: SequenceRegressionDataModule | SequenceClassificationDataModule) -> dict[str, list[dict]]:
    """Every item of each split's dataset, in dataset order (no loader, no shuffle, no drop_last)."""
    out: dict[str, list[dict]] = {}
    for split in ("train", "val", "test"):
        dataset = getattr(dm, f"{split}_dataset")
        out[split] = [] if dataset is None else [dataset[i] for i in range(len(dataset))]
    return out


def stored_masks(data: regrex.Data) -> torch.Tensor:
    """Content masks ``(N, L)`` from the stored padding geometry, as the loader derives them."""
    frame = data.sequences
    masks = torch.ones((len(frame), data.input_length), dtype=torch.bool)
    for i, (left, right) in enumerate(zip(frame["left_pad"], frame["right_pad"], strict=True)):
        masks[i, : int(left)] = False
        if int(right):
            masks[i, data.input_length - int(right) :] = False
    return masks


# --------------------------------------------------------------------------- #
# Configured export matches the datamodule
# --------------------------------------------------------------------------- #


def test_configured_export_stores_what_setup_serves(tmp_path: Path) -> None:
    table = messy_table(tmp_path / "messy.tsv")
    dm = regression_dm(tmp_path / "messy.tsv")
    report = dm.to_store(
        tmp_path / "messy.zarr", preparation="configured", duplicate_sequence_policy="allow", id_column="row_id"
    )
    dm.setup()
    served = loader_items(dm)
    data = regrex.Data(report.store_path).split(report.split_column)
    frame = data.sequences

    # Rows: the retained source rows in source order, each in exactly one canonical split.
    assert report.preparation == "configured" and report.n_source_rows == 9 and report.n_rows == 6
    assert report.dropped_rows == {"blank_sequence_or_target": 2, "unassigned_split": 1}
    assert report.padded_rows == 3 and report.cropped_rows == 2
    assert frame[SOURCE_ROW_VARIABLE].tolist() == RETAINED
    assert frame["id"].tolist() == [f"r{i:02d}" for i in RETAINED]
    assert frame["partition"].tolist() == EXPECTED_SPLITS
    assert frame["partition_source"].tolist() == table["partition"].iloc[RETAINED].tolist()
    assert report.split_counts == {"train": 3, "val": 2, "test": 1}

    # Sequence values, content masks and targets agree with the datamodule's datasets per split.
    seq = torch.as_tensor(data.seq())
    masks = stored_masks(data)
    target = torch.as_tensor(data.target())
    for split in ("train", "val", "test"):
        rows = [i for i, name in enumerate(EXPECTED_SPLITS) if name == split]
        items = served[split]
        assert len(items) == len(rows)
        torch.testing.assert_close(torch.stack([item["seq"] for item in items]), seq[rows])
        torch.testing.assert_close(torch.stack([item["content_mask"] for item in items]), masks[rows])
        torch.testing.assert_close(torch.stack([item["target"] for item in items]), target[rows])
    assert list(zip(frame["left_pad"], frame["right_pad"], strict=True)) == EXPECTED_PADS
    assert frame["wide_left_pad"].tolist() == frame["left_pad"].tolist()
    assert (frame["tgt_n_left_invalid"] == 0).all() and (frame["tgt_n_right_invalid"] == 0).all()

    # Biological N versus N fill: the same stored value, different masks.
    cropped = data.seq(as_str=True)[2]
    assert cropped == "GTNACGTACGTA" and bool(masks[2].all())  # the N is content
    padded = seq[5]
    assert bool((padded[:4] == N_INDEX).all()) and not bool(masks[5][:4].any())  # the fill is not
    assert data.seq(as_str=True)[5] == "NNNNTTTTNNNN"

    # Provenance records what the operation did, not the raw table.
    provenance = resolve(report.store_path, SPECIES, "sequences").dataset().attrs[PROVENANCE_ATTR]
    assert provenance["rows"] == {
        "source_rows": 9,
        "retained_rows": 6,
        "dropped": {"blank_sequence_or_target": 2, "unassigned_split": 1},
    }
    assert provenance["sequence"]["policy"] == "configured" and provenance["sequence"]["crop_pad"] == {
        "method": "center",
        "fill": "N",
        "padded_rows": 3,
        "cropped_rows": 2,
        "source_length_min": 4,
        "source_length_max": 16,
    }
    assert provenance["split"]["policy"] == "supplied_normalized" and provenance["split"]["column"] == "partition"
    assert provenance["ids"] == {"policy": "supplied", "column": "row_id"}
    assert provenance["duplicates"] == {"policy": "allow", "duplicate_rows": 0, "cross_split_sequences": 0}


def test_configured_store_feeds_the_stored_loader_with_real_masks(tmp_path: Path) -> None:
    messy_table(tmp_path / "messy.tsv")
    report = regression_dm(tmp_path / "messy.tsv").to_store(
        tmp_path / "messy.zarr", preparation="configured", duplicate_sequence_policy="allow"
    )
    data = regrex.Data(report.store_path).split("partition")
    datamodule = ZarrDataModule(**dict(data.config), batch_size=2, num_workers=0, pin_memory=False)
    datamodule.setup("train")
    batch = next(iter(datamodule.val_dataloader()))  # val rows are source rows 2 and 7, in order
    assert batch["seq"].shape == (2, LENGTH) and batch["target"].shape == (2, 1, 2)
    torch.testing.assert_close(batch["content_mask"], stored_masks(data)[[2, 4]])
    assert batch["target_mask"].shape == (2, 1) and bool(batch["target_mask"].all())


def test_generated_ids_name_the_original_source_rows(tmp_path: Path) -> None:
    messy_table(tmp_path / "messy.tsv")
    report = regression_dm(tmp_path / "messy.tsv").to_store(
        tmp_path / "messy.zarr", preparation="configured", duplicate_sequence_policy="allow"
    )
    data = regrex.Data(report.store_path)
    assert data.sequences["id"].tolist() == [f"{report.source_sha256[:12]}-{i}" for i in RETAINED]
    assert resolve(report.store_path, SPECIES, "sequences").dataset().attrs[PROVENANCE_ATTR]["ids"]["policy"] == (
        "generated_source_row"
    )


def test_export_is_independent_of_setup_batching_and_leaves_the_datamodule_unchanged(tmp_path: Path) -> None:
    messy_table(tmp_path / "messy.tsv")
    dm = regression_dm(tmp_path / "messy.tsv", batch_size=1, drop_last=False, num_workers=0)
    splitter = dm.splitter
    before = dm.to_store(tmp_path / "before.zarr", preparation="configured", duplicate_sequence_policy="allow")
    assert dm.train_dataset is None and dm.val_dataset is None and dm.test_dataset is None  # no setup happened
    dm.setup()
    after = dm.to_store(tmp_path / "after.zarr", preparation="configured", duplicate_sequence_policy="allow")
    assert dm.splitter is splitter and dm.batch_size == 1 and dm.drop_last is False
    assert len(dm.train_dataset) == 3  # setup's datasets are untouched by the export

    other = regression_dm(tmp_path / "messy.tsv", batch_size=4, drop_last=True, seed=11)
    standalone = other.to_store(tmp_path / "other.zarr", preparation="configured", duplicate_sequence_policy="allow")
    for report in (after, standalone):
        a, b = regrex.Data(before.store_path), regrex.Data(report.store_path)
        pd.testing.assert_frame_equal(a.sequences, b.sequences)
        np.testing.assert_array_equal(a.seq(), b.seq())
        np.testing.assert_array_equal(a.target(), b.target())


# --------------------------------------------------------------------------- #
# Strict export
# --------------------------------------------------------------------------- #


def strict_table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dna = ["".join(rng.choice(list("ACGT"), LENGTH)) for _ in range(6)]
    dna[2] = dna[2][:5] + "N" + dna[2][6:]  # a biological N is exact content
    return pd.DataFrame(
        {
            "peak_id": [f"p{i}" for i in range(6)],
            "dna": dna,
            "signal": np.round(rng.normal(0, 1, 6), 3),
            "partition": ["train", "train", "train", "val", "val", "test"],
        }
    )


def test_strict_and_configured_agree_on_an_already_prepared_table(tmp_path: Path) -> None:
    table = strict_table()
    table.to_csv(tmp_path / "peaks.tsv", sep="\t", index=False)
    dm = SequenceRegressionDataModule(
        tmp_path / "peaks.tsv", "dna", ["signal"], LENGTH, ColumnSplitter("partition"), species=SPECIES, seed=17
    )
    strict = dm.to_store(tmp_path / "strict.zarr", duplicate_sequence_policy="auto", id_column="peak_id")
    configured = dm.to_store(
        tmp_path / "configured.zarr", preparation="configured", duplicate_sequence_policy="auto", id_column="peak_id"
    )
    assert strict.preparation == "strict" and configured.preparation == "configured"
    a, b = regrex.Data(strict.store_path), regrex.Data(configured.store_path)
    np.testing.assert_array_equal(a.seq(), b.seq())
    assert a.seq(as_str=True) == table["dna"].tolist()
    pd.testing.assert_frame_equal(a.sequences, b.sequences)
    assert (a.sequences[["left_pad", "right_pad", "wide_left_pad", "wide_right_pad"]] == 0).all().all()
    assert bool(stored_masks(a).all())
    assert a.sequences["partition"].tolist() == table["partition"].tolist() and "partition_source" not in a.sequences
    provenance = resolve(strict.store_path, SPECIES, "sequences").dataset().attrs[PROVENANCE_ATTR]
    assert provenance["sequence"] == {"policy": "as_supplied", "length": LENGTH}
    assert provenance["rows"] == {"source_rows": 6, "retained_rows": 6, "dropped": {}}
    assert provenance["split"]["policy"] == "supplied"


@pytest.mark.parametrize(
    ("column", "value", "match"),
    [
        ("dna", "ACGTACGTAC", r"is 10 bp, not the declared sequence length 12"),
        ("dna", "acgtacgtacgt", r"has character\(s\) \['a', 'c', 'g', 't'\]"),
        ("dna", "ACGT ACGTACGT", r"has character\(s\) \[' '\]"),
        ("dna", "", r"is empty; sequences must be uppercase"),
        ("signal", "", r"is not a finite float32 target"),
        ("partition", "Train", r"'Train' is not exactly one of \['train', 'val', 'test'\]"),
        ("partition", "unassigned", r"'unassigned' is not exactly one of"),
    ],
)
def test_strict_export_rejects_what_configured_would_change(
    tmp_path: Path, column: str, value: str, match: str
) -> None:
    table = strict_table()
    table.loc[1, column] = value
    table.to_csv(tmp_path / "peaks.tsv", sep="\t", index=False)
    dm = SequenceRegressionDataModule(
        tmp_path / "peaks.tsv", "dna", ["signal"], LENGTH, ColumnSplitter("partition"), species=SPECIES
    )
    with pytest.raises(ValueError, match=rf"row 1 \(line 3\) column '{column}'.*{match}"):
        dm.to_store(tmp_path / "strict.zarr", duplicate_sequence_policy="auto")
    assert not (tmp_path / "strict.zarr").exists() and not list(tmp_path.glob(".strict.zarr.partial-*"))
    # The same table is fine under the configured policy (the row is cleaned, cropped, padded or dropped).
    report = dm.to_store(tmp_path / "configured.zarr", preparation="configured", duplicate_sequence_policy="auto")
    assert report.n_rows in (5, 6)


def test_strict_export_rejects_labels_the_loader_would_trim(tmp_path: Path) -> None:
    table = strict_table().rename(columns={"signal": "grade"})
    table["grade"] = ["high", "low", "high", "low", "high", "low"]
    table.loc[4, "grade"] = " high"
    table.to_csv(tmp_path / "labels.tsv", sep="\t", index=False)
    dm = SequenceClassificationDataModule(
        tmp_path / "labels.tsv", "dna", "grade", LENGTH, ColumnSplitter("partition"), species=SPECIES
    )
    with pytest.raises(ValueError, match=r"row 4 \(line 6\) column 'grade' = ' high' has surrounding whitespace"):
        dm.to_store(tmp_path / "strict.zarr", duplicate_sequence_policy="reject")
    report = dm.to_store(tmp_path / "configured.zarr", preparation="configured", duplicate_sequence_policy="reject")
    assert report.track_ids == ("high", "low")  # trimmed, so no third class


def test_unknown_preparation_is_rejected_by_name(tmp_path: Path) -> None:
    strict_table().to_csv(tmp_path / "peaks.tsv", sep="\t", index=False)
    dm = SequenceRegressionDataModule(
        tmp_path / "peaks.tsv", "dna", ["signal"], LENGTH, ColumnSplitter("partition"), species=SPECIES
    )
    with pytest.raises(ValueError, match=r"preparation must be one of \['strict', 'configured'\]; got 'lenient'"):
        dm.to_store(tmp_path / "x.zarr", preparation="lenient", duplicate_sequence_policy="auto")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Standalone operation and classification
# --------------------------------------------------------------------------- #


def test_datamodule_and_standalone_export_write_the_same_dataset(tmp_path: Path) -> None:
    messy_table(tmp_path / "messy.tsv")
    via_dm = regression_dm(tmp_path / "messy.tsv").to_store(
        tmp_path / "dm.zarr", preparation="configured", duplicate_sequence_policy="allow", id_column="row_id"
    )
    standalone = prepare_table_store(
        tmp_path / "messy.tsv",
        tmp_path / "standalone.zarr",
        species=SPECIES,
        sequence_column="seq",
        sequence_length=LENGTH,
        target=ContinuousTargets(["a", "b"]),
        splitter=ColumnSplitter("partition"),
        seed=3,
        preparation="configured",
        duplicate_sequence_policy="allow",
        id_column="row_id",
    )
    a, b = regrex.Data(via_dm.store_path), regrex.Data(standalone.store_path)
    pd.testing.assert_frame_equal(a.sequences, b.sequences)
    pd.testing.assert_frame_equal(a.tracks, b.tracks)
    np.testing.assert_array_equal(a.seq(), b.seq())
    np.testing.assert_array_equal(a.target(), b.target())
    assert a.target_metadata == b.target_metadata
    assert via_dm.split_counts == standalone.split_counts and via_dm.dropped_rows == standalone.dropped_rows


def test_classification_export_keeps_class_order_and_the_seeded_stratified_split(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    n = 15
    classes = ("mid", "low", "high")  # not alphabetical
    frame = pd.DataFrame(
        {
            "enhancer": ["".join(rng.choice(list("ACGT"), rng.integers(8, 17))) for _ in range(n)],  # mixed lengths
            "activity_class": [classes[i % 3] for i in range(n)],
        }
    )
    frame.loc[4, "activity_class"] = " low "  # trimmed by the configured policy
    frame.to_csv(tmp_path / "enhancers.tsv", sep="\t", index=False)
    for class_names, expected in ((list(classes), classes), (None, ("high", "low", "mid"))):
        dm = SequenceClassificationDataModule(
            tmp_path / "enhancers.tsv",
            "enhancer",
            "activity_class",
            LENGTH,
            KFoldSplitter(n_splits=5, fold=2),
            class_names=class_names,
            species=SPECIES,
            seed=17,
        )
        out = tmp_path / f"{'supplied' if class_names else 'sorted'}.zarr"
        report = dm.to_store(out, preparation="configured", duplicate_sequence_policy="reject", split_name="fold2")
        dm.setup()
        served = loader_items(dm)
        data = regrex.Data(report.store_path).split("fold2")
        assert report.track_ids == expected and data.tracks["track_id"].tolist() == list(expected)
        assert list(data.target_metadata["target"]["class_order"]) == list(expected)
        splits = data.sequences["fold2"].tolist()
        target = torch.as_tensor(data.target())
        seq = torch.as_tensor(data.seq())
        for split in ("train", "val", "test"):
            rows = [i for i, name in enumerate(splits) if name == split]
            items = served[split]
            assert len(items) == len(rows)
            if not rows:
                continue  # K-fold generates no test split
            torch.testing.assert_close(torch.stack([item["seq"] for item in items]), seq[rows])
            torch.testing.assert_close(torch.stack([item["target"] for item in items]), target[rows])
        assert splits.count("train") == 12 and splits.count("val") == 3
        assert data.sequences[SOURCE_ROW_VARIABLE].tolist() == list(range(n))
        provenance = resolve(report.store_path, SPECIES, "sequences").dataset().attrs[PROVENANCE_ATTR]
        assert provenance["split"]["policy"] == "generated" and provenance["split"]["seed"] == 17


def test_duplicates_are_judged_on_the_final_cropped_sequences(tmp_path: Path) -> None:
    core = "ACGTACGTACGT"
    frame = pd.DataFrame(
        {
            "dna": ["AA" + core + "AA", "CC" + core + "CC", "GGGGGGGGGGGG"],  # the first two crop to the same 12 bp
            "signal": [1.0, 2.0, 3.0],
            "partition": ["train", "val", "train"],
        }
    )
    frame.to_csv(tmp_path / "dup.tsv", sep="\t", index=False)
    dm = SequenceRegressionDataModule(
        tmp_path / "dup.tsv", "dna", ["signal"], LENGTH, ColumnSplitter("partition"), species=SPECIES
    )
    with pytest.raises(ValueError, match="duplicate"):
        dm.to_store(tmp_path / "reject.zarr", preparation="configured", duplicate_sequence_policy="reject")
    assert not (tmp_path / "reject.zarr").exists()
    report = dm.to_store(tmp_path / "allow.zarr", preparation="configured", duplicate_sequence_policy="allow")
    assert report.duplicate_sequence_rows == 2 and report.cross_split_sequences == 1
    assert regrex.Data(report.store_path).seq(as_str=True)[:2] == [core, core]


def test_appended_sequence_is_content_and_only_the_fill_is_not(tmp_path: Path) -> None:
    promoter = "ACGTACGT"
    frame = pd.DataFrame(
        {"dna": ["GGGG" + promoter, "TTTTT" + promoter], "signal": [1.0, 2.0], "partition": ["train", "val"]}
    )
    frame.to_csv(tmp_path / "constructs.tsv", sep="\t", index=False)
    report = prepare_table_store(
        tmp_path / "constructs.tsv",
        tmp_path / "constructs.zarr",
        species=SPECIES,
        sequence_column="dna",
        sequence_length=16,
        target=ContinuousTargets(["signal"]),
        splitter=ColumnSplitter("partition"),
        preparation="configured",
        duplicate_sequence_policy="allow",
    )
    data = regrex.Data(report.store_path)
    assert data.seq(as_str=True) == ["NNGGGGACGTACGTNN", "NTTTTTACGTACGTNN"]  # odd difference: extra fill on the right
    masks = stored_masks(data)
    assert masks[0].tolist() == [False] * 2 + [True] * 12 + [False] * 2
    assert masks[1].tolist() == [False] + [True] * 13 + [False] * 2
    assert data.sequences[["left_pad", "right_pad"]].to_numpy().tolist() == [[2, 2], [1, 2]]


def test_mpra_recipe_defaults_to_strict_and_can_prepare_configured(tmp_path: Path) -> None:
    table = write_lentimpra_table(tmp_path / "mpra.csv", n_train=4, n_val=2, n_test=2)
    table.loc[0, "seq"] = table.loc[0, "seq"][:200]  # one short construct
    table.to_csv(tmp_path / "mpra.csv", index=False)
    with pytest.raises(ValueError, match=r"is 200 bp, not the declared sequence length 281"):
        prepare_mpra_store(tmp_path / "mpra.csv", tmp_path / "strict.zarr", species=SPECIES)
    report = prepare_mpra_store(
        tmp_path / "mpra.csv", tmp_path / "configured.zarr", species=SPECIES, preparation="configured"
    )
    data = regrex.Data(report.store_path)
    assert report.padded_rows == 1 and data.sequences.loc[0, ["left_pad", "right_pad"]].tolist() == [40, 41]
    provenance = resolve(report.store_path, SPECIES, "sequences").dataset().attrs[PROVENANCE_ATTR]
    assert provenance["recipe"]["construct"] == {"policy": "configured", "length": 281}
    assert data.sequences["fold"].tolist() == table["fold"].tolist()
