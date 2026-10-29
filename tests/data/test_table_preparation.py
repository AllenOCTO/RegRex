"""Tests for the shared supervised-table preparation: reading, target conversion and stored output."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import regrex
from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.data.preparation.splitters import ColumnSplitter, KFoldSplitter, RandomSplitter
from regrex.data.preparation.table_export import SOURCE_ROW_VARIABLE, prepare_table_store
from regrex.data.preparation.table_preparation import AnnotationColumn, CategoricalTarget, ContinuousTargets
from regrex.data.preparation.table_source import read_table
from regrex.data.preparation.target_conversion import categorical_labels, continuous_targets
from regrex.data.storage import store_assembly
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import PROVENANCE_ATTR
from regrex.data.targets.encoding import one_hot_targets

SPECIES = "Homo_sapiens"
LENGTH = 24
CLASSES = ("high", "low", "mid")  # deliberately not alphabetical


def _sequences(n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    out: list[str] = []
    while len(out) < n:
        candidate = "".join(rng.choice(list("ACGT"), LENGTH))
        if candidate not in out:
            out.append(candidate)
    return out


def peak_table(n: int = 12, seed: int = 0) -> pd.DataFrame:
    """Prepared peak sequences with two continuous targets in non-alphabetical column order and coordinates."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "peak_id": [f"peak_{i:03d}" for i in range(n)],
            "chromosome": ["chr1" if i % 2 else "chr2" for i in range(n)],
            "start": [1000 * i for i in range(n)],
            "end": [1000 * i + LENGTH for i in range(n)],
            "dna": _sequences(n, seed),
            "signal_b": np.round(rng.normal(0, 1, n), 3),
            "signal_a": np.round(rng.normal(5, 2, n), 3),
            "partition": ["train"] * (n - 4) + ["val"] * 2 + ["test"] * 2,
        }
    )


def label_table(per_class: int = 4, seed: int = 1) -> pd.DataFrame:
    n = per_class * len(CLASSES)
    labels = [CLASSES[i % len(CLASSES)] for i in range(n)]
    return pd.DataFrame({"enhancer": _sequences(n, seed), "strength": labels})


def _write(path: Path, frame: pd.DataFrame, **kwargs) -> Path:
    frame.to_csv(path, index=False, **kwargs)
    return path


# --------------------------------------------------------------------------- #
# read_table
# --------------------------------------------------------------------------- #


def test_read_table_keeps_text_and_fingerprints_the_parsed_bytes(tmp_path: Path) -> None:
    path = tmp_path / "t.tsv"
    path.write_text('id\tseq\tnote\n007\tACGT\t"multi\nline, with comma"\n010\tTTTT\tback\\slash\n')
    source = read_table(path)
    assert source.delimiter == "\t"
    assert source.sha256 == hashlib.sha256(path.read_bytes()).hexdigest() and source.n_bytes == path.stat().st_size
    assert source.frame["id"].tolist() == ["007", "010"]  # leading zeros survive
    assert source.frame["note"].tolist() == ["multi\nline, with comma", "back\\slash"]
    assert source.lines.tolist() == [2, 4]  # the second record starts after the two-line first record
    assert source.row(1) == "row 1 (line 4)"


def test_read_table_explicit_delimiter_and_literal_na_text(tmp_path: Path) -> None:
    path = tmp_path / "t.txt"
    path.write_text("seq;label\nACGT;NA\nTTTT;None\n")
    source = read_table(path, delimiter=";")
    assert source.frame["label"].tolist() == ["NA", "None"]


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("seq,y\nAC\x00GT,1\n", r"row 0 \(line 2\) column 'seq' contains a NUL byte"),
        ("seq,y\x00z\nACGT,1\n", r"the header column 'y\\x00z' contains a NUL byte"),
        ("seq,y,seq\nACGT,1,2\n", r"header repeats column name\(s\) \['seq'\]"),
        ("seq,y\n", r"no data rows"),
        ("\n\n", r"first line must be a header"),
    ],
)
def test_read_table_rejects_malformed_tables(tmp_path: Path, text: str, match: str) -> None:
    path = tmp_path / "t.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        read_table(path)


def test_read_table_rejects_non_utf8(tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    path.write_bytes(b"seq,y\nACGT,\xff\n")
    with pytest.raises(ValueError, match="not UTF-8"):
        read_table(path)


# --------------------------------------------------------------------------- #
# Target conversion
# --------------------------------------------------------------------------- #


def test_continuous_targets_keep_column_order_and_signed_values() -> None:
    frame = pd.DataFrame({"b": ["-1.5", " 0 ", "2.25"], "a": ["3", "4e-3", "-0"]})
    values = continuous_targets(frame, ["b", "a"], label="t")
    assert values.dtype == np.float32 and values.shape == (3, 2)
    torch.testing.assert_close(torch.from_numpy(values), torch.tensor([[-1.5, 3.0], [0.0, 0.004], [2.25, -0.0]]))


@pytest.mark.parametrize("bad", ["", "high", "nan", "inf", "-inf", "1e39"])
def test_continuous_targets_reject_each_non_finite_form(bad: str) -> None:
    frame = pd.DataFrame({"y": ["1.0", bad, "2.0"]})
    with pytest.raises(ValueError, match=rf"row 1 column 'y' = {bad!r} is not a finite float32 target"):
        continuous_targets(frame, ["y"], label="t")


def test_categorical_labels_keep_supplied_order_and_discover_sorted_order() -> None:
    frame = pd.DataFrame({"c": ["mid", "high", "low", "high"]})
    indices, order = categorical_labels(frame, "c", CLASSES, label="t")
    assert order == list(CLASSES) and indices.tolist() == [2, 0, 1, 0]
    indices, order = categorical_labels(frame, "c", None, label="t")
    assert order == ["high", "low", "mid"] and indices.tolist() == [2, 0, 1, 0]
    with pytest.raises(ValueError, match=r"row 2 column 'c' = 'low' is not in class_names \['high', 'mid'\]"):
        categorical_labels(frame, "c", ["high", "mid"], label="t")


def test_one_hot_targets_layout() -> None:
    targets = one_hot_targets(np.array([2, 0]), 3)
    assert targets.shape == (2, 1, 3) and targets.dtype == np.float32
    assert targets[:, 0, :].tolist() == [[0, 0, 1], [1, 0, 0]]
    with pytest.raises(ValueError, match=r"labels must be in \[0, 3\)"):
        one_hot_targets(np.array([3]), 3)


# --------------------------------------------------------------------------- #
# Stored preparation: peaks
# --------------------------------------------------------------------------- #


def _prepare_peaks(tmp_path: Path, **overrides):
    table = _write(tmp_path / "peaks.csv", peak_table())
    settings = {
        "species": SPECIES,
        "sequence_column": "dna",
        "sequence_length": LENGTH,
        "target": ContinuousTargets(["signal_b", "signal_a"]),
        "splitter": ColumnSplitter("partition", strict=True),
        "duplicate_sequence_policy": "auto",
        "id_column": "peak_id",
        "annotations": {
            "chromosome": AnnotationColumn(),
            "start": AnnotationColumn("int"),
            "end": AnnotationColumn("int"),
        },
    }
    return pd.read_csv(table), prepare_table_store(table, tmp_path / "peaks.zarr", **{**settings, **overrides})


def test_peak_regression_store_keeps_ids_order_targets_and_coordinates(tmp_path: Path) -> None:
    table, report = _prepare_peaks(tmp_path)
    data = regrex.Data(report.store_path)

    assert report.track_ids == ("signal_b", "signal_a") and report.split_column == "partition"
    assert report.split_counts == {"train": 8, "val": 2, "test": 2}
    assert data.tracks["track_id"].tolist() == ["signal_b", "signal_a"]
    assert data.target_metadata == {"target": {"kind": "continuous", "output_bins": 1, "num_tracks": 2}}
    assert data.sequences["id"].tolist() == table["peak_id"].tolist()
    assert data.sequences["partition"].tolist() == table["partition"].tolist()
    assert data.sequences["start"].tolist() == table["start"].tolist()
    assert data.sequences["chromosome"].tolist() == table["chromosome"].tolist()
    assert data.split_options == ("chromosome", "partition")  # coordinates also allow a chromosome split
    sequences = data.seq(as_str=True)
    assert sequences == table["dna"].tolist()
    assert sequences[5][:3] == table["dna"].iloc[5][:3] and sequences[5][-1] == table["dna"].iloc[5][-1]
    target = torch.as_tensor(data.target())
    assert target.shape == (len(table), 1, 2)
    torch.testing.assert_close(target[:, 0, 0], torch.tensor(table["signal_b"].to_numpy(), dtype=torch.float32))
    torch.testing.assert_close(target[:, 0, 1], torch.tensor(table["signal_a"].to_numpy(), dtype=torch.float32))
    provenance = resolve(report.store_path, SPECIES, "sequences").dataset().attrs[PROVENANCE_ATTR]
    assert "recipe" not in provenance and provenance["target"] == {
        "kind": "continuous",
        "columns": ["signal_b", "signal_a"],
    }
    assert provenance["ids"] == {"policy": "supplied", "column": "peak_id"}


def test_peak_store_feeds_the_stored_loader_with_full_masks(tmp_path: Path) -> None:
    _, report = _prepare_peaks(tmp_path)
    config = dict(regrex.Data(report.store_path).split("partition").config)
    datamodule = ZarrDataModule(**config, batch_size=2, num_workers=0, pin_memory=False)
    datamodule.setup("train")
    batch = next(iter(datamodule.val_dataloader()))
    assert batch["seq"].shape == (2, LENGTH) and batch["target"].shape == (2, 1, 2)
    assert (
        bool(batch["content_mask"].all()) and batch["target_mask"].shape == (2, 1) and bool(batch["target_mask"].all())
    )


def test_requested_coordinates_must_be_integers(tmp_path: Path) -> None:
    frame = peak_table()
    frame.loc[3, "start"] = "1000.5"
    _write(tmp_path / "peaks.csv", frame)
    with pytest.raises(ValueError, match=r"row 3 \(line 5\) column 'start' = '1000.5' is not an integer"):
        prepare_table_store(
            tmp_path / "peaks.csv",
            tmp_path / "bad.zarr",
            species=SPECIES,
            sequence_column="dna",
            sequence_length=LENGTH,
            target=ContinuousTargets(["signal_b"]),
            splitter=ColumnSplitter("partition", strict=True),
            duplicate_sequence_policy="reject",
            annotations={"start": AnnotationColumn("int")},
        )


def test_duplicate_policy_reject_fails_on_equal_sequences(tmp_path: Path) -> None:
    frame = peak_table()
    frame.loc[1, "dna"] = frame.loc[0, "dna"]
    _write(tmp_path / "peaks.csv", frame)
    with pytest.raises(Exception, match="duplicate stored sequence"):
        prepare_table_store(
            tmp_path / "peaks.csv",
            tmp_path / "bad.zarr",
            species=SPECIES,
            sequence_column="dna",
            sequence_length=LENGTH,
            target=ContinuousTargets(["signal_b"]),
            splitter=ColumnSplitter("partition", strict=True),
            duplicate_sequence_policy="reject",
        )
    assert not (tmp_path / "bad.zarr").exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]


# --------------------------------------------------------------------------- #
# Stored preparation: categorical
# --------------------------------------------------------------------------- #


def _prepare_labels(tmp_path: Path, splitter, **overrides):
    table = _write(tmp_path / "labels.csv", label_table())
    settings = {
        "species": SPECIES,
        "sequence_column": "enhancer",
        "sequence_length": LENGTH,
        "target": CategoricalTarget("strength", CLASSES),
        "splitter": splitter,
        "duplicate_sequence_policy": "reject",
        "seed": 7,
    }
    return pd.read_csv(table), prepare_table_store(table, tmp_path / "labels.zarr", **{**settings, **overrides})


def test_categorical_store_keeps_supplied_class_order(tmp_path: Path) -> None:
    table, report = _prepare_labels(tmp_path, KFoldSplitter(n_splits=4, fold=1))
    data = regrex.Data(report.store_path)

    assert report.track_ids == CLASSES and data.tracks["track_id"].tolist() == list(CLASSES)
    assert data.target_metadata == {
        "target": {"kind": "categorical", "class_order": CLASSES, "output_bins": 1, "num_tracks": 3}
    }
    target = torch.as_tensor(data.target())
    assert target.shape == (len(table), 1, 3)
    expected = torch.tensor([[float(c == label) for c in CLASSES] for label in table["strength"]])
    torch.testing.assert_close(target[:, 0, :], expected)
    assert data.sequences["id"].tolist() == [f"{report.source_sha256[:12]}-{i:02d}" for i in range(len(table))]
    assert data.sequences[SOURCE_ROW_VARIABLE].tolist() == list(range(len(table)))


def test_generated_stratified_split_is_recorded_repeatable_and_complete(tmp_path: Path) -> None:
    table, report = _prepare_labels(tmp_path, KFoldSplitter(n_splits=4, fold=1))
    splits = regrex.Data(report.store_path).sequences["split"]
    assert report.split_counts == {"train": 9, "val": 3, "test": 0}
    assert sorted(set(splits)) == ["train", "val"]
    val_labels = table["strength"][splits == "val"]
    assert sorted(val_labels) == sorted(CLASSES)  # stratified: one of each class in the held-out fold
    provenance = resolve(report.store_path, SPECIES, "sequences").dataset().attrs[PROVENANCE_ATTR]
    assert provenance["split"] == {
        "column": "split",
        "policy": "generated",
        "seed": 7,
        "strategy": "KFoldSplitter",
        "parameters": {"n_splits": 4, "fold": 1},
        "describe": "kfold fold=1/4",
    }
    assert provenance["target"]["class_order_policy"] == "supplied"

    again = prepare_table_store(
        tmp_path / "labels.csv",
        tmp_path / "again.zarr",
        species=SPECIES,
        sequence_column="enhancer",
        sequence_length=LENGTH,
        target=CategoricalTarget("strength", CLASSES),
        splitter=KFoldSplitter(n_splits=4, fold=1),
        duplicate_sequence_policy="reject",
        seed=7,
    )
    assert regrex.Data(again.store_path).sequences["split"].tolist() == splits.tolist()


def test_random_split_covers_every_row_once(tmp_path: Path) -> None:
    _, report = _prepare_labels(tmp_path, RandomSplitter(val_fraction=0.25, n_splits=2, fold=1), split_name="draw")
    splits = regrex.Data(report.store_path).sequences["draw"]
    assert report.split_column == "draw" and (splits == "val").sum() == 3 and (splits == "train").sum() == 9


def test_sorted_discovery_recipe_records_the_resolved_order(tmp_path: Path) -> None:
    _, report = _prepare_labels(tmp_path, KFoldSplitter(n_splits=4), target=CategoricalTarget("strength"))
    assert report.track_ids == ("high", "low", "mid")
    provenance = resolve(report.store_path, SPECIES, "sequences").dataset().attrs[PROVENANCE_ATTR]
    assert provenance["target"]["class_order"] == ["high", "low", "mid"]
    assert provenance["target"]["class_order_policy"] == "sorted_labels"


def test_unknown_label_and_small_class_fail(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"row \d+ \(line \d+\) column 'strength' = 'mid' is not in class_names"):
        _prepare_labels(tmp_path, KFoldSplitter(n_splits=2), target=CategoricalTarget("strength", ["high", "low"]))
    with pytest.raises(ValueError, match="stratified K-fold needs at least n_splits samples per class"):
        _prepare_labels(tmp_path, KFoldSplitter(n_splits=5))
    assert not (tmp_path / "labels.zarr").exists()


# --------------------------------------------------------------------------- #
# Split and publication guards
# --------------------------------------------------------------------------- #


def test_strict_split_values_must_be_canonical_and_a_tolerant_splitter_is_accepted(tmp_path: Path) -> None:
    """Strict export validates the supplied values themselves; the splitter object is never replaced."""
    table, report = _prepare_peaks(tmp_path, splitter=ColumnSplitter("partition"))  # tolerant, canonical values
    assert report.split_counts == {"train": 8, "val": 2, "test": 2}
    provenance = resolve(report.store_path, SPECIES, "sequences").dataset().attrs[PROVENANCE_ATTR]
    assert provenance["split"]["policy"] == "supplied" and provenance["split"]["parameters"]["strict"] is False
    assert regrex.Data(report.store_path).sequences["partition"].tolist() == table["partition"].tolist()

    def attempt(frame: pd.DataFrame, splitter: ColumnSplitter) -> None:
        _write(tmp_path / "bad.csv", frame)
        prepare_table_store(
            tmp_path / "bad.csv",
            tmp_path / "bad.zarr",
            species=SPECIES,
            sequence_column="dna",
            sequence_length=LENGTH,
            target=ContinuousTargets(["signal_a"]),
            splitter=splitter,
            duplicate_sequence_policy="reject",
        )

    frame = peak_table()
    frame.loc[0, "partition"] = "unassigned"
    with pytest.raises(ValueError, match=r"row 0 \(line 2\) column 'partition' = 'unassigned' is not exactly one of"):
        attempt(frame, ColumnSplitter("partition", strict=True))
    frame.loc[0, "partition"] = " Train"  # the tolerant splitter would normalize it; strict export refuses
    with pytest.raises(ValueError, match=r"' Train' is not exactly one of .* use preparation='configured'"):
        attempt(frame, ColumnSplitter("partition"))
    with pytest.raises(ValueError, match=r"must use the values \['train', 'val', 'test'\]; the splitter maps"):
        attempt(peak_table(), ColumnSplitter("partition", split_labels=("tr", "va", "te")))
    assert not (tmp_path / "bad.zarr").exists()


def test_annotation_names_cannot_shadow_written_variables(tmp_path: Path) -> None:
    frame = peak_table().rename(columns={"start": "source_row"})
    _write(tmp_path / "peaks.csv", frame)
    with pytest.raises(ValueError, match=r"annotation column\(s\) \['source_row'\] use names the preparation writes"):
        prepare_table_store(
            tmp_path / "peaks.csv",
            tmp_path / "bad.zarr",
            species=SPECIES,
            sequence_column="dna",
            sequence_length=LENGTH,
            target=ContinuousTargets(["signal_a"]),
            splitter=ColumnSplitter("partition", strict=True),
            duplicate_sequence_policy="reject",
            annotations={"source_row": AnnotationColumn("int", "x")},
        )


def test_existing_output_and_failed_stage_leave_nothing_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, report = _prepare_peaks(tmp_path)
    before = regrex.Data(report.store_path).sequences["id"].tolist()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _prepare_peaks(tmp_path)
    assert regrex.Data(report.store_path).sequences["id"].tolist() == before

    def fail(*_a: object, **_k: object) -> None:
        raise RuntimeError("simulated failure after annotations")

    monkeypatch.setattr(store_assembly, "publish_target_metadata", fail)
    with pytest.raises(RuntimeError, match="simulated failure"):
        _prepare_labels(tmp_path, KFoldSplitter(n_splits=4))
    assert not (tmp_path / "labels.zarr").exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]
