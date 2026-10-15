"""Boundary regressions for table preparation: exclusion order, schema collisions, the reader and splitters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import regrex
from regrex.data.sequence_classification import SequenceClassificationDataModule
from regrex.data.sequence_regression import SequenceRegressionDataModule
from regrex.data.splitters import ColumnSplitter, KFoldSplitter, SplitIndices, Splitter, split_assignments
from regrex.data.table_export import AnnotationColumn
from regrex.data.table_preparation import prepare_table
from regrex.data.table_source import read_table
from tests.data import table_fixtures as fx

SPECIES = fx.SPECIES
L = fx.INPUT_LENGTH


def _write(path: Path, rows: list[tuple]) -> Path:
    pd.DataFrame(rows, columns=["id", "dna", "activity", "partition"]).to_csv(path, sep="\t", index=False)
    return path


def _dm(path: Path, **kwargs) -> SequenceRegressionDataModule:
    settings = {"splitter": ColumnSplitter("partition"), "species": SPECIES, "seed": 1}
    return SequenceRegressionDataModule(path, "dna", ["activity"], L, **{**settings, **kwargs})


# --------------------------------------------------------------------------- #
# R2: rows no split claims are excluded before their values are validated
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "excluded_row", [("x", "BAD!", "9.0", "excluded"), ("x", "ACGTACGTAC", "not-numeric", "excluded")]
)
def test_configured_loading_and_export_skip_invalid_rows_no_split_claims(tmp_path: Path, excluded_row: tuple) -> None:
    rows = [("a", "ACGTACGTAC", "1.0", "train"), ("b", "ACGTACGTAC", "2.0", "val"), excluded_row]
    dm = _dm(_write(tmp_path / "t.tsv", rows))
    dm.setup()
    assert len(dm.train_dataset) == 1 and len(dm.val_dataset) == 1
    report = dm.to_store(
        tmp_path / "out.zarr", preparation="configured", duplicate_sequence_policy="allow", id_column="id"
    )
    assert report.n_rows == 2 and report.dropped_rows == {"unassigned_split": 1}
    assert regrex.Data(report.store_path).sequences["source_row"].tolist() == [0, 1]
    with pytest.raises(ValueError):  # strict export still refuses the table as a whole
        dm.to_store(tmp_path / "strict.zarr", preparation="strict", duplicate_sequence_policy="allow")


@pytest.mark.parametrize(
    ("retained_row", "match"),
    [
        (("x", "BAD!", "9.0", "train"), r"row 2 \(line 4\) column 'dna' has character\(s\)"),
        (("x", "ACGTACGTAC", "not-numeric", "val"), r"row 2 \(line 4\) column 'activity' = 'not-numeric'"),
    ],
)
def test_configured_loading_still_rejects_invalid_retained_rows(
    tmp_path: Path, retained_row: tuple, match: str
) -> None:
    rows = [("a", "ACGTACGTAC", "1.0", "train"), ("b", "ACGTACGTAC", "2.0", "val"), retained_row]
    dm = _dm(_write(tmp_path / "t.tsv", rows))
    with pytest.raises(ValueError, match=match):
        dm.setup()
    with pytest.raises(ValueError, match=match):
        dm.to_store(tmp_path / "out.zarr", preparation="configured", duplicate_sequence_policy="allow")


def test_classification_class_vocabulary_is_resolved_before_splitting(tmp_path: Path) -> None:
    """An unknown label fails even on an excluded row: the class vocabulary covers the cleaned table."""
    rows = [
        ("a", "ACGTACGTAC", "high", "train"),
        ("b", "ACGTACGTAC", "low", "val"),
        ("x", "ACGTACGTAC", "weird", "excluded"),
    ]
    path = _write(tmp_path / "labels.tsv", rows)
    dm = SequenceClassificationDataModule(
        path, "dna", "activity", L, ColumnSplitter("partition"), class_names=["high", "low"], species=SPECIES
    )
    with pytest.raises(ValueError, match=r"row 2 \(line 4\) column 'activity' = 'weird' is not in class_names"):
        dm.setup()
    discovered = SequenceClassificationDataModule(
        path, "dna", "activity", L, ColumnSplitter("partition"), species=SPECIES
    )
    discovered.setup()
    assert discovered._resolved_class_names == ["high", "low", "weird"]  # sorted labels of the cleaned table


# --------------------------------------------------------------------------- #
# R3: annotations cannot replace generated fields
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("preparation", ["strict", "configured"])
@pytest.mark.parametrize(
    "annotations",
    [
        {"partition": AnnotationColumn(description="Original partition")},
        {"partition_source": AnnotationColumn(description="Shadows the generated source values")},
        {"source_row": AnnotationColumn("int", "Shadows the generated row mapping")},
        {"left_pad": AnnotationColumn("int", "Shadows geometry")},
        {"id": AnnotationColumn(description="Shadows the ID column")},
    ],
)
def test_annotations_cannot_shadow_generated_fields(tmp_path: Path, preparation: str, annotations: dict) -> None:
    rows = [("a", "ACGTACGTAC", "1.0", "train"), ("b", "ACGTACGTAC", "2.0", "val")]
    frame = pd.DataFrame(rows, columns=["id", "dna", "activity", "partition"])
    for name in annotations:
        if name not in frame:
            frame[name] = ["0", "1"]
    frame.to_csv(tmp_path / "t.tsv", sep="\t", index=False)
    dm = _dm(tmp_path / "t.tsv")
    with pytest.raises(ValueError, match="names the preparation writes itself|already the sequence, target or ID"):
        dm.to_store(
            tmp_path / "out.zarr", preparation=preparation, duplicate_sequence_policy="allow", annotations=annotations
        )
    assert not (tmp_path / "out.zarr").exists()


def test_generated_split_name_cannot_collide_with_an_annotation_or_id(tmp_path: Path) -> None:
    rows = [("a", "ACGTACGTAC", "1.0", "x"), ("b", "ACGTACGTAC", "2.0", "y"), ("c", "ACGTACGTAC", "3.0", "z")]
    path = _write(tmp_path / "t.tsv", rows)
    dm = _dm(path, splitter=KFoldSplitter(n_splits=3, fold=0))
    with pytest.raises(ValueError, match="names the preparation writes itself"):
        dm.to_store(
            tmp_path / "out.zarr",
            preparation="configured",
            duplicate_sequence_policy="allow",
            split_name="partition",
            annotations={"partition": AnnotationColumn(description="source")},
        )
    report = dm.to_store(
        tmp_path / "ok.zarr", preparation="configured", duplicate_sequence_policy="allow", id_column="id"
    )
    data = regrex.Data(report.store_path).split(report.split_column)
    assert data.sequences["split"].isin(["train", "val"]).all()


# --------------------------------------------------------------------------- #
# Reader: record width and source snapshot
# --------------------------------------------------------------------------- #


def test_reader_rejects_records_whose_width_differs_from_the_header(tmp_path: Path) -> None:
    wide = tmp_path / "wide.csv"
    wide.write_text("id,dna,activity\na,ACGT,1.0,extra\nb,ACGT,2.0,extra\n")
    with pytest.raises(ValueError, match=r"row 0 \(line 2\) has 4 field\(s\) but the header names 3"):
        read_table(wide)
    short = tmp_path / "short.csv"
    short.write_text("id,dna,activity\na,ACGT,1.0\nb,ACGT\n")
    with pytest.raises(ValueError, match=r"row 1 \(line 3\) has 2 field\(s\) but the header names 3"):
        read_table(short)
    quoted = tmp_path / "quoted.csv"
    quoted.write_text('id,dna,note\na,ACGT,"one, two"\nb,ACGT,"multi\nline"\nc,ACGT,\n')
    source = read_table(quoted)
    assert source.frame["note"].tolist() == ["one, two", "multi\nline", ""] and source.lines.tolist() == [2, 3, 5]


def test_a_mutated_source_snapshot_is_not_prepared_as_the_original(tmp_path: Path) -> None:
    fx.write_table(tmp_path / "t.tsv", fx.STRICT_ROWS)
    source = read_table(tmp_path / "t.tsv")
    source.frame.loc[0, "activity"] = "100"
    specification = _dm(tmp_path / "t.tsv")._specification()
    with pytest.raises(ValueError, match="modified after it was read"):
        prepare_table(source, specification, preparation="strict")
    assert prepare_table(read_table(tmp_path / "t.tsv"), specification, preparation="strict").n_rows == 3


def test_preparation_does_not_mutate_the_source_or_the_specification(tmp_path: Path) -> None:
    fx.write_table(tmp_path / "t.tsv")
    source = read_table(tmp_path / "t.tsv")
    before = source.frame.copy()
    specification = _dm(tmp_path / "t.tsv")._specification()
    prepare_table(source, specification, preparation="configured")
    pd.testing.assert_frame_equal(source.frame, before)
    assert specification.splitter.split_column == "partition"


# --------------------------------------------------------------------------- #
# Splitters: returned membership is validated, extra columns are checked
# --------------------------------------------------------------------------- #


class _Returns(Splitter):
    def __init__(self, train, val=None, test=None, columns=()):
        self.indices = SplitIndices(train, np.array([], dtype=np.int64) if val is None else val, test)
        self.columns = list(columns)

    def extra_columns(self) -> list[str]:
        return self.columns

    def split(self, df, *, stratify_labels, seed):
        return self.indices

    def describe(self) -> str:
        return "returns"


@pytest.mark.parametrize(
    ("train", "match"),
    [
        (np.array([0, 0]), "assigned to both 'train' and 'train'|more than once"),
        (np.array([0.9]), "integer"),
        (np.array([[0]]), "1-D"),
        (np.array([True, False]), "integer"),
        (np.array([5]), r"outside \[0, 2\)"),
    ],
)
def test_split_assignments_reject_malformed_membership(train, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        split_assignments(SplitIndices(train, np.array([], dtype=np.int64), None), 2, label="t")


def test_split_assignments_keep_legitimate_empty_splits_and_custom_order() -> None:
    assignments = split_assignments(SplitIndices(np.array([1, 0]), np.array([], dtype=np.int64), None), 2, label="t")
    assert assignments.tolist() == ["train", "train"]


def test_custom_splitter_extra_columns_must_exist_and_may_name_declared_columns(tmp_path: Path) -> None:
    rows = [("a", "ACGTACGTAC", "1.0", "train"), ("b", "ACGTACGTAC", "2.0", "val")]
    path = _write(tmp_path / "t.tsv", rows)
    with pytest.raises(ValueError, match=r"splitter 'returns' needs column\(s\) \['absent'\]"):
        _dm(path, splitter=_Returns(np.array([0]), np.array([1]), columns=["absent"])).setup()
    dm = _dm(path, splitter=_Returns(np.array([0]), np.array([1]), columns=["activity"]))  # a target column is fine
    dm.setup()
    assert len(dm.train_dataset) == 1 and len(dm.val_dataset) == 1


# --------------------------------------------------------------------------- #
# Round 3: generated-name collisions, post-preparation snapshot edits, coordinate roles
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("preparation", ["strict", "configured"])
@pytest.mark.parametrize("split_name", ["source_row", "left_pad", "id", "partition_source"])
def test_a_generated_split_name_cannot_take_another_generated_name(
    tmp_path: Path, preparation: str, split_name: str
) -> None:
    rows = [("a", "ACGTACGTAC", "1.0", "x"), ("b", "ACGTACGTAC", "2.0", "y"), ("c", "ACGTACGTAC", "3.0", "z")]
    dm = _dm(_write(tmp_path / "t.tsv", rows), splitter=KFoldSplitter(n_splits=3, fold=0))
    if split_name == "partition_source":
        pytest.skip("no supplied split column, so no companion name is generated")
    with pytest.raises(ValueError, match="the preparation writes itself"):
        dm.to_store(
            tmp_path / "out.zarr", preparation=preparation, duplicate_sequence_policy="allow", split_name=split_name
        )
    assert not (tmp_path / "out.zarr").exists() and not list(tmp_path.glob(".out.zarr.partial-*"))


@pytest.mark.parametrize("preparation", ["strict", "configured"])
def test_a_supplied_split_column_cannot_take_a_generated_name(tmp_path: Path, preparation: str) -> None:
    frame = pd.DataFrame(
        {"id": ["a", "b"], "dna": ["ACGTACGTAC"] * 2, "activity": ["1.0", "2.0"], "source_row": ["train", "val"]}
    )
    frame.to_csv(tmp_path / "t.tsv", sep="\t", index=False)
    dm = _dm(tmp_path / "t.tsv", splitter=ColumnSplitter("source_row"))
    with pytest.raises(ValueError, match="the preparation writes itself"):
        dm.to_store(tmp_path / "out.zarr", preparation=preparation, duplicate_sequence_policy="allow")
    assert not (tmp_path / "out.zarr").exists()


def test_a_schema_adapter_refuses_a_colliding_specification_when_called_directly(tmp_path: Path) -> None:
    import dataclasses

    from regrex.data.table_export import publication_from_prepared_table

    rows = [("a", "ACGTACGTAC", "1.0", "x"), ("b", "ACGTACGTAC", "2.0", "y"), ("c", "ACGTACGTAC", "3.0", "z")]
    path = _write(tmp_path / "t.tsv", rows)
    specification = dataclasses.replace(
        _dm(path, splitter=KFoldSplitter(n_splits=3, fold=0))._specification(), split_name="left_pad"
    )
    prepared = prepare_table(read_table(path), specification, preparation="configured")
    with pytest.raises(ValueError, match="left_pad"):
        publication_from_prepared_table(
            prepared,
            species=SPECIES,
            duplicate_sequence_policy="allow",
            id_column=None,
            annotations={},
            description=None,
            produced_by="test",
            recipe=None,
        )


def test_b_source_edits_after_preparation_are_rejected_at_publication(tmp_path: Path) -> None:
    from regrex.data.store_assembly import publish_new_store
    from regrex.data.table_export import publication_from_prepared_table

    frame = pd.DataFrame(fx.STRICT_ROWS, columns=fx.COLUMNS)
    frame.to_csv(tmp_path / "t.tsv", sep="\t", index=False)
    specification = _dm(tmp_path / "t.tsv")._specification()
    settings = {
        "species": SPECIES,
        "duplicate_sequence_policy": "allow",
        "id_column": "construct_id",
        "annotations": {"note": AnnotationColumn(description="User note")},
        "description": None,
        "produced_by": "test",
        "recipe": None,
    }
    source = read_table(tmp_path / "t.tsv")
    prepared = prepare_table(source, specification, preparation="strict")
    source.frame.loc[0, "construct_id"] = "edited-after-preparation"
    source.frame.loc[0, "note"] = "edited-note"
    with pytest.raises(ValueError, match="modified after it was read"):
        publication_from_prepared_table(prepared, **settings)

    # An unchanged prepared result still publishes, without rereading the file.
    source = read_table(tmp_path / "t.tsv")
    prepared = prepare_table(source, specification, preparation="strict")
    (tmp_path / "t.tsv").unlink()
    publication, _ = publication_from_prepared_table(prepared, **settings)
    publish_new_store(tmp_path / "ok.zarr", publication, label="test")
    data = regrex.Data(tmp_path / "ok.zarr")
    assert data.sequences["id"].tolist() == ["c0", "c8", "c9"]
    assert data.sequences["note"].tolist() == [row[4] for row in fx.STRICT_ROWS]


@pytest.mark.parametrize(("preparation", "length"), [("strict", 10), ("configured", 10), ("configured", 14)])
def test_c_coordinate_annotations_keep_their_role_under_both_policies(
    tmp_path: Path, preparation: str, length: int
) -> None:
    frame = pd.DataFrame(
        {
            "id": ["a", "b"],
            "dna": ["ACGTACGTAC", "GGGGCCCCAA"],
            "activity": ["1.0", "2.0"],
            "partition": ["train", "val"],
            "chromosome": ["chr1", "chr2"],
            "start": ["100", "5000"],
            "end": ["110", "5010"],
        }
    )
    frame.to_csv(tmp_path / "t.tsv", sep="\t", index=False)
    dm = SequenceRegressionDataModule(
        tmp_path / "t.tsv", "dna", ["activity"], length, ColumnSplitter("partition"), species=SPECIES
    )
    report = dm.to_store(
        tmp_path / "out.zarr",
        preparation=preparation,
        duplicate_sequence_policy="auto",
        id_column="id",
        annotations={
            "chromosome": AnnotationColumn(),
            "start": AnnotationColumn("int"),
            "end": AnnotationColumn("int"),
        },
    )
    data = regrex.Data(report.store_path)
    assert data.split_options == ("chromosome", "partition")
    assert data.sequences["chromosome"].tolist() == ["chr1", "chr2"]
    assert data.sequences["start"].tolist() == [100, 5000] and data.sequences["end"].tolist() == [110, 5010]
    assert data.sequences["left_pad"].tolist() == ([0, 0] if length == 10 else [2, 2])
    from regrex.data.annotations import ROLE_ATTR, ROLE_COORDINATE
    from regrex.data.dataset_store import resolve

    ds = resolve(report.store_path, SPECIES, "sequences").dataset()
    assert all(ds[name].attrs[ROLE_ATTR] == ROLE_COORDINATE for name in ("chromosome", "start", "end"))
    if preparation == "configured":
        assert "source sequence before the centre crop/pad" in ds["start"].attrs["description"]
