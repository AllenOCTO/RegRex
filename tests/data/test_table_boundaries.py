"""Boundary regressions for table preparation: exclusion order, schema collisions, the reader and splitters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import regrex
from regrex.data.loading.sequence_classification import SequenceClassificationDataModule
from regrex.data.loading.sequence_regression import SequenceRegressionDataModule
from regrex.data.preparation.splitters import ColumnSplitter, KFoldSplitter, SplitIndices, Splitter, split_assignments
from regrex.data.preparation.table_preparation import AnnotationColumn, prepare_table
from regrex.data.preparation.table_source import read_table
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

    from regrex.data.preparation.table_export import publication_from_prepared_table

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
            description=None,
            produced_by="test",
            recipe=None,
        )


def _export_specification(path: Path, **overrides):
    import dataclasses

    settings = {"id_column": "construct_id", "annotations": {"note": AnnotationColumn(description="User note")}}
    return dataclasses.replace(_dm(path)._specification(), **{**settings, **overrides})


def test_b_export_publishes_the_prepared_values_and_never_the_source_frame(tmp_path: Path) -> None:
    from regrex.data.preparation.table_export import export_prepared_table

    fx.write_table(tmp_path / "t.tsv", fx.STRICT_ROWS)
    source = read_table(tmp_path / "t.tsv")
    prepared = prepare_table(source, _export_specification(tmp_path / "t.tsv"), preparation="strict")
    assert not any(isinstance(value, pd.DataFrame) for value in vars(prepared).values())
    assert not hasattr(prepared.source, "frame") and prepared.source.sha256 == source.sha256

    # Edits to the borrowed frame after preparation, and the file's disappearance, cannot reach the store.
    source.frame.loc[0, "construct_id"] = "edited-after-preparation"
    source.frame.loc[0, "note"] = "edited-note"
    (tmp_path / "t.tsv").unlink()
    del source
    report = export_prepared_table(prepared, tmp_path / "ok.zarr", species=SPECIES, duplicate_sequence_policy="allow")
    data = regrex.Data(report.store_path)
    assert data.sequences["id"].tolist() == ["c0", "c8", "c9"] == prepared.ids.tolist()
    assert data.sequences["note"].tolist() == [row[4] for row in fx.STRICT_ROWS]
    assert data.sequences["note"].tolist() == prepared.annotations["note"].values.tolist()
    assert report.n_source_rows == 3 and report.source_sha256 == prepared.source.sha256


@pytest.mark.parametrize("preparation", ["strict", "configured"])
def test_ids_and_annotations_are_resolved_and_validated_during_preparation(tmp_path: Path, preparation: str) -> None:
    from regrex.data.preparation.table_preparation import GENERATED_ID_FORMAT, PreparedAnnotation

    rows = fx.STRICT_ROWS if preparation == "strict" else fx.ROWS
    expected_ids = ["c0", "c8", "c9"] if preparation == "strict" else fx.IDS
    frame = fx.write_table(tmp_path / "t.tsv", rows)
    path = tmp_path / "t.tsv"

    prepared = prepare_table(read_table(path), _export_specification(path), preparation=preparation)
    assert prepared.ids.tolist() == expected_ids and prepared.ids.dtype == object
    note = prepared.annotations["note"]
    assert isinstance(note, PreparedAnnotation) and note.info == "User note"
    assert note.values.tolist() == frame["note"].iloc[prepared.source_rows].tolist()
    assert prepared.provenance["ids"] == {"policy": "supplied", "column": "construct_id"}
    assert prepared.provenance["columns"]["id"] == "construct_id"
    assert prepared.provenance["columns"]["annotation[note]"] == "note"

    generated = prepare_table(read_table(path), _export_specification(path, id_column=None), preparation=preparation)
    assert generated.provenance["ids"] == {"policy": "generated_source_row", "format": GENERATED_ID_FORMAT}
    assert generated.ids.tolist() == [f"{generated.source.sha256[:12]}-{row}" for row in prepared.source_rows]

    # Every ID/annotation failure is a preparation failure; nothing reaches an export.
    frame.loc[len(frame) - 1, "construct_id"] = expected_ids[0]
    frame.to_csv(tmp_path / "dup.tsv", sep="\t", index=False)
    with pytest.raises(ValueError, match="repeats ID"):
        prepare_table(
            read_table(tmp_path / "dup.tsv"), _export_specification(tmp_path / "dup.tsv"), preparation=preparation
        )
    with pytest.raises(ValueError, match="needs a description"):
        prepare_table(
            read_table(path),
            _export_specification(path, annotations={"note": AnnotationColumn()}),
            preparation=preparation,
        )
    with pytest.raises(ValueError, match="not a valid integer|integer"):
        prepare_table(
            read_table(path),
            _export_specification(path, annotations={"note": AnnotationColumn("int", "n")}),
            preparation=preparation,
        )
    with pytest.raises(ValueError, match="not found"):
        prepare_table(read_table(path), _export_specification(path, id_column="absent"), preparation=preparation)
    with pytest.raises(ValueError, match="already the sequence, target or ID"):
        prepare_table(
            read_table(path),
            _export_specification(path, annotations={"dna": AnnotationColumn(description="x")}),
            preparation=preparation,
        )


@pytest.mark.parametrize("preparation", ["strict", "configured"])
def test_d_exporting_a_prepared_result_does_not_interpret_the_source(
    tmp_path: Path, preparation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exporting an already prepared result reads no source, resolves no IDs, parses no annotations,
    encodes/crops no sequence, converts no target and splits nothing again."""
    from regrex.data.preparation import splitters, table_export, table_preparation, table_source
    from regrex.data.preparation.table_export import export_prepared_table

    rows = fx.STRICT_ROWS if preparation == "strict" else fx.ROWS
    fx.write_table(tmp_path / "t.tsv", rows)
    path = tmp_path / "t.tsv"
    prepared = prepare_table(read_table(path), _export_specification(path), preparation=preparation)
    expected_ids, expected_notes = prepared.ids.tolist(), prepared.annotations["note"].values.tolist()
    path.unlink()

    def forbidden(name: str):
        def _call(*args, **kwargs):
            raise AssertionError(f"export of a prepared result called {name}")

        return _call

    boundaries = {
        table_source: ["read_table", "frame_digest", "integer_column", "float_column", "require_columns"],
        table_export: ["read_table", "prepare_table"],
        table_preparation: [
            "prepare_table",
            "exact_sequences",
            "_configured_rows",
            "_configured_sequences",
            "_prepared_annotation",
            "supplied_ids",
            "generated_ids",
            "categorical_labels",
            "continuous_targets",
            "one_hot_targets",
            "seq_to_indices",
            "center_pad_or_crop",
            "split_assignments",
            "require_columns",
        ],
    }
    for module, names in boundaries.items():
        for name in names:
            monkeypatch.setattr(module, name, forbidden(f"{module.__name__}.{name}"))
    monkeypatch.setattr(table_source.TableSource, "check_unchanged", forbidden("TableSource.check_unchanged"))
    monkeypatch.setattr(splitters.ColumnSplitter, "split", forbidden("ColumnSplitter.split"))
    monkeypatch.setattr(pd, "read_csv", forbidden("pandas.read_csv"))

    report = export_prepared_table(prepared, tmp_path / "out.zarr", species=SPECIES, duplicate_sequence_policy="allow")
    data = regrex.Data(report.store_path).split(report.split_column)
    assert data.sequences["id"].tolist() == expected_ids and data.sequences["note"].tolist() == expected_notes
    assert data.seq(as_str=True) == ["".join("ACGTN"[i] for i in row) for row in prepared.seq]
    assert data.sequences["partition"].tolist() == prepared.splits.tolist()
    np.testing.assert_array_equal(data.target(), prepared.target)
    assert report.preparation == preparation and report.n_rows == prepared.n_rows


@pytest.mark.parametrize("preparation", ["strict", "configured"])
def test_e_prepared_result_is_independent_of_caller_owned_configuration_and_metadata(
    tmp_path: Path, preparation: str
) -> None:
    """Editing the specification's annotations, the splitter, a supplied VariableInfo (nested attrs
    included) or the splitter's returned arrays after preparation changes neither the prepared
    result nor the store exported from it."""
    import dataclasses

    from regrex.data.preparation.table_export import export_prepared_table
    from regrex.data.storage.annotation_storage import resolve
    from regrex.data.storage.annotations import PROVENANCE_ATTR, VariableInfo

    rows = fx.STRICT_ROWS if preparation == "strict" else fx.ROWS
    fx.write_table(tmp_path / "t.tsv", rows)
    path = tmp_path / "t.tsv"
    info = VariableInfo("User note", attrs={"method": {"k": 1}})
    annotations = {"note": AnnotationColumn(description=info)}
    splitter = ColumnSplitter("partition", strict=preparation == "strict")
    specification = dataclasses.replace(
        _dm(path, splitter=splitter)._specification(), id_column="construct_id", annotations=annotations
    )
    prepared = prepare_table(read_table(path), specification, preparation=preparation)
    assert not hasattr(prepared, "specification")
    expected_splits = prepared.splits.tolist()

    # Caller-side edits after preparation.
    splitter.split_column = "renamed"
    annotations["extra"] = AnnotationColumn(description="added later")
    annotations["left_pad"] = AnnotationColumn(description="would collide")
    info.attrs["method"]["k"] = 999
    assert prepared.annotations["note"].info.attrs == {"method": {"k": 1}}
    assert prepared.split_column == "partition" and "extra" not in prepared.annotations

    report = export_prepared_table(prepared, tmp_path / "out.zarr", species=SPECIES, duplicate_sequence_policy="allow")
    data = regrex.Data(report.store_path).split("partition")
    frame = data.sequences
    assert report.split_column == "partition" and frame["partition"].tolist() == expected_splits
    assert "renamed" not in frame and "extra" not in frame and "left_pad" in frame  # left_pad is the geometry count
    dataset = resolve(report.store_path, SPECIES, "sequences").dataset()
    assert dataset.attrs[PROVENANCE_ATTR]["split"]["column"] == "partition"
    assert dataset["note"].attrs["method"] == {"k": 1}


def test_e_split_indices_are_copies_of_what_a_custom_splitter_returned(tmp_path: Path) -> None:
    rows = [("a", "ACGTACGTAC", "1.0", "x"), ("b", "ACGTACGTAC", "2.0", "y"), ("c", "ACGTACGTAC", "3.0", "z")]
    path = _write(tmp_path / "t.tsv", rows)
    splitter = _Returns(np.array([2, 0]), np.array([1]))
    prepared = prepare_table(read_table(path), _dm(path, splitter=splitter)._specification(), preparation="configured")
    splitter.indices.train[:] = 0
    assert prepared.split_indices.train.tolist() == [2, 0] and prepared.split_indices.val.tolist() == [1]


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
    from regrex.data.storage.annotation_storage import resolve
    from regrex.data.storage.annotations import ROLE_ATTR, ROLE_COORDINATE

    ds = resolve(report.store_path, SPECIES, "sequences").dataset()
    assert all(ds[name].attrs[ROLE_ATTR] == ROLE_COORDINATE for name in ("chromosome", "start", "end"))
    if preparation == "configured":
        assert "source sequence before the centre crop/pad" in ds["start"].attrs["description"]
