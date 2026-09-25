"""Tests for :mod:`regrex.data.annotations`: schema validation, digesting and I/O."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from regrex.data import annotations as ann
from regrex.data.annotations import SEQUENCES, InvalidAnnotationError

LABEL = "test"


def _sequences_frame(n: int = 3, **overrides: object) -> pd.DataFrame:
    """A minimal valid ``sequences`` DataFrame, optionally extended with extra columns."""
    frame = pd.DataFrame(
        {
            "id": [f"r{i}" for i in range(n)],
            "chromosome": [f"chr{i + 1}" for i in range(n)],
            "start": np.arange(n, dtype=np.int64) * 100,
            "end": np.arange(n, dtype=np.int64) * 100 + 10,
        }
    )
    return frame.assign(**overrides)


def _from(frame: pd.DataFrame, **variables: str | ann.VariableInfo) -> xr.Dataset:
    """``from_frame`` with an annotation description and auto-described extra columns."""
    described = {c: f"Test column {c}." for c in frame.columns if c not in ("id", *SEQUENCES.coordinates)}
    return ann.from_frame(
        frame, SEQUENCES, label=LABEL, description="Test sequences.", variables={**described, **variables}
    )


class TestFromFrameRejections:
    """``from_frame``/``validate`` reject malformed input before anything is written."""

    def test_rejects_categorical_id(self) -> None:
        frame = _sequences_frame()
        frame["id"] = frame["id"].astype("category")
        with pytest.raises(InvalidAnnotationError, match="categorical"):
            _from(frame)

    def test_rejects_categorical_variable(self) -> None:
        frame = _sequences_frame()
        frame["chromosome"] = frame["chromosome"].astype("category")
        with pytest.raises(InvalidAnnotationError, match="categorical"):
            _from(frame)

    def test_rejects_duplicate_column_names(self) -> None:
        frame = _sequences_frame().rename(columns={"end": "start"})
        with pytest.raises(InvalidAnnotationError, match="duplicate column"):
            _from(frame)

    def test_rejects_duplicate_ids(self) -> None:
        frame = _sequences_frame()
        frame.loc[1, "id"] = frame.loc[0, "id"]
        with pytest.raises(InvalidAnnotationError, match="unique"):
            _from(frame)

    def test_rejects_missing_id_column(self) -> None:
        frame = _sequences_frame().drop(columns=["id"])
        with pytest.raises(InvalidAnnotationError, match="missing the ID column"):
            _from(frame)

    def test_rejects_incomplete_coordinates(self) -> None:
        frame = _sequences_frame().drop(columns=["end"])
        with pytest.raises(InvalidAnnotationError, match="all-or-none"):
            _from(frame)

    @pytest.mark.parametrize(
        ("column", "values", "message"),
        [
            ("chromosome", ["chr1", "", "chr3"], "chromosome must be non-empty"),
            ("start", [0, -1, 200], "start must be nonnegative"),
            ("end", [10, 100, 200], "end > start"),
        ],
    )
    def test_rejects_invalid_half_open_coordinates(
        self, column: str, values: list[str] | list[int], message: str
    ) -> None:
        frame = _sequences_frame()
        frame[column] = values
        with pytest.raises(InvalidAnnotationError, match=message):
            _from(frame)

    def test_rejects_coordinate_wrong_kind(self) -> None:
        frame = _sequences_frame()
        frame["start"] = frame["start"].astype(float)
        with pytest.raises(InvalidAnnotationError, match="must be int"):
            _from(frame)

    def test_rejects_none_in_string_variable(self) -> None:
        frame = _sequences_frame(note=["a", None, "c"])
        with pytest.raises(InvalidAnnotationError, match="cannot be missing"):
            _from(frame)

    @pytest.mark.parametrize(
        ("dtype", "with_na"),
        [("Int64", [1, None, 3]), ("boolean", [True, None, False])],
    )
    def test_rejects_nullable_dtype_with_na(self, dtype: str, with_na: list[object]) -> None:
        frame = _sequences_frame(extra=pd.array(with_na, dtype=dtype))
        with pytest.raises(InvalidAnnotationError, match="missing values"):
            _from(frame)

    @pytest.mark.parametrize(
        ("dtype", "without_na"),
        [("Int64", [1, 2, 3]), ("boolean", [True, False, True])],
    )
    def test_accepts_nullable_dtype_without_na(self, dtype: str, without_na: list[object]) -> None:
        frame = _sequences_frame(extra=pd.array(without_na, dtype=dtype))
        ds = _from(frame)
        values = ds["extra"].values
        assert isinstance(values, np.ndarray)
        assert not isinstance(values.dtype, pd.api.extensions.ExtensionDtype)
        assert list(values) == without_na

    def test_allows_nan_in_optional_float_variable(self) -> None:
        frame = _sequences_frame(score=[1.0, np.nan, 3.0])
        ds = _from(frame)
        assert np.isnan(ds["score"].values[1])
        assert ds["score"].values[0] == 1.0

    def test_rejects_datetime_dtype(self) -> None:
        frame = _sequences_frame(when=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]))
        with pytest.raises(InvalidAnnotationError, match="unsupported dtype"):
            _from(frame)

    def test_rejects_extra_coordinate(self) -> None:
        ds = _from(_sequences_frame())
        ds = ds.assign_coords(extra=("sequence", np.arange(len(ds["sequence"]))))
        with pytest.raises(InvalidAnnotationError, match="unexpected coordinate"):
            ann.validate(ds, SEQUENCES, label=LABEL)


class TestToFrame:
    """``to_frame`` orders columns deterministically and rejects unknown names."""

    def test_orders_id_first_then_coordinates_then_sorted(self) -> None:
        ds = _from(_sequences_frame(zeta=[1, 2, 3], alpha=[4, 5, 6]))
        out = ann.to_frame(ds, SEQUENCES)
        assert list(out.columns) == ["id", "chromosome", "start", "end", "alpha", "zeta"]

    def test_unknown_column_raises_key_error(self) -> None:
        ds = _from(_sequences_frame())
        with pytest.raises(KeyError):
            ann.to_frame(ds, SEQUENCES, columns=["nope"])


class TestAnnotationDigest:
    """``annotation_digest`` hashes logical content, ignoring storage details."""

    def test_changed_by_split_role(self) -> None:
        frame = _sequences_frame(candidate=["train", "val", "test"])
        ordinary = _from(frame, candidate="Candidate assignment.")
        split = _from(frame, candidate=ann.split_info("Candidate assignment."))
        assert ann.annotation_digest(ordinary, SEQUENCES) != ann.annotation_digest(split, SEQUENCES)

    def test_unchanged_by_descriptions_and_provenance(self) -> None:
        original = _from(_sequences_frame())
        edited = original.copy(deep=True)
        edited.attrs.update(description="Reworded.", regrex_provenance={"source": "moved"})
        edited["start"].attrs["description"] = "Reworded start."
        assert ann.annotation_digest(original, SEQUENCES) == ann.annotation_digest(edited, SEQUENCES)

    def test_unchanged_by_variable_insertion_order(self) -> None:
        frame = _sequences_frame(alpha=[1, 2, 3], zeta=[4, 5, 6])
        ds1 = _from(frame)
        reordered = frame[["id", "chromosome", "start", "end", "zeta", "alpha"]]
        ds2 = _from(reordered)
        assert ann.annotation_digest(ds1, SEQUENCES) == ann.annotation_digest(ds2, SEQUENCES)

    def test_changed_by_value(self) -> None:
        frame = _sequences_frame()
        ds1 = _from(frame)
        changed = frame.copy()
        changed.loc[0, "start"] = 1
        ds2 = _from(changed)
        assert ann.annotation_digest(ds1, SEQUENCES).sha256 != ann.annotation_digest(ds2, SEQUENCES).sha256

    def test_changed_by_dtype(self) -> None:
        frame = _sequences_frame()
        ds1 = _from(frame)
        narrowed = frame.copy()
        narrowed["start"] = narrowed["start"].astype(np.int32)
        ds2 = _from(narrowed)
        assert ann.annotation_digest(ds1, SEQUENCES).sha256 != ann.annotation_digest(ds2, SEQUENCES).sha256

    def test_changed_by_variable_rename(self) -> None:
        frame = _sequences_frame(score=[1.0, 2.0, 3.0])
        ds1 = _from(frame)
        renamed = frame.rename(columns={"score": "score2"})
        ds2 = _from(renamed)
        assert ann.annotation_digest(ds1, SEQUENCES).sha256 != ann.annotation_digest(ds2, SEQUENCES).sha256

    def test_changed_by_row_order(self) -> None:
        frame = _sequences_frame()
        ds1 = _from(frame)
        reversed_frame = frame.iloc[::-1].reset_index(drop=True)
        ds2 = _from(reversed_frame)
        assert ann.annotation_digest(ds1, SEQUENCES).sha256 != ann.annotation_digest(ds2, SEQUENCES).sha256

    def test_canonicalizes_nan_payloads(self) -> None:
        ds1 = _from(_sequences_frame(score=[1.0, np.nan, 3.0]))
        ds2 = ds1.copy(deep=True)
        # A different NaN bit pattern than the one produced by `np.nan`.
        alt_nan = np.frombuffer(np.uint64(0x7FF8000000000001).tobytes(), dtype=np.float64)[0]
        values = ds2["score"].values.astype(np.float64).copy()
        values[1] = alt_nan
        ds2["score"] = (ds2["score"].dims, values)
        assert ann.annotation_digest(ds1, SEQUENCES) == ann.annotation_digest(ds2, SEQUENCES)


class TestMetadata:
    """Descriptions are required; roles are checked."""

    def test_sequences_without_coordinates_are_valid(self) -> None:
        frame = pd.DataFrame({"id": ["a", "b"], "split": ["train", "test"]})
        ds = _from(frame, split=ann.split_info("Holdout."))
        assert ann.split_variables(ds) == ["split"]

    def test_coordinates_get_canonical_descriptions_and_role(self) -> None:
        ds = _from(_sequences_frame())
        assert ds["start"].attrs == {"description": ann.COORDINATE_DESCRIPTIONS["start"], "role": "coordinate"}

    def test_rejects_undescribed_column(self) -> None:
        with pytest.raises(InvalidAnnotationError, match="no description given"):
            ann.from_frame(_sequences_frame(gc=[0.1, 0.2, 0.3]), SEQUENCES, label=LABEL, description="Test sequences.")

    def test_rejects_blank_annotation_description(self) -> None:
        with pytest.raises(InvalidAnnotationError, match="annotation needs a non-empty"):
            ann.from_frame(_sequences_frame(), SEQUENCES, label=LABEL, description="  ")

    def test_rejects_description_for_absent_column(self) -> None:
        with pytest.raises(InvalidAnnotationError, match="absent column"):
            _from(_sequences_frame(), gc="GC fraction.")

    def test_validate_rejects_variable_without_description(self) -> None:
        ds = _from(_sequences_frame(gc=[0.1, 0.2, 0.3]))
        del ds["gc"].attrs["description"]
        with pytest.raises(InvalidAnnotationError, match="every variable needs"):
            ann.validate(ds, SEQUENCES, label=LABEL)

    def test_rejects_unknown_role(self) -> None:
        with pytest.raises(InvalidAnnotationError, match="unknown role"):
            _from(_sequences_frame(gc=[0.1, 0.2, 0.3]), gc=ann.VariableInfo("GC.", role="qc"))  # type: ignore[arg-type]

    def test_coordinate_role_is_reserved(self) -> None:
        with pytest.raises(InvalidAnnotationError, match="reserved for coordinates"):
            _from(_sequences_frame(gc=[0.1, 0.2, 0.3]), gc=ann.VariableInfo("GC.", role="coordinate"))

    def test_split_role_rejects_unknown_values(self) -> None:
        frame = _sequences_frame(fold_0=["train", "validation", "test"])
        with pytest.raises(InvalidAnnotationError, match="unknown split value"):
            _from(frame, fold_0=ann.split_info("Folds."))

    def test_split_role_requires_strings(self) -> None:
        with pytest.raises(InvalidAnnotationError, match="must hold strings"):
            _from(_sequences_frame(fold_0=[0, 1, 2]), fold_0=ann.split_info("Folds."))
