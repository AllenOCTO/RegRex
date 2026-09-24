"""Tests for :mod:`regrex.data.annotations`: schema validation, digesting and I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regrex.data import annotations as ann
from regrex.data.annotations import REGIONS, InvalidAnnotationError

LABEL = "test"


def _regions_frame(n: int = 3, **overrides: object) -> pd.DataFrame:
    """A minimal valid ``regions`` DataFrame, optionally extended with extra columns."""
    frame = pd.DataFrame(
        {
            "id": [f"r{i}" for i in range(n)],
            "chromosome": [f"chr{i + 1}" for i in range(n)],
            "start": np.arange(n, dtype=np.int64) * 100,
            "end": np.arange(n, dtype=np.int64) * 100 + 10,
        }
    )
    return frame.assign(**overrides)


class TestFromFrameRejections:
    """``from_frame``/``validate`` reject malformed input before anything is written."""

    def test_rejects_categorical_id(self) -> None:
        frame = _regions_frame()
        frame["id"] = frame["id"].astype("category")
        with pytest.raises(InvalidAnnotationError, match="categorical"):
            ann.from_frame(frame, REGIONS, label=LABEL)

    def test_rejects_categorical_variable(self) -> None:
        frame = _regions_frame()
        frame["chromosome"] = frame["chromosome"].astype("category")
        with pytest.raises(InvalidAnnotationError, match="categorical"):
            ann.from_frame(frame, REGIONS, label=LABEL)

    def test_rejects_duplicate_column_names(self) -> None:
        frame = _regions_frame().rename(columns={"end": "start"})
        with pytest.raises(InvalidAnnotationError, match="duplicate column"):
            ann.from_frame(frame, REGIONS, label=LABEL)

    def test_rejects_duplicate_ids(self) -> None:
        frame = _regions_frame()
        frame.loc[1, "id"] = frame.loc[0, "id"]
        with pytest.raises(InvalidAnnotationError, match="unique"):
            ann.from_frame(frame, REGIONS, label=LABEL)

    def test_rejects_missing_id_column(self) -> None:
        frame = _regions_frame().drop(columns=["id"])
        with pytest.raises(InvalidAnnotationError, match="missing the ID column"):
            ann.from_frame(frame, REGIONS, label=LABEL)

    def test_rejects_missing_required_variable(self) -> None:
        frame = _regions_frame().drop(columns=["end"])
        with pytest.raises(InvalidAnnotationError, match="missing required variable"):
            ann.from_frame(frame, REGIONS, label=LABEL)

    def test_rejects_required_variable_wrong_kind(self) -> None:
        frame = _regions_frame()
        frame["start"] = frame["start"].astype(float)
        with pytest.raises(InvalidAnnotationError, match="must be int"):
            ann.from_frame(frame, REGIONS, label=LABEL)

    def test_rejects_none_in_string_variable(self) -> None:
        frame = _regions_frame(note=["a", None, "c"])
        with pytest.raises(InvalidAnnotationError, match="cannot be missing"):
            ann.from_frame(frame, REGIONS, label=LABEL)

    @pytest.mark.parametrize(
        ("dtype", "with_na"),
        [("Int64", [1, None, 3]), ("boolean", [True, None, False])],
    )
    def test_rejects_nullable_dtype_with_na(self, dtype: str, with_na: list[object]) -> None:
        frame = _regions_frame(extra=pd.array(with_na, dtype=dtype))
        with pytest.raises(InvalidAnnotationError, match="missing values"):
            ann.from_frame(frame, REGIONS, label=LABEL)

    @pytest.mark.parametrize(
        ("dtype", "without_na"),
        [("Int64", [1, 2, 3]), ("boolean", [True, False, True])],
    )
    def test_accepts_nullable_dtype_without_na(self, dtype: str, without_na: list[object]) -> None:
        frame = _regions_frame(extra=pd.array(without_na, dtype=dtype))
        ds = ann.from_frame(frame, REGIONS, label=LABEL)
        values = ds["extra"].values
        assert isinstance(values, np.ndarray)
        assert not isinstance(values.dtype, pd.api.extensions.ExtensionDtype)
        assert list(values) == without_na

    def test_allows_nan_in_optional_float_variable(self) -> None:
        frame = _regions_frame(score=[1.0, np.nan, 3.0])
        ds = ann.from_frame(frame, REGIONS, label=LABEL)
        assert np.isnan(ds["score"].values[1])
        assert ds["score"].values[0] == 1.0

    def test_rejects_datetime_dtype(self) -> None:
        frame = _regions_frame(when=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]))
        with pytest.raises(InvalidAnnotationError, match="unsupported dtype"):
            ann.from_frame(frame, REGIONS, label=LABEL)

    def test_rejects_extra_coordinate(self) -> None:
        ds = ann.from_frame(_regions_frame(), REGIONS, label=LABEL)
        ds = ds.assign_coords(extra=("region", np.arange(len(ds["region"]))))
        with pytest.raises(InvalidAnnotationError, match="unexpected coordinate"):
            ann.validate(ds, REGIONS, label=LABEL)


class TestToFrame:
    """``to_frame`` orders columns deterministically and rejects unknown names."""

    def test_orders_id_first_then_required_then_sorted(self) -> None:
        ds = ann.from_frame(_regions_frame(zeta=[1, 2, 3], alpha=[4, 5, 6]), REGIONS, label=LABEL)
        out = ann.to_frame(ds, REGIONS)
        assert list(out.columns) == ["id", "chromosome", "start", "end", "alpha", "zeta"]

    def test_unknown_column_raises_key_error(self) -> None:
        ds = ann.from_frame(_regions_frame(), REGIONS, label=LABEL)
        with pytest.raises(KeyError):
            ann.to_frame(ds, REGIONS, columns=["nope"])


class TestAnnotationDigest:
    """``annotation_digest`` hashes logical content, ignoring storage details."""

    def test_unchanged_by_rechunking(self, tmp_path: Path) -> None:
        ds = ann.from_frame(_regions_frame(n=6), REGIONS, label=LABEL)
        store_a, store_b = tmp_path / "a.zarr", tmp_path / "b.zarr"
        for store, chunk in ((store_a, 2), (store_b, 3)):
            ds.to_zarr(
                str(store),
                group="regions/gen",
                mode="w-",
                consolidated=False,
                zarr_format=3,
                encoding={str(name): {"chunks": (chunk,)} for name in ds.variables},
            )
        read_a = ann.read(str(store_a), "regions/gen", REGIONS, label="a")
        read_b = ann.read(str(store_b), "regions/gen", REGIONS, label="b")
        assert ann.annotation_digest(read_a, REGIONS) == ann.annotation_digest(read_b, REGIONS)

    def test_unchanged_by_variable_insertion_order(self) -> None:
        frame = _regions_frame(alpha=[1, 2, 3], zeta=[4, 5, 6])
        ds1 = ann.from_frame(frame, REGIONS, label=LABEL)
        reordered = frame[["id", "chromosome", "start", "end", "zeta", "alpha"]]
        ds2 = ann.from_frame(reordered, REGIONS, label=LABEL)
        assert ann.annotation_digest(ds1, REGIONS) == ann.annotation_digest(ds2, REGIONS)

    def test_changed_by_value(self) -> None:
        frame = _regions_frame()
        ds1 = ann.from_frame(frame, REGIONS, label=LABEL)
        changed = frame.copy()
        changed.loc[0, "start"] = 9999
        ds2 = ann.from_frame(changed, REGIONS, label=LABEL)
        assert ann.annotation_digest(ds1, REGIONS).sha256 != ann.annotation_digest(ds2, REGIONS).sha256

    def test_changed_by_dtype(self) -> None:
        frame = _regions_frame()
        ds1 = ann.from_frame(frame, REGIONS, label=LABEL)
        narrowed = frame.copy()
        narrowed["start"] = narrowed["start"].astype(np.int32)
        ds2 = ann.from_frame(narrowed, REGIONS, label=LABEL)
        assert ann.annotation_digest(ds1, REGIONS).sha256 != ann.annotation_digest(ds2, REGIONS).sha256

    def test_changed_by_variable_rename(self) -> None:
        frame = _regions_frame(score=[1.0, 2.0, 3.0])
        ds1 = ann.from_frame(frame, REGIONS, label=LABEL)
        renamed = frame.rename(columns={"score": "score2"})
        ds2 = ann.from_frame(renamed, REGIONS, label=LABEL)
        assert ann.annotation_digest(ds1, REGIONS).sha256 != ann.annotation_digest(ds2, REGIONS).sha256

    def test_changed_by_row_order(self) -> None:
        frame = _regions_frame()
        ds1 = ann.from_frame(frame, REGIONS, label=LABEL)
        reversed_frame = frame.iloc[::-1].reset_index(drop=True)
        ds2 = ann.from_frame(reversed_frame, REGIONS, label=LABEL)
        assert ann.annotation_digest(ds1, REGIONS).sha256 != ann.annotation_digest(ds2, REGIONS).sha256

    def test_canonicalizes_nan_payloads(self) -> None:
        ds1 = ann.from_frame(_regions_frame(score=[1.0, np.nan, 3.0]), REGIONS, label=LABEL)
        ds2 = ds1.copy(deep=True)
        # A different NaN bit pattern than the one produced by `np.nan`.
        alt_nan = np.frombuffer(np.uint64(0x7FF8000000000001).tobytes(), dtype=np.float64)[0]
        values = ds2["score"].values.astype(np.float64).copy()
        values[1] = alt_nan
        ds2["score"] = (ds2["score"].dims, values)
        assert ann.annotation_digest(ds1, REGIONS) == ann.annotation_digest(ds2, REGIONS)


class TestRoundTrip:
    """Writing and reading back an annotation must not corrupt zero-like values."""

    def test_preserves_zero_and_empty_string(self, tmp_path: Path) -> None:
        frame = _regions_frame()
        frame["start"] = [0, 0, 0]
        frame["chromosome"] = ["", "chr2", ""]
        ds = ann.from_frame(frame, REGIONS, label=LABEL)
        store = tmp_path / "store.zarr"
        ann.write(ds, str(store), "regions/gen", REGIONS)
        read_ds = ann.read(str(store), "regions/gen", REGIONS, label=LABEL)
        assert read_ds["start"].values.tolist() == [0, 0, 0]
        assert read_ds["chromosome"].values.tolist() == ["", "chr2", ""]

    def test_preserves_nan_float(self, tmp_path: Path) -> None:
        frame = _regions_frame(score=[1.0, np.nan, 3.0])
        ds = ann.from_frame(frame, REGIONS, label=LABEL)
        store = tmp_path / "store.zarr"
        ann.write(ds, str(store), "regions/gen", REGIONS)
        read_ds = ann.read(str(store), "regions/gen", REGIONS, label=LABEL)
        values = read_ds["score"].values
        assert np.isnan(values[1])
        assert values[[0, 2]].tolist() == [1.0, 3.0]
