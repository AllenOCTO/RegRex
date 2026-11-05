"""Tests for :mod:`regrex.data.storage.annotations`: schema validation, digesting and I/O."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from regrex.data.storage import annotations as ann
from regrex.data.storage.annotations import SEQUENCES, InvalidAnnotationError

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


def _tracks(**variables: tuple[list[object], str | None]) -> xr.Dataset:
    """A tracks annotation with three tracks and ``name=(values, role)`` variables."""
    data_vars = {
        name: ("track", np.asarray(values), {"description": f"Test {name}.", "role": role})
        for name, (values, role) in variables.items()
    }
    for variable in data_vars.values():
        if variable[2]["role"] is None:
            del variable[2]["role"]
    return xr.Dataset(
        data_vars, coords={"track": np.array(["t0", "t1", "t2"], dtype=object)}, attrs={"description": "Tracks."}
    )


class TestStrandRole:
    """The ``strand`` role: tracks only, at most once, BED strand strings."""

    def test_accepts_bed_strand_values_on_tracks(self) -> None:
        validated = ann.validate(_tracks(strand=(["+", "-", "."], "strand")), ann.TRACKS, label=LABEL)
        assert validated["strand"].attrs["role"] == ann.ROLE_STRAND
        assert ann.strand_variable({"strand": "strand", "assay": None}, ann.TRACKS, label=LABEL) == "strand"
        assert ann.strand_variable({"assay": None}, ann.TRACKS, label=LABEL) is None

    @pytest.mark.parametrize(
        ("values", "match"),
        [
            (["+", "forward", "."], r"unknown strand value\(s\) \['forward'\]"),
            ([1, 0, 1], "must hold strings"),
        ],
    )
    def test_rejects_invalid_strand_values(self, values: list[object], match: str) -> None:
        with pytest.raises(InvalidAnnotationError, match=match):
            ann.validate(_tracks(strand=(values, "strand")), ann.TRACKS, label=LABEL)

    def test_rejects_two_strand_roles(self) -> None:
        tracks = _tracks(strand=(["+", "-", "."], "strand"), orientation=([".", ".", "."], "strand"))
        with pytest.raises(InvalidAnnotationError, match=r"at most one.*\['orientation', 'strand'\]"):
            ann.validate(tracks, ann.TRACKS, label=LABEL)

    def test_rejects_strand_role_on_sequences(self) -> None:
        with pytest.raises(InvalidAnnotationError, match="applies only to tracks"):
            _from(_sequences_frame(strand=["+", "-", "."]), strand=ann.VariableInfo("Strand.", role=ann.ROLE_STRAND))

    def test_role_values_are_checked_by_one_shared_rule(self) -> None:
        ann.check_role_values(LABEL, ann.ROLE_SPLIT, np.array(["train", "unassigned"], dtype=object))
        ann.check_role_values(LABEL, None, np.array([1, 2]))
        with pytest.raises(InvalidAnnotationError, match=r"unknown split value\(s\) \['fold_1'\]"):
            ann.check_role_values(LABEL, ann.ROLE_SPLIT, np.array(["train", "fold_1"], dtype=object))


class TestExistingDigestsUnchanged:
    """Adding the strand role must not change the digest of annotations written before it."""

    def test_digests_match_values_pinned_before_the_strand_role(self) -> None:
        sequences = xr.Dataset(
            {
                "chromosome": ("sequence", np.array(["chr1", "chr2"], dtype=object), {"role": "coordinate"}),
                "start": ("sequence", np.array([0, 10]), {"role": "coordinate"}),
                "end": ("sequence", np.array([5, 20]), {"role": "coordinate"}),
                "fold": ("sequence", np.array(["train", "val"], dtype=object), {"role": "split"}),
                "gc": ("sequence", np.array([0.5, np.nan]), {}),
            },
            coords={"sequence": np.array(["a", "b"], dtype=object)},
        )
        tracks = xr.Dataset(
            {"assay": ("track", np.array(["atac", "rna"], dtype=object), {})},
            coords={"track": np.array(["t0", "t1"], dtype=object)},
        )

        # Computed with the annotation schema at 4ffbfb25, before the strand role existed.
        assert (
            ann.annotation_digest(sequences, SEQUENCES).sha256
            == "4996d7f7e423bfba407673025aa79a378b9d13636ad3f15a4810ad6122b012b6"
        )
        assert (
            ann.annotation_digest(tracks, ann.TRACKS).sha256
            == "1e8847459fe9ee8af9b0974ee70c9a55e090bedf3a3e7ac43f06023361bf5453"
        )


class TestDeclaredTargetInvalidity:
    """The geometry name rule; its parity with the loader is checked in ``test_dataset.py``."""

    @pytest.mark.parametrize(
        ("names", "expected"),
        [
            ((), False),
            (("left_pad", "right_pad"), False),
            (ann.GEOMETRY_VARIABLES, True),
            ((*ann.GEOMETRY_VARIABLES, "gc"), True),
        ],
    )
    def test_true_only_with_all_four_geometry_names(self, names: tuple[str, ...], expected: bool) -> None:
        assert ann.declared_target_invalidity(names, label=LABEL) is expected

    @pytest.mark.parametrize(
        ("names", "match"),
        [
            (("left_pad",), r"incomplete padding metadata; missing \['right_pad'\]"),
            (("left_pad", "right_pad", "tgt_n_left_invalid"), "incomplete target-invalidity metadata"),
            (ann.TARGET_INVALIDITY_VARIABLES, "requires both 'left_pad' and 'right_pad'"),
        ],
    )
    def test_rejects_partial_geometry_sets(self, names: tuple[str, ...], match: str) -> None:
        with pytest.raises(InvalidAnnotationError, match=match):
            ann.declared_target_invalidity(names, label=LABEL)
