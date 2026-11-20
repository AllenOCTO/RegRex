"""Published specificity and peak-normalization round trips on scalar Zarr stores."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regrex import Data
from regrex.api import data as data_api
from regrex.data.storage.annotation_access import set_annotation_variables
from regrex.data.storage.annotations import AnnotationVariable, InvalidAnnotationError
from regrex.utils.sequence_encoding import NUC_TO_IDX


def _peaks(path: Path, values: np.ndarray, *, invalid: int | None = None) -> Data:
    rows, tracks = values.shape
    sequences = pd.DataFrame({"id": [f"peak{i}" for i in range(rows)]})
    data = Data.from_arrays(
        seq=np.full((rows, 8), NUC_TO_IDX["A"], dtype=np.int8),
        targets=values[:, None, :],
        tracks=pd.DataFrame({"track_id": list("abc"[:tracks])}),
        sequences=sequences,
        species="human",
        target_metadata={"target": {"kind": "continuous"}},
        duplicate_sequence_policy="allow",
    ).to_zarr(path)
    if invalid is None:
        return data
    counts = np.zeros(rows, dtype=np.int32)
    counts[invalid] = 1
    set_annotation_variables(
        path,
        "human",
        "sequences",
        {
            "left_pad": AnnotationVariable(counts, description="Left sequence padding in bases."),
            "right_pad": AnnotationVariable(np.zeros_like(counts), description="Right sequence padding in bases."),
            "tgt_n_left_invalid": AnnotationVariable(counts, description="Invalid left target bins."),
            "tgt_n_right_invalid": AnnotationVariable(np.zeros_like(counts), description="Invalid right target bins."),
        },
        produced_by=__name__,
    )
    return Data(path)


@pytest.mark.parametrize("fill", [0.0, np.nan])
def test_publication_excludes_invalid_fill_without_losing_row_alignment(tmp_path: Path, fill: float) -> None:
    data = _peaks(tmp_path / "masked.zarr", np.array([[1, 1], [fill, fill], [3, 1], [1, 0]]), invalid=1)
    scores, meta = data.compute_specificity(method="proportion", std_threshold=0, chunk_size=2, persist=True)
    assert meta["n_valid"] == 3 and meta["n_total"] == 4
    assert meta["score_threshold"] == 0.75
    assert scores.id.tolist() == ["peak0", "peak1", "peak2", "peak3"]
    stored = Data(tmp_path / "masked.zarr").sequences
    assert stored.id.tolist() == scores.id.tolist()
    np.testing.assert_equal(stored.specificity_score.to_numpy(), np.array([0.5, np.nan, 0.75, 1.0]))
    assert stored.is_specific.tolist() == [False, False, False, True]
    weights = data.fit_peak_normalization(
        input_space="raw",
        output_space="scaled",
        fit_scope="dataset",
        fit_population="all",
        gini_std_threshold=0,
        top_k_percent=1,
        return_weights=True,
    )
    assert weights == {"a": 1.0, "b": 1.0}
    np.testing.assert_equal(data.isel(sequences=[1]).normalized_target(), np.full((1, 1, 2), fill))


def test_overwrite_refreshes_existing_selected_view_and_conflict_does_not_read_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _peaks(tmp_path / "overwrite.zarr", np.array([[1.0, 1], [3, 1], [1, 0]]))
    data.compute_specificity(method="proportion", std_threshold=0, persist=True)
    selected = data.isel(sequences=[2, 0])
    assert selected.sequences.is_specific.tolist() == [True, False]
    data.compute_specificity(method="proportion", std_threshold=3, persist=True, overwrite=True)
    assert selected.sequences.is_specific.tolist() == [False, False]

    def forbid_read(*args: object, **kwargs: object) -> None:
        pytest.fail("Existing output must be detected before reading targets")

    monkeypatch.setattr(data_api, "read_target", forbid_read)
    with pytest.raises(InvalidAnnotationError, match="overwrite=True"):
        data.compute_specificity(persist=True)


def test_float64_gini_survives_publication_and_identity_selections(tmp_path: Path) -> None:
    path = tmp_path / "precision.zarr"
    values = np.array([[100, 50], [200, 100], [400, 200], [800, 400]], dtype=np.float64)
    full = _peaks(path, values).isel(sequences=range(4), tracks=range(2))
    full.compute_specificity(persist=True)
    reopened = Data(path).isel(sequences=range(4), tracks=range(2))
    scores = reopened.sequences.specificity_score.to_numpy()
    assert scores.dtype == np.float64
    assert len(np.unique(scores.astype(np.float32))) == 1
    assert (scores < scores.mean() - scores.std()).tolist() == [True, False, False, False]
    assert reopened.fit_peak_normalization(
        input_space="raw",
        output_space="scaled",
        fit_scope="dataset",
        fit_population="all",
        gini_std_threshold=1,
        top_k_percent=1,
        return_weights=True,
    ) == {"a": 1.0, "b": 2.0}
    np.testing.assert_allclose(reopened.normalized_target()[:, 0, :], values * [1, 2])
    with pytest.raises(ValueError, match="store order"):
        reopened.isel(tracks=[1, 0]).normalized_target()


@pytest.mark.parametrize(("method", "expected"), [("gini", [1.0, 6.0, 9.0]), ("proportion", [1.0, 2.0, 30.0])])
def test_saved_method_selects_different_broad_peaks_and_scales_heldout(
    tmp_path: Path, method: str, expected: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "method.zarr"
    data = _peaks(path, np.array([[5.0, 5.0, 0.5], [6.0, 2.0, 2.0], [1.0, 2.0, 3.0]]))
    data.compute_specificity(method=method, persist=True)
    # Of the two fitting rows, the first has lower max/sum, the second lower Gini.
    # With all peaks eligible and the cutoff at the mean, just that row sets the weights.
    Data(path).isel(sequences=[1, 0]).fit_peak_normalization(
        input_space="raw",
        output_space="scaled",
        fit_scope="train",
        fit_population="peak1, peak0",
        gini_std_threshold=0,
        top_k_percent=1,
    )
    read_target = data_api.read_target
    sizes = []

    def record_read(*args, **kwargs):
        values = read_target(*args, **kwargs)
        sizes.append(len(values))
        return values

    monkeypatch.setattr(data_api, "read_target", record_read)
    values = Data(path).isel(sequences=[2, 0, 1]).normalized_target(chunk_size=2)
    assert sizes == [2, 1]
    np.testing.assert_allclose(values[0, 0], expected)
