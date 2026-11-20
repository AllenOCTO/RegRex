"""Numerical and provenance tests for the shared CREsted processing stage."""

import json
from collections.abc import Iterator
from dataclasses import dataclass, replace

import pytest
import torch

from regrex.data.targets.peak_normalization import PeakNormalization, PeakNormalizationFitter
from regrex.data.targets.target_processing import TargetChunk, TargetPipeline, TargetStageRecord
from regrex.data.targets.target_transforms import build_target_transform


@dataclass
class PeakSource:
    values: torch.Tensor
    chunk_size: int = 2
    mask: torch.Tensor | None = None
    target_space: str = "cpm"
    track_names: tuple[str, ...] = ("high", "middle", "low")

    def iter_chunks(self) -> Iterator[TargetChunk]:
        for start in range(0, len(self.values), self.chunk_size):
            stop = start + self.chunk_size
            yield TargetChunk(self.values[start:stop], None if self.mask is None else self.mask[start:stop])


@pytest.fixture
def source() -> PeakSource:
    values = torch.tensor([[10, 5, 2.5], [9, 4.5, 2.25], [20, 0, 0], [0, 10, 0], [0, 0, 5]], dtype=torch.float64)
    return PeakSource(values[:, None, :])


@pytest.fixture
def fitter() -> PeakNormalizationFitter:
    return PeakNormalizationFitter(
        input_space="cpm",
        output_space="normalized_cpm",
        fit_scope="train",
        fit_population="synthetic-v1/split=train",
        gini_std_threshold=0,
        top_k_percent=1,
    )


def test_fit_numerics_chunking_and_source_preservation(source: PeakSource, fitter: PeakNormalizationFitter) -> None:
    original = source.values.clone()
    full = fitter.fit(replace(source, chunk_size=len(source.values)))
    chunked = fitter.fit(source)
    torch.testing.assert_close(torch.tensor(chunked.weights), torch.tensor([1.0, 2.0, 4.0]))
    assert full.record == chunked.record
    assert TargetPipeline([full]).fingerprint == TargetPipeline([chunked]).fingerprint
    torch.testing.assert_close(source.values, original)
    assert chunked.record.parameters["top_peak_means"] == (9.5, 4.75, 2.375)


def test_pipeline_masks_roundtrip_and_gradients(source: PeakSource, fitter: PeakNormalizationFitter) -> None:
    invalid = torch.full((1, 1, 3), float("nan"), dtype=torch.float64)
    values = torch.cat((source.values, invalid))
    mask = torch.tensor([[True]] * len(source.values) + [[False]])
    transform = fitter.fit(replace(source, values=values, mask=mask))
    assert transform.record == fitter.fit(source).record
    restored = PeakNormalization(TargetStageRecord.from_dict(json.loads(json.dumps(transform.record.to_dict()))))
    pipeline = TargetPipeline([restored])
    result = pipeline.forward_chunk(TargetChunk(values, mask))
    torch.testing.assert_close(result.values[:-1], source.values * torch.tensor([1.0, 2.0, 4.0]))
    assert torch.isnan(result.values[-1]).all()
    torch.testing.assert_close(pipeline.inverse(result.values[:-1]), source.values)
    x = source.values.clone().requires_grad_()
    pipeline.forward(x).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([1.0, 2.0, 4.0], dtype=x.dtype).expand_as(x))
    assert build_target_transform(restored, source.track_names) is restored
    with pytest.raises(ValueError, match="different tracks"):
        build_target_transform(restored, tuple(reversed(source.track_names)))


def test_fit_population_is_explicit_and_weights_reused(source: PeakSource, fitter: PeakNormalizationFitter) -> None:
    fitted = fitter.fit(source)
    other_scope = replace(fitter, fit_scope="dataset", fit_population="synthetic-v1/all").fit(source)
    assert TargetPipeline([fitted]).fingerprint != TargetPipeline([other_scope]).fingerprint
    heldout = torch.tensor([[[30.0, 3.0, 1.0]]])
    torch.testing.assert_close(fitted.forward(heldout), torch.tensor([[[30.0, 6.0, 4.0]]]))
    with pytest.raises(ValueError, match="space"):
        fitter.fit(replace(source, target_space=fitted.record.output_space))


def test_fraction_selects_top_peaks_before_gini_filter(source: PeakSource, fitter: PeakNormalizationFitter) -> None:
    fitted = replace(fitter, top_k_percent=0.67).fit(source)
    assert fitted.record.parameters["top_peak_counts"] == (2, 2, 2)
    assert fitted.record.parameters["broad_top_peak_counts"] == (1, 1, 1)
    assert fitted.record.parameters["top_peak_means"] == (10.0, 5.0, 2.5)


@pytest.mark.parametrize("chunk_size", [1, 2, 4])
def test_tied_top_peaks_prefer_earlier_source_rows(fitter: PeakNormalizationFitter, chunk_size: int) -> None:
    # CREsted's reversed sort picks the second tied row here, which fails the Gini cutoff.
    values = torch.tensor([[10, 10, 10], [10, 0, 0], [0, 1, 1]], dtype=torch.float64)[:, None, :]
    source = PeakSource(values, chunk_size=chunk_size)
    top_one = replace(fitter, top_k_percent=0.5)
    assert top_one.fit(source).weights == (1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="No low-Gini"):
        top_one.fit(replace(source, values=values[[1, 0, 2]]))


def test_gini_offset_distinguishes_weak_peaks_with_equal_track_ratios(fitter: PeakNormalizationFitter) -> None:
    # CREsted selects the weaker row on both tracks; the offset affects Gini, not peak means.
    values = torch.tensor([[[1e-8, 5e-9]], [[2e-8, 1e-8]]], dtype=torch.float64)
    fitted = fitter.fit(PeakSource(values, track_names=("high", "low")))
    assert fitted.weights == (1.0, 2.0)
    assert fitted.record.parameters["top_peak_means"] == (1e-8, 5e-9)


def test_fit_values_affect_provenance_even_when_weights_match(
    source: PeakSource, fitter: PeakNormalizationFitter
) -> None:
    first = fitter.fit(source)
    scaled = fitter.fit(replace(source, values=source.values * 2))
    assert first.weights == scaled.weights
    assert first.record.parameters["fit_values_sha256"] != scaled.record.parameters["fit_values_sha256"]
    assert TargetPipeline([first]).fingerprint != TargetPipeline([scaled]).fingerprint


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"top_k_percent": 0.1}, "selects no peaks"),
        ({"gini_std_threshold": 100}, "No low-Gini"),
        ({"top_k_percent": 0}, "fraction"),
        ({"peak_threshold": float("nan")}, "finite"),
        ({"fit_population": ""}, "nonempty"),
        ({"fit_scope": "implicit"}, "fit_scope"),
    ],
)
def test_invalid_fit_choices(source: PeakSource, fitter: PeakNormalizationFitter, changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        replace(fitter, **changes).fit(source)


@pytest.mark.parametrize("bad_value", [-1.0, float("nan"), float("inf")])
def test_invalid_valid_measurements(source: PeakSource, fitter: PeakNormalizationFitter, bad_value: float) -> None:
    source.values[0, 0, 0] = bad_value
    with pytest.raises(ValueError, match="finite nonnegative"):
        fitter.fit(source)


def test_rejects_non_scalar_and_empty_fit_population(source: PeakSource, fitter: PeakNormalizationFitter) -> None:
    with pytest.raises(ValueError, match="scalar targets"):
        fitter.fit(replace(source, values=source.values.expand(-1, 2, -1)))
    with pytest.raises(ValueError, match="no valid rows"):
        fitter.fit(replace(source, mask=torch.zeros(source.values.shape[:2], dtype=torch.bool)))


def test_changed_source_is_not_silently_refitted(source: PeakSource, fitter: PeakNormalizationFitter) -> None:
    class ChangingSource(PeakSource):
        def iter_chunks(self) -> Iterator[TargetChunk]:
            yield from super().iter_chunks()
            self.values *= 2

    with pytest.raises(ValueError, match="changed between passes"):
        fitter.fit(ChangingSource(source.values.clone()))


def test_record_rejects_invalid_weights(source: PeakSource, fitter: PeakNormalizationFitter) -> None:
    serialized = fitter.fit(source).record.to_dict()
    serialized["parameters"]["weights"] = [1, 0, 4]
    with pytest.raises(ValueError, match="finite positive"):
        PeakNormalization(TargetStageRecord(serialized))


def test_application_rejects_overflow(source: PeakSource, fitter: PeakNormalizationFitter) -> None:
    transform = fitter.fit(source)
    values = torch.full((1, 1, 3), torch.finfo(torch.float32).max)
    with pytest.raises(ValueError, match="overflowed"):
        transform.forward(values)


def test_float16_scaling_with_large_weights(fitter: PeakNormalizationFitter) -> None:
    values = torch.tensor([[[10, 1e-4]], [[20, 0]], [[0, 10]]], dtype=torch.float64)
    transform = fitter.fit(PeakSource(values, track_names=("high", "low")))
    x = torch.tensor([[[1, 1e-4]]], dtype=torch.float16)
    expected = torch.tensor([[[1, 10]]], dtype=torch.float16)
    scaled = TargetPipeline([transform]).forward(x)
    torch.testing.assert_close(scaled, expected, rtol=0, atol=0)
    torch.testing.assert_close(transform.inverse(scaled), x, rtol=0, atol=0)
