"""Fit CREsted-style peak scaling through the shared target-processing contracts."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray

import regrex
from regrex.data.targets.specificity import compute_offset_gini
from regrex.data.targets.target_processing import (
    TARGET_PROCESSING_SCHEMA_VERSION,
    TargetChunkSource,
    TargetStageRecord,
)
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _fail(message: str) -> ValueError:
    logger.error(message)
    return ValueError(message)


@dataclass(frozen=True)
class PeakNormalization:
    """Immutable fitted per-track scaling, reconstructible from its stage record.

    Fit on scalar peaks with :class:`PeakNormalizationFitter`; application is elementwise
    on ``(B, output_bins, C)`` so masked :class:`TargetPipeline` execution can gather
    valid bins. Forward multiplies by the weights; inverse divides, without clipping.
    Floating-point input dtype and device are preserved. Neither path mutates input.
    """

    record: TargetStageRecord
    weights: tuple[float, ...] = field(init=False)

    def __post_init__(self) -> None:
        if (
            self.record.name != "peak_normalization"
            or self.record.implementation_version != "1"
            or self.record.application != "per_track"
            or self.record.inverse_kind != "exact"
            or self.record.fit_scope not in ("dataset", "train")
            or self.record.input_space == self.record.output_space
        ):
            raise _fail(
                "Invalid CREsted normalization stage contract; use a record produced by PeakNormalizationFitter."
            )
        values = self.record.parameters.get("weights")
        if (
            not isinstance(values, Sequence)
            or isinstance(values, str | bytes)
            or len(values) != len(self.record.track_names)
            or any(
                isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0
                for value in values
            )
        ):
            raise _fail("CREsted weights must contain one finite positive number per ordered track.")
        object.__setattr__(self, "weights", tuple(float(value) for value in values))

    def _apply(self, x: torch.Tensor, *, inverse: bool) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != len(self.weights):
            raise _fail(
                f"CREsted scaling expects (B, output_bins, C) with C={len(self.weights)}; got {tuple(x.shape)}."
            )
        if not x.is_floating_point() or not torch.isfinite(x).all():
            raise _fail("CREsted scaling requires finite floating-point values; mask invalid bins with TargetPipeline.")
        # A weight can exceed the input dtype's range even when the scaled value fits.
        compute_dtype = torch.float32 if x.device.type == "mps" else torch.float64
        weights = x.new_tensor(self.weights, dtype=compute_dtype).reshape(1, 1, -1)
        if not torch.isfinite(weights).all() or (weights <= 0).any():
            raise _fail("CREsted weights exceed the device's compute precision; use a device that supports float64.")
        values = x.to(dtype=compute_dtype)
        result = (values / weights if inverse else values * weights).to(dtype=x.dtype)
        if not torch.isfinite(result).all():
            raise _fail("CREsted scaling overflowed; use a higher-precision input dtype.")
        return result

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scale ``(B, output_bins, C)`` values without changing their shape."""
        return self._apply(x, inverse=False)

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Undo scaling up to floating-point rounding; no clipping is applied."""
        return self._apply(x, inverse=True)


@dataclass(frozen=True, kw_only=True)
class PeakNormalizationFitter:
    """Fit CREsted-style weights from an explicitly selected scalar-peak population.

    The caller supplies a reusable source containing exactly the fitting rows.
    ``fit_scope`` declares dataset-wide or training-only fitting; ``fit_population``
    identifies the dataset revision and row selection (including split, if used).
    No splitting or population inference happens here. Invalid bins are excluded.

    Per track, retain ``floor(eligible_peaks * top_k_percent)`` highest peaks above
    ``peak_threshold``, then retain those with Gini strictly below population mean
    minus ``gini_std_threshold`` population standard deviations. Scale their mean
    to the largest such mean across tracks. Gini uses CREsted's ``1e-7`` offset;
    unlike CREsted's reversed sort, equal peaks prefer earlier source rows.

    Two source passes retain one Gini score per valid row plus top candidates, not
    the complete target matrix. A content digest detects source changes between
    passes. Fitting is an offline CPU operation; applying the result is differentiable.
    """

    input_space: str
    output_space: str
    fit_scope: Literal["dataset", "train"]
    fit_population: str
    peak_threshold: float = 0.0
    gini_std_threshold: float = 1.0
    top_k_percent: float = 0.01

    def __post_init__(self) -> None:
        if self.fit_scope not in ("dataset", "train"):
            raise _fail("fit_scope must explicitly be 'dataset' or 'train'.")
        for name in ("input_space", "output_space", "fit_population"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise _fail(f"{name} must be a nonempty explicit declaration.")
        if self.input_space == self.output_space:
            raise _fail("CREsted input_space and output_space must differ to identify the processing step.")
        for name in ("peak_threshold", "gini_std_threshold", "top_k_percent"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise _fail(f"{name} must be finite and nonnegative.")
        if not 0 < self.top_k_percent <= 1:
            raise _fail("top_k_percent must be a fraction in (0, 1].")

    def _matrices(self, source: TargetChunkSource, tracks: tuple[str, ...]) -> Iterator[NDArray[np.float64]]:
        if source.target_space != self.input_space or source.track_names != tracks:
            raise _fail("Fitting source space or ordered tracks changed; supply a stable, unprocessed source.")
        for chunk in source.iter_chunks():
            values = chunk.values
            if values.shape[1:] != (1, len(tracks)):
                raise _fail(f"CREsted fitting requires scalar targets (B, 1, C); got {tuple(values.shape)}.")
            if not values.is_floating_point():
                raise _fail("CREsted fitting requires floating-point continuous measurements.")
            matrix = values[:, 0, :]
            if chunk.valid_mask is not None:
                matrix = matrix[chunk.valid_mask[:, 0]]
            if not torch.isfinite(matrix).all() or (matrix < 0).any():
                raise _fail("CREsted fitting requires finite nonnegative valid targets; repair values or masks.")
            yield matrix.detach().to(device="cpu", dtype=torch.float64).numpy()

    def fit(
        self,
        source: TargetChunkSource,
        *,
        specificity_scores: NDArray[np.float32] | None = None,
        specificity_method: str = "offset_gini",
    ) -> PeakNormalization:
        """Fit the supplied population; optional precomputed scores follow valid rows in source order."""
        tracks = source.track_names
        if not tracks or any(not name for name in tracks) or len(set(tracks)) != len(tracks):
            raise _fail("CREsted fitting requires nonempty, unique, ordered track names.")
        eligible = np.zeros(len(tracks), dtype=np.int64)
        n_rows = 0
        scores: list[NDArray[np.float32]] = []
        first_digest = hashlib.sha256()
        for matrix in self._matrices(source, tracks):
            first_digest.update(matrix.astype("<f8", copy=False).tobytes())
            if specificity_scores is None:
                scores.append(compute_offset_gini(matrix))
            n_rows += len(matrix)
            eligible += (matrix > self.peak_threshold).sum(axis=0)
        if not n_rows:
            raise _fail("CREsted fitting population has no valid rows; check the selection and validity mask.")
        gini = np.concatenate(scores) if specificity_scores is None else np.array(specificity_scores, copy=True)
        del scores
        if gini.shape != (n_rows,) or not np.isfinite(gini).all():
            raise _fail("Specificity scores must be finite and aligned to the valid fitting rows.")
        threshold = float(gini.mean() - self.gini_std_threshold * gini.std())
        counts = np.floor(eligible * self.top_k_percent).astype(np.int64)
        if (counts == 0).any():
            missing = [name for name, count in zip(tracks, counts, strict=True) if count == 0]
            raise _fail(f"Top fraction selects no peaks for {missing}; increase top_k_percent or lower peak_threshold.")

        top_values = [np.empty(0, dtype=np.float64) for _ in tracks]
        top_rows = [np.empty(0, dtype=np.int64) for _ in tracks]
        second_digest = hashlib.sha256()
        offset = 0
        for matrix in self._matrices(source, tracks):
            second_digest.update(matrix.astype("<f8", copy=False).tobytes())
            for index, count in enumerate(counts):
                rows = np.flatnonzero(matrix[:, index] > self.peak_threshold)
                values = np.concatenate((top_values[index], matrix[rows, index]))
                indices = np.concatenate((top_rows[index], rows + offset))
                order = np.lexsort((indices, -values))[:count]
                top_values[index], top_rows[index] = values[order], indices[order]
            offset += len(matrix)
        if offset != len(gini) or first_digest.digest() != second_digest.digest():
            raise _fail("Fitting source changed between passes; supply a repeatable, immutable population.")

        means = np.empty(len(tracks), dtype=np.float64)
        broad_counts: list[int] = []
        for index, name in enumerate(tracks):
            broad = gini[top_rows[index]] < threshold
            if not broad.any():
                raise _fail(
                    f"No low-Gini top peaks remain for track {name!r}; "
                    "decrease gini_std_threshold or increase top_k_percent."
                )
            broad_counts.append(int(broad.sum()))
            selected = top_values[index][broad]
            # Scale before averaging to avoid overflow in the sum of large finite peaks.
            maximum = selected.max()
            means[index] = maximum * (selected / maximum).mean()
        with np.errstate(over="ignore"):
            weights = means.max() / means
        if not np.isfinite(weights).all():
            raise _fail("CREsted reference means imply nonfinite weights; check the input signal scales.")
        record = TargetStageRecord(
            {
                "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
                "name": "peak_normalization",
                "implementation_version": "1",
                "input_space": self.input_space,
                "output_space": self.output_space,
                "inverse_kind": "exact",
                "application": "per_track",
                "fit_scope": self.fit_scope,
                "track_names": list(tracks),
                "generator": "regrex.data.targets.peak_normalization:PeakNormalizationFitter",
                "regrex_version": regrex.__version__,
                "parameters": {
                    "fit_population": self.fit_population,
                    "fit_values_sha256": first_digest.hexdigest(),
                    "n_valid_rows": len(gini),
                    "peak_threshold": self.peak_threshold,
                    "gini_std_threshold": self.gini_std_threshold,
                    "top_k_percent": self.top_k_percent,
                    "gini_threshold": threshold,
                    "specificity_method": "offset_gini" if specificity_scores is None else specificity_method,
                    "specificity_scores_sha256": hashlib.sha256(gini.astype("<f4", copy=False).tobytes()).hexdigest(),
                    "eligible_peak_counts": eligible.tolist(),
                    "top_peak_counts": counts.tolist(),
                    "broad_top_peak_counts": broad_counts,
                    "top_peak_means": means.tolist(),
                    "weights": weights.tolist(),
                },
            }
        )
        return PeakNormalization(record)
