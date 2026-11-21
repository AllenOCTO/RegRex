"""Per-model peak accessibility reports from paired Stage 1 predictions and targets."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colormaps
from scipy.stats import pearsonr, rankdata

from regrex.evaluation.prediction_cache import PredBundle, _validate_bundle
from regrex.evaluation.predictor import masked_bin_mean
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

_REPORT_HASH_HEX_LENGTH = 12
_MAX_REPORT_LABEL_LENGTH = 80


@dataclass
class AccessibilityConfig:
    """Options for correlations across peaks, not across bins within a peak.

    ``tracks`` selects an ordered subset for every report artifact; otherwise all
    model tracks are used. Plot sampling never changes the reported statistics.
    ``max_scatter_points=None`` plots all paired values without sampling.
    """

    correlation_method: str = "pearson"
    log_transform: bool = True
    tracks: list[str] | None = None
    vmin: float = 0.0
    vmax: float = 1.0
    cmap: str = "viridis"
    density_indication: bool = True
    identity_line: bool = True
    square: bool = True
    scatter_per_track: bool = False
    max_scatter_points: int | None = 50000
    scatter_gridsize: int = 60
    heatmap_size: float = 12.0
    label_fontsize: float = 5.0
    title_fontsize: float = 10.0
    scatter_size: list[float] = field(default_factory=lambda: [7.0, 6.0])
    scatter_fontsize: float = 9.0
    scatter_point_size: float = 3.0
    scatter_alpha: float = 0.3
    scatter_padding: float = 0.03
    dpi: int = 200

    def __post_init__(self) -> None:
        """Reject invalid options before inference or plotting."""
        error = None
        if self.correlation_method not in ("pearson", "spearman"):
            error = "accessibility.correlation_method must be 'pearson' or 'spearman'"
        elif not (-1 <= self.vmin < self.vmax <= 1):
            error = "accessibility requires -1 <= vmin < vmax <= 1"
        elif self.cmap not in colormaps:
            error = f"accessibility.cmap is not a registered matplotlib colormap: {self.cmap!r}"
        elif isinstance(self.dpi, bool) or not isinstance(self.dpi, int) or self.dpi <= 0:
            error = "accessibility.dpi must be a positive integer"
        elif (
            isinstance(self.scatter_gridsize, bool)
            or not isinstance(self.scatter_gridsize, int)
            or self.scatter_gridsize < 2
        ):
            # One hexagon column leaves matplotlib no vertical divisions to bin into.
            error = "accessibility.scatter_gridsize must be an integer of at least 2"
        elif self.max_scatter_points is not None and (
            isinstance(self.max_scatter_points, bool)
            or not isinstance(self.max_scatter_points, int)
            or self.max_scatter_points <= 0
        ):
            error = "accessibility.max_scatter_points must be null (all values) or a positive integer"
        elif len(self.scatter_size) != 2:
            error = "accessibility.scatter_size must have two values: width and height"
        elif any(
            not np.isfinite(value) or value <= 0
            for value in (
                self.heatmap_size,
                self.label_fontsize,
                self.title_fontsize,
                *self.scatter_size,
                self.scatter_fontsize,
                self.scatter_point_size,
            )
        ):
            error = "accessibility plot sizes and fonts must be finite and positive"
        elif not 0 < self.scatter_alpha <= 1 or not np.isfinite(self.scatter_padding) or self.scatter_padding < 0:
            error = "accessibility requires 0 < scatter_alpha <= 1 and finite scatter_padding >= 0"
        elif self.tracks is not None and (
            not self.tracks or len(set(self.tracks)) != len(self.tracks) or any(not name for name in self.tracks)
        ):
            error = "accessibility.tracks must contain unique, non-empty track names"
        if error:
            logger.error(error)
            raise ValueError(error)


@dataclass
class AccessibilityCorrelations:
    """Paired peak matrices (N, C) and cell-type correlations (C, C).

    N is the number of retained peaks; C is the number of selected cell types.
    Matrix columns and correlation axes follow the ordered ``per_track.track``.
    """

    measured: np.ndarray
    predicted: np.ndarray
    measured_correlation: np.ndarray
    predicted_correlation: np.ndarray
    combined_correlation: np.ndarray
    per_track: pd.DataFrame
    n_input_peaks: int


def _paired_pearson(measured: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Use SciPy's scaled Pearson implementation on paired (N, C) matrices."""
    nonconstant = (np.ptp(measured, axis=0) > 0) & (np.ptp(predicted, axis=0) > 0)
    correlations = np.full(measured.shape[1], np.nan)
    # Constant tracks stay undefined, including the two-peak special case. Avoid
    # custom sums of squares, which can overflow for finite inputs.
    if nonconstant.any():
        correlations[nonconstant] = pearsonr(measured[:, nonconstant], predicted[:, nonconstant], axis=0).statistic
    return correlations


def _correlation_matrix(values: np.ndarray, method: str) -> np.ndarray:
    if method == "spearman":
        values = rankdata(values, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        # np.corrcoef squeezes a single-track result to a scalar.
        return np.atleast_2d(np.corrcoef(values, rowvar=False))


def compute_accessibility_correlations(bundle: PredBundle, config: AccessibilityConfig) -> AccessibilityCorrelations:
    """Compare cell types across the same peaks using matched measured/predicted values.

    Bin averages use only valid bins. Rows lacking any selected track, or holding
    non-finite values in a valid bin, are removed from *both* matrices (complete
    cases). ``log1p`` is applied after bin averaging, without clipping negatives.
    The strict upper triangle is measured, the lower predicted, and the diagonal
    is measured-versus-predicted correlation for the corresponding cell type.

    Args:
        bundle: Paired predictions/targets/masks of shape (N, output_bins, C),
            where N is the number of input peaks and C is the model track count.
        config: Validated report options; ``tracks`` may select/reorder C.

    Returns:
        Complete-case matrices and labelled statistics in selected track order.
    """
    _validate_bundle(bundle)
    names = bundle.target_names if config.tracks is None else config.tracks
    if not names or len(set(bundle.target_names)) != len(bundle.target_names):
        msg = "Accessibility evaluation requires a non-empty, unique target vocabulary"
        logger.error(msg)
        raise ValueError(msg)
    missing = sorted(set(names) - set(bundle.target_names))
    if missing:
        msg = f"Unknown accessibility tracks: {missing}"
        logger.error(msg)
        raise ValueError(msg)
    indices = [bundle.target_names.index(name) for name in names]
    # Reduce the selected tracks again in float64 rather than trusting collapsed caches,
    # and keep the support counts: an entirely masked peak is "no support", not zero
    # accessibility, and complete-case filtering below is this report's own policy.
    mask = bundle.mask[:, :, indices]
    measured, counts = masked_bin_mean(bundle.targets[:, :, indices], mask, dtype=np.float64)
    predicted, _ = masked_bin_mean(bundle.preds[:, :, indices], mask, dtype=np.float64)
    keep = ((counts > 0) & np.isfinite(measured) & np.isfinite(predicted)).all(axis=1)
    measured, predicted = measured[keep], predicted[keep]
    n_input = bundle.preds.shape[0]
    logger.info("Accessibility: retained %d/%d complete peaks across %d tracks", len(measured), n_input, len(names))
    if len(measured) < 2:
        msg = "Accessibility correlations require at least two complete, finite peaks"
        logger.error(msg)
        raise ValueError(msg)
    if config.log_transform:
        if np.any(measured < 0) or np.any(predicted < 0):
            msg = "Accessibility log_transform requires non-negative values; fix target space or disable log_transform"
            logger.error(msg)
            raise ValueError(msg)
        measured, predicted = np.log1p(measured), np.log1p(predicted)

    pearson = _paired_pearson(measured, predicted)
    spearman = _paired_pearson(rankdata(measured, axis=0), rankdata(predicted, axis=0))
    per_track = pd.DataFrame(
        {
            "track": names,
            "n_peaks": len(measured),
            "pearson": pearson,
            "spearman": spearman,
            "mae": np.abs(predicted - measured).mean(axis=0),
            "mse": np.square(predicted - measured).mean(axis=0),
        }
    )
    measured_corr = _correlation_matrix(measured, config.correlation_method)
    predicted_corr = _correlation_matrix(predicted, config.correlation_method)
    combined = np.where(np.triu(np.ones_like(measured_corr, dtype=bool), k=1), measured_corr, predicted_corr)
    np.fill_diagonal(combined, pearson if config.correlation_method == "pearson" else spearman)
    if not np.isfinite(combined).all():
        logger.warning("Undefined correlations (e.g. constant tracks) are retained as NaN and shown in grey")
    return AccessibilityCorrelations(measured, predicted, measured_corr, predicted_corr, combined, per_track, n_input)


def write_accessibility_report(
    bundle: PredBundle,
    config: AccessibilityConfig,
    *,
    output_dir: Path,
    entry_name: str,
    model_reference: str,
    dataset: str,
    reporting_space: str,
    seed: int,
    data_config: Mapping[str, object] | None = None,
    inverse_transform: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Write plots, labelled matrices, per-track metrics and reproducibility metadata.

    Returns the per-track metrics; no predictions are retained by the evaluator
    after reporting this model. Artifacts are isolated by entry/dataset/split/head
    and report settings, including the reporting space and the inverse transform
    that produced it: two transforms into the same space give different numbers,
    so they must not share an output directory.

    Args:
        inverse_transform: Serialized identity of the transform applied before
            reporting (a :class:`~regrex.data.targets.target_processing.TargetStageRecord`
            as a dict), or ``None`` when reporting in model space.
    """
    from regrex.evaluation.plots import plot_accessibility_heatmap, plot_accessibility_scatter
    from regrex.evaluation.validated_enhancers import model_output_subdir

    result = compute_accessibility_correlations(bundle, config)
    names = result.per_track["track"].tolist()
    metadata = {
        "entry_name": entry_name,
        "model": model_reference,
        "dataset": dataset,
        "split": bundle.split,
        "species": bundle.species,
        "reporting_space": reporting_space,
        "inverse_transform": dict(inverse_transform) if inverse_transform is not None else None,
        "seed": seed,
        "config": asdict(config),
        "target_names": names,
        # Distinguish entry-specific target arrays, splits and data sources without
        # persisting potentially sensitive source configuration in plot metadata.
        "data_config_sha256": hashlib.sha256(json.dumps(data_config, sort_keys=True).encode()).hexdigest(),
    }
    fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:_REPORT_HASH_HEX_LENGTH]
    # Bound filesystem component length; the hash includes the untruncated name.
    label = model_output_subdir(entry_name)[:_MAX_REPORT_LABEL_LENGTH]
    out = output_dir / "accessibility" / f"{label}__{fingerprint}"
    out.mkdir(parents=True, exist_ok=True)
    for label, matrix in (
        ("measured", result.measured_correlation),
        ("predicted", result.predicted_correlation),
        ("combined", result.combined_correlation),
    ):
        pd.DataFrame(matrix, index=names, columns=names).to_csv(out / f"{label}_correlations.csv", index_label="track")
    result.per_track.to_csv(out / "per_track_metrics.csv", index=False)
    metadata.update(
        n_input_peaks=result.n_input_peaks,
        n_peaks=len(result.measured),
        n_dropped_peaks=result.n_input_peaks - len(result.measured),
        n_scatter_values=result.measured.size,
        n_scatter_plotted=(
            result.measured.size
            if config.max_scatter_points is None
            else min(result.measured.size, config.max_scatter_points)
        ),
        upper_triangle="measured cell-type correlations across peaks",
        lower_triangle="predicted cell-type correlations across peaks",
        diagonal="measured versus predicted per cell type",
        scatter_density="hexagonal bin counts of plotted points" if config.density_indication else None,
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    title = f"{entry_name} | {bundle.split}" + (f" | {bundle.species}" if bundle.species else "")
    plot_accessibility_heatmap(result, config, out, title=title)
    plot_accessibility_scatter(result, config, out, title=title, reporting_space=reporting_space, seed=seed)
    logger.info("Wrote accessibility report: %s", out)
    return result.per_track
