"""Scientific and reporting contracts for per-model peak accessibility evaluation."""

import json
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from scipy.stats import spearmanr

from regrex.evaluation.accessibility import (
    AccessibilityConfig,
    compute_accessibility_correlations,
    write_accessibility_report,
)
from regrex.evaluation.evaluator import _resolve_data_config, run_evaluation
from regrex.evaluation.manifest import EvaluationManifest
from regrex.evaluation.plots import _accessibility_scatter_figure, plot_accessibility_scatter
from regrex.evaluation.prediction_cache import PredBundle


def _bundle() -> PredBundle:
    measured = np.array([[1, 2, 1], [2, 4, 3], [4, 1, 2], [8, 3, 4]], dtype=float)
    predicted = np.array([[2, 1, 2], [3, 3, 4], [6, 4, 1], [7, 2, 3]], dtype=float)
    return PredBundle(
        preds=predicted[:, None, :],
        targets=measured[:, None, :],
        mask=np.ones((4, 1, 3)),
        preds_collapsed=predicted.copy(),
        targets_collapsed=measured.copy(),
        split="test",
        target_names=["A", "B", "C"],
    )


def _assert_close(actual: np.ndarray, expected: np.ndarray) -> None:
    torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected), equal_nan=True)


@pytest.mark.parametrize("log_transform", [True, False])
@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_triangle_orientation_and_per_track_statistics(log_transform: bool, method: str) -> None:
    bundle = _bundle()
    result = compute_accessibility_correlations(
        bundle, AccessibilityConfig(log_transform=log_transform, correlation_method=method)
    )
    measured = np.log1p(bundle.targets_collapsed) if log_transform else bundle.targets_collapsed
    predicted = np.log1p(bundle.preds_collapsed) if log_transform else bundle.preds_collapsed
    expected_measured = np.corrcoef(measured.T) if method == "pearson" else spearmanr(measured).statistic
    expected_predicted = np.corrcoef(predicted.T) if method == "pearson" else spearmanr(predicted).statistic
    upper, lower = np.triu_indices(3, 1), np.tril_indices(3, -1)
    _assert_close(result.combined_correlation[upper], expected_measured[upper])
    _assert_close(result.combined_correlation[lower], expected_predicted[lower])
    _assert_close(np.diag(result.combined_correlation), result.per_track[method].to_numpy())
    for index in range(3):
        assert result.per_track.loc[index, "pearson"] == pytest.approx(
            np.corrcoef(measured[:, index], predicted[:, index])[0, 1]
        )
    _assert_close(result.measured, measured)
    assert result.per_track["n_peaks"].tolist() == [4, 4, 4]
    _assert_close(bundle.targets[:, 0, :], bundle.targets_collapsed)  # no mutation


def test_masked_bins_nonfinite_rows_and_constant_tracks() -> None:
    bundle = _bundle()
    for name in ("preds", "targets", "mask"):
        setattr(bundle, name, np.repeat(getattr(bundle, name), 2, axis=1))
    bundle.mask[:, 1] = 0
    bundle.targets[:, 1] = np.nan
    bundle.preds[:, 1] = -999
    bundle.mask[0] = 0  # not a zero-accessibility peak
    bundle.targets[1, 0, 0] = np.inf
    bundle.targets[2:, 0, 2] = 1  # constant measured track
    result = compute_accessibility_correlations(bundle, AccessibilityConfig())
    assert result.measured.shape == (2, 3)
    assert np.isnan(result.measured_correlation[2]).all()
    assert np.isnan(result.per_track.loc[2, "pearson"])
    assert np.isfinite(result.measured).all()


def test_log_applied_after_masked_bin_mean() -> None:
    bundle = _bundle()
    for name in ("preds", "targets", "mask"):
        setattr(bundle, name, np.repeat(getattr(bundle, name), 2, axis=1))
    bundle.targets[:, 1] *= 3
    bundle.preds[:, 1] *= 5
    bundle.mask[0, 1] = 0
    result = compute_accessibility_correlations(bundle, AccessibilityConfig())
    _assert_close(result.measured[0], np.log1p(bundle.targets_collapsed[0]))
    _assert_close(result.measured[1:], np.log1p(2 * bundle.targets_collapsed[1:]))
    _assert_close(result.predicted[1:], np.log1p(3 * bundle.preds_collapsed[1:]))


def test_ordered_subset_and_single_track() -> None:
    bundle = _bundle()
    result = compute_accessibility_correlations(bundle, AccessibilityConfig(tracks=["C", "A"]))
    assert result.per_track["track"].tolist() == ["C", "A"]
    _assert_close(result.measured, np.log1p(bundle.targets_collapsed[:, [2, 0]]))
    single = compute_accessibility_correlations(bundle, AccessibilityConfig(tracks=["B"]))
    assert single.combined_correlation.shape == (1, 1)
    assert single.combined_correlation[0, 0] == single.per_track.loc[0, "pearson"]


@pytest.mark.parametrize("error", ["negative", "empty", "missing", "duplicate"])
def test_invalid_data_fails_explicitly(error: str) -> None:
    bundle = _bundle()
    config = AccessibilityConfig()
    if error == "negative":
        bundle.preds[0, 0, 0] = -0.1
        match = "non-negative"
    elif error == "empty":
        bundle.mask[:] = 0
        match = "at least two"
    elif error == "missing":
        config.tracks = ["unknown"]
        match = "Unknown accessibility tracks"
    else:
        bundle.target_names = ["A", "A", "B"]
        match = "unique target vocabulary"
    with pytest.raises(ValueError, match=match):
        compute_accessibility_correlations(bundle, config)


def test_negative_values_allowed_without_log_transform() -> None:
    bundle = _bundle()
    bundle.preds *= -1
    assert np.isfinite(
        compute_accessibility_correlations(bundle, AccessibilityConfig(log_transform=False)).predicted
    ).all()


@pytest.mark.parametrize(
    "options",
    [
        {"correlation_method": "kendall"},
        {"vmin": 1, "vmax": 0},
        {"max_scatter_points": 0},
        {"tracks": ["A", "A"]},
        {"tracks": []},
        {"max_scatter_points": float("inf")},
        {"scatter_gridsize": 1.5},
        {"scatter_gridsize": 1},  # accepted before: matplotlib divided by zero rows
        {"dpi": 0},
        {"heatmap_size": float("nan")},
        {"cmap": "not-a-colormap"},
        {"scatter_size": [7]},
        {"scatter_size": [7, float("inf")]},
        {"scatter_alpha": 0},
        {"scatter_padding": -1},
    ],
)
def test_invalid_options(options: dict) -> None:
    with pytest.raises(ValueError, match="accessibility"):
        AccessibilityConfig(**options)


def test_manifest_opt_in_shared_options_and_overrides() -> None:
    parsed = EvaluationManifest.from_config(
        {
            "manifest": {
                "accessibility": {"tracks": ["B", "A"], "scatter_per_track": True},
                "entries": [
                    {
                        "model": "m1.ckpt",
                        "dataset": "demo/single_species",
                        "datamodule": "demo/default",
                        "data_overrides": {"zarr_root": "/data/m1.zarr", "batch_size": 16},
                    },
                    {"model": "m2.ckpt", "dataset": "demo/single_species", "accessibility": False},
                ],
            }
        }
    ).stage1_entries
    assert parsed[0].accessibility.tracks == ["B", "A"]
    assert parsed[0].accessibility.scatter_per_track is True
    assert parsed[0].data_overrides == {"zarr_root": "/data/m1.zarr", "batch_size": 16}
    assert parsed[1].accessibility is None
    assert parsed[1].data_overrides == {}
    with pytest.raises(ValueError, match="'data_overrides' must be a mapping"):
        EvaluationManifest.from_config(
            {"manifest": {"entries": [{"model": "m.ckpt", "dataset": "demo/single_species", "data_overrides": [1]}]}}
        )


def test_manifest_default_unchanged_and_boolean_enable() -> None:
    entry = {"model": "model.ckpt", "dataset": "toy"}
    default = EvaluationManifest.from_config({"manifest": {"entries": [entry]}}).stage1_entries[0]
    enabled = EvaluationManifest.from_config(
        {"manifest": {"entries": [{**entry, "accessibility": True}]}}
    ).stage1_entries[0]
    assert default.accessibility is None
    assert enabled.accessibility == AccessibilityConfig()


@pytest.mark.parametrize("dataset", ["", "??", "???"])
def test_missing_dataset_binding_rejected(dataset: str) -> None:
    with pytest.raises(ValueError, match="this model's measured targets"):
        EvaluationManifest.from_config({"manifest": {"entries": [{"model": "model.ckpt", "dataset": dataset}]}})


def test_report_artifacts_sampling_and_identity(tmp_path: Path) -> None:
    config = AccessibilityConfig(max_scatter_points=3, dpi=50, heatmap_size=5, scatter_per_track=True)
    kwargs = {
        "output_dir": tmp_path,
        "entry_name": "/absolute/model.ckpt",
        "model_reference": "/absolute/model.ckpt",
        "dataset": "toy",
        "reporting_space": "model",
        "seed": 42,
    }
    metrics = write_accessibility_report(_bundle(), config, **kwargs)
    out = next((tmp_path / "accessibility").iterdir())
    expected = {
        "correlation_heatmap.png",
        "correlation_heatmap.pdf",
        "scatter.png",
        "scatter_per_track.pdf",
        "measured_correlations.csv",
        "predicted_correlations.csv",
        "combined_correlations.csv",
        "per_track_metrics.csv",
        "metadata.json",
    }
    assert {p.name for p in out.iterdir()} == expected
    assert all(p.stat().st_size > 0 for p in out.iterdir())
    metadata = json.loads((out / "metadata.json").read_text())
    assert metadata["n_peaks"] == 4  # plotting cap is not a metric cap
    assert metadata["target_names"] == ["A", "B", "C"]
    assert metrics["n_peaks"].tolist() == [4, 4, 4]
    # No overwrite when a head/split changes under the same model label.
    bundle = _bundle()
    bundle.species = "human"
    write_accessibility_report(bundle, AccessibilityConfig(dpi=50, heatmap_size=5), **kwargs)
    assert len(list((tmp_path / "accessibility").iterdir())) == 2
    # Same named data preset with different per-entry sources must not overwrite.
    write_accessibility_report(
        bundle, AccessibilityConfig(dpi=50, heatmap_size=5), data_config={"target_array": "normalized"}, **kwargs
    )
    assert len(list((tmp_path / "accessibility").iterdir())) == 3
    subset = _bundle()
    indices = [2, 0]
    subset.preds = subset.preds[:, :, indices]
    subset.targets = subset.targets[:, :, indices]
    subset.mask = subset.mask[:, :, indices]
    subset.preds_collapsed = subset.preds_collapsed[:, indices]
    subset.targets_collapsed = subset.targets_collapsed[:, indices]
    subset.target_names = ["C", "A"]
    write_accessibility_report(subset, config, **kwargs)
    assert len(list((tmp_path / "accessibility").iterdir())) == 4
    assert plt.get_fignums() == []


def test_stage1_wiring_labels_report_rows_and_applies_data_overrides(tmp_path: Path) -> None:
    """Report rows carry their own space/track labels; overrides reach the datamodule and cache identity.

    Model loading and prediction are mocked here; ``test_accessibility_workflow.py`` runs
    the public entry point end to end.
    """
    manifest = EvaluationManifest.from_config(
        {
            "manifest": {
                "entries": [
                    {
                        "name": "model_A",
                        "model": "checkpoint.ckpt",
                        "dataset": "demo/single_species",
                        "datamodule": "demo/default",
                        "metrics": [],
                        "data_overrides": {"batch_size": 2, "samples_per_specie": "${data.batch_size}"},
                        "accessibility": {"tracks": ["C", "A"], "dpi": 50, "heatmap_size": 5},
                    }
                ]
            }
        }
    )
    cfg = OmegaConf.create({"output_dir": str(tmp_path), "device": "cpu"})
    with (
        patch("regrex.evaluation.evaluator.load_model"),
        patch("regrex.evaluation.evaluator.instantiate") as instantiate,
        patch("regrex.evaluation.evaluator.predict_and_cache", return_value={"test": _bundle()}) as predict,
    ):
        result = run_evaluation(manifest, cfg).stage1
    assert instantiate.call_args.args[0].batch_size == 2
    assert instantiate.call_args.args[0].samples_per_specie == 2
    assert predict.call_args.kwargs["data_config"]["batch_size"] == 2
    assert set(result["metric"]) == {"accessibility_pearson", "accessibility_spearman"}
    assert result["n_tracks"].tolist() == [2, 2]
    assert result["target_names"].tolist() == [["C", "A"], ["C", "A"]]
    assert set(result["reporting_space"]) == {"log1p(model)"}
    assert len(list((tmp_path / "accessibility").glob("*/correlation_heatmap.png"))) == 1


def test_data_overrides_merge_before_interpolations_resolve() -> None:
    resolved = _resolve_data_config(
        "demo/single_species",
        seed=2137,
        datamodule="demo/default",
        data_overrides={"batch_size": 2, "samples_per_specie": "${data.batch_size}", "zarr_root": "/elsewhere.zarr"},
    )
    assert resolved.seed == 2137
    assert resolved.batch_size == 2
    assert resolved.samples_per_specie == 2
    assert resolved.zarr_root == "/elsewhere.zarr"
    assert resolved.split_config.test_chroms == ["chr22"]  # the composed preset is kept


def test_manifest_defers_override_interpolations_to_the_composed_data_config() -> None:
    cfg = OmegaConf.create(
        {
            "data": {"batch_size": 12},  # the eval config's own node, not the entry's dataset
            "manifest": {
                "entries": [
                    {
                        "model": "m.ckpt",
                        "dataset": "demo/single_species",
                        "data_overrides": {"batch_size": 2, "samples_per_specie": "${data.batch_size}"},
                    }
                ]
            },
        }
    )
    entry = EvaluationManifest.from_config(cfg).stage1_entries[0]
    assert entry.data_overrides["samples_per_specie"] == "${data.batch_size}"  # not resolved to the top-level 12
    resolved = _resolve_data_config(
        "demo/single_species", seed=1, datamodule="demo/default", data_overrides=entry.data_overrides
    )
    assert (resolved.batch_size, resolved.samples_per_specie) == (2, 2)


def test_manifest_override_expression_needs_no_matching_eval_config_node() -> None:
    cfg = OmegaConf.create(
        {
            "manifest": {
                "entries": [
                    {
                        "model": "m.ckpt",
                        "dataset": "demo/single_species",
                        "data_overrides": {"batch_size": 3, "samples_per_specie": "${data.batch_size}"},
                    }
                ]
            }
        }
    )
    entry = EvaluationManifest.from_config(cfg).stage1_entries[0]  # no top-level data: used to raise
    resolved = _resolve_data_config(
        "demo/single_species", seed=1, datamodule="demo/default", data_overrides=entry.data_overrides
    )
    assert resolved.samples_per_specie == 3


def test_report_identity_separates_inverse_transforms(tmp_path: Path) -> None:
    config = AccessibilityConfig(dpi=50, heatmap_size=5)
    kwargs = {
        "output_dir": tmp_path,
        "entry_name": "model.ckpt",
        "model_reference": "model.ckpt",
        "dataset": "toy",
        "reporting_space": "coverage",
        "seed": 42,
    }
    for scale in (1.0, 2.0):
        # Same reporting space, different numbers: the identity must separate them.
        write_accessibility_report(
            _bundle(), config, inverse_transform={"name": "scale", "parameters": {"scale": scale}}, **kwargs
        )
    reports = sorted((tmp_path / "accessibility").iterdir())
    assert len(reports) == 2
    recorded = [json.loads((report / "metadata.json").read_text())["inverse_transform"] for report in reports]
    assert sorted(entry["parameters"]["scale"] for entry in recorded) == [1.0, 2.0]
    plt.close("all")


def test_large_finite_pearson_uses_stable_library_calculation() -> None:
    bundle = _bundle()
    bundle.preds *= 1e100
    bundle.targets *= 1e100
    scaled = compute_accessibility_correlations(bundle, AccessibilityConfig(log_transform=False))
    original = compute_accessibility_correlations(_bundle(), AccessibilityConfig(log_transform=False))
    _assert_close(scaled.per_track["pearson"].to_numpy(), original.per_track["pearson"].to_numpy())


def test_unknown_plot_option_logged_before_raising(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("ERROR", logger="regrex.evaluation.manifest"):
        with pytest.raises((KeyError, ValueError)):
            EvaluationManifest.from_config(
                {"manifest": {"entries": [{"model": "m.ckpt", "dataset": "toy", "accessibility": {"typo": True}}]}}
            )
    assert "Invalid accessibility options for entry 0" in caplog.text


@pytest.mark.parametrize("density", [True, False])
def test_scatter_null_limit_plots_every_value(density: bool) -> None:
    entry = EvaluationManifest.from_config(
        {
            "manifest": {
                "entries": [{"model": "m.ckpt", "dataset": "toy", "accessibility": {"max_scatter_points": None}}]
            }
        }
    ).stage1_entries[0]
    assert entry.accessibility.max_scatter_points is None
    config = AccessibilityConfig(max_scatter_points=None, density_indication=density)
    values = np.arange(100, dtype=float)
    fig = _accessibility_scatter_figure(
        values, values, config, np.random.default_rng(42), title="all", reporting_space="model"
    )
    try:
        ax = fig.axes[0]
        if density:
            assert ax.collections[0].get_array().sum() == 100
        else:
            assert len(ax.collections[0].get_offsets()) == 100
        assert ax.get_title(loc="left") == "all"  # nothing dropped, so the annotation carries the count
        assert any("n = 100" in text.get_text() for text in ax.texts)
        assert ax.get_xlabel() == "Measured accessibility [log1p(model)]"
    finally:
        plt.close(fig)


def test_scatter_title_names_the_sampling_only_when_values_were_dropped() -> None:
    config = AccessibilityConfig(max_scatter_points=10, density_indication=False)
    values = np.arange(100, dtype=float)
    fig = _accessibility_scatter_figure(
        values, values, config, np.random.default_rng(42), title="sampled", reporting_space="model"
    )
    try:
        ax = fig.axes[0]
        assert ax.get_title(loc="left") == "sampled\nPlotted 10 of 100 values"
        assert any("n = 10" in text.get_text() for text in ax.texts)
    finally:
        plt.close(fig)


def test_scatter_sampling_is_seeded_and_config_defaults_are_instance_owned(tmp_path: Path) -> None:
    config = AccessibilityConfig(density_indication=False, max_scatter_points=3, dpi=50, cmap="plasma")
    config.scatter_size[0] = 5
    assert AccessibilityConfig().scatter_size == [7.0, 6.0]
    result = compute_accessibility_correlations(_bundle(), config)
    images = []
    for index, seed in enumerate((42, 42, 43)):
        out = tmp_path / str(index)
        out.mkdir()
        plot_accessibility_scatter(result, config, out, title="seeded", reporting_space="model", seed=seed)
        images.append((out / "scatter.png").read_bytes())
    assert images[0] == images[1]
    assert images[0] != images[2]
    assert result.per_track["n_peaks"].tolist() == [4, 4, 4]
    assert plt.get_fignums() == []
