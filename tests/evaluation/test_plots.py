"""Tests for evaluation plotting helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.collections import PathCollection

import regrex.evaluation.plots
from regrex.evaluation.plots import (
    _model_display_names,
    build_prediction_matrix,
    matrix_to_dataframe,
    normalize_scores,
    order_enhancers_by_target,
    plot_accuracy_per_celltype_by_model,
    plot_min_gap_per_celltype,
    plot_prediction_heatmap,
    plot_roc_overall,
    sort_celltypes,
)


def _roc_df() -> pd.DataFrame:
    """Two models keyed by full checkpoint paths, each with both classes."""
    rows: list[dict] = []
    for model in [
        "/data/zoo/V1/V1_human_DCNN_2048/V1_human_DCNN_2048.ckpt",
        "/data/zoo/V1/V1_mouse_DCNN_2048/V1_mouse_DCNN_2048.ckpt",
    ]:
        for score, pos in [(0.9, True), (0.8, True), (0.2, False), (0.1, False)]:
            rows.append({"model": model, "best_target_score": score, "is_positive": pos})
    return pd.DataFrame(rows)


def test_roc_overall_legend_uses_model_basename(tmp_path: Path) -> None:
    """The per-model ROC legend labels with the slugified basename, not the full path."""
    figures: list = []
    real_plot_roc = regrex.evaluation.plots.plot_roc

    def capture(curves, **kwargs):
        figures.append(real_plot_roc(curves, **kwargs))
        return figures[-1]

    with patch("regrex.evaluation.plots.plot_roc", side_effect=capture):
        plot_roc_overall(_roc_df(), tmp_path / "roc_overall.png")

    labels = [t.get_text() for t in figures[0].axes[0].get_legend().get_texts() if t.get_text() != "chance"]
    assert len(labels) == 2
    assert all("/" not in label for label in labels)
    assert any(label.startswith("V1_human_DCNN_2048 ") for label in labels)
    assert any(label.startswith("V1_mouse_DCNN_2048 ") for label in labels)


def _accuracy_df() -> pd.DataFrame:
    """Two models over two cell types; model_a is perfect, model_b misses one."""
    rows: list[dict] = []
    specs = {
        "/z/model_a.ckpt": {"CellA": ["tA", "tA"], "CellB": ["tB"]},
        "/z/model_b.ckpt": {"CellA": ["tA", "tB"], "CellB": ["tB"]},
    }
    target_track = {"CellA": "tA", "CellB": "tB"}
    for model, per_label in specs.items():
        for label, predictions in per_label.items():
            for predicted in predictions:
                rows.append(
                    {
                        "model": model,
                        "target_label": label,
                        "predicted_top1_track": predicted,
                        "target_tracks": [target_track[label]],
                    }
                )
    return pd.DataFrame(rows)


def test_accuracy_per_celltype_by_model_writes_png(tmp_path: Path) -> None:
    out = tmp_path / "accuracy_per_celltype_by_model.png"
    plot_accuracy_per_celltype_by_model(_accuracy_df(), out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_accuracy_per_celltype_by_model_skips_when_columns_missing(tmp_path: Path) -> None:
    out = tmp_path / "accuracy_per_celltype_by_model.png"
    plot_accuracy_per_celltype_by_model(pd.DataFrame({"model": ["m"]}), out)
    assert not out.exists()


# ---------------------------------------------------------------------------
# Cell-type x enhancer prediction heatmap helpers
# ---------------------------------------------------------------------------


def _matrix():
    # 3 enhancers x 2 cell types (scorer layout: rows=enhancers, cols=tracks).
    scores = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    return build_prediction_matrix(
        scores=scores,
        celltypes=["Vip", "Astro"],
        enhancer_ids=["e0", "e1", "e2"],
        target_labels=["Astro", "Vip", "Astro"],
    )


def test_build_transposes_to_celltype_by_enhancer():
    matrix = _matrix()
    assert matrix.scores.shape == (2, 3)  # (n_celltypes, n_enhancers)
    np.testing.assert_array_equal(matrix.scores, np.array([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]))


@pytest.mark.parametrize(
    "celltypes,enhancer_ids,target_labels",
    [
        (["Vip"], ["e0", "e1", "e2"], ["Astro", "Vip", "Astro"]),  # wrong column count
        (["Vip", "Astro"], ["e0", "e1"], ["Astro", "Vip", "Astro"]),  # wrong id count
        (["Vip", "Astro"], ["e0", "e1", "e2"], ["Astro", "Vip"]),  # wrong label count
    ],
)
def test_build_rejects_mismatched_lengths(celltypes, enhancer_ids, target_labels):
    with pytest.raises(ValueError):
        build_prediction_matrix(
            scores=torch.zeros(3, 2),
            celltypes=celltypes,
            enhancer_ids=enhancer_ids,
            target_labels=target_labels,
        )


def test_build_rejects_non_2d():
    with pytest.raises(ValueError):
        build_prediction_matrix(torch.zeros(3), ["a"], ["e"], ["t"])


def test_sort_celltypes_orders_rows():
    sorted_matrix = sort_celltypes(_matrix())
    assert sorted_matrix.celltypes == ["Astro", "Vip"]
    # Astro row was originally index 1 ([2, 4, 6]).
    np.testing.assert_array_equal(sorted_matrix.scores[0], np.array([2.0, 4.0, 6.0]))


def test_order_enhancers_groups_by_target():
    ordered, spans = order_enhancers_by_target(_matrix())
    assert ordered.target_labels == ["Astro", "Astro", "Vip"]
    assert ordered.enhancer_ids == ["e0", "e2", "e1"]
    assert [(s.label, s.start, s.end) for s in spans] == [("Astro", 0, 2), ("Vip", 2, 3)]


def test_normalize_none_is_identity():
    scores = np.array([[1.0, 2.0], [3.0, 4.0]])
    out, label = normalize_scores(scores, "none")
    np.testing.assert_array_equal(out, scores)
    assert "predicted activity" in label


def test_normalize_per_enhancer_zscores_columns():
    scores = np.array([[1.0, 10.0], [3.0, 10.0]])
    out, _ = normalize_scores(scores, "per_enhancer")
    np.testing.assert_allclose(out.mean(axis=0), [0.0, 0.0], atol=1e-7)
    # Constant column has zero variance -> mapped to zeros, not NaN.
    np.testing.assert_array_equal(out[:, 1], [0.0, 0.0])
    np.testing.assert_allclose(out[:, 0], [-1.0, 1.0])


def test_normalize_per_celltype_zscores_rows():
    scores = np.array([[1.0, 3.0], [10.0, 10.0]])
    out, _ = normalize_scores(scores, "per_celltype")
    np.testing.assert_allclose(out[0], [-1.0, 1.0])
    np.testing.assert_array_equal(out[1], [0.0, 0.0])


def test_normalize_rejects_unknown_mode():
    with pytest.raises(ValueError):
        normalize_scores(np.zeros((2, 2)), "bogus")


def test_matrix_to_dataframe_carries_target_labels():
    df = matrix_to_dataframe(_matrix())
    assert list(df.index) == ["Vip", "Astro"]
    assert df.columns.names == ["target_label", "enhancer_id"]
    assert df.columns.tolist() == [("Astro", "e0"), ("Vip", "e1"), ("Astro", "e2")]


def test_plot_writes_file(tmp_path):
    ordered, spans = order_enhancers_by_target(_matrix())
    out = plot_prediction_heatmap(
        ordered,
        spans,
        output_path=tmp_path / "hm.png",
        title="test",
        normalize="per_enhancer",
    )
    assert out.exists() and out.stat().st_size > 0


def _roc_df_for(models: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    for index, model in enumerate(models):
        # even models rank positives first (AUC 1), odd ones invert the ranking (AUC 0)
        scores = [0.9, 0.8, 0.2, 0.1] if index % 2 == 0 else [0.1, 0.2, 0.8, 0.9]
        for score, pos in zip(scores, [True, True, False, False], strict=True):
            rows.append({"model": model, "best_target_score": score, "is_positive": pos})
    return pd.DataFrame(rows)


def test_roc_overall_keeps_models_with_identical_checkpoint_basenames(tmp_path: Path) -> None:
    figures: list = []
    real_plot_roc = regrex.evaluation.plots.plot_roc

    def capture(curves, **kwargs):
        figures.append(real_plot_roc(curves, **kwargs))
        return figures[-1]

    with patch("regrex.evaluation.plots.plot_roc", side_effect=capture):
        plot_roc_overall(_roc_df_for(["/runA/best.ckpt", "/runB/best.ckpt"]), tmp_path / "roc.png")

    labels = [t.get_text() for t in figures[0].axes[0].get_legend().get_texts() if t.get_text() != "chance"]
    assert len(labels) == 2
    assert any(label.startswith("runA/best ") and "AUC = 1.00" in label for label in labels)
    assert any(label.startswith("runB/best ") and "AUC = 0.00" in label for label in labels)


@pytest.mark.parametrize(
    ("models", "expected"),
    [
        # A label widened to the full name must not land on another model's label ("foo.ckpt").
        (
            ["/foo.ckpt", "foo", "foo.ckpt", "dir/foo.ckpt_"],
            {"/foo.ckpt": "/foo.ckpt", "foo": "foo", "foo.ckpt": "foo.ckpt", "dir/foo.ckpt_": "dir/foo.ckpt"},
        ),
        (
            ["c1/m_full", "c2/m_full", "m_full_b"],
            {"c1/m_full": "c1/m_full", "c2/m_full": "c2/m_full", "m_full_b": "m_full_b"},
        ),
        # Shared parents widen one directory at a time instead of jumping to the full path.
        (
            ["/zoo/exp/run_a/shared/best.ckpt", "/zoo/exp/run_b/shared/best.ckpt"],
            {
                "/zoo/exp/run_a/shared/best.ckpt": "run_a/shared/best",
                "/zoo/exp/run_b/shared/best.ckpt": "run_b/shared/best",
            },
        ),
        # "$" is escaped so Matplotlib draws the label instead of parsing mathtext.
        (
            ["runs/a$x$/best.ckpt", "other/best.ckpt"],
            {"runs/a$x$/best.ckpt": r"a\$x\$/best", "other/best.ckpt": "other/best"},
        ),
    ],
)
def test_model_display_names_are_unique_and_literal(models: list[str], expected: dict[str, str]) -> None:
    assert _model_display_names(models) == expected


def test_roc_overall_saved_image_contains_the_legend(tmp_path: Path) -> None:
    figures: list = []
    real_plot_roc = regrex.evaluation.plots.plot_roc

    def capture(curves, **kwargs):
        figures.append(real_plot_roc(curves, **kwargs))
        return figures[-1]

    out = tmp_path / "roc_overall.png"
    with patch("regrex.evaluation.plots.plot_roc", side_effect=capture):
        plot_roc_overall(_roc_df(), out)
    fig = figures[0]
    fig.canvas.draw()
    box = fig.axes[0].get_legend().get_window_extent(fig.canvas.get_renderer())
    assert box.y0 >= 0 and box.x0 >= 0 and box.x1 <= fig.bbox.width, "legend lies inside the saved canvas"
    assert out.exists()


def test_accuracy_plot_handles_nine_models(tmp_path: Path) -> None:
    rows: list[dict] = []
    models = [f"/zoo/model_{index}.ckpt" for index in range(9)]
    for model in models:
        for label in ["CellA", "CellB"]:
            rows.append({"model": model, "target_label": label, "predicted_top1_track": "tA", "target_tracks": ["tA"]})
    figures: list = []
    real = regrex.evaluation.plots.plot_grouped_bars

    def capture(table, **kwargs):
        figures.append(real(table, **kwargs))
        return figures[-1]

    out = tmp_path / "accuracy.png"
    with patch("regrex.evaluation.plots.plot_grouped_bars", side_effect=capture):
        plot_accuracy_per_celltype_by_model(pd.DataFrame(rows), out)
    assert out.exists()
    legend_labels = [t.get_text() for t in figures[0].axes[0].get_legend().get_texts()]
    assert legend_labels == [f"model_{index}" for index in range(9)]


def test_roc_overall_keeps_long_disambiguated_labels_inside_the_saved_canvas(tmp_path: Path) -> None:
    models = [f"experiments/2026-10/very_long_run_name_{name}/checkpoints/best.ckpt" for name in ("alpha", "beta")]
    figures: list = []
    real_plot_roc = regrex.evaluation.plots.plot_roc

    def capture(curves, **kwargs):
        figures.append(real_plot_roc(curves, **kwargs))
        return figures[-1]

    out = tmp_path / "roc_overall.png"
    with patch("regrex.evaluation.plots.plot_roc", side_effect=capture):
        plot_roc_overall(_roc_df_for(models), out)
    assert out.exists()
    fig = figures[0]
    fig.set_dpi(300)  # the writer saves at 300 dpi
    fig.canvas.draw()
    legend = fig.axes[0].get_legend()
    box = legend.get_window_extent(fig.canvas.get_renderer())
    assert box.x0 >= 0 and box.x1 <= fig.bbox.width and box.y0 >= 0, "legend lies inside the saved canvas"
    labels = ["".join(t.get_text().split()) for t in legend.get_texts() if t.get_text() != "chance"]
    assert len(labels) == 2
    assert "very_long_run_name_alpha" in labels[0] and labels[0].endswith("(AUC=1.00)")
    assert "very_long_run_name_beta" in labels[1] and labels[1].endswith("(AUC=0.00)")


@pytest.mark.parametrize("normalize", ["none", "per_enhancer", "per_celltype"])
@pytest.mark.parametrize("max_xticklabels", [1, 60])
def test_prediction_heatmap_delegates_groups_without_changing_values_or_contract(tmp_path, normalize, max_xticklabels):
    matrix, spans = order_enhancers_by_target(sort_celltypes(_matrix()))
    before = matrix_to_dataframe(matrix).copy(deep=True)
    csv_before = before.to_csv()
    expected, label = normalize_scores(matrix.scores, normalize)
    figures = []
    real = regrex.evaluation.plots.plot_heatmap

    def capture(values, **kwargs):
        np.testing.assert_array_equal(values, expected)
        assert kwargs["column_groups"] == [("Astro", 0, 2), ("Vip", 2, 3)]
        assert kwargs["row_labels"] == ["Astro", "Vip"]
        assert kwargs["col_labels"] == ["e0", "e2", "e1"]
        assert kwargs["colorbar_label"] == label
        figures.append(real(values, **kwargs))
        return figures[-1]

    output = tmp_path / "nested" / f"heatmap_{normalize}.png"
    with patch("regrex.evaluation.plots.plot_heatmap", side_effect=capture):
        result = plot_prediction_heatmap(
            matrix,
            spans,
            output_path=output,
            title="Prediction matrix",
            normalize=normalize,
            dpi=130,
            max_xticklabels=max_xticklabels,
        )
    assert result == output and output.stat().st_size > 0
    assert list(output.parent.iterdir()) == [output]
    fig = figures[0]
    assert not plt.fignum_exists(fig.number)
    ax = fig.axes[0]
    np.testing.assert_array_equal(ax.images[0].get_array(), expected)
    assert [tick.get_text() for tick in ax.get_yticklabels()] == ["Astro", "Vip"]
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ([] if max_xticklabels == 1 else ["e0", "e2", "e1"])
    top = ax.child_axes[0]
    np.testing.assert_allclose(top.get_xticks(), [0.5, 2])
    assert [tick.get_text() for tick in top.get_xticklabels()] == ["Astro", "Vip"]
    assert len(ax.lines) == 1  # no duplicate wrapper separators
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [1.5, 1.5])
    pd.testing.assert_frame_equal(matrix_to_dataframe(matrix), before)
    assert matrix_to_dataframe(matrix).to_csv() == csv_before


def test_min_gap_delegates_prepared_values_counts_and_preserves_overlay_and_output(tmp_path):
    frame = pd.DataFrame({"target_label": ["Z", "A", "Z", "A", "A"], "top1_top2_gap": [0.9, 0.4, 0.2, 0.1, 0.3]})
    before = frame.copy(deep=True)
    figures = []
    real = regrex.evaluation.plots.plot_distributions
    expected = [np.array([0.4, 0.1, 0.3]), np.array([0.9, 0.2])]

    def capture(values, labels, **kwargs):
        for actual, wanted in zip(values, expected, strict=True):
            np.testing.assert_array_equal(actual, wanted)
        assert labels == ["A\n(n=3)", "Z\n(n=2)"]
        assert kwargs["kind"] == "violin" and kwargs["points"]
        figures.append(real(values, labels, **kwargs))
        return figures[-1]

    output = tmp_path / "min_gap_per_celltype.png"
    with patch("regrex.evaluation.plots.plot_distributions", side_effect=capture):
        assert plot_min_gap_per_celltype(frame, output) is None
    assert output.stat().st_size > 0
    fig = figures[0]
    assert not plt.fignum_exists(fig.number)
    ax = fig.axes[0]
    overlays = [artist for artist in ax.collections if isinstance(artist, PathCollection)]
    rng = np.random.default_rng(0)
    for pos, artist, values in zip([1, 2], overlays, expected, strict=True):
        np.testing.assert_allclose(artist.get_offsets()[:, 0], pos + rng.uniform(-0.15, 0.15, values.size))
        np.testing.assert_array_equal(artist.get_offsets()[:, 1], values)
    assert len(ax.lines) == 1
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), [0, 0])
    assert ax.lines[0].get_linestyle() == ":"
    pd.testing.assert_frame_equal(frame, before)


def test_min_gap_empty_input_skips_file_and_singleton_constant_groups_write(tmp_path):
    output = tmp_path / "min_gap_per_celltype.png"
    empty = pd.DataFrame({"target_label": [], "top1_top2_gap": []})
    with patch("regrex.evaluation.plots.plot_distributions") as drawing:
        assert plot_min_gap_per_celltype(empty, output) is None
    drawing.assert_not_called()
    assert not output.exists()
    frame = pd.DataFrame({"target_label": ["one", "constant", "constant"], "top1_top2_gap": [0.4, 0.2, 0.2]})
    assert plot_min_gap_per_celltype(frame, output) is None
    assert output.stat().st_size > 0
