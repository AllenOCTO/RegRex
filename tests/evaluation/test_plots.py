"""Tests for evaluation plotting helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from enhancerdesigner.evaluation.plots import plot_roc_overall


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
    labels: list[str] = []
    mock_ax = MagicMock()
    mock_ax.plot.side_effect = lambda *args, **kwargs: labels.append(kwargs["label"]) if kwargs.get("label") else None

    with patch("enhancerdesigner.evaluation.plots.plt") as mock_plt:
        mock_plt.subplots.return_value = (MagicMock(), mock_ax)
        plot_roc_overall(_roc_df(), tmp_path / "roc_overall.png")

    assert len(labels) == 2
    assert all("/" not in label for label in labels)
    assert any(label.startswith("V1_human_DCNN_2048 ") for label in labels)
    assert any(label.startswith("V1_mouse_DCNN_2048 ") for label in labels)
