"""Tests for contribution score visualisation utilities."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from enhancerdesigner.utils.visualize_contributions import plot_contribution_scores

matplotlib.use("Agg")  # non-interactive backend for CI


@pytest.fixture()
def scores_and_seq():
    """Random contribution scores and integer-encoded sequence (L=20)."""
    rng = np.random.default_rng(42)
    L = 20
    scores = rng.standard_normal((L, 4)).astype(np.float32)
    seq = rng.integers(0, 4, size=L)
    return scores, seq


class TestPlotContributionScores:
    def test_logo_returns_figure(self, scores_and_seq):
        scores, seq = scores_and_seq
        fig = plot_contribution_scores(scores, seq, style="logo")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_bar_returns_figure(self, scores_and_seq):
        scores, seq = scores_and_seq
        fig = plot_contribution_scores(scores, seq, style="bar")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_logo_without_seq_indices(self, scores_and_seq):
        scores, _ = scores_and_seq
        fig = plot_contribution_scores(scores, style="logo")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_bar_without_seq_raises(self, scores_and_seq):
        scores, _ = scores_and_seq
        with pytest.raises(ValueError, match="seq_indices is required"):
            plot_contribution_scores(scores, style="bar")

    def test_invalid_style_raises(self, scores_and_seq):
        scores, seq = scores_and_seq
        with pytest.raises(ValueError, match="style must be"):
            plot_contribution_scores(scores, seq, style="invalid")

    def test_invalid_scores_shape_raises(self):
        with pytest.raises(ValueError, match="shape"):
            plot_contribution_scores(np.zeros((10, 3)), style="logo")

    def test_custom_title(self, scores_and_seq):
        scores, seq = scores_and_seq
        fig = plot_contribution_scores(scores, seq, style="logo", title="Test title")
        ax = fig.axes[0]
        assert ax.get_title() == "Test title"
        plt.close(fig)

    def test_existing_axes(self, scores_and_seq):
        scores, seq = scores_and_seq
        fig, ax = plt.subplots()
        returned_fig = plot_contribution_scores(scores, seq, style="logo", ax=ax)
        assert returned_fig is fig
        plt.close(fig)

    def test_custom_figsize(self, scores_and_seq):
        scores, seq = scores_and_seq
        fig = plot_contribution_scores(scores, seq, style="bar", figsize=(12, 4))
        w, h = fig.get_size_inches()
        assert abs(w - 12) < 0.1
        assert abs(h - 4) < 0.1
        plt.close(fig)
