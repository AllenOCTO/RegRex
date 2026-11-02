"""Contribution logos and bars: coordinates, strand handling, colours and validation."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex

from regrex.plotting import (
    NUCLEOTIDE_COLORS,
    PlotBudgetWarning,
    plot_contribution_scores,
    plot_contribution_tracks,
)
from regrex.plotting.logos import _display_frame
from regrex.utils.sequence_encoding import IDX_TO_NUC

plt.switch_backend("Agg")


@pytest.fixture()
def scores_and_seq():
    """Asymmetric scores (L=6): the observed base scores 1..6 with alternating sign."""
    seq = np.array([0, 1, 2, 3, 4, 1])  # A C G T N C
    scores = np.full((6, 4), 0.1)
    for pos, base in enumerate(seq[:4]):
        scores[pos, base] = (pos + 1) * (-1) ** pos
    scores[5, 1] = 6.0
    return scores, seq


def _bar_colors(ax):
    return [to_hex(patch.get_facecolor()) for patch in ax.patches]


class TestValidation:
    def test_invalid_style_raises(self, scores_and_seq):
        with pytest.raises(ValueError, match="style must be"):
            plot_contribution_scores(*scores_and_seq, style="invalid")

    def test_invalid_scores_shape_raises(self):
        with pytest.raises(ValueError, match="shape"):
            plot_contribution_scores(np.zeros((10, 3)))

    def test_mismatched_sequence_length_raises(self, scores_and_seq):
        scores, seq = scores_and_seq
        with pytest.raises(ValueError, match="seq_indices"):
            plot_contribution_scores(scores, seq[:-1])

    def test_bar_without_seq_raises(self, scores_and_seq):
        with pytest.raises(ValueError, match="seq_indices is required"):
            plot_contribution_scores(scores_and_seq[0], style="bar")

    def test_bad_strand_and_region_raise(self, scores_and_seq):
        with pytest.raises(ValueError, match="strand"):
            plot_contribution_scores(*scores_and_seq, strand="x")
        with pytest.raises(ValueError, match="region end"):
            plot_contribution_scores(*scores_and_seq, regions=[(3, 3)])

    def test_budget_warning(self, scores_and_seq):
        with pytest.warns(PlotBudgetWarning):
            fig = plot_contribution_scores(*scores_and_seq, style="bar", max_positions=3)
        plt.close(fig)


class TestBars:
    def test_bars_show_observed_scores_with_sign_and_nucleotide_colour(self, scores_and_seq):
        scores, seq = scores_and_seq
        fig = plot_contribution_scores(scores, seq, style="bar", start=100)
        ax = fig.axes[0]
        heights = [patch.get_height() for patch in ax.patches[:6]]
        np.testing.assert_allclose(heights, [1, -2, 3, -4, 0, 6])
        xs = [patch.get_x() + patch.get_width() / 2 for patch in ax.patches[:6]]
        np.testing.assert_allclose(xs, np.arange(100, 106))
        expected = [NUCLEOTIDE_COLORS[IDX_TO_NUC[i]] for i in seq]
        assert _bar_colors(ax)[:6] == expected
        assert ax.get_xlabel() == "Input position (bp)"
        plt.close(fig)

    def test_reverse_strand_complements_letters_and_reads_towards_the_gene(self, scores_and_seq):
        scores, seq = scores_and_seq
        fig = plot_contribution_scores(scores, seq, style="bar", start=100, origin=103, strand="-")
        ax = fig.axes[0]
        xs = np.array([patch.get_x() + patch.get_width() / 2 for patch in ax.patches[:6]])
        heights = np.array([patch.get_height() for patch in ax.patches[:6]])
        # x = origin - position: position 103 (T, -4) sits at 0, position 100 (A, +1) at +3
        np.testing.assert_allclose(xs, [-2, -1, 0, 1, 2, 3])
        np.testing.assert_allclose(heights, [6, 0, -4, 3, -2, 1])
        complement = {"A": "T", "C": "G", "G": "C", "T": "A", "N": "N"}
        expected = [NUCLEOTIDE_COLORS[complement[IDX_TO_NUC[i]]] for i in seq[::-1]]
        assert _bar_colors(ax)[:6] == expected
        assert ax.get_xlabel().endswith("reverse strand")
        plt.close(fig)

    def test_reverse_strand_without_origin_keeps_input_positions_without_inverting_the_axis(self, scores_and_seq):
        scores, seq = scores_and_seq
        fig = plot_contribution_scores(scores, seq, style="bar", start=100, strand="-")
        ax = fig.axes[0]
        assert not ax.xaxis_inverted()
        xs = [patch.get_x() + patch.get_width() / 2 for patch in ax.patches[:6]]
        np.testing.assert_allclose(xs, -np.arange(100, 106)[::-1])  # x increases along the reverse strand
        fig.canvas.draw()
        low, high = ax.get_xlim()
        shown = [
            float(t.get_text())
            for tick, t in zip(ax.get_xticks(), ax.get_xticklabels(), strict=True)
            if low <= tick <= high
        ]
        assert shown and shown == sorted(shown, reverse=True)  # input positions decrease left to right
        assert all(100 <= value <= 105 for value in shown)
        plt.close(fig)

    def test_reverse_strand_letters_are_not_mirrored(self):
        """A logomaker glyph is a path in data coordinates; inverting the axis would reflect it."""
        length = 6
        seq = np.array([1] * length)  # all C, complement G
        scores = np.zeros((length, 4))
        scores[:, 1] = 1.0
        forward = plot_contribution_scores(scores, seq, style="logo")
        reverse = plot_contribution_scores(scores, seq, style="logo", strand="-")
        orientations = []
        for fig in (forward, reverse):
            fig.canvas.draw()
            glyph = fig.axes[0].patches[0]
            points = glyph.get_path().transformed(glyph.get_transform()).vertices
            box_centre = (points[:, 0].min() + points[:, 0].max()) / 2
            orientations.append(np.sign(points[:, 0].mean() - box_centre))  # a C or G is heavier on one side
            plt.close(fig)
        assert orientations[0] != 0 and orientations[0] == orientations[1]

    def test_regions_and_mark_use_input_positions(self, scores_and_seq):
        scores, seq = scores_and_seq
        fig = plot_contribution_scores(
            scores,
            seq,
            style="bar",
            start=100,
            origin=102,
            regions=[(101, 103)],
            region_labels=["R"],
            mark=104,
            mark_label="TSS",
        )
        ax = fig.axes[0]
        span = [p for p in ax.patches if p.get_height() > 100 or p.get_width() == 2.0][-1]
        assert (span.get_x(), span.get_x() + span.get_width()) == (-1.5, 0.5)  # positions 101..102 -> x -1..0
        marks = [line for line in ax.lines if line.get_label() == "TSS"]
        np.testing.assert_allclose(marks[0].get_xdata(), [2, 2])
        assert [t.get_text() for t in ax.texts] == ["R"]
        plt.close(fig)

    def test_regions_flip_with_the_reverse_strand(self, scores_and_seq):
        scores, seq = scores_and_seq
        fig = plot_contribution_scores(
            scores, seq, style="bar", start=100, origin=105, strand="-", regions=[(100, 102)]
        )
        ax = fig.axes[0]
        span = ax.patches[-1]
        # positions 100,101 -> x = 5, 4 -> extent [3.5, 5.5]
        assert (span.get_x(), span.get_x() + span.get_width()) == (3.5, 5.5)
        plt.close(fig)


class TestLogo:
    def test_logo_returns_figure_with_title_and_limits(self, scores_and_seq):
        scores, seq = scores_and_seq
        fig = plot_contribution_scores(scores, seq, title="Test title", start=10, tick_step=2)
        ax = fig.axes[0]
        assert ax.get_title(loc="left") == "Test title"  # the publication style places titles left
        assert ax.get_xlim() == (9.5, 15.5)
        plt.close(fig)

    def test_full_logo_without_sequence(self, scores_and_seq):
        fig = plot_contribution_scores(scores_and_seq[0])
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_existing_axes_and_figsize(self, scores_and_seq):
        scores, seq = scores_and_seq
        fig, ax = plt.subplots()
        assert plot_contribution_scores(scores, seq, ax=ax) is fig
        plt.close(fig)
        fig = plot_contribution_scores(scores, seq, style="bar", figsize=(12, 4))
        np.testing.assert_allclose(fig.get_size_inches(), [12, 4])
        plt.close(fig)

    def test_display_frame_ties_scores_to_displayed_letters(self, scores_and_seq):
        scores, seq = scores_and_seq
        x, shown, indices = _display_frame(scores, seq, 0, 5, "-")
        np.testing.assert_allclose(x, [0, 1, 2, 3, 4, 5])
        # displayed first = last input position (C, score 6 in column C) -> complement G column
        assert indices[0] == 2 and shown[0, 2] == 6.0
        assert indices[1] == 4  # N stays N
        assert shown[-1, 3] == 1.0  # first input A (+1) is shown last as T


class TestContributionTracks:
    def test_rows_share_x_and_y_with_one_key_under_the_bottom_row(self, scores_and_seq):
        scores, seq = scores_and_seq
        stacked = np.stack([scores, 3 * scores])
        fig, rows = plot_contribution_tracks(
            stacked, seq, ["K562", "HepG2"], style="bar", start=100, mark=102, mark_label="TSS"
        )
        assert len(rows) == 2 and len(fig.axes) == 2
        assert [ax.get_ylabel() for ax in rows] == ["K562", "HepG2"]
        assert rows[0].get_ylim() == rows[1].get_ylim(), "shared scale: a flat row means a small contribution"
        assert rows[1].get_ylim()[1] >= 3 * scores.max()
        assert rows[0].get_legend() is None
        assert [t.get_text() for t in rows[1].get_legend().get_texts()] == ["A", "C", "G", "T", "TSS"]
        assert rows[0].get_xlabel() == "" and rows[1].get_xlabel() == "Input position (bp)"
        assert to_hex(rows[0].yaxis.label.get_color()) != to_hex(rows[1].yaxis.label.get_color())
        assert fig._supylabel.get_text() == "Contribution score"
        plt.close(fig)

    def test_independent_scales_labels_and_supplied_axes(self, scores_and_seq):
        scores, seq = scores_and_seq
        stacked = np.stack([scores, 3 * scores])
        fig, axes = plt.subplots(2, 1)
        out_fig, rows = plot_contribution_tracks(
            stacked, seq, ["a", "b"], label_colors="black", share_y=False, axes=axes, title="two cell types"
        )
        assert out_fig is fig and rows[0].get_ylim() != rows[1].get_ylim()
        # caller-owned axes keep the caller's rc, so the title sits at matplotlib's default centre location
        assert rows[0].get_title() == "two cell types" and rows[1].get_title() == ""
        assert to_hex(rows[1].yaxis.label.get_color()) == "#000000"
        plt.close(fig)

    def test_validation(self, scores_and_seq):
        scores, seq = scores_and_seq
        stacked = np.stack([scores, scores])
        with pytest.raises(ValueError, match=r"\(C, L, 4\)"):
            plot_contribution_tracks(scores, seq, ["a"])
        with pytest.raises(ValueError, match="labels"):
            plot_contribution_tracks(stacked, seq, ["a"])
        with pytest.raises(ValueError, match="axes"):
            plot_contribution_tracks(stacked, seq, ["a", "b"], axes=[plt.figure().gca()])
        plt.close("all")
