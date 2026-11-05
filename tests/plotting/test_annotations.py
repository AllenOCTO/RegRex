"""Shaded regions, stacked labels, markers and relative ticks."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from regrex.plotting import mark_position, relative_ticks, shade_regions


def _spans(ax):
    return [tuple(patch.get_extents().x0 for _ in [0]) for patch in ax.patches]


def test_shade_regions_covers_requested_extents_and_stacks_overlapping_labels():
    fig, ax = plt.subplots(figsize=(4, 2))
    ax.set_xlim(0, 100)
    texts = shade_regions(
        ax, [(10, 20), (12, 22), (60, 70)], labels=["ALPHA", "BETA", "GAMMA"], colors=["#ff0000", "#00ff00", "#0000ff"]
    )
    xs = sorted((patch.get_x(), patch.get_x() + patch.get_width()) for patch in ax.patches)
    assert xs == [(10, 20), (12, 22), (60, 70)]
    rows = {text.get_text(): round(text.get_position()[1], 3) for text in texts}
    assert rows["ALPHA"] == rows["GAMMA"]  # far apart: same row
    assert rows["BETA"] > rows["ALPHA"]  # overlaps ALPHA: pushed to the next row
    assert {text.get_text(): text.get_color() for text in texts}["BETA"] == "#00ff00"
    plt.close(fig)


def test_shade_regions_validates_label_and_color_counts():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="labels"):
        shade_regions(ax, [(0, 1)], labels=["a", "b"])
    with pytest.raises(ValueError, match="colors"):
        shade_regions(ax, [(0, 1)], colors=["#000", "#fff"])
    plt.close(fig)


def test_mark_position_draws_a_vertical_line_at_x():
    fig, ax = plt.subplots()
    mark_position(ax, 42.0, label="TSS")
    (line,) = ax.lines
    np.testing.assert_allclose(line.get_xdata(), [42.0, 42.0])
    assert line.get_label() == "TSS"
    plt.close(fig)


def test_relative_ticks_label_offsets_from_origin():
    fig, ax = plt.subplots()
    ax.set_xlim(995, 1030)
    relative_ticks(ax, 1000, 10)
    fig.canvas.draw()
    assert [label.get_text() for label in ax.get_xticklabels()] == ["0", "+10", "+20", "+30"]
    np.testing.assert_allclose(ax.get_xticks(), [1000, 1010, 1020, 1030])
    plt.close(fig)
