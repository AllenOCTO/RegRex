"""ROC curves."""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from regrex.plotting import CATEGORY_COLORS, plot_roc


def test_roc_labels_each_curve_with_its_auc_and_skips_single_class(caplog):
    y = np.array([0, 0, 1, 1, 1, 0])
    good = np.array([0.1, 0.2, 0.9, 0.8, 0.7, 0.3])
    with caplog.at_level(logging.WARNING):
        fig = plot_roc({"good": (y, good), "flat": (np.zeros(6), good)})
    ax = fig.axes[0]
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == [f"good (AUC = {roc_auc_score(y, good):.2f})", "chance"]
    assert "only one class" in caplog.text
    assert ax.lines[0].get_color() == CATEGORY_COLORS[0]
    assert ax.get_xlim() == (0, 1) and ax.get_ylim() == (0, 1)
    plt.close(fig)


def test_roc_validates_shapes_and_colours():
    y = np.array([0, 1, 1, 0])
    with pytest.raises(ValueError, match="same shape"):
        plot_roc({"a": (y, np.ones(3))})
    with pytest.raises(ValueError, match="colors"):
        plot_roc({"a": (y, y)}, colors=["#000", "#fff"])
    outer, ax = plt.subplots()
    assert plot_roc({"a": (y, y)}, ax=ax, chance=False) is outer
    plt.close(outer)
