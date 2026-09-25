"""Tests for the validation correlation heatmap callback."""

from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

from regrex.training.callbacks.correlation_heatmap import CorrelationHeatmapCallback


def _run_callback(callback_metrics, *, mode, species, callback=None):
    callback = callback or CorrelationHeatmapCallback()
    trainer = SimpleNamespace(current_epoch=0, callback_metrics=callback_metrics, logger=None)
    module = SimpleNamespace(mode=mode, species=species)
    callback.on_validation_epoch_end(trainer, module)


def test_multi_species_heatmap_separates_panels_and_preserves_order(monkeypatch):
    callback = CorrelationHeatmapCallback()
    captured_figures = []
    create_heatmap = callback._create_multi_species_heatmap

    def capture_figure(correlations, species, epoch):
        figure = create_heatmap(correlations, species, epoch)
        captured_figures.append(figure)
        return figure

    monkeypatch.setattr(callback, "_create_multi_species_heatmap", capture_figure)
    trainer = SimpleNamespace(
        current_epoch=0,
        callback_metrics=OrderedDict(
            [
                ("val__corr__human", torch.tensor(0.5)),
                ("val__corr__human__h_second", torch.tensor(0.8)),
                ("val__corr__mouse", torch.tensor(0.4)),
                ("val__corr__mouse__m_first", torch.tensor(0.7)),
                ("val__corr__human__h_first", torch.tensor(0.9)),
                ("val__corr__mouse__m_second", torch.tensor(0.6)),
            ]
        ),
        logger=None,
    )
    module = SimpleNamespace(mode="multi-species", species=["human", "mouse"])

    callback.on_validation_epoch_end(trainer, module)

    assert len(captured_figures) == 1
    figure = captured_figures[0]
    panel_axes = [axis for axis in figure.axes if axis.get_title()]
    assert [axis.get_title() for axis in panel_axes] == ["human - Epoch 0", "mouse - Epoch 0"]
    assert [[label.get_text() for label in axis.get_yticklabels()] for axis in panel_axes] == [
        ["h_second", "h_first"],
        ["m_first", "m_second"],
    ]


@pytest.mark.parametrize(
    "metric_key, message",
    [
        ("val__corr__human__track__extra", "Malformed"),
        ("val__corr__unknown__track", "Unknown species"),
        ("val__corr__track", "Malformed"),
    ],
)
def test_multi_species_heatmap_rejects_invalid_track_keys(metric_key, message):
    with pytest.raises(ValueError, match=message):
        _run_callback(
            OrderedDict([(metric_key, torch.tensor(0.5))]),
            mode="multi-species",
            species=["human", "mouse"],
        )


def test_single_species_heatmap_keeps_logged_track_order(monkeypatch):
    callback = CorrelationHeatmapCallback()
    captured_figures = []
    create_heatmap = callback._create_single_species_heatmap

    def capture_figure(correlations, epoch):
        figure = create_heatmap(correlations, epoch)
        captured_figures.append(figure)
        return figure

    monkeypatch.setattr(callback, "_create_single_species_heatmap", capture_figure)
    _run_callback(
        OrderedDict(
            [
                ("val__corr__track_b", torch.tensor(0.8)),
                ("val__corr__track_a", torch.tensor(0.9)),
            ]
        ),
        mode="single-species",
        species=["human"],
        callback=callback,
    )

    assert len(captured_figures) == 1
    panel_axis = next(axis for axis in captured_figures[0].axes if axis.get_title())
    assert [label.get_text() for label in panel_axis.get_yticklabels()] == [
        "track_b",
        "track_a",
    ]
