"""Tests for the validation correlation heatmap callback."""

from collections import OrderedDict
from types import SimpleNamespace

import lightning as L
import matplotlib.pyplot as plt
import pytest
import torch
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader, TensorDataset

from regrex.training.callbacks.correlation_heatmap import CorrelationHeatmapCallback


def _fake_trainer(callback_metrics):
    # A non-zero rank without W&B builds the heatmap but writes nothing.
    return SimpleNamespace(current_epoch=0, callback_metrics=callback_metrics, loggers=[], is_global_zero=False)


def _run_callback(callback_metrics, *, mode, species, callback=None):
    callback = callback or CorrelationHeatmapCallback()
    trainer = _fake_trainer(callback_metrics)
    module = SimpleNamespace(mode=mode, species=species)
    callback.on_validation_end(trainer, module)


def test_multi_species_heatmap_separates_panels_and_preserves_order(monkeypatch):
    callback = CorrelationHeatmapCallback()
    captured_figures = []
    create_heatmap = callback._create_multi_species_heatmap

    def capture_figure(correlations, species, epoch):
        figure = create_heatmap(correlations, species, epoch)
        captured_figures.append(figure)
        return figure

    monkeypatch.setattr(callback, "_create_multi_species_heatmap", capture_figure)
    trainer = _fake_trainer(
        OrderedDict(
            [
                ("val__corr__human", torch.tensor(0.5)),
                ("val__corr__human__h_second", torch.tensor(0.8)),
                ("val__corr__mouse", torch.tensor(0.4)),
                ("val__corr__mouse__m_first", torch.tensor(0.7)),
                ("val__corr__human__h_first__extra", torch.tensor(0.9)),
                ("val__corr__mouse__m_second", torch.tensor(0.6)),
            ]
        )
    )
    module = SimpleNamespace(mode="multi-species", species=["human", "mouse"])

    callback.on_validation_end(trainer, module)

    assert len(captured_figures) == 1
    figure = captured_figures[0]
    panel_axes = [axis for axis in figure.axes if axis.get_title(loc="left")]
    assert [axis.get_title(loc="left") for axis in panel_axes] == ["human - Epoch 0", "mouse - Epoch 0"]
    assert [[label.get_text() for label in axis.get_yticklabels()] for axis in panel_axes] == [
        ["h_second", "h_first__extra"],
        ["m_first", "m_second"],
    ]


@pytest.mark.parametrize(
    "metric_key, message",
    [
        ("val__corr__unknown__track", "Unknown species"),
        ("val__corr__track", "Malformed"),
        ("val__corr__human__", "Malformed"),
        ("val__corr__human__mouse__track", "Ambiguous species"),
    ],
)
def test_multi_species_heatmap_rejects_invalid_track_keys(metric_key, message):
    with pytest.raises(ValueError, match=message):
        _run_callback(
            OrderedDict([(metric_key, torch.tensor(0.5))]),
            mode="multi-species",
            species=(
                ["human", "mouse"] if metric_key != "val__corr__human__mouse__track" else ["human", "human__mouse"]
            ),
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
    panel_axis = next(axis for axis in captured_figures[0].axes if axis.get_title(loc="left"))
    assert [label.get_text() for label in panel_axis.get_yticklabels()] == [
        "track_b",
        "track_a",
    ]


def test_multi_species_aggregates_only_skip_empty_panels(monkeypatch):
    callback = CorrelationHeatmapCallback()
    monkeypatch.setattr(
        callback,
        "_create_multi_species_heatmap",
        lambda *args: pytest.fail("species aggregates must not create an empty heatmap"),
    )

    _run_callback(
        OrderedDict(
            [
                ("val__corr__human", torch.tensor(0.8)),
                ("val__corr__mouse", torch.tensor(0.7)),
            ]
        ),
        mode="multi-species",
        species=["human", "mouse"],
        callback=callback,
    )


def test_ambiguous_species_vocab_is_rejected_before_aggregate_filtering():
    with pytest.raises(ValueError, match="Ambiguous species vocabulary"):
        _run_callback(
            OrderedDict([("val__corr__human__mouse", torch.tensor(0.8))]),
            mode="multi-species",
            species=["human", "human__mouse"],
        )


class _ValidationModule(L.LightningModule):
    mode = "single-species"
    species = ["human"]

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)

    def training_step(self, batch, batch_idx):  # noqa: ARG002
        return self.weight.square()

    def validation_step(self, batch, batch_idx):  # noqa: ARG002
        self.log("val__corr__track", torch.tensor(0.75), on_step=False, on_epoch=True)


def test_real_fit_skips_sanity_heatmap_and_logs_one_epoch_artifact(wandb_logger_spy):
    logger = wandb_logger_spy
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        logger=logger,
        callbacks=[CorrelationHeatmapCallback()],
        max_epochs=1,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        num_sanity_val_steps=1,
    )
    loader = DataLoader(TensorDataset(torch.zeros(1, 1)), batch_size=1)

    trainer.fit(_ValidationModule(), train_dataloaders=loader, val_dataloaders=loader)

    heatmaps = [payload for payload in logger.spy.logged if "val__correlation_heatmap" in payload]
    assert len(heatmaps) == 1
    assert heatmaps[0]["epoch"] == 0


def test_real_fit_with_csv_logger_saves_heatmap_beside_metrics(tmp_path):
    csv_logger = CSVLogger(tmp_path)
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        logger=csv_logger,
        callbacks=[CorrelationHeatmapCallback()],
        max_epochs=1,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
    )
    loader = DataLoader(TensorDataset(torch.zeros(1, 1)), batch_size=1)

    trainer.fit(_ValidationModule(), train_dataloaders=loader, val_dataloaders=loader)

    log_dir = tmp_path / "lightning_logs" / "version_0"
    assert (log_dir / "metrics.csv").is_file()
    assert [path.name for path in (log_dir / "figures").iterdir()] == ["val__correlation_heatmap_epoch000.png"]


def test_single_species_heatmap_labels_every_track_above_sixty():
    callback = CorrelationHeatmapCallback()
    correlations = {f"track_{index:02d}": 0.5 for index in range(61)}
    figure = callback._create_single_species_heatmap(correlations, epoch=0)
    panel_axis = next(axis for axis in figure.axes if axis.get_title(loc="left"))
    assert [label.get_text() for label in panel_axis.get_yticklabels()] == list(correlations)
    assert len(panel_axis.texts) == 61  # one annotation per track
    plt.close(figure)
