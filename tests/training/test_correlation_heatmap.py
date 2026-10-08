"""Tests for the validation correlation heatmap callback."""

from collections import OrderedDict
from types import SimpleNamespace

import lightning as L
import pytest
import torch
from lightning.pytorch.loggers import CSVLogger, Logger
from torch.utils.data import DataLoader, TensorDataset

from regrex.training.callbacks.correlation_heatmap import CorrelationHeatmapCallback


def _run_callback(callback_metrics, *, mode, species, callback=None):
    callback = callback or CorrelationHeatmapCallback()
    trainer = SimpleNamespace(current_epoch=0, callback_metrics=callback_metrics, logger=None)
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
    trainer = SimpleNamespace(
        current_epoch=0,
        callback_metrics=OrderedDict(
            [
                ("val__corr__human", torch.tensor(0.5)),
                ("val__corr__human__h_second", torch.tensor(0.8)),
                ("val__corr__mouse", torch.tensor(0.4)),
                ("val__corr__mouse__m_first", torch.tensor(0.7)),
                ("val__corr__human__h_first__extra", torch.tensor(0.9)),
                ("val__corr__mouse__m_second", torch.tensor(0.6)),
            ]
        ),
        logger=None,
    )
    module = SimpleNamespace(mode="multi-species", species=["human", "mouse"])

    callback.on_validation_end(trainer, module)

    assert len(captured_figures) == 1
    figure = captured_figures[0]
    panel_axes = [axis for axis in figure.axes if axis.get_title()]
    assert [axis.get_title() for axis in panel_axes] == ["human - Epoch 0", "mouse - Epoch 0"]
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
    panel_axis = next(axis for axis in captured_figures[0].axes if axis.get_title())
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


class _ExperimentSpy:
    def __init__(self) -> None:
        self.logged: list[dict] = []

    def log(self, payload: dict) -> None:
        self.logged.append(payload)


class _LoggerSpy(Logger):
    def __init__(self) -> None:
        super().__init__()
        self._experiment = _ExperimentSpy()

    @property
    def experiment(self) -> _ExperimentSpy:
        return self._experiment

    @property
    def name(self) -> str:
        return "test"

    @property
    def version(self) -> str:
        return "0"

    def log_hyperparams(self, params, *args, **kwargs) -> None:
        pass

    def log_metrics(self, metrics, step=None) -> None:
        pass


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


def test_real_fit_skips_sanity_heatmap_and_logs_one_epoch_artifact():
    logger = _LoggerSpy()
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

    heatmaps = [payload for payload in logger.experiment.logged if "val__correlation_heatmap" in payload]
    assert len(heatmaps) == 1
    assert heatmaps[0]["epoch"] == 0


def test_real_fit_with_csv_logger_skips_heatmap_upload_and_warns(tmp_path, caplog):
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        logger=CSVLogger(tmp_path),
        callbacks=[CorrelationHeatmapCallback()],
        max_epochs=1,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
    )
    loader = DataLoader(TensorDataset(torch.zeros(1, 1)), batch_size=1)

    with caplog.at_level("WARNING"):
        trainer.fit(_ValidationModule(), train_dataloaders=loader, val_dataloaders=loader)

    assert "CorrelationHeatmapCallback: logger CSVLogger cannot store figures" in caplog.text
