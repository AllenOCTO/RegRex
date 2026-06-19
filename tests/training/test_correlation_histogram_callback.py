"""Tests for CorrelationHistogramCallback."""

from unittest.mock import MagicMock, patch

import torch

from enhancerdesigner.training.callbacks.correlation_histogram import CorrelationHistogramCallback
from enhancerdesigner.training.metrics import PearsonCorrAcrossTargetsPerSequence


def _make_trainer(callback_metrics: dict, current_epoch: int = 0):
    trainer = MagicMock()
    trainer.current_epoch = current_epoch
    trainer.callback_metrics = callback_metrics
    trainer.logger = MagicMock()
    return trainer


def _make_pl_module(val_metrics=None, species=None):
    pl_module = MagicMock()
    pl_module.val_metrics = val_metrics or []
    pl_module.species = species or []
    return pl_module


class TestCorrelationHistogramCallback:
    def test_logs_per_pseudobulk_histogram(self):
        callback = CorrelationHistogramCallback()
        metrics = {
            "val__corr": torch.tensor(0.5),
            "val__corr__bulk_A": torch.tensor(0.6),
            "val__corr__bulk_B": torch.tensor(0.4),
        }
        trainer = _make_trainer(metrics)
        pl_module = _make_pl_module()

        with (
            patch("wandb.Image") as mock_img,
            patch("wandb.plot.histogram") as mock_plot_hist,
            patch("wandb.Histogram") as mock_hist,
        ):
            callback.on_validation_epoch_end(trainer, pl_module)

        assert mock_img.call_count == 1
        assert mock_plot_hist.call_count == 1
        assert mock_hist.call_count == 1

    def test_logs_per_gene_histogram_when_metric_present(self):
        metric = PearsonCorrAcrossTargetsPerSequence()
        N, C = 20, 10
        preds = torch.randn(N, 1, C)
        targets = preds + 0.1 * torch.randn(N, 1, C)
        metric.update(preds, targets)
        metric.compute()
        metric.reset()  # state cleared, but last_result survives

        callback = CorrelationHistogramCallback()
        trainer = _make_trainer({"val__corr__cellA": torch.tensor(0.7)})
        pl_module = _make_pl_module(val_metrics=[metric])

        with (
            patch("wandb.Image") as mock_img,
            patch("wandb.plot.histogram") as mock_plot_hist,
            patch("wandb.Histogram") as mock_hist,
        ):
            callback.on_validation_epoch_end(trainer, pl_module)

        assert mock_img.call_count == 2  # per_pseudobulk + per_gene
        assert mock_plot_hist.call_count == 2
        assert mock_hist.call_count == 2

    def test_skips_species_aggregate_keys(self):
        callback = CorrelationHistogramCallback()
        metrics = {
            "val__corr": torch.tensor(0.5),
            "val__corr__human": torch.tensor(0.6),  # species aggregate — should be skipped
            "val__corr__human__track1": torch.tensor(0.7),
        }
        trainer = _make_trainer(metrics)
        pl_module = _make_pl_module(species=["human"])

        with (
            patch("wandb.Image") as mock_img,
            patch("wandb.plot.histogram") as mock_plot_hist,
            patch("wandb.Histogram") as mock_hist,
        ):
            callback.on_validation_epoch_end(trainer, pl_module)

        # Only track1 should appear — image was created once for that one value
        assert mock_img.call_count == 1
        assert mock_plot_hist.call_count == 1
        assert mock_hist.call_count == 1

    def test_skips_when_no_logger(self):
        callback = CorrelationHistogramCallback()
        trainer = _make_trainer({"val__corr__x": torch.tensor(0.5)})
        trainer.logger = None
        pl_module = _make_pl_module()

        with (
            patch("wandb.Image") as mock_img,
            patch("wandb.plot.histogram") as mock_plot_hist,
            patch("wandb.Histogram") as mock_hist,
        ):
            callback.on_validation_epoch_end(trainer, pl_module)

        mock_img.assert_not_called()
        mock_plot_hist.assert_not_called()
        mock_hist.assert_not_called()

    def test_respects_log_every_n_epochs(self):
        callback = CorrelationHistogramCallback(log_every_n_epochs=3)
        trainer = _make_trainer({"val__corr__x": torch.tensor(0.5)}, current_epoch=1)
        pl_module = _make_pl_module()

        with (
            patch("wandb.Image") as mock_img,
            patch("wandb.plot.histogram") as mock_plot_hist,
            patch("wandb.Histogram") as mock_hist,
        ):
            callback.on_validation_epoch_end(trainer, pl_module)

        mock_img.assert_not_called()
        mock_plot_hist.assert_not_called()
        mock_hist.assert_not_called()

    def test_no_histogram_when_no_corr_metrics(self):
        callback = CorrelationHistogramCallback()
        trainer = _make_trainer({"val__loss": torch.tensor(0.3)})
        pl_module = _make_pl_module()

        with (
            patch("wandb.Image") as mock_img,
            patch("wandb.plot.histogram") as mock_plot_hist,
            patch("wandb.Histogram") as mock_hist,
        ):
            callback.on_validation_epoch_end(trainer, pl_module)

        mock_img.assert_not_called()
        mock_plot_hist.assert_not_called()
        mock_hist.assert_not_called()
