"""Callback that logs per-pseudobulk and per-gene Pearson correlation histograms to W&B."""

import matplotlib

matplotlib.use("Agg")  # headless backend -- must be set before importing pyplot
import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

from enhancerdesigner.training.metrics import PearsonCorrAcrossTargetsPerSequence
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class CorrelationHistogramCallback(L.Callback):
    """Log histograms of per-pseudobulk and per-gene Pearson correlations to W&B.

    At the end of each validation epoch, logs two matplotlib histogram images:

    * ``val__corr_histogram__per_pseudobulk`` -- distribution of per-pseudobulk
      correlations (one value per pseudobulk, computed across genes).
    * ``val__corr_histogram__per_gene`` -- distribution of per-gene correlations
      (one value per gene, computed across pseudobulks). Requires
      :class:`~enhancerdesigner.training.metrics.PearsonCorrAcrossTargetsPerSequence`
      to be present in ``val_metrics``.

    Args:
        log_every_n_epochs: How often to generate the histograms.
        n_bins: Number of histogram bins.
    """

    def __init__(self, log_every_n_epochs: int = 1, n_bins: int = 40) -> None:
        super().__init__()
        self.log_every_n_epochs = log_every_n_epochs
        self.n_bins = n_bins

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Collect correlation data and log histogram images to W&B."""
        if trainer.current_epoch % self.log_every_n_epochs != 0:
            return
        if not trainer.logger:
            return

        log_data: dict = {"epoch": trainer.current_epoch}

        per_pseudobulk = self._collect_per_pseudobulk(trainer, pl_module)
        if per_pseudobulk is not None:
            values_pb = per_pseudobulk.cpu().numpy()
            fig = self._make_histogram(
                values_pb,
                xlabel="Pearson correlation per pseudobulk",
                title=f"Per-pseudobulk Pearson correlations -- Epoch {trainer.current_epoch}",
            )
            log_data["val__corr_histogram__per_pseudobulk"] = wandb.Image(fig)
            log_data["val__corr_dist__per_pseudobulk"] = wandb.plot.histogram(
                wandb.Table(data=[[float(v)] for v in values_pb], columns=["Pearson r"]),
                "Pearson r",
                title="Per-pseudobulk Pearson correlations",
            )
            log_data["val__corr_heatmap__per_pseudobulk"] = wandb.Histogram(values_pb.tolist(), num_bins=self.n_bins)
            plt.close(fig)
        else:
            logger.warning("CorrelationHistogramCallback: no per-pseudobulk correlations found in callback_metrics")

        per_gene = self._collect_per_gene(pl_module)
        if per_gene is not None:
            values_pg = per_gene.cpu().numpy()
            fig = self._make_histogram(
                values_pg,
                xlabel="Pearson correlation per gene",
                title=f"Per-gene Pearson correlations -- Epoch {trainer.current_epoch}",
            )
            log_data["val__corr_histogram__per_gene"] = wandb.Image(fig)
            log_data["val__corr_dist__per_gene"] = wandb.plot.histogram(
                wandb.Table(data=[[float(v)] for v in values_pg], columns=["Pearson r"]),
                "Pearson r",
                title="Per-gene Pearson correlations",
            )
            log_data["val__corr_heatmap__per_gene"] = wandb.Histogram(values_pg.tolist(), num_bins=self.n_bins)
            plt.close(fig)
        else:
            logger.warning("CorrelationHistogramCallback: PearsonCorrAcrossTargetsPerSequence not found in val_metrics")

        if len(log_data) > 1:
            trainer.logger.experiment.log(log_data)  # type: ignore[attr-defined]

    def _make_histogram(self, values: np.ndarray, xlabel: str, title: str) -> plt.Figure:
        """Build a count histogram figure.

        Args:
            values: 1-D array of correlation values.
            xlabel: X-axis label.
            title: Plot title.

        Returns:
            Matplotlib figure (caller must close it).
        """
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(values, bins=self.n_bins, range=(-1.0, 1.0), color="steelblue", edgecolor="white", linewidth=0.4)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.set_title(title)
        ax.set_xlim(-1.0, 1.0)
        mean_val = float(np.mean(values))
        median_val = float(np.median(values))
        ax.axvline(mean_val, color="tomato", linestyle="--", linewidth=1.2, label=f"mean={mean_val:.3f}")
        ax.axvline(median_val, color="gold", linestyle=":", linewidth=1.2, label=f"median={median_val:.3f}")
        ax.legend(fontsize=8)
        plt.tight_layout()
        return fig

    def _collect_per_pseudobulk(self, trainer: L.Trainer, pl_module: L.LightningModule) -> torch.Tensor | None:
        """Collect per-pseudobulk correlation values from callback_metrics.

        Returns:
            1-D tensor of correlation values, one per pseudobulk, or None.
        """
        species = getattr(pl_module, "species", [])
        values = []
        for key, value in trainer.callback_metrics.items():
            if not key.startswith("val__corr__"):
                continue
            tail = key[len("val__corr__") :]
            if tail in species:
                continue
            values.append(value.item())

        if not values:
            return None
        return torch.tensor(values)

    def _collect_per_gene(self, pl_module: L.LightningModule) -> torch.Tensor | None:
        """Read last_result from PearsonCorrAcrossTargetsPerSequence, if present.

        Returns:
            1-D tensor of per-gene correlations, or None.
        """
        val_metrics = getattr(pl_module, "val_metrics", None)
        if val_metrics is None:
            return None
        for metric in val_metrics:
            if isinstance(metric, PearsonCorrAcrossTargetsPerSequence):
                result = getattr(metric, "last_result", None)
                if result is not None and result.numel() > 0:
                    return result
        return None
