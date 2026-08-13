"""Callback that logs a per-cell-type correlation heatmap to W&B."""

import matplotlib

matplotlib.use("Agg")  # headless backend — must be set before importing pyplot
import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import wandb


class CorrelationHeatmapCallback(L.Callback):
    """Log a heatmap of per-cell-type Pearson correlations to W&B at the end of validation.

    Supports both single-species and multi-species modes.

    Args:
        log_every_n_epochs: How often to generate the heatmap.
    """

    def __init__(self, log_every_n_epochs: int = 1):
        super().__init__()
        self.log_every_n_epochs = log_every_n_epochs

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Collect correlation metrics and log a heatmap image."""
        if trainer.current_epoch % self.log_every_n_epochs != 0:
            return

        # Extract correlation metrics from logged metrics
        correlations = {}
        species = getattr(pl_module, "species", [])
        for key, value in trainer.callback_metrics.items():
            if key.startswith("val__corr__") and key != "val__corr":
                celltype = key.replace("val__corr__", "")
                # Skip species-level aggregates if in multi-species mode
                if celltype not in species:
                    correlations[celltype] = value.item()

        if not correlations:
            return

        # Create visualization based on mode
        mode = getattr(pl_module, "mode", None)
        if mode == "single-species":
            fig = self._create_single_species_heatmap(correlations, trainer.current_epoch)
        elif mode == "multi-species":
            fig = self._create_multi_species_heatmap(correlations, species, trainer.current_epoch)
        else:
            return

        # Log to wandb
        experiment = getattr(getattr(trainer, "logger", None), "experiment", None)
        if experiment is not None and hasattr(experiment, "log"):
            experiment.log({"val__correlation_heatmap": wandb.Image(fig), "epoch": trainer.current_epoch})

        plt.close(fig)

    def _create_single_species_heatmap(self, correlations: dict[str, float], epoch: int) -> plt.Figure:
        """Build a heatmap figure for single-species correlations.

        Returns:
            Matplotlib figure.
        """
        celltypes = list(correlations.keys())
        values = list(correlations.values())

        # Cap row height so heatmaps with many assay groups remain readable
        fig, ax = plt.subplots(figsize=(12, max(4, min(len(celltypes) * 0.4, 40))))
        data = np.array(values).reshape(-1, 1)

        sns.heatmap(
            data,
            annot=True,
            fmt=".3f",
            cmap="RdYlGn",
            vmin=0,
            vmax=1,
            yticklabels=celltypes,
            xticklabels=["Correlation"],
            cbar_kws={"label": "Pearson Correlation"},
            ax=ax,
        )
        ax.set_title(f"Validation Correlations - Epoch {epoch}")
        plt.tight_layout()

        return fig

    def _create_multi_species_heatmap(
        self, correlations: dict[str, float], species_list: list[str], epoch: int
    ) -> plt.Figure:
        """Build a multi-panel heatmap figure, one panel per species.

        Returns:
            Matplotlib figure.
        """
        # Organize by species — keys are either "<label>" (single-species) or
        # "<species>__<label>" (multi-species, using __ separator matching W&B key convention).
        from collections import defaultdict

        species_correlations: dict[str, dict[str, float]] = defaultdict(dict)

        for key, value in correlations.items():
            matched = False
            for sp in species_list:
                prefix = sp + "__"
                if key.startswith(prefix):
                    species_correlations[sp][key[len(prefix) :]] = value
                    matched = True
                    break
            if not matched:
                species_correlations[species_list[0]][key] = value

        # Create subplots
        n_species = len(species_correlations)
        max_celltypes = max(len(corr_dict) for corr_dict in species_correlations.values())
        # Cap height so large assay-group heatmaps remain legible
        row_height = min(max_celltypes * 0.4, 40)
        fig, axes = plt.subplots(1, n_species, figsize=(6 * n_species, max(6, row_height)))
        if n_species == 1:
            axes = [axes]

        for ax, (species, corr_dict) in zip(axes, species_correlations.items(), strict=False):
            celltypes = list(corr_dict.keys())
            values = list(corr_dict.values())
            data = np.array(values).reshape(-1, 1)

            sns.heatmap(
                data,
                annot=True,
                fmt=".3f",
                cmap="RdYlGn",
                vmin=0,
                vmax=1,
                yticklabels=celltypes,
                xticklabels=["Correlation"],
                cbar_kws={"label": "Pearson Correlation"},
                ax=ax,
            )
            ax.set_title(f"{species} - Epoch {epoch}")

        plt.tight_layout()
        return fig
