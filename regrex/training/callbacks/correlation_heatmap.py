"""Callback that logs a per-cell-type correlation heatmap (W&B, or PNG files without W&B)."""

import os

import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import lightning as L
import matplotlib.pyplot as plt
import numpy as np

from regrex.plotting import plot_heatmap, publication_style
from regrex.training.callbacks._figure_logging import log_figure


class CorrelationHeatmapCallback(L.Callback):
    """Log a heatmap of per-cell-type Pearson correlations at the end of validation.

    Figures go to W&B, or to PNG files when the run has no W&B logger (see ``log_figure``).
    Supports both single-species and multi-species modes.

    Args:
        log_every_n_epochs: How often to generate the heatmap.
    """

    def __init__(self, log_every_n_epochs: int = 1):
        super().__init__()
        self.log_every_n_epochs = log_every_n_epochs

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Collect logged correlation metrics and log a heatmap image.

        This runs after the module's ``on_validation_epoch_end`` hook, which is
        where the validation metrics are computed and logged.
        """
        if getattr(trainer, "sanity_checking", False):
            return
        if trainer.current_epoch % self.log_every_n_epochs != 0:
            return

        # Extract correlation metrics from logged metrics
        correlations = {}
        species = getattr(pl_module, "species", [])
        mode = getattr(pl_module, "mode", None)
        if mode == "multi-species":
            self._validate_species_vocab(species)
        for key, value in trainer.callback_metrics.items():
            if key.startswith("val__corr__") and key != "val__corr":
                celltype = key.removeprefix("val__corr__")
                # Skip species-level aggregates if in multi-species mode
                if mode != "multi-species" or celltype not in species:
                    correlations[celltype] = value.item()

        if not correlations:
            return

        # Create visualization based on mode
        if mode == "single-species":
            fig = self._create_single_species_heatmap(correlations, trainer.current_epoch)
        elif mode == "multi-species":
            fig = self._create_multi_species_heatmap(correlations, species, trainer.current_epoch)
        else:
            return

        log_figure(trainer, "val__correlation_heatmap", fig, epoch=trainer.current_epoch)

    @staticmethod
    def _validate_species_vocab(species_list: list[str]) -> None:
        """Reject species names that make delimiter-based metric keys ambiguous."""
        if len(set(species_list)) != len(species_list):
            raise ValueError(f"Duplicate species names are not allowed: {species_list!r}.")
        if any(not species for species in species_list):
            raise ValueError("Species names must be non-empty.")

        for index, species in enumerate(species_list):
            for other_species in species_list[index + 1 :]:
                if other_species.startswith(f"{species}__") or species.startswith(f"{other_species}__"):
                    raise ValueError(
                        "Ambiguous species vocabulary: delimiter-prefix overlap between "
                        f"{species!r} and {other_species!r}."
                    )

    def _create_single_species_heatmap(self, correlations: dict[str, float], epoch: int) -> plt.Figure:
        """Build a heatmap figure for single-species correlations.

        Returns:
            Matplotlib figure.
        """
        celltypes = list(correlations.keys())
        values = list(correlations.values())

        fig = plot_heatmap(
            np.array(values).reshape(-1, 1),
            row_labels=celltypes,
            max_tick_labels=len(celltypes),  # every track stays identifiable; the figure is height-scaled
            col_labels=["Correlation"],
            kind="diverging",
            vmin=-1,
            vmax=1,
            annotate=True,
            fmt=".3f",
            colorbar_label="Pearson correlation",
            title=f"Validation correlations - epoch {epoch}",
            figsize=(3.2, max(2.5, len(celltypes) * 0.28 + 1.0)),
        )
        return fig

    def _create_multi_species_heatmap(
        self, correlations: dict[str, float], species_list: list[str], epoch: int
    ) -> plt.Figure:
        """Build a multi-panel heatmap figure, one panel per species.

        Returns:
            Matplotlib figure.
        """
        # Organize by species.  Multi-species metric keys use the canonical
        # ``{species}__{track}`` suffix after ``val__corr__``.
        species_correlations: dict[str, dict[str, float]] = {species: {} for species in species_list}

        for key, value in correlations.items():
            if "__" not in key:
                raise ValueError(f"Malformed multi-species correlation key {key!r}; expected '<species>__<track>'.")

            matches = [species for species in species_list if key.startswith(f"{species}__")]
            if not matches:
                raise ValueError(f"Unknown species in multi-species correlation key {key!r}.")
            if len(matches) > 1:
                raise ValueError(f"Ambiguous species in multi-species correlation key {key!r}: {matches!r}.")

            species = matches[0]
            celltype = key[len(species) + 2 :]
            if not celltype:
                raise ValueError(f"Malformed multi-species correlation key {key!r}; track name is empty.")
            species_correlations[species][celltype] = value

        species_correlations = {species: corr for species, corr in species_correlations.items() if corr}

        # Create subplots
        n_species = len(species_correlations)
        # get the maximum number of cell types across species
        max_celltypes = max(len(corr_dict) for corr_dict in species_correlations.values())
        with publication_style():  # stays active while the panels are drawn, so every font matches
            fig, axes = plt.subplots(
                1, n_species, figsize=(3.2 * n_species, max(2.5, max_celltypes * 0.28 + 1.0)), squeeze=False
            )
            for ax, (species, corr_dict) in zip(axes[0], species_correlations.items(), strict=True):
                plot_heatmap(
                    np.array(list(corr_dict.values())).reshape(-1, 1),
                    row_labels=list(corr_dict.keys()),
                    col_labels=["Correlation"],
                    kind="diverging",
                    vmin=-1,
                    vmax=1,
                    annotate=True,
                    fmt=".3f",
                    colorbar_label="Pearson correlation",
                    title=f"{species} - Epoch {epoch}",
                    max_tick_labels=max_celltypes,
                    ax=ax,
                )
            fig.tight_layout()
        return fig
