"""Callback that runs the LR finder and logs the curve (W&B, or a PNG file without W&B)."""

import matplotlib.pyplot as plt
from lightning.pytorch.callbacks import LearningRateFinder

from regrex.training.callbacks._figure_logging import log_figure


class LearningRateFinderWithPlot(LearningRateFinder):
    """Run Lightning's LR finder at fit start and log the loss-vs-LR curve with ``log_figure``."""

    def on_fit_start(self, trainer, pl_module):
        """Execute LR range test and log the resulting plot."""
        super().on_fit_start(trainer, pl_module)

        # After lr_find completes, plot and log
        if self.optimal_lr is not None:
            results = self.optimal_lr.results

            from regrex.plotting import SIGNAL_COLORS, publication_style

            with publication_style():  # stays active while drawing, so every font matches
                fig, ax = plt.subplots(figsize=(5.0, 3.2))
                ax.plot(results["lr"], results["loss"], color=SIGNAL_COLORS["predicted"])
                ax.set_xscale("log")
                ax.set_xlabel("Learning rate")
                ax.set_ylabel("Loss")
                ax.set_title("Learning rate finder")

                if hasattr(self.optimal_lr, "suggestion"):
                    suggested_lr = self.optimal_lr.suggestion()
                    ax.axvline(
                        x=suggested_lr,
                        color=SIGNAL_COLORS["highlight"],
                        linestyle="--",
                        label=f"Suggested LR: {suggested_lr:.2e}",
                    )
                    ax.axvspan(
                        suggested_lr * 0.5, suggested_lr * 2, alpha=0.15, color=SIGNAL_COLORS["highlight"], linewidth=0
                    )
                    ax.legend()

                fig.tight_layout()
                log_figure(trainer, "lr_finder_curve", fig)
