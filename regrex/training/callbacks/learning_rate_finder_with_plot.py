"""Callback that runs the LR finder and logs the curve to W&B."""

import matplotlib.pyplot as plt
import seaborn as sns
import wandb
from lightning.pytorch.callbacks import LearningRateFinder

from regrex.training.callbacks._figure_logging import figure_experiment, warn_if_figures_dropped


class LearningRateFinderWithPlot(LearningRateFinder):
    """Run Lightning's LR finder at fit start and log the loss-vs-LR curve to W&B."""

    def on_fit_start(self, trainer, pl_module):
        """Execute LR range test and log the resulting plot."""
        super().on_fit_start(trainer, pl_module)

        # After lr_find completes, plot and log
        if self.optimal_lr is not None:
            results = self.optimal_lr.results

            # Set seaborn style
            sns.set_style("whitegrid")
            sns.set_context("notebook", font_scale=1.2)

            fig, ax = plt.subplots(figsize=(12, 7))

            # Plot with seaborn color palette
            color = sns.color_palette("husl", 1)[0]
            ax.plot(results["lr"], results["loss"], linewidth=2.5, color=color, alpha=0.8)

            ax.set_xscale("log")
            ax.set_xlabel("Learning Rate", fontsize=14, fontweight="bold")
            ax.set_ylabel("Loss", fontsize=14, fontweight="bold")
            ax.set_title("Learning Rate Finder", fontsize=16, fontweight="bold", pad=20)

            # Improve grid
            ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.7)

            # Mark the suggested LR if available
            if hasattr(self.optimal_lr, "suggestion"):
                suggested_lr = self.optimal_lr.suggestion()
                ax.axvline(
                    x=suggested_lr,
                    color=sns.color_palette("Set1")[0],  # Red from Set1 palette
                    linestyle="--",
                    linewidth=2.5,
                    label=f"Suggested LR: {suggested_lr:.2e}",
                    alpha=0.8,
                )

                # Add a subtle background highlight
                ax.axvspan(suggested_lr * 0.5, suggested_lr * 2, alpha=0.1, color=sns.color_palette("Set1")[0])

                ax.legend(fontsize=12, frameon=True, shadow=True, fancybox=True)

            # Improve tick labels
            ax.tick_params(labelsize=11)

            # Add a subtle border
            for spine in ax.spines.values():
                spine.set_edgecolor("#CCCCCC")
                spine.set_linewidth(1.5)

            plt.tight_layout()

            # Log to wandb
            experiment = figure_experiment(trainer)
            if experiment is not None:
                experiment.log({"lr_finder_curve": wandb.Image(fig)})
            else:
                warn_if_figures_dropped(trainer, type(self).__name__)

            plt.close(fig)
