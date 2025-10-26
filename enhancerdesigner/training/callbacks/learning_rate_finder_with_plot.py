import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import wandb
from lightning.pytorch.callbacks import LearningRateFinder


class LearningRateFinderWithPlot(LearningRateFinder):
    def on_fit_start(self, trainer, pl_module):
        super().on_fit_start(trainer, pl_module)

        if self.optimal_lr is not None:
            results = self.optimal_lr.results

            # Use a clean seaborn style
            sns.set_style("white")
            sns.set_context("talk")

            fig, ax = plt.subplots(figsize=(14, 8))

            # Create gradient color effect
            lrs = np.array(results["lr"])
            losses = np.array(results["loss"])

            # Plot with gradient colors based on position
            colors = sns.color_palette("viridis", len(lrs))
            for i in range(len(lrs) - 1):
                ax.plot(lrs[i : i + 2], losses[i : i + 2], color=colors[i], linewidth=3, alpha=0.8)

            ax.set_xscale("log")
            ax.set_xlabel("Learning Rate", fontsize=16, fontweight="bold")
            ax.set_ylabel("Loss", fontsize=16, fontweight="bold")
            ax.set_title("Learning Rate Finder", fontsize=18, fontweight="bold", pad=25)

            # Subtle grid
            ax.grid(True, alpha=0.2, linestyle=":", linewidth=1)

            # Mark the suggested LR
            if hasattr(self.optimal_lr, "suggestion"):
                suggested_lr = self.optimal_lr.suggestion()

                # Vertical line
                ax.axvline(
                    x=suggested_lr,
                    color="#E74C3C",  # Vibrant red
                    linestyle="--",
                    linewidth=3,
                    alpha=0.9,
                    label=f"Optimal LR: {suggested_lr:.2e}",
                )

                # Add annotation with arrow
                loss_at_lr = losses[np.argmin(np.abs(lrs - suggested_lr))]
                ax.annotate(
                    f"Optimal: {suggested_lr:.2e}",
                    xy=(suggested_lr, loss_at_lr),
                    xytext=(suggested_lr * 10, loss_at_lr * 1.2),
                    fontsize=12,
                    fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.5", "facecolor": "#E74C3C", "alpha": 0.2},
                    arrowprops={"arrowstyle": "->", "color": "#E74C3C", "lw": 2, "connectionstyle": "arc3,rad=0.3"},
                )

                ax.legend(fontsize=13, loc="best", frameon=True, shadow=True, fancybox=True, framealpha=0.9)

            # Clean up spines
            sns.despine(left=False, bottom=False)

            plt.tight_layout()

            if trainer.logger is not None:
                trainer.logger.experiment.log({"lr_finder_curve": wandb.Image(fig)})

            plt.close(fig)
