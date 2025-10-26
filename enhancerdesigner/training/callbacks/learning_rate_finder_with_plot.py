import matplotlib.pyplot as plt
from lightning.pytorch.callbacks import LearningRateFinder


class LearningRateFinderWithPlot(LearningRateFinder):
    def on_fit_start(self, trainer, pl_module):
        super().on_fit_start(trainer, pl_module)

        # After lr_find completes, plot and log
        if self.optimal_lr is not None:
            results = self.optimal_lr.results

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(results["lr"], results["loss"])
            ax.set_xscale("log")
            ax.set_xlabel("Learning Rate")
            ax.set_ylabel("Loss")
            ax.set_title("Learning Rate Finder")
            ax.grid(True, alpha=0.3)

            # Mark the suggested LR if available
            if hasattr(self.optimal_lr, "suggestion"):
                suggested_lr = self.optimal_lr.suggestion()
                ax.axvline(x=suggested_lr, color="r", linestyle="--", label=f"Suggested LR: {suggested_lr:.2e}")
                ax.legend()

            # Log to wandb
            if trainer.logger is not None:
                trainer.logger.experiment.log({"lr_finder_curve": fig})

            plt.close(fig)
