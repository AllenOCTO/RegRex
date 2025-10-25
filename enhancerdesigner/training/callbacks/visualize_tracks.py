import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

from enhancerdesigner.training.batch_utils import center_crop_target


class VisualizeTracksCallback(L.Callback):
    def __init__(self, n_samples=3, log_every_n_epochs=1, seed=42):
        super().__init__()
        self.n_samples = n_samples
        self.log_every_n_epochs = log_every_n_epochs
        self.rng = np.random.RandomState(seed)

    def on_validation_epoch_start(self, trainer, pl_module):
        if pl_module.mode == "single-species":
            self.sample_data = []
        else:  # multi-species
            self.sample_data = {species: [] for species in pl_module.species}
        self.batches_seen = 0

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.current_epoch % self.log_every_n_epochs != 0:
            return

        self.batches_seen += 1

        if pl_module.mode == "single-species":
            self._process_single_species_batch(pl_module, batch)
        elif pl_module.mode == "multi-species":
            self._process_multi_species_batch(pl_module, batch)

    def _process_single_species_batch(self, pl_module, batch):
        """Process single-species batch."""
        if len(self.sample_data) >= self.n_samples:
            return

        batch_size = batch["seq"].shape[0]

        with torch.no_grad():
            predictions = pl_module(batch["seq"].to(pl_module.device))

            # Get targets and masks
            targets = batch["target"]
            masks = batch.get("mask", torch.ones_like(targets))

            # Center crop targets to match prediction length
            if predictions.size(1) < targets.size(1):
                targets, masks = center_crop_target(targets, masks, predictions.size(1))

            for i in range(batch_size):
                if len(self.sample_data) < self.n_samples:
                    # Fill up to n_samples
                    self.sample_data.append(
                        {
                            "output": predictions[i].detach().cpu().numpy(),
                            "target": targets[i].cpu().numpy(),
                            "mask": masks[i].cpu().numpy(),
                        }
                    )
                else:
                    # Reservoir sampling: randomly replace with decreasing probability
                    j = self.rng.randint(0, self.batches_seen * batch_size)
                    if j < self.n_samples:
                        self.sample_data[j] = {
                            "output": predictions[i].detach().cpu().numpy(),
                            "target": targets[i].cpu().numpy(),
                            "mask": masks[i].cpu().numpy(),
                        }

    def _process_multi_species_batch(self, pl_module, batch):
        """Process multi-species batch."""
        with torch.no_grad():
            for species in pl_module.species:
                if species not in batch:
                    continue

                # Check if we already have enough samples for this species
                if len(self.sample_data[species]) >= self.n_samples:
                    continue

                species_batch = batch[species]
                batch_size = species_batch["seq"].shape[0]

                # Get predictions for this species
                predictions = pl_module(species_batch["seq"].to(pl_module.device))[species]

                # Get targets and masks
                targets = species_batch["target"]
                masks = species_batch.get("mask", torch.ones_like(targets))

                # Center crop targets to match prediction length
                if predictions.size(1) < targets.size(1):
                    targets, masks = center_crop_target(targets, masks, predictions.size(1))

                for i in range(batch_size):
                    if len(self.sample_data[species]) < self.n_samples:
                        # Fill up to n_samples
                        self.sample_data[species].append(
                            {
                                "output": predictions[i].detach().cpu().numpy(),
                                "target": targets[i].cpu().numpy(),
                                "mask": masks[i].cpu().numpy(),
                            }
                        )
                    else:
                        # Reservoir sampling: randomly replace with decreasing probability
                        j = self.rng.randint(0, self.batches_seen * batch_size)
                        if j < self.n_samples:
                            self.sample_data[species][j] = {
                                "output": predictions[i].detach().cpu().numpy(),
                                "target": targets[i].cpu().numpy(),
                                "mask": masks[i].cpu().numpy(),
                            }

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.current_epoch % self.log_every_n_epochs != 0:
            return

        if pl_module.mode == "single-species":
            self._log_single_species(trainer, pl_module)
        elif pl_module.mode == "multi-species":
            self._log_multi_species(trainer, pl_module)

    def _log_single_species(self, trainer, pl_module):
        """Log single-species visualizations."""
        if not self.sample_data:
            return

        celltype_names = pl_module.model.target_names

        # Create and log plots
        for sample_idx, sample in enumerate(self.sample_data):
            fig = self._create_track_plot(
                sample["output"], sample["target"], sample["mask"], celltype_names, sample_idx, trainer.current_epoch
            )

            if trainer.logger:
                trainer.logger.experiment.log(
                    {f"val/predictions/sample_{sample_idx}": wandb.Image(fig), "epoch": trainer.current_epoch}
                )

            plt.close(fig)

    def _log_multi_species(self, trainer, pl_module):
        """Log multi-species visualizations."""
        for species in pl_module.species:
            if not self.sample_data[species]:
                continue

            celltype_names = pl_module.model.target_names[species]

            # Create and log plots for this species
            for sample_idx, sample in enumerate(self.sample_data[species]):
                fig = self._create_track_plot(
                    sample["output"],
                    sample["target"],
                    sample["mask"],
                    celltype_names,
                    sample_idx,
                    trainer.current_epoch,
                    species=species,
                )

                if trainer.logger:
                    trainer.logger.experiment.log(
                        {
                            f"val/predictions/{species}/sample_{sample_idx}": wandb.Image(fig),
                            "epoch": trainer.current_epoch,
                        }
                    )

                plt.close(fig)

    def _create_track_plot(self, output, target, mask, celltype_names, sample_idx, epoch, species=None):
        """Create the track visualization plot."""
        n_bins = output.shape[0]
        n_celltypes = len(celltype_names)

        # Create figure with subplots for each celltype
        fig, axes = plt.subplots(n_celltypes, 2, figsize=(20, n_celltypes * 2), sharex=True, sharey="row")

        if n_celltypes == 1:
            axes = axes.reshape(1, -1)

        # Add species to title if multi-species
        title = f"Sample {sample_idx} - Epoch {epoch}"
        if species:
            title = f"{species} - {title}"
        fig.suptitle(title, fontsize=14, y=0.995)

        # Plot each celltype
        for idx, celltype in enumerate(celltype_names):
            # Target
            ax_target = axes[idx, 0]
            target_data = target[:, idx]
            mask_data = mask[:, idx]
            x = np.arange(len(target_data))

            ax_target.fill_between(x, 0, target_data, color="royalblue", linewidth=0, alpha=0.8)

            ax_target.set_ylabel(f"{celltype}\n(Target)", fontsize=9, rotation=0, ha="right", va="center")
            ax_target.set_xlim(0, n_bins)
            ax_target.set_ylim(0, max(np.max(target_data), np.max(output[:, idx])) * 1.1)
            self._style_axis(ax_target)

            # Prediction
            ax_pred = axes[idx, 1]
            pred_data = output[:, idx]

            ax_pred.fill_between(x, 0, pred_data, color="darkorange", linewidth=0, alpha=0.8)
            ax_pred.set_ylabel("Prediction", fontsize=9, rotation=0, ha="right", va="center")
            ax_pred.set_xlim(0, n_bins)
            self._style_axis(ax_pred)

        # X-axis labels only on bottom
        axes[-1, 0].set_xlabel("Bin position", fontsize=10)
        axes[-1, 1].set_xlabel("Bin position", fontsize=10)
        axes[-1, 0].spines["bottom"].set_visible(True)
        axes[-1, 1].spines["bottom"].set_visible(True)

        plt.tight_layout()
        plt.subplots_adjust(hspace=0.15, top=0.97)

        return fig

    def _style_axis(self, ax):
        """Apply consistent styling to axis."""
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(True)
        ax.spines["bottom"].set_visible(False)
        ax.grid(axis="y", alpha=0.2, linewidth=0.5)
        ax.tick_params(axis="y", labelsize=8)
        ax.tick_params(axis="x", length=0)
