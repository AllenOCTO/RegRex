"""Callback that logs predicted vs. target track plots (W&B, or PNG files without W&B)."""

import os
from typing import Any

import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import lightning as L
import numpy as np
import torch

from regrex.models.base import model_output_geometry
from regrex.training.batch_utils import forward_batch, prepare_targets
from regrex.training.callbacks._figure_logging import log_figure
from regrex.utils.visualize_tracks import create_track_plot


class VisualizeTracksCallback(L.Callback):
    """Sample validation predictions and log overlay plots with ``log_figure``.

    Uses reservoir sampling to pick representative samples without
    requiring an extra data pass.

    Args:
        n_samples: Number of samples to visualize per epoch.
        log_every_n_epochs: How often to generate plots.
        seed: Random seed for reproducible sampling.
    """

    def __init__(self, n_samples: int = 3, log_every_n_epochs: int = 1, seed: int = 42):
        super().__init__()
        self.n_samples = n_samples
        self.log_every_n_epochs = log_every_n_epochs
        self.rng = np.random.RandomState(seed)

    def on_validation_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Reset sample buffers for the new epoch."""
        if getattr(pl_module, "mode", None) == "single-species":
            self.sample_data: list[dict[str, Any]] | dict[str, list[dict[str, Any]]] = []
        else:  # multi-species
            self.sample_data = {species: [] for species in pl_module.species}  # type: ignore[union-attr]
        self.batches_seen = 0

    def on_validation_batch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule, outputs, batch, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        """Collect prediction samples via reservoir sampling."""
        if trainer.current_epoch % self.log_every_n_epochs != 0:
            return

        self.batches_seen += 1

        if pl_module.mode == "single-species":
            self._process_single_species_batch(pl_module, batch)
        elif pl_module.mode == "multi-species":
            self._process_multi_species_batch(pl_module, batch)

    def _process_single_species_batch(self, pl_module, batch):
        """Process single-species batch."""
        assert isinstance(self.sample_data, list), "sample_data should be a list for single-species mode"

        if len(self.sample_data) >= self.n_samples:
            return

        batch_size = batch["seq"].shape[0]

        with torch.no_grad():
            predictions, content_mask = forward_batch(batch, pl_module.model, pl_module.device)
            assert isinstance(predictions, torch.Tensor), "Single-species model must return a tensor"

            targets, mask = prepare_targets(
                batch["target"],
                batch.get("target_mask"),
                content_mask,
                output_bins=predictions.size(1),
                bin_size=pl_module.model.bin_size,
                target_coordinates=batch.get("target_coordinates"),
                output_geometry=model_output_geometry(pl_module.model),
            )
            for i in range(batch_size):
                if len(self.sample_data) < self.n_samples:
                    # Fill up to n_samples
                    self.sample_data.append(
                        {
                            "output": predictions[i].detach().float().cpu().numpy(),
                            "target": targets[i].cpu().numpy(),
                            "mask": mask[i].cpu().numpy(),
                        }
                    )
                else:
                    # Reservoir sampling: randomly replace with decreasing probability
                    j = self.rng.randint(0, self.batches_seen * batch_size)
                    if j < self.n_samples:
                        self.sample_data[j] = {
                            "output": predictions[i].detach().float().cpu().numpy(),
                            "target": targets[i].cpu().numpy(),
                            "mask": mask[i].cpu().numpy(),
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
                predictions_by_species, content_mask = forward_batch(species_batch, pl_module.model, pl_module.device)
                assert isinstance(predictions_by_species, dict), (
                    "Multi-species model must return a species-keyed mapping"
                )
                predictions = predictions_by_species[species]

                targets, mask = prepare_targets(
                    species_batch["target"],
                    species_batch.get("target_mask"),
                    content_mask,
                    output_bins=predictions.size(1),
                    bin_size=pl_module.model.bin_size,
                    target_coordinates=species_batch.get("target_coordinates"),
                    output_geometry=model_output_geometry(pl_module.model),
                )

                for i in range(batch_size):
                    if len(self.sample_data[species]) < self.n_samples:
                        # Fill up to n_samples
                        self.sample_data[species].append(
                            {
                                "output": predictions[i].detach().float().cpu().numpy(),
                                "target": targets[i].cpu().numpy(),
                                "mask": mask[i].cpu().numpy(),
                            }
                        )
                    else:
                        # Reservoir sampling: randomly replace with decreasing probability
                        j = self.rng.randint(0, self.batches_seen * batch_size)
                        if j < self.n_samples:
                            self.sample_data[species][j] = {
                                "output": predictions[i].detach().float().cpu().numpy(),
                                "target": targets[i].cpu().numpy(),
                                "mask": mask[i].cpu().numpy(),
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

        # Get target_names - from pl_module for finetuning, from pl_module.model for training
        celltype_names = getattr(pl_module, "target_names", None) or pl_module.model.target_names
        # Ensure celltype_names is a list (could be dict or Collection)
        if isinstance(celltype_names, dict):
            # For multi-species, get the first species' names as fallback
            celltype_names = list(celltype_names.values())[0]
        elif not isinstance(celltype_names, list):
            celltype_names = list(celltype_names) if celltype_names else []

        # Create and log plots
        assert isinstance(self.sample_data, list), "sample_data should be a list for single-species mode"
        for sample_idx, sample in enumerate(self.sample_data):
            title_prefix = f"Epoch {trainer.current_epoch}"
            fig = create_track_plot(
                output=sample["output"],
                target=sample["target"],
                mask=sample["mask"],
                celltype_names=celltype_names,
                sample_idx=sample_idx,
                title_prefix=title_prefix,
            )

            log_figure(trainer, f"val__predictions__sample_{sample_idx}", fig, epoch=trainer.current_epoch)

    def _log_multi_species(self, trainer, pl_module):
        """Log multi-species visualizations."""
        for species in pl_module.species:
            if not self.sample_data[species]:
                continue

            # Get target names - from pl_module for finetuning, from pl_module.model for training
            # (multi-species training only, finetuning is single-species)
            # Get celltype_names for this species
            target_names = getattr(pl_module, "target_names", None) or pl_module.model.target_names
            if isinstance(target_names, dict):
                celltype_names = list(target_names[species])
            else:
                celltype_names = list(target_names) if target_names else []

            # Create and log plots for this species
            assert isinstance(self.sample_data, dict), "sample_data should be a dict for multi-species mode"
            for sample_idx, sample in enumerate(self.sample_data[species]):
                title_prefix = f"{species} - Epoch {trainer.current_epoch}"
                fig = create_track_plot(
                    output=sample["output"],
                    target=sample["target"],
                    mask=sample["mask"],
                    celltype_names=celltype_names,
                    sample_idx=sample_idx,
                    title_prefix=title_prefix,
                )

                log_figure(
                    trainer, f"val__predictions__{species}__sample_{sample_idx}", fig, epoch=trainer.current_epoch
                )
