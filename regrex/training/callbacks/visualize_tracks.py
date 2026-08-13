"""Callback that logs predicted vs. target track plots to W&B."""

import os
from typing import Any

import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

from regrex.training.batch_utils import center_crop_target
from regrex.utils.logger import setup_logger
from regrex.utils.visualize_tracks import create_track_plot

logger = setup_logger(__name__)


class VisualizeTracksCallback(L.Callback):
    """Sample validation predictions and log overlay plots to W&B.

    Uses reservoir sampling to pick representative samples without
    requiring an extra data pass.

    Args:
        n_samples: Number of samples to visualize per epoch.
        log_every_n_epochs: How often to generate plots.
        seed: Random seed for reproducible sampling.
        track_names: Explicit track names to plot (resolved per-species). When
            set, only these tracks are drawn — the primary knob for large heads
            like Enformer/Borzoi where plotting every track produces an
            unreadable figure.
        max_tracks: Fallback cap when ``track_names`` is not set. If a species
            has more tracks than this, the plot is skipped with a warning
            rather than producing a figure with thousands of subplots.
    """

    def __init__(
        self,
        n_samples: int = 3,
        log_every_n_epochs: int = 1,
        seed: int = 42,
        track_names: list[str] | None = None,
        max_tracks: int = 8,
    ):
        super().__init__()
        self.n_samples = n_samples
        self.log_every_n_epochs = log_every_n_epochs
        self.rng = np.random.RandomState(seed)
        self.track_names = list(track_names) if track_names is not None else None
        self.max_tracks = max_tracks
        # Skip-once per (species, epoch) to keep the log signal to noise reasonable.
        self._skip_warned: set[str] = set()

    def _select_tracks(self, celltype_names: list[str], species: str = "") -> list[int] | None:
        """Return the track indices to plot, or None to skip this species/head.

        - Explicit ``track_names`` → keep only those present in ``celltype_names``.
        - Otherwise, plot everything if ``len <= max_tracks``; else skip.
        """
        if self.track_names is not None:
            name_to_idx = {n: i for i, n in enumerate(celltype_names)}
            indices = [name_to_idx[n] for n in self.track_names if n in name_to_idx]
            if not indices and species not in self._skip_warned:
                logger.warning(
                    "VisualizeTracksCallback: none of track_names=%s found for %r; skipping.",
                    self.track_names,
                    species or "(single-species)",
                )
                self._skip_warned.add(species)
                return None
            return indices
        if len(celltype_names) <= self.max_tracks:
            return list(range(len(celltype_names)))
        if species not in self._skip_warned:
            logger.warning(
                "VisualizeTracksCallback: %d tracks for %r exceeds max_tracks=%d and no "
                "track_names configured; skipping track plot. Set `track_names: [...]` to opt in.",
                len(celltype_names),
                species or "(single-species)",
                self.max_tracks,
            )
            self._skip_warned.add(species)
        return None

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
            predictions = pl_module(batch["seq"].to(pl_module.device))

            # Get targets
            targets = batch["target"]

            # Center crop targets to match prediction length
            if predictions.size(1) < targets.size(1):
                targets, _ = center_crop_target(target=targets, mask=None, output_length=predictions.size(1))
            for i in range(batch_size):
                if len(self.sample_data) < self.n_samples:
                    # Fill up to n_samples
                    self.sample_data.append(
                        {
                            "output": predictions[i].detach().cpu().numpy(),
                            "target": targets[i].cpu().numpy(),
                        }
                    )
                else:
                    # Reservoir sampling: randomly replace with decreasing probability
                    j = self.rng.randint(0, self.batches_seen * batch_size)
                    if j < self.n_samples:
                        self.sample_data[j] = {
                            "output": predictions[i].detach().cpu().numpy(),
                            "target": targets[i].cpu().numpy(),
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

                # Get targets
                targets = species_batch["target"]

                # Center crop targets to match prediction length
                if predictions.size(1) < targets.size(1):
                    targets, _ = center_crop_target(target=targets, mask=None, output_length=predictions.size(1))

                for i in range(batch_size):
                    if len(self.sample_data[species]) < self.n_samples:
                        # Fill up to n_samples
                        self.sample_data[species].append(
                            {
                                "output": predictions[i].detach().cpu().numpy(),
                                "target": targets[i].cpu().numpy(),
                            }
                        )
                    else:
                        # Reservoir sampling: randomly replace with decreasing probability
                        j = self.rng.randint(0, self.batches_seen * batch_size)
                        if j < self.n_samples:
                            self.sample_data[species][j] = {
                                "output": predictions[i].detach().cpu().numpy(),
                                "target": targets[i].cpu().numpy(),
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

        indices = self._select_tracks(celltype_names)
        if not indices:
            return
        selected_names = [celltype_names[i] for i in indices]

        assert isinstance(self.sample_data, list), "sample_data should be a list for single-species mode"
        for sample_idx, sample in enumerate(self.sample_data):
            title_prefix = f"Epoch {trainer.current_epoch}"
            fig = create_track_plot(
                output=sample["output"][:, indices],
                target=sample["target"][:, indices],
                celltype_names=selected_names,
                sample_idx=sample_idx,
                title_prefix=title_prefix,
            )

            if trainer.logger:
                trainer.logger.experiment.log(
                    {f"val__predictions__sample_{sample_idx}": wandb.Image(fig), "epoch": trainer.current_epoch}
                )

            plt.close(fig)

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

            indices = self._select_tracks(celltype_names, species)
            if not indices:
                continue
            selected_names = [celltype_names[i] for i in indices]

            assert isinstance(self.sample_data, dict), "sample_data should be a dict for multi-species mode"
            for sample_idx, sample in enumerate(self.sample_data[species]):
                title_prefix = f"{species} - Epoch {trainer.current_epoch}"
                fig = create_track_plot(
                    output=sample["output"][:, indices],
                    target=sample["target"][:, indices],
                    celltype_names=selected_names,
                    sample_idx=sample_idx,
                    title_prefix=title_prefix,
                )

                if trainer.logger:
                    trainer.logger.experiment.log(
                        {
                            f"val__predictions__{species}__sample_{sample_idx}": wandb.Image(fig),
                            "epoch": trainer.current_epoch,
                        }
                    )

                plt.close(fig)
