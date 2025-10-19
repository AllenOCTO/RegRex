"""
Plot predicted vs target tracks using pyGenomeTracks.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
from pygenometracks.tracksClass import PlotTracks

from enhancerdesigner.training.callbacks.manager import CallbackManager
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class TrackVisualizationCallback(CallbackManager):
    """
    Simplified callback to visualize tracks using pyGenomeTracks.
    Plots predictions vs targets for random validation examples.
    """

    def __init__(
        self,
        save_dir: str | Path,
        wandb_run=None,
        num_examples: int = 2,
        num_tracks: int = 5,
        plot_every_n_epochs: int = 5,
        bin_size: int = 128,
        rank: int = 0,
        target_names: list[str] | None = None,
    ):
        """
        Args:
            save_dir: Directory to save plots
            wandb_run: WandB run object for logging
            num_examples: Number of examples to plot per epoch
            num_tracks: Number of cell types to show per example
            plot_every_n_epochs: Plot every N epochs
            bin_size: Size of genomic bins in bp
            rank: DDP rank (only rank 0 plots)
            target_names: Names of cell types/targets
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.wandb_run = wandb_run
        self.num_examples = num_examples
        self.num_tracks = num_tracks
        self.plot_every_n_epochs = plot_every_n_epochs
        self.bin_size = bin_size
        self.rank = rank
        self.target_names = target_names or []
        self.logger = setup_logger(__name__)

        self.stored_examples = []

    def accumulate_batch(self, predictions, targets, mask, species, phase="val"):
        """Store examples during validation."""
        if phase != "val" or self.rank != 0:
            return

        if len(self.stored_examples) >= self.num_examples:
            return

        # Store first example from batch
        self.stored_examples.append(
            {
                "predictions": predictions[0].detach().cpu().numpy(),
                "targets": targets[0].detach().cpu().numpy(),
                "mask": mask[0].detach().cpu().numpy(),
                "species": species,
            }
        )

    def on_validation_epoch_end(self, epoch, logs):
        """Plot tracks at epoch end."""
        if self.rank != 0:
            return

        if epoch % self.plot_every_n_epochs != 0:
            self.stored_examples = []
            return

        if not self.stored_examples:
            return

        self.logger.info(f"Plotting {len(self.stored_examples)} track examples")

        for idx, example in enumerate(self.stored_examples):
            self._plot_example(example, idx, epoch)

        self.stored_examples = []

    def _create_bedgraph(self, values, output_path):
        """Create bedGraph file from prediction values."""
        seq_len = len(values)

        with open(output_path, "w") as f:
            f.write("track type=bedGraph\n")
            for i, value in enumerate(values):
                start = i * self.bin_size
                end = (i + 1) * self.bin_size
                f.write(f"chr1\t{start}\t{end}\t{value}\n")

    def _plot_example(self, example, example_idx, epoch):
        """Plot one example using pyGenomeTracks."""
        predictions = example["predictions"]  # [seq_len, num_targets]
        targets = example["targets"]
        mask = example["mask"]
        species = example["species"]

        seq_len, num_targets = predictions.shape

        # Select random tracks to plot
        if num_targets > self.num_tracks:
            track_indices = np.random.choice(num_targets, self.num_tracks, replace=False)
        else:
            track_indices = np.arange(num_targets)

        # Create temp directory for bedGraph files
        temp_dir = Path(tempfile.mkdtemp())

        try:
            # Create ini file
            ini_path = temp_dir / "tracks.ini"

            with open(ini_path, "w") as f:
                for i, track_idx in enumerate(track_indices):
                    # Get track name
                    if isinstance(self.target_names, list) and track_idx < len(self.target_names):
                        track_name = self.target_names[track_idx]
                    else:
                        track_name = f"Track {track_idx}"

                    # Extract and mask data
                    pred_track = predictions[:, track_idx]
                    target_track = targets[:, track_idx]
                    mask_track = mask[:, track_idx]

                    # Apply mask (set masked regions to 0)
                    pred_track = np.where(mask_track > 0.5, pred_track, 0)
                    target_track = np.where(mask_track > 0.5, target_track, 0)

                    # Normalize to 0-1 for comparison
                    max_val = max(pred_track.max(), target_track.max())
                    if max_val > 0:
                        pred_track = pred_track / max_val
                        target_track = target_track / max_val

                    # Create bedGraph files
                    target_bg = temp_dir / f"target_{i}.bedgraph"
                    pred_bg = temp_dir / f"pred_{i}.bedgraph"

                    self._create_bedgraph(target_track, target_bg)
                    self._create_bedgraph(pred_track, pred_bg)

                    # Compute correlation
                    valid_mask = mask_track > 0.5
                    if valid_mask.sum() > 1:
                        corr = np.corrcoef(pred_track[valid_mask], target_track[valid_mask])[0, 1]
                    else:
                        corr = 0.0

                    # Add to ini file - Target track
                    f.write(f"""[target_{i}]
file = {target_bg}
height = 1.5
title = {track_name} - Observed (r={corr:.3f})
min_value = 0
max_value = 1
color = #2E7D32
number_of_bins = 700

""")

                    # Add prediction track
                    f.write(f"""[pred_{i}]
file = {pred_bg}
height = 1.5
title = {track_name} - Predicted
min_value = 0
max_value = 1
color = #FF6F00
number_of_bins = 700

""")

                    # Add spacer
                    if i < len(track_indices) - 1:
                        f.write("[spacer]\nheight = 0.3\n\n")

                # Add x-axis
                f.write("""[x-axis]
fontsize = 10
where = bottom
""")

            # Create plot
            plot_path = self.save_dir / f"epoch{epoch:03d}_ex{example_idx}_{species}.png"

            region_start = 0
            region_end = seq_len * self.bin_size

            pt = PlotTracks(str(ini_path), track_label_width=0.25, fig_width=16, dpi=150)
            pt.plot(str(plot_path), "chr1", region_start, region_end)

            self.logger.info(f"Saved: {plot_path}")

            # Log to wandb
            if self.wandb_run:
                import wandb

                self.wandb_run.log(
                    {f"tracks/{species}/example_{example_idx}": wandb.Image(str(plot_path)), "epoch": epoch}
                )

        except Exception as e:
            self.logger.error(f"Error creating plot: {e}")
            import traceback

            traceback.print_exc()

        finally:
            # Cleanup temp files
            shutil.rmtree(temp_dir)

    def on_train_epoch_end(self, epoch, logs):
        """Not used."""
        pass

    def on_train_batch_end(self, batch_idx, outputs, batch):
        """Not used."""
        pass

    def on_validation_batch_end(self, batch_idx, outputs, batch):
        """Not used."""
        pass
