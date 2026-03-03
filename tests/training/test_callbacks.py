"""Tests for training callbacks."""

from unittest.mock import MagicMock

import lightning as L
import pytest
import torch

from enhancerdesigner.training.callbacks.visualize_tracks import VisualizeTracksCallback


class TestVisualizeTracksCallback:
    """Tests for VisualizeTracksCallback."""

    def test_skip_visualization_for_scalar_outputs_single_species(self):
        """Test that visualization is skipped when outputs are scalar for single-species."""
        callback = VisualizeTracksCallback(n_samples=3, log_every_n_epochs=1)

        # Create mock trainer and pl_module
        trainer = MagicMock(spec=L.Trainer)
        trainer.current_epoch = 0
        trainer.logger = None

        pl_module = MagicMock()
        pl_module.mode = "single-species"
        pl_module.device = "cpu"

        # Initialize epoch
        callback.on_validation_epoch_start(trainer, pl_module)

        # Create batch with scalar output (sequence_length = 1)
        batch = {
            "seq": torch.randint(0, 4, (2, 1000)),  # batch_size=2, seq_len=1000
            "target": torch.randn(2, 1, 10),  # batch_size=2, seq_len=1, num_targets=10
        }

        # Mock pl_module to return scalar predictions
        pl_module.return_value = torch.randn(2, 1, 10)  # scalar output (seq_len=1)

        # Process batch
        callback.on_validation_batch_end(trainer, pl_module, None, batch, 0)

        # Verify that skip_visualization is set to True
        assert callback.skip_visualization is True

        # Verify that no samples were collected
        assert len(callback.sample_data) == 0

        # Verify that epoch end doesn't process anything
        callback.on_validation_epoch_end(trainer, pl_module)
        # If logger was set, we'd verify no logs were sent, but logger is None here

    def test_visualization_for_non_scalar_outputs_single_species(self):
        """Test that visualization proceeds normally when outputs are non-scalar."""
        callback = VisualizeTracksCallback(n_samples=3, log_every_n_epochs=1)

        # Create mock trainer and pl_module
        trainer = MagicMock(spec=L.Trainer)
        trainer.current_epoch = 0
        trainer.logger = None

        pl_module = MagicMock()
        pl_module.mode = "single-species"
        pl_module.device = "cpu"
        pl_module.model = MagicMock()
        pl_module.model.target_names = ["target1", "target2"]

        # Initialize epoch
        callback.on_validation_epoch_start(trainer, pl_module)

        # Create batch with non-scalar output (sequence_length = 10)
        batch = {
            "seq": torch.randint(0, 4, (2, 1000)),  # batch_size=2, seq_len=1000
            "target": torch.randn(2, 10, 2),  # batch_size=2, seq_len=10, num_targets=2
        }

        # Mock pl_module to return non-scalar predictions
        pl_module.return_value = torch.randn(2, 10, 2)  # non-scalar output (seq_len=10)

        # Process batch
        callback.on_validation_batch_end(trainer, pl_module, None, batch, 0)

        # Verify that skip_visualization is False
        assert callback.skip_visualization is False

        # Verify that samples were collected
        assert len(callback.sample_data) == 2  # Both samples from batch

    def test_skip_visualization_for_scalar_outputs_multi_species(self):
        """Test that visualization is skipped when outputs are scalar for multi-species."""
        callback = VisualizeTracksCallback(n_samples=3, log_every_n_epochs=1)

        # Create mock trainer and pl_module
        trainer = MagicMock(spec=L.Trainer)
        trainer.current_epoch = 0
        trainer.logger = None

        pl_module = MagicMock()
        pl_module.mode = "multi-species"
        pl_module.species = ["human", "mouse"]
        pl_module.device = "cpu"

        # Initialize epoch
        callback.on_validation_epoch_start(trainer, pl_module)

        # Create batch with scalar output (sequence_length = 1)
        batch = {
            "human": {
                "seq": torch.randint(0, 4, (2, 1000)),  # batch_size=2, seq_len=1000
                "target": torch.randn(2, 1, 10),  # batch_size=2, seq_len=1, num_targets=10
            }
        }

        # Mock pl_module to return scalar predictions
        pl_module.return_value = {"human": torch.randn(2, 1, 10)}  # scalar output (seq_len=1)

        # Process batch
        callback.on_validation_batch_end(trainer, pl_module, None, batch, 0)

        # Verify that skip_visualization is set to True
        assert callback.skip_visualization is True

        # Verify that no samples were collected
        assert len(callback.sample_data["human"]) == 0

        # Verify that epoch end doesn't process anything
        callback.on_validation_epoch_end(trainer, pl_module)
