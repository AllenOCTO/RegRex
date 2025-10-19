"""
Tests for training callbacks.
"""

from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from enhancerdesigner.training.callbacks import (
    Callback,
    CallbackManager,
    MultiSpeciesPearsonCallback,
    PearsonCorrelationCallback,
)


class TestCallback:
    """Tests for base Callback class."""

    def test_callback_is_abstract(self):
        """Test that Callback cannot be instantiated directly."""
        with pytest.raises(TypeError):
            Callback()


class TestPearsonCorrelationCallback:
    """Tests for PearsonCorrelationCallback."""

    @pytest.fixture
    def callback(self):
        """Create a basic callback instance."""
        return PearsonCorrelationCallback(
            wandb_run=None,
            compute_per_target=True,
            target_names=["cell_type_1", "cell_type_2"],
            log_to_console=False,
        )

    @pytest.fixture
    def mock_wandb_run(self):
        """Create a mock WandB run."""
        return Mock()

    def test_initialization(self, callback):
        """Test callback initialization."""
        assert callback.wandb_run is None
        assert callback.compute_per_target is True
        assert callback.target_names == ["cell_type_1", "cell_type_2"]
        assert callback.log_to_console is False
        assert callback.predictions == []
        assert callback.targets == []
        assert callback.masks == []

    def test_reset(self, callback):
        """Test reset method clears accumulated data."""
        # Add some data
        callback.predictions.append(torch.randn(2, 10, 2))
        callback.targets.append(torch.randn(2, 10, 2))
        callback.masks.append(torch.ones(2, 10, 2))
        callback.species_info.append("human")

        # Reset
        callback.reset()

        assert callback.predictions == []
        assert callback.targets == []
        assert callback.masks == []
        assert callback.species_info == []

    def test_accumulate_batch(self, callback):
        """Test accumulating a batch of predictions."""
        batch_size = 4
        seq_len = 10
        num_targets = 2

        preds = torch.randn(batch_size, seq_len, num_targets)
        targets = torch.randn(batch_size, seq_len, num_targets)
        mask = torch.ones(batch_size, seq_len, num_targets)

        callback.accumulate_batch(preds, targets, mask, species="human")

        assert len(callback.predictions) == 1
        assert len(callback.targets) == 1
        assert len(callback.masks) == 1
        assert len(callback.species_info) == batch_size
        assert all(s == "human" for s in callback.species_info)

        # Check data is on CPU
        assert callback.predictions[0].device.type == "cpu"
        assert callback.targets[0].device.type == "cpu"
        assert callback.masks[0].device.type == "cpu"

    def test_accumulate_multiple_batches(self, callback):
        """Test accumulating multiple batches."""
        for i in range(3):
            preds = torch.randn(2, 10, 2)
            targets = torch.randn(2, 10, 2)
            mask = torch.ones(2, 10, 2)
            callback.accumulate_batch(preds, targets, mask, species=f"species_{i}")

        assert len(callback.predictions) == 3
        assert len(callback.targets) == 3
        assert len(callback.masks) == 3
        assert len(callback.species_info) == 6

    def test_compute_correlations_empty(self, callback):
        """Test compute_correlations with no data."""
        correlations = callback.compute_correlations()
        assert correlations == {}

    def test_compute_correlations_perfect_correlation(self, callback):
        """Test compute_correlations with perfectly correlated data."""
        # Create perfectly correlated data
        preds = torch.linspace(0, 1, 100).reshape(10, 10, 1)
        targets = preds.clone()
        mask = torch.ones_like(preds)

        callback.accumulate_batch(preds, targets, mask)
        correlations = callback.compute_correlations()

        assert "corr/overall" in correlations
        assert np.isclose(correlations["corr/overall"], 1.0, atol=1e-6)

    def test_compute_correlations_no_correlation(self, callback):
        """Test compute_correlations with uncorrelated data."""
        torch.manual_seed(42)
        preds = torch.randn(10, 10, 1)
        targets = torch.randn(10, 10, 1)
        mask = torch.ones_like(preds)

        callback.accumulate_batch(preds, targets, mask)
        correlations = callback.compute_correlations()

        assert "corr/overall" in correlations
        # Should be close to 0 but not exactly due to random noise
        assert -0.5 < correlations["corr/overall"] < 0.5

    def test_compute_correlations_with_mask(self, callback):
        """Test compute_correlations respects mask."""
        # Create data where only some positions are valid
        preds = torch.ones(5, 10, 1)
        targets = torch.ones(5, 10, 1)
        mask = torch.zeros(5, 10, 1)
        mask[:, :5, :] = 1  # Only first half is valid

        callback.accumulate_batch(preds, targets, mask)
        correlations = callback.compute_correlations()

        # With constant values, correlation should fail or be NaN
        # but the test is that it doesn't crash and respects mask
        assert "corr/overall" in correlations

    def test_compute_correlations_per_target(self, callback):
        """Test per-target correlation computation."""
        # Create different correlations for each target
        preds = torch.zeros(10, 10, 2)
        targets = torch.zeros(10, 10, 2)

        # Target 0: perfect correlation
        x = torch.linspace(0, 1, 100).reshape(10, 10)
        preds[:, :, 0] = x
        targets[:, :, 0] = x

        # Target 1: negative correlation
        preds[:, :, 1] = x
        targets[:, :, 1] = -x

        mask = torch.ones_like(preds)

        callback.accumulate_batch(preds, targets, mask)
        correlations = callback.compute_correlations()

        assert "corr/cell_type_1" in correlations
        assert "corr/cell_type_2" in correlations
        assert np.isclose(correlations["corr/cell_type_1"], 1.0, atol=1e-6)
        assert np.isclose(correlations["corr/cell_type_2"], -1.0, atol=1e-6)

    def test_compute_correlations_insufficient_data(self, callback):
        """Test correlation computation with insufficient data points."""
        # Only 1 valid point - can't compute correlation
        preds = torch.tensor([[[1.0]]])
        targets = torch.tensor([[[1.0]]])
        mask = torch.tensor([[[1.0]]])

        callback.accumulate_batch(preds, targets, mask)
        correlations = callback.compute_correlations()

        # Should not crash, but may not have overall correlation
        assert isinstance(correlations, dict)

    @patch("enhancerdesigner.training.callbacks.logger")
    def test_compute_correlations_handles_exceptions(self, mock_logger, callback):
        """Test that correlation computation handles exceptions gracefully."""
        # Create data that might cause issues (e.g., all same values)
        preds = torch.ones(10, 10, 2)
        targets = torch.ones(10, 10, 2)
        mask = torch.ones_like(preds)

        callback.accumulate_batch(preds, targets, mask)
        correlations = callback.compute_correlations()

        # Should handle the error and possibly log a warning
        assert isinstance(correlations, dict)

    def test_on_validation_epoch_end_no_wandb(self, callback):
        """Test on_validation_epoch_end without WandB."""
        preds = torch.linspace(0, 1, 100).reshape(10, 10, 1)
        targets = preds.clone()
        mask = torch.ones_like(preds)

        callback.accumulate_batch(preds, targets, mask)

        logs = {}
        callback.on_validation_epoch_end(epoch=5, logs=logs)

        # Check that logs were updated
        assert "pearson_corr/overall" in logs
        # Check that data was reset
        assert len(callback.predictions) == 0

    def test_on_validation_epoch_end_with_wandb(self, mock_wandb_run):
        """Test on_validation_epoch_end with WandB logging."""
        callback = PearsonCorrelationCallback(
            wandb_run=mock_wandb_run,
            compute_per_target=False,
            log_to_console=False,
        )

        preds = torch.linspace(0, 1, 100).reshape(10, 10, 1)
        targets = preds.clone()
        mask = torch.ones_like(preds)

        callback.accumulate_batch(preds, targets, mask)
        callback.on_validation_epoch_end(epoch=5, logs={})

        # Check WandB was called
        mock_wandb_run.log.assert_called_once()
        logged_data = mock_wandb_run.log.call_args[0][0]
        assert "val/pearson_corr/overall" in logged_data
        assert logged_data["epoch"] == 5

    def test_on_epoch_end(self, callback):
        """Test on_epoch_end method (should be a no-op)."""
        logs = {}
        callback.on_epoch_end(epoch=1, logs=logs)
        # Should not crash and not modify logs
        assert logs == {}


class TestMultiSpeciesPearsonCallback:
    """Tests for MultiSpeciesPearsonCallback."""

    @pytest.fixture
    def callback(self):
        """Create a multi-species callback instance."""
        return MultiSpeciesPearsonCallback(
            species_list=["human", "mouse"],
            wandb_run=None,
            compute_per_target=True,
            target_names=["cell_type_1", "cell_type_2"],
            log_to_console=False,
        )

    def test_initialization(self, callback):
        """Test multi-species callback initialization."""
        assert callback.species_list == ["human", "mouse"]
        assert callback.compute_per_target is True

    def test_compute_correlations_per_species(self, callback):
        """Test correlation computation per species."""
        # Add data for human
        human_preds = torch.linspace(0, 1, 100).reshape(10, 10, 1)
        human_targets = human_preds.clone()
        human_mask = torch.ones_like(human_preds)
        callback.accumulate_batch(human_preds, human_targets, human_mask, species="human")

        # Add data for mouse
        mouse_preds = torch.linspace(0, 1, 100).reshape(10, 10, 1)
        mouse_targets = -mouse_preds  # Negative correlation
        mouse_mask = torch.ones_like(mouse_preds)
        callback.accumulate_batch(mouse_preds, mouse_targets, mouse_mask, species="mouse")

        correlations = callback.compute_correlations()

        # Check overall correlation exists
        assert "corr/overall" in correlations

        # Check per-species correlations
        assert "human_overall" in correlations
        assert "mouse_overall" in correlations
        assert np.isclose(correlations["human_overall"], 1.0, atol=1e-6)
        assert np.isclose(correlations["mouse_overall"], -1.0, atol=1e-6)

    def test_compute_correlations_per_species_per_target(self, callback):
        """Test correlation computation per species per target."""
        # Create multi-target data
        preds = torch.zeros(10, 10, 2)
        targets = torch.zeros(10, 10, 2)
        x = torch.linspace(0, 1, 100).reshape(10, 10)

        # Target 0: positive correlation
        preds[:, :, 0] = x
        targets[:, :, 0] = x

        # Target 1: negative correlation
        preds[:, :, 1] = x
        targets[:, :, 1] = -x

        mask = torch.ones_like(preds)

        callback.accumulate_batch(preds, targets, mask, species="human")
        correlations = callback.compute_correlations()

        assert "human_corr_cell_type_1" in correlations
        assert "human_corr_cell_type_2" in correlations
        assert np.isclose(correlations["human_corr_cell_type_1"], 1.0, atol=1e-6)
        assert np.isclose(correlations["human_corr_cell_type_2"], -1.0, atol=1e-6)

    def test_compute_correlations_missing_species(self, callback):
        """Test that missing species don't cause errors."""
        # Only add data for human, not mouse
        preds = torch.linspace(0, 1, 100).reshape(10, 10, 1)
        targets = preds.clone()
        mask = torch.ones_like(preds)

        callback.accumulate_batch(preds, targets, mask, species="human")
        correlations = callback.compute_correlations()

        assert "human_overall" in correlations
        # Mouse should be skipped without errors

    def test_compute_correlations_empty_species_data(self, callback):
        """Test handling of species with no valid data."""
        preds = torch.randn(10, 10, 1)
        targets = torch.randn(10, 10, 1)
        mask = torch.zeros_like(preds)  # All masked out

        callback.accumulate_batch(preds, targets, mask, species="human")
        correlations = callback.compute_correlations()

        # Should handle gracefully without human_overall key or with appropriate handling


class TestCallbackManager:
    """Tests for CallbackManager."""

    @pytest.fixture
    def mock_callbacks(self):
        """Create mock callback instances."""
        callback1 = Mock(spec=Callback)
        callback2 = Mock(spec=Callback)
        return [callback1, callback2]

    def test_initialization_empty(self):
        """Test CallbackManager initialization with no callbacks."""
        manager = CallbackManager()
        assert manager.callbacks == []

    def test_initialization_with_callbacks(self, mock_callbacks):
        """Test CallbackManager initialization with callbacks."""
        manager = CallbackManager(callbacks=mock_callbacks)
        assert len(manager.callbacks) == 2
        assert manager.callbacks == mock_callbacks

    def test_add_callback(self, mock_callbacks):
        """Test adding a callback to the manager."""
        manager = CallbackManager()
        manager.add_callback(mock_callbacks[0])

        assert len(manager.callbacks) == 1
        assert manager.callbacks[0] == mock_callbacks[0]

    def test_on_epoch_end(self, mock_callbacks):
        """Test on_epoch_end calls all callbacks."""
        manager = CallbackManager(callbacks=mock_callbacks)
        logs = {"loss": 0.5}

        manager.on_epoch_end(epoch=5, logs=logs)

        for callback in mock_callbacks:
            callback.on_epoch_end.assert_called_once_with(5, logs)

    def test_multiple_callback_types(self):
        """Test manager with different callback types."""
        pearson_callback = PearsonCorrelationCallback(log_to_console=False)
        multi_species_callback = MultiSpeciesPearsonCallback(species_list=["human"], log_to_console=False)

        manager = CallbackManager(callbacks=[pearson_callback, multi_species_callback])

        # Add some data
        preds = torch.randn(5, 10, 2)
        targets = torch.randn(5, 10, 2)
        mask = torch.ones_like(preds)

        pearson_callback.accumulate_batch(preds, targets, mask)
        multi_species_callback.accumulate_batch(preds, targets, mask, species="human")

        logs = {}
        manager.on_validation_epoch_end(epoch=1, logs=logs)

        # Both callbacks should have updated logs
        assert len(logs) > 0


class TestIntegration:
    """Integration tests for callback workflow."""

    def test_full_training_loop_simulation(self):
        """Test callbacks in a simulated training loop."""
        callback = PearsonCorrelationCallback(
            wandb_run=None,
            compute_per_target=True,
            target_names=["cell1", "cell2"],
            log_to_console=False,
        )

        manager = CallbackManager(callbacks=[callback])

        # Simulate 3 epochs
        for epoch in range(3):
            # Simulate validation batches
            for batch in range(5):
                preds = torch.randn(4, 10, 2)
                targets = torch.randn(4, 10, 2)
                mask = torch.ones_like(preds)
                callback.accumulate_batch(preds, targets, mask)

            # End of validation epoch
            logs = {}
            manager.on_validation_epoch_end(epoch=epoch, logs=logs)

            # Check logs were populated
            assert len(logs) > 0
            assert any("pearson" in key for key in logs.keys())

            # Check data was reset for next epoch
            assert len(callback.predictions) == 0

    def test_multi_species_full_workflow(self):
        """Test multi-species callback in full workflow."""
        callback = MultiSpeciesPearsonCallback(
            species_list=["human", "mouse", "rat"],
            wandb_run=None,
            compute_per_target=False,
            log_to_console=False,
        )

        # Add data for different species
        species_data = {
            "human": (torch.randn(10, 10, 1), torch.randn(10, 10, 1)),
            "mouse": (torch.randn(8, 10, 1), torch.randn(8, 10, 1)),
            "rat": (torch.randn(6, 10, 1), torch.randn(6, 10, 1)),
        }

        for species, (preds, targets) in species_data.items():
            mask = torch.ones_like(preds)
            callback.accumulate_batch(preds, targets, mask, species=species)

        logs = {}
        callback.on_validation_epoch_end(epoch=1, logs=logs)

        # Check all species have correlations
        for species in ["human", "mouse", "rat"]:
            assert any(species in key for key in logs.keys())
