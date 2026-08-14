"""
Simplified integration tests for generate.py that execute real code paths.

These tests focus on actually running the code to improve coverage.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
from omegaconf import OmegaConf

from regrex.generate import main


class SimpleMockEnformer(torch.nn.Module):
    """Minimal mock Enformer for testing."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.target_names = [f"track_{i}" for i in range(5313)]

    def forward(self, x):
        batch_size = x.shape[0]
        return {"human": torch.ones(batch_size, 896, 5313)}

    def predict_on_design(
        self,
        x,
        padding_mode="random",
        reduce="mean",
        target_tracks=None,
        species=None,
    ):
        """Minimal predict_on_design for DesignOracle compatibility."""
        batch_size = x.shape[0]
        n_tracks = len(target_tracks) if target_tracks is not None else 5313
        if reduce is not None:
            return torch.full((batch_size, n_tracks), 1.0, device=x.device)
        return torch.full((batch_size, 16, n_tracks), 1.0, device=x.device)

    def eval(self):
        return self

    def to(self, device):
        return self

    def parameters(self):
        return self.linear.parameters()


class TestGenerateRealExecution:
    """Tests that actually execute generate.py code paths."""

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_generate_executes_fully(self, mock_ledidi_with_callback):
        """Test that generate.py main function executes completely."""
        # Setup mock
        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        # Create configuration
        cfg = OmegaConf.create(
            {
                "seed": 42,
                "model": {
                    "_target_": "tests.generating.test_generate_simple.SimpleMockEnformer",
                },
                "data": {
                    "_target_": "regrex.data.sequences.RandomSequenceProvider",
                    "length": 2048,
                    "random_state": 42,
                },
                "generator": {
                    "_target_": "regrex.generating.generator.LedidiGenerator",
                    "target_configs": {
                        "tracks": [0],
                        "signals": [2.0],
                        "species": "human",
                        "reduce": "mean",
                    },
                    "ledidi_params": {},
                },
            }
        )

        # Execute main
        with patch("regrex.generate.L.seed_everything") as mock_seed_everything:
            main.__wrapped__(cfg)

        # Verify Ledidi and configured seeding were used.
        assert mock_ledidi_with_callback.called
        mock_seed_everything.assert_called_once_with(42, workers=True)

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_generate_with_wandb(self, mock_ledidi_with_callback):
        """Test generate with W&B logging."""
        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        history = {"input_loss": [1.0], "output_loss": [1.0], "total_loss": [2.0]}
        mock_ledidi_with_callback.return_value = [X_optimized, history]

        cfg = OmegaConf.create(
            {
                "model": {
                    "_target_": "tests.generating.test_generate_simple.SimpleMockEnformer",
                },
                "data": {
                    "_target_": "regrex.data.sequences.RandomSequenceProvider",
                    "length": 2048,
                },
                "generator": {
                    "_target_": "regrex.generating.generator.LedidiGenerator",
                    "target_configs": {
                        "tracks": [0],
                        "signals": [2.0],
                        "species": "human",
                        "reduce": "mean",
                    },
                    "ledidi_params": {"return_history": True},
                },
                "logger": {
                    "project": "test-project",
                    "name": "test-run",
                },
            }
        )

        with patch("regrex.generate.wandb") as mock_wandb:
            mock_run = MagicMock()
            mock_wandb.init.return_value = mock_run
            mock_wandb.run = mock_run

            main.__wrapped__(cfg)

            # Verify W&B was initialized
            assert mock_wandb.init.called
            assert mock_wandb.finish.called

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_error_propagation(self, mock_ledidi_with_callback):
        """Test that errors are properly propagated."""
        mock_ledidi_with_callback.side_effect = RuntimeError("Optimization failed")

        cfg = OmegaConf.create(
            {
                "model": {
                    "_target_": "tests.generating.test_generate_simple.SimpleMockEnformer",
                },
                "data": {
                    "_target_": "regrex.data.sequences.RandomSequenceProvider",
                    "length": 2048,
                },
                "generator": {
                    "_target_": "regrex.generating.generator.LedidiGenerator",
                    "target_configs": {
                        "tracks": [0],
                        "signals": [2.0],
                        "species": "human",
                        "reduce": "mean",
                    },
                },
            }
        )

        with pytest.raises(RuntimeError, match="Optimization failed"):
            main.__wrapped__(cfg)

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_generate_multi_model(self, mock_ledidi_with_callback):
        """Test multi-model path where generator.model is a ListConfig.

        Regression test for ConfigAttributeError raised when Hydra tries to do
        attribute access on a ListConfig during recursive instantiation.
        """
        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        # Embed the model list directly in the generator config, mimicking the
        # ledidi_brain_multi-model.yaml pattern.
        cfg = OmegaConf.create(
            {
                "data": {
                    "_target_": "regrex.data.sequences.RandomSequenceProvider",
                    "length": 2048,
                    "random_state": 42,
                },
                "generator": {
                    "_target_": "regrex.generating.generator.LedidiGenerator",
                    "models": [
                        {
                            "_target_": "tests.generating.test_generate_simple.SimpleMockEnformer",
                        },
                        {
                            "_target_": "tests.generating.test_generate_simple.SimpleMockEnformer",
                        },
                    ],
                    "target_configs": [
                        {
                            "tracks": [0],
                            "signals": [2.0],
                            "species": "human",
                            "reduce": "mean",
                        },
                        {
                            "tracks": [0],
                            "signals": [0.0],
                            "species": "human",
                            "reduce": "mean",
                        },
                    ],
                    "ledidi_params": {},
                },
            }
        )

        # Should not raise ConfigAttributeError
        main.__wrapped__(cfg)
        assert mock_ledidi_with_callback.called
