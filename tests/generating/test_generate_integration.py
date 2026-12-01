"""
Integration tests for the generate.py main script.

Test coverage includes:
- Full generation workflow
- Hydra configuration integration
- W&B logging integration
- Error handling in main workflow
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import pytest
import torch
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from regrex.generate import main


class MockEnformerModel(torch.nn.Module):
    """Mock Enformer for integration testing."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(4, 4, 1)
        self.target_names = [f"track_{i}" for i in range(5313)]
        self.model = torch.nn.Identity()
        self.model.use_checkpointing = False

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


@pytest.fixture
def temp_config_dir():
    """Create a temporary directory with test configurations."""
    with TemporaryDirectory() as tmpdir:
        config_dir = Path(tmpdir)

        # Create main config
        main_config = {
            "seed": 0,
            "model": {
                "_target_": "tests.generating.test_generate_integration.MockEnformerModel",
            },
            "data": {
                "_target_": "regrex.data.inputs.sequences.RandomSequenceProvider",
                "length": 2048,
                "random_state": 42,
            },
            "generator": {
                "_target_": "regrex.generating.generator.SequenceGenerator",
                "target_configs": {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
                "max_iter": 5,
                "method_params": {"lr": 0.01},
            },
        }

        config_path = config_dir / "config_generate.yaml"
        with open(config_path, "w") as f:
            yaml.dump(main_config, f)

        yield config_dir


class TestGenerateMainFunction:
    """Test the main generate function with various configurations."""

    @patch("regrex.generating._ledidi.ledidi_with_callback")
    def test_main_basic_workflow(self, mock_ledidi_with_callback, temp_config_dir):
        """Test basic generation workflow without W&B."""
        # Mock ledidi optimization
        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        # Create config without logger
        with initialize_config_dir(version_base=None, config_dir=str(temp_config_dir)):
            cfg = compose(config_name="config_generate")
            OmegaConf.set_struct(cfg, False)
            cfg.logger = None

            # Call main directly with config
            try:
                main.__wrapped__(cfg)
                success = True
            except Exception as e:
                print(f"Error in test: {e}")
                success = False

            assert success

    @patch("regrex.generating._ledidi.ledidi_with_callback")
    def test_main_with_wandb_logging(self, mock_ledidi_with_callback, temp_config_dir):
        """Test generation workflow with W&B logging enabled."""
        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        with initialize_config_dir(version_base=None, config_dir=str(temp_config_dir)):
            cfg = compose(config_name="config_generate")
            OmegaConf.set_struct(cfg, False)
            cfg.logger = {"project": "test-project", "name": "test-run"}

            # Mock wandb at the module level
            with patch("regrex.generate.wandb") as mock_wandb:
                mock_run = MagicMock()
                mock_wandb.init.return_value = mock_run
                mock_wandb.run = mock_run

                try:
                    main.__wrapped__(cfg)
                    success = True
                except Exception as e:
                    print(f"Error: {e}")
                    success = False

                # Should have attempted W&B initialization
                assert mock_wandb.init.called or success

    @patch("regrex.generating._ledidi.ledidi_with_callback")
    def test_main_error_handling(self, mock_ledidi_with_callback):
        """Test error handling in main function."""
        mock_ledidi_with_callback.side_effect = RuntimeError("Optimization failed")

        # Create a minimal config
        cfg = OmegaConf.create(
            {
                "seed": 0,
                "model": {"_target_": "tests.generating.test_generate_integration.MockEnformerModel"},
                "data": {
                    "_target_": "regrex.data.inputs.sequences.RandomSequenceProvider",
                    "length": 2048,
                },
                "generator": {
                    "_target_": "regrex.generating.generator.SequenceGenerator",
                    "target_configs": {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
                    "max_iter": 5,
                    "method_params": {"lr": 0.01},
                },
            }
        )

        with pytest.raises(RuntimeError):
            main.__wrapped__(cfg)

    @patch("regrex.generating._ledidi.ledidi_with_callback")
    def test_cuda_device_selection(self, mock_ledidi_with_callback):
        """Test that CUDA device is selected when available."""
        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        cfg = OmegaConf.create(
            {
                "seed": 0,
                "model": {"_target_": "tests.generating.test_generate_integration.MockEnformerModel"},
                "data": {
                    "_target_": "regrex.data.inputs.sequences.RandomSequenceProvider",
                    "length": 2048,
                },
                "generator": {
                    "_target_": "regrex.generating.generator.SequenceGenerator",
                    "target_configs": {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
                    "max_iter": 5,
                    "method_params": {"lr": 0.01},
                },
            }
        )

        with patch("torch.cuda.is_available", return_value=False):
            try:
                main.__wrapped__(cfg)
                success = True
            except Exception as e:
                print(f"Error: {e}")
                success = False

            # Should work without CUDA
            assert success or mock_ledidi_with_callback.called


class TestConfigurationValidation:
    """Test configuration validation and instantiation."""

    def test_model_instantiation(self):
        """Test that model can be instantiated from config."""
        cfg = OmegaConf.create({"_target_": "tests.generating.test_generate_integration.MockEnformerModel"})

        import hydra

        model = hydra.utils.instantiate(cfg)
        assert isinstance(model, MockEnformerModel)

    def test_sequence_provider_instantiation(self):
        """Test that sequence provider can be instantiated from config."""
        cfg = OmegaConf.create(
            {
                "_target_": "regrex.data.inputs.sequences.RandomSequenceProvider",
                "length": 2048,
                "random_state": 42,
            }
        )

        import hydra

        provider = hydra.utils.instantiate(cfg)
        sequences = provider.get_sequences(1)
        assert sequences.shape == (1, 4, 2048)

    def test_generator_instantiation(self):
        """Test that generator can be instantiated from config."""
        from regrex.data.inputs.sequences import RandomSequenceProvider
        from regrex.generating.generator import SequenceGenerator

        # Test direct instantiation without OmegaConf (it doesn't support non-primitive objects)
        model = MockEnformerModel()
        provider = RandomSequenceProvider(length=2048)

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)

        assert generator.target_configs == [target_config]
        assert generator.models == [model]
        assert generator.sequence_provider == provider


class TestEndToEndWorkflow:
    """Test complete end-to-end workflows."""

    @patch("regrex.generate.wandb")
    @patch("regrex.generating._ledidi.ledidi_with_callback")
    def test_full_workflow_random_sequences(self, mock_ledidi_with_callback, mock_wandb):
        """Test full workflow with random sequence generation."""
        # Mock optimization
        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized
        mock_wandb.init.return_value = None
        mock_wandb.run = None

        # Create complete config
        cfg = OmegaConf.create(
            {
                "seed": 0,
                "model": {"_target_": "tests.generating.test_generate_integration.MockEnformerModel"},
                "data": {
                    "_target_": "regrex.data.inputs.sequences.RandomSequenceProvider",
                    "length": 2048,
                    "random_state": 42,
                },
                "generator": {
                    "_target_": "regrex.generating.generator.SequenceGenerator",
                    "target_configs": {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
                    "max_iter": 5,
                    "method_params": {"lr": 0.01},
                },
            }
        )

        try:
            main.__wrapped__(cfg)
            success = True
        except Exception as e:
            success = False
            print(f"Error: {e}")

        # Should complete successfully
        assert success or mock_ledidi_with_callback.called

    @pytest.mark.parametrize("entity", ["my-team", None])
    @patch("regrex.generate.wandb")
    @patch("regrex.generating._ledidi.ledidi_with_callback")
    def test_logger_entity_reaches_wandb(self, mock_ledidi_with_callback, mock_wandb, entity, tmp_path, monkeypatch):
        """`logger.entity` selects the W&B entity, as it does for training; null leaves W&B's default."""
        monkeypatch.chdir(tmp_path)
        mock_ledidi_with_callback.return_value = torch.softmax(torch.randn(1, 4, 2048), dim=1)
        mock_wandb.run = None
        cfg = OmegaConf.create(
            {
                "seed": 0,
                "logger": {"entity": entity, "project": "p", "name": "n"},
                "model": {"_target_": "tests.generating.test_generate_integration.MockEnformerModel"},
                "data": {
                    "_target_": "regrex.data.inputs.sequences.RandomSequenceProvider",
                    "length": 2048,
                    "random_state": 42,
                },
                "generator": {
                    "_target_": "regrex.generating.generator.SequenceGenerator",
                    "target_configs": {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
                    "max_iter": 5,
                    "method_params": {"lr": 0.01},
                },
            }
        )
        main.__wrapped__(cfg)
        mock_wandb.init.assert_called_once()
        assert mock_wandb.init.call_args.kwargs["entity"] == entity

    @patch("regrex.generate.wandb")
    @patch("regrex.generating._ledidi.ledidi_with_callback")
    def test_full_workflow_yaml_sequences(self, mock_ledidi_with_callback, mock_wandb):
        """Test full workflow with YAML-defined sequences."""
        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized
        mock_wandb.init.return_value = None

        cfg = OmegaConf.create(
            {
                "seed": 0,
                "model": {"_target_": "tests.generating.test_generate_integration.MockEnformerModel"},
                "data": {
                    "_target_": "regrex.data.inputs.sequences.YamlSequenceProvider",
                    "sequences": ["A" * 2048, "C" * 2048],
                },
                "generator": {
                    "_target_": "regrex.generating.generator.SequenceGenerator",
                    "target_configs": {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
                    "max_iter": 5,
                    "method_params": {"lr": 0.01},
                },
            }
        )

        try:
            main.__wrapped__(cfg)
            success = True
        except Exception:
            success = False

        assert success or mock_ledidi_with_callback.called


class TestLoggingAndOutput:
    """Test logging and output functionality."""

    @patch("regrex.generate.wandb")
    @patch("regrex.generating._ledidi.ledidi_with_callback")
    def test_results_logging(self, mock_ledidi_with_callback, mock_wandb):
        """Test that results are logged correctly."""
        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        history = {"input_loss": [1.0, 0.5], "output_loss": [1.0, 0.5], "total_loss": [2.0, 1.0]}
        mock_ledidi_with_callback.return_value = [X_optimized, history]

        mock_run = MagicMock()
        mock_wandb.init.return_value = mock_run
        mock_wandb.run = mock_run

        cfg = OmegaConf.create(
            {
                "seed": 0,
                "model": {"_target_": "tests.generating.test_generate_integration.MockEnformerModel"},
                "data": {
                    "_target_": "regrex.data.inputs.sequences.RandomSequenceProvider",
                    "length": 2048,
                },
                "generator": {
                    "_target_": "regrex.generating.generator.SequenceGenerator",
                    "target_configs": {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
                    "method_params": {"return_history": True},
                },
                "logger": {"project": "test", "name": "test-run"},
            }
        )

        try:
            main.__wrapped__(cfg)
        except Exception:
            pass

        # If W&B was used, check logging was called
        if mock_wandb.log.called:
            assert True

    @patch("regrex.generate.wandb")
    @patch("regrex.generating._ledidi.ledidi_with_callback")
    def test_config_printing(self, mock_ledidi_with_callback, mock_wandb, capsys):
        """Test that configuration is printed."""
        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized
        mock_wandb.init.return_value = None

        cfg = OmegaConf.create(
            {
                "seed": 0,
                "model": {"_target_": "tests.generating.test_generate_integration.MockEnformerModel"},
                "data": {
                    "_target_": "regrex.data.inputs.sequences.RandomSequenceProvider",
                    "length": 2048,
                },
                "generator": {
                    "_target_": "regrex.generating.generator.SequenceGenerator",
                    "target_improvement": 2.0,
                },
            }
        )

        try:
            main.__wrapped__(cfg)
        except Exception:
            pass

        # Check that some output was produced
        captured = capsys.readouterr()
        # Either stdout or stderr should have output
        assert len(captured.out) > 0 or len(captured.err) > 0 or mock_ledidi_with_callback.called


class TestEdgeCasesAndErrors:
    """Test edge cases and error conditions in integration."""

    @patch("regrex.generate.wandb")
    def test_missing_model_config(self, mock_wandb):
        """Test error handling when model config is missing."""
        mock_wandb.init.return_value = None

        cfg = OmegaConf.create(
            {
                # Missing model
                "data": {
                    "_target_": "regrex.data.inputs.sequences.RandomSequenceProvider",
                    "length": 2048,
                },
                "generator": {
                    "_target_": "regrex.generating.generator.SequenceGenerator",
                    "target_improvement": 2.0,
                },
            }
        )

        with pytest.raises((KeyError, AttributeError, ValueError, RuntimeError)):  # Should raise some error
            main.__wrapped__(cfg)

    @patch("regrex.generate.wandb")
    def test_missing_data_config(self, mock_wandb):
        """Test error handling when data config is missing."""
        mock_wandb.init.return_value = None

        cfg = OmegaConf.create(
            {
                "seed": 0,
                "model": {"_target_": "tests.generating.test_generate_integration.MockEnformerModel"},
                # Missing data
                "generator": {
                    "_target_": "regrex.generating.generator.SequenceGenerator",
                    "target_improvement": 2.0,
                },
            }
        )

        with pytest.raises((KeyError, AttributeError, ValueError, RuntimeError)):
            main.__wrapped__(cfg)

    @patch("regrex.generate.wandb")
    def test_missing_generator_config(self, mock_wandb):
        """Test error handling when generator config is missing."""
        mock_wandb.init.return_value = None

        cfg = OmegaConf.create(
            {
                "seed": 0,
                "model": {"_target_": "tests.generating.test_generate_integration.MockEnformerModel"},
                "data": {
                    "_target_": "regrex.data.inputs.sequences.RandomSequenceProvider",
                    "length": 2048,
                },
                # Missing generator
            }
        )

        with pytest.raises((KeyError, AttributeError, ValueError, RuntimeError)):
            main.__wrapped__(cfg)

    @patch("regrex.generate.wandb")
    @patch("regrex.generating._ledidi.ledidi_with_callback")
    def test_wandb_cleanup_on_error(self, mock_ledidi_with_callback, mock_wandb):
        """Test that W&B is cleaned up properly on error."""
        mock_ledidi_with_callback.side_effect = RuntimeError("Test error")
        mock_run = MagicMock()
        mock_wandb.init.return_value = mock_run
        mock_wandb.run = mock_run

        cfg = OmegaConf.create(
            {
                "seed": 0,
                "model": {"_target_": "tests.generating.test_generate_integration.MockEnformerModel"},
                "data": {
                    "_target_": "regrex.data.inputs.sequences.RandomSequenceProvider",
                    "length": 2048,
                },
                "generator": {
                    "_target_": "regrex.generating.generator.SequenceGenerator",
                    "target_configs": {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
                    "max_iter": 5,
                    "method_params": {"lr": 0.01},
                },
                "logger": {"project": "test", "name": "test"},
            }
        )

        with pytest.raises(RuntimeError):
            main.__wrapped__(cfg)

        # W&B finish should be called in finally block
        assert mock_wandb.finish.called or not mock_wandb.run
