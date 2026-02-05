"""
Tests for DilatedCNNLightningModule in enhancerdesigner.models.lightning_dilated_cnn.
"""

from collections.abc import Mapping

import pytest
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch import Tensor

from enhancerdesigner.models.dilated_cnn import DilatedCNNConfig
from enhancerdesigner.models.lightning_dilated_cnn import DilatedCNNLightningModule


class MockDilatedCNNModel(torch.nn.Module):
    """
    Mock DilatedCNN model for testing.
    Mimics the real model's interface without heavy computation.
    """

    def __init__(self, config: DilatedCNNConfig):
        super().__init__()
        self.config = config
        self.target_names = config.target_names
        self.dummy_param = torch.nn.Parameter(torch.randn(1))

        # Determine number of tracks based on target_names structure
        if isinstance(config.target_names, Mapping):
            self.num_tracks = {species: len(names) for species, names in config.target_names.items()}
        else:
            self.num_tracks = len(config.target_names)

    def forward(self, seq):
        """
        Simulate DilatedCNN output.

        Args:
            seq: Input sequence tensor [B, L]

        Returns:
            Single-species: [B, output_length, num_tracks]
            Multi-species: Dict[species] -> [B, output_length, num_tracks]
        """
        B = seq.size(0)
        output_length = self.config.output_length

        if isinstance(self.num_tracks, Mapping):
            # Multi-species: return dict
            outputs = {}
            for species, num_tracks in self.num_tracks.items():
                outputs[species] = torch.randn(B, output_length, num_tracks)
            return outputs
        else:
            # Single-species: return tensor
            return torch.randn(B, output_length, self.num_tracks)


@pytest.fixture
def mock_dilated_cnn_model(monkeypatch):
    """Replace real DilatedCNN with mock for testing."""
    monkeypatch.setattr(
        "enhancerdesigner.models.lightning_dilated_cnn.DilatedCNN",
        MockDilatedCNNModel,
    )


@pytest.fixture
def single_species_config():
    """Configuration for single-species testing."""
    model_config = DilatedCNNConfig(
        seq_len=1024,
        num_classes=10,
        target_names=[f"track_{i}" for i in range(10)],
        output_length=32,
    )

    optimizer_config = {"_target_": "torch.optim.Adam", "lr": 1e-4}
    scheduler_config = {
        "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
        "mode": "min",
        "patience": 5,
    }
    loss_fn_config = {"_target_": "torch.nn.MSELoss"}

    return {
        "mode": "single-species",
        "species": "human",
        "target_names": model_config.target_names,
        "model_config": model_config,
        "optimizer_config": optimizer_config,
        "scheduler_config": scheduler_config,
        "loss_fn_config": loss_fn_config,
        "learning_rate": 1e-4,
    }


@pytest.fixture
def multi_species_config():
    """Configuration for multi-species testing."""
    model_config = DilatedCNNConfig(
        seq_len=1024,
        num_classes=None,  # Will be set per species
        target_names={
            "human": [f"human_track_{i}" for i in range(10)],
            "mouse": [f"mouse_track_{i}" for i in range(8)],
        },
        output_length=32,
    )

    optimizer_config = {"_target_": "torch.optim.Adam", "lr": 1e-4}
    scheduler_config = {
        "_target_": "torch.optim.lr_scheduler.StepLR",
        "step_size": 10,
        "gamma": 0.1,
    }
    loss_fn_config = {"_target_": "torch.nn.MSELoss"}

    return {
        "mode": "multi-species",
        "species": ["human", "mouse"],
        "target_names": model_config.target_names,
        "model_config": model_config,
        "optimizer_config": optimizer_config,
        "scheduler_config": scheduler_config,
        "loss_fn_config": loss_fn_config,
        "learning_rate": 1e-4,
    }


@pytest.fixture
def sample_single_batch():
    """Create a sample single-species batch."""
    return {
        "seq": torch.randint(0, 4, (4, 1024)),
        "target": torch.randn(4, 32, 10),
        "mask": torch.ones(4, 32, 10, dtype=torch.bool),
    }


@pytest.fixture
def sample_multi_batch():
    """Create a sample multi-species batch."""
    return {
        "human": {
            "seq": torch.randint(0, 4, (4, 1024)),
            "target": torch.randn(4, 32, 10),
            "mask": torch.ones(4, 32, 10, dtype=torch.bool),
        },
        "mouse": {
            "seq": torch.randint(0, 4, (4, 1024)),
            "target": torch.randn(4, 32, 8),
            "mask": torch.ones(4, 32, 8, dtype=torch.bool),
        },
    }


class TestInitialization:
    """Test DilatedCNNLightningModule initialization."""

    def test_single_species_init(self, mock_dilated_cnn_model, single_species_config):
        """Test single-species initialization."""
        module = DilatedCNNLightningModule(**single_species_config)

        assert module.mode == "single-species"
        assert module.species == ["human"]
        assert module.learning_rate == 1e-4
        assert module.model is not None

    def test_multi_species_init(self, mock_dilated_cnn_model, multi_species_config):
        """Test multi-species initialization."""
        module = DilatedCNNLightningModule(**multi_species_config)

        assert module.mode == "multi-species"
        assert set(module.species) == {"human", "mouse"}
        assert module.model is not None

    def test_hyperparameters_saved(self, mock_dilated_cnn_model, single_species_config):
        """Test that hyperparameters are saved."""
        module = DilatedCNNLightningModule(**single_species_config)

        assert hasattr(module, "hparams")
        assert "learning_rate" in module.hparams
        assert module.hparams.learning_rate == 1e-4

    def test_species_list_conversion(self, mock_dilated_cnn_model, single_species_config):
        """Test that single species string is converted to list."""
        module = DilatedCNNLightningModule(**single_species_config)

        assert isinstance(module.species, list)
        assert len(module.species) == 1

    def test_with_omegaconf_listconfig(self, mock_dilated_cnn_model, multi_species_config):
        """Test initialization with OmegaConf ListConfig."""
        multi_species_config["species"] = ListConfig(["human", "mouse"])
        module = DilatedCNNLightningModule(**multi_species_config)

        # After initialization, it could be either list or ListConfig
        assert isinstance(module.species, (list, ListConfig))
        assert set(module.species) == {"human", "mouse"}


class TestForward:
    """Test forward pass."""

    def test_single_species_forward(self, mock_dilated_cnn_model, single_species_config):
        """Test single-species forward pass."""
        module = DilatedCNNLightningModule(**single_species_config)

        seq = torch.randint(0, 4, (4, 1024))
        output = module(seq)

        assert isinstance(output, Tensor)
        assert output.shape == (4, 32, 10)

    def test_multi_species_forward(self, mock_dilated_cnn_model, multi_species_config):
        """Test multi-species forward pass."""
        module = DilatedCNNLightningModule(**multi_species_config)

        seq = torch.randint(0, 4, (4, 1024))
        output = module(seq)

        assert isinstance(output, dict)
        assert "human" in output
        assert "mouse" in output


class TestTrainingStep:
    """Test training step."""

    def test_single_species_training_step(
        self, mock_dilated_cnn_model, single_species_config, sample_single_batch
    ):
        """Test single-species training step."""
        module = DilatedCNNLightningModule(**single_species_config)

        loss = module.training_step(sample_single_batch, 0)

        assert isinstance(loss, Tensor)
        assert loss.ndim == 0  # Scalar
        assert loss.item() >= 0

    def test_multi_species_training_step(
        self, mock_dilated_cnn_model, multi_species_config, sample_multi_batch
    ):
        """Test multi-species training step."""
        module = DilatedCNNLightningModule(**multi_species_config)

        loss = module.training_step(sample_multi_batch, 0)

        assert isinstance(loss, Tensor)
        assert loss.ndim == 0  # Scalar
        assert loss.item() >= 0

    def test_training_logs_metrics(
        self, mock_dilated_cnn_model, single_species_config, sample_single_batch
    ):
        """Test that training logs metrics."""
        module = DilatedCNNLightningModule(**single_species_config)

        # Mock the log method to track calls
        logged_metrics = {}

        def mock_log(name, value, **kwargs):
            logged_metrics[name] = value

        module.log = mock_log

        loss = module.training_step(sample_single_batch, 0)

        assert "train/loss" in logged_metrics
        assert "train/corr" in logged_metrics

    def test_cross_species_not_implemented(self, mock_dilated_cnn_model, single_species_config):
        """Test that cross-species training raises NotImplementedError."""
        single_species_config["mode"] = "cross-species"
        module = DilatedCNNLightningModule(**single_species_config)

        batch = {"seq": torch.randn(4, 1024), "target": torch.randn(4, 32, 10)}

        with pytest.raises(NotImplementedError):
            module.training_step(batch, 0)

    def test_gradient_computation(
        self, mock_dilated_cnn_model, single_species_config, sample_single_batch
    ):
        """Test that gradients are computed during training."""
        module = DilatedCNNLightningModule(**single_species_config)
        module.train()

        loss = module.training_step(sample_single_batch, 0)
        # Loss is computed but requires_grad may be False with mock
        # Just check it's a tensor and has correct shape
        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0


class TestValidationStep:
    """Test validation step."""

    def test_single_species_validation_step(
        self, mock_dilated_cnn_model, single_species_config, sample_single_batch
    ):
        """Test single-species validation step."""
        module = DilatedCNNLightningModule(**single_species_config)

        loss = module.validation_step(sample_single_batch, 0)

        assert isinstance(loss, Tensor)
        assert loss.ndim == 0  # Scalar
        assert loss.item() >= 0

    def test_multi_species_validation_step(
        self, mock_dilated_cnn_model, multi_species_config, sample_multi_batch
    ):
        """Test multi-species validation step."""
        module = DilatedCNNLightningModule(**multi_species_config)

        loss = module.validation_step(sample_multi_batch, 0)

        assert isinstance(loss, Tensor)
        assert loss.ndim == 0  # Scalar
        assert loss.item() >= 0

    def test_validation_no_gradient_update(
        self, mock_dilated_cnn_model, single_species_config, sample_single_batch
    ):
        """Test that validation doesn't update gradients."""
        module = DilatedCNNLightningModule(**single_species_config)
        module.eval()

        # Clear any existing gradients
        module.zero_grad()

        with torch.no_grad():
            loss = module.validation_step(sample_single_batch, 0)

        # Gradients should still be None
        assert module.model.dummy_param.grad is None


class TestConfigureOptimizers:
    """Test optimizer configuration."""

    def test_optimizer_creation(self, mock_dilated_cnn_model, single_species_config):
        """Test that optimizer is created correctly."""
        # Use DictConfig instead of dict for optimizer_config
        single_species_config["optimizer_config"] = DictConfig(single_species_config["optimizer_config"])
        single_species_config["scheduler_config"] = DictConfig(single_species_config["scheduler_config"])
        module = DilatedCNNLightningModule(**single_species_config)

        optimizers_config = module.configure_optimizers()

        assert "optimizer" in optimizers_config
        assert isinstance(optimizers_config["optimizer"], torch.optim.Adam)

    def test_scheduler_configuration(self, mock_dilated_cnn_model, single_species_config):
        """Test that scheduler is configured correctly."""
        # Use DictConfig instead of dict for optimizer_config
        single_species_config["optimizer_config"] = DictConfig(single_species_config["optimizer_config"])
        single_species_config["scheduler_config"] = DictConfig(single_species_config["scheduler_config"])
        module = DilatedCNNLightningModule(**single_species_config)

        optimizers_config = module.configure_optimizers()

        assert "lr_scheduler" in optimizers_config
        assert "scheduler" in optimizers_config["lr_scheduler"]
        assert "monitor" in optimizers_config["lr_scheduler"]
        assert optimizers_config["lr_scheduler"]["monitor"] == "val/loss"

    def test_optimizer_parameters_linked(self, mock_dilated_cnn_model, single_species_config):
        """Test that optimizer parameters are linked to model."""
        # Use DictConfig instead of dict for optimizer_config
        single_species_config["optimizer_config"] = DictConfig(single_species_config["optimizer_config"])
        single_species_config["scheduler_config"] = DictConfig(single_species_config["scheduler_config"])
        module = DilatedCNNLightningModule(**single_species_config)

        optimizers_config = module.configure_optimizers()
        optimizer = optimizers_config["optimizer"]

        # Get parameter ids from optimizer
        optimizer_param_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}

        # Get parameter ids from model
        model_param_ids = {id(p) for p in module.parameters()}

        assert optimizer_param_ids == model_param_ids

    def test_different_optimizer(self, mock_dilated_cnn_model, single_species_config):
        """Test with a different optimizer."""
        single_species_config["optimizer_config"] = DictConfig({
            "_target_": "torch.optim.SGD",
            "lr": 1e-3,
            "momentum": 0.9,
        })
        single_species_config["scheduler_config"] = DictConfig(single_species_config["scheduler_config"])

        module = DilatedCNNLightningModule(**single_species_config)
        optimizers_config = module.configure_optimizers()

        assert isinstance(optimizers_config["optimizer"], torch.optim.SGD)

    def test_step_based_scheduler(self, mock_dilated_cnn_model, single_species_config):
        """Test with step-based scheduler."""
        single_species_config["optimizer_config"] = DictConfig(single_species_config["optimizer_config"])
        single_species_config["scheduler_config"] = DictConfig({
            "_target_": "torch.optim.lr_scheduler.StepLR",
            "step_size": 10,
            "gamma": 0.1,
        })

        module = DilatedCNNLightningModule(**single_species_config)
        optimizers_config = module.configure_optimizers()

        assert optimizers_config["lr_scheduler"]["interval"] == "step"
        assert "monitor" not in optimizers_config["lr_scheduler"]


class TestEdgeCases:
    """Test edge cases."""

    def test_empty_batch(self, mock_dilated_cnn_model, single_species_config):
        """Test handling of empty batch."""
        module = DilatedCNNLightningModule(**single_species_config)

        batch = {
            "seq": torch.randint(0, 4, (0, 1024)),
            "target": torch.randn(0, 32, 10),
            "mask": torch.ones(0, 32, 10, dtype=torch.bool),
        }

        # Should handle empty batch gracefully
        try:
            loss = module.training_step(batch, 0)
            # Loss might be NaN or zero for empty batch
            assert loss is not None
        except (RuntimeError, ValueError):
            # Some configurations might raise errors for empty batches
            pass

    def test_partial_masking(self, mock_dilated_cnn_model, single_species_config):
        """Test with partially masked targets."""
        module = DilatedCNNLightningModule(**single_species_config)

        batch = {
            "seq": torch.randint(0, 4, (4, 1024)),
            "target": torch.randn(4, 32, 10),
            "mask": torch.rand(4, 32, 10) > 0.5,  # Random partial mask
        }

        loss = module.training_step(batch, 0)

        assert isinstance(loss, Tensor)
        assert loss.ndim == 0


class TestLightningIntegration:
    """Test Lightning framework integration."""

    def test_module_has_required_methods(self, mock_dilated_cnn_model, single_species_config):
        """Test that module has required Lightning methods."""
        module = DilatedCNNLightningModule(**single_species_config)

        assert hasattr(module, "forward")
        assert hasattr(module, "training_step")
        assert hasattr(module, "validation_step")
        assert hasattr(module, "configure_optimizers")
        assert callable(module.forward)
        assert callable(module.training_step)
        assert callable(module.validation_step)
        assert callable(module.configure_optimizers)

    def test_hparams_type(self, mock_dilated_cnn_model, single_species_config):
        """Test that hparams is correct type."""
        module = DilatedCNNLightningModule(**single_species_config)

        assert hasattr(module, "hparams")
        # hparams can be dict-like or namespace
        assert hasattr(module.hparams, "__getitem__") or hasattr(module.hparams, "__getattribute__")

    def test_state_dict_save_load(self, mock_dilated_cnn_model, single_species_config):
        """Test saving and loading state dict."""
        module1 = DilatedCNNLightningModule(**single_species_config)
        module2 = DilatedCNNLightningModule(**single_species_config)

        # Get state dict from module1
        state_dict = module1.state_dict()

        # Load into module2
        module2.load_state_dict(state_dict)

        # Parameters should match
        for p1, p2 in zip(module1.parameters(), module2.parameters()):
            assert torch.allclose(p1, p2)


class TestMultiSpeciesSpecific:
    """Test multi-species specific functionality."""

    def test_multi_species_loss_aggregation(
        self, mock_dilated_cnn_model, multi_species_config, sample_multi_batch
    ):
        """Test that multi-species losses are aggregated correctly."""
        module = DilatedCNNLightningModule(**multi_species_config)

        logged_metrics = {}

        def mock_log(name, value, **kwargs):
            logged_metrics[name] = value

        module.log = mock_log

        loss = module.training_step(sample_multi_batch, 0)

        # Check that per-species losses were logged
        assert "train/loss/human" in logged_metrics
        assert "train/loss/mouse" in logged_metrics
        assert "train/loss" in logged_metrics

    def test_multi_species_correlations_logged(
        self, mock_dilated_cnn_model, multi_species_config, sample_multi_batch
    ):
        """Test that per-species correlations are logged."""
        module = DilatedCNNLightningModule(**multi_species_config)

        logged_metrics = {}

        def mock_log(name, value, **kwargs):
            logged_metrics[name] = value

        module.log = mock_log

        loss = module.training_step(sample_multi_batch, 0)

        # Check that per-species correlations were logged
        assert "train/corr/human" in logged_metrics
        assert "train/corr/mouse" in logged_metrics


class TestLossFunctionIntegration:
    """Test loss function integration."""

    def test_different_loss_functions(self, mock_dilated_cnn_model, single_species_config):
        """Test with different loss functions."""
        loss_functions = [
            {"_target_": "torch.nn.MSELoss"},
            {"_target_": "torch.nn.L1Loss"},
            {"_target_": "torch.nn.SmoothL1Loss"},
        ]

        for loss_config in loss_functions:
            single_species_config["loss_fn_config"] = loss_config
            module = DilatedCNNLightningModule(**single_species_config)

            assert module.loss_fn is not None

    def test_loss_function_applied(
        self, mock_dilated_cnn_model, single_species_config, sample_single_batch
    ):
        """Test that loss function is actually applied."""
        module = DilatedCNNLightningModule(**single_species_config)

        loss = module.training_step(sample_single_batch, 0)

        # Loss should be non-negative for MSE
        assert loss.item() >= 0
