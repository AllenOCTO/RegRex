"""Tests for BaseLightningModule with an Enformer _target_ config."""

from collections.abc import Mapping

import pytest
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch import Tensor

from regrex.models.lightning_module import BaseLightningModule, _to_plain


class TestToPlain:
    """Unit tests for the _to_plain helper."""

    def test_dictconfig_converted(self):
        cfg = OmegaConf.create({"a": 1, "b": "x"})
        result = _to_plain(cfg)
        assert result == {"a": 1, "b": "x"}
        assert isinstance(result, dict)
        assert not OmegaConf.is_config(result)

    def test_listconfig_converted(self):
        cfg = OmegaConf.create(["a", "b"])
        result = _to_plain(cfg)
        assert result == ["a", "b"]
        assert isinstance(result, list)
        assert not OmegaConf.is_config(result)

    def test_plain_dict_passed_through(self):
        d = {"key": "value"}
        assert _to_plain(d) is d

    def test_plain_list_passed_through(self):
        lst = [1, 2, 3]
        assert _to_plain(lst) is lst

    def test_scalar_passed_through(self):
        assert _to_plain(42) == 42
        assert _to_plain("hello") == "hello"
        assert _to_plain(None) is None


class MockEnformerModel(torch.nn.Module):
    """
    Mock Enformer model for testing.
    Mimics the real model's interface without heavy computation.
    """

    def __init__(self, species_list, target_names, learning_rate=1e-4):
        super().__init__()
        self.species_list = list(species_list) if isinstance(species_list, (list, ListConfig)) else [species_list]
        self.target_names = target_names
        self.dummy_param = torch.nn.Parameter(torch.randn(1))

        self.learning_rate = learning_rate

        # Determine number of tracks based on target_names structure
        if isinstance(target_names, Mapping):
            self.num_tracks = {species: len(names) for species, names in target_names.items()}
        else:
            self.num_tracks = len(target_names)

    def forward(self, seq):
        """
        Simulate Enformer output.

        Args:
            seq: Input sequence tensor [B, L]

        Returns:
            Single-species: [B, 896, num_tracks]
            Multi-species: Dict[species] -> [B, 896, num_tracks]
        """
        B = seq.size(0)

        if isinstance(self.num_tracks, Mapping):
            # Multi-species: return dict
            outputs = {}
            for species in self.species_list:
                # Handle both string keys and potential index access
                if species in self.num_tracks:
                    num_tracks = self.num_tracks[species]
                else:
                    # Fallback: try to get from target_names
                    num_tracks = len(self.target_names[species])

                base = torch.rand(B, 896, num_tracks) * self.dummy_param.abs()
                outputs[species] = torch.nn.functional.softplus(base) + 1e-6
            return outputs
        else:
            # Single-species: return tensor
            base = torch.rand(B, 896, self.num_tracks) * self.dummy_param.abs()
            return torch.nn.functional.softplus(base) + 1e-6


@pytest.fixture
def single_species_config():
    """Configuration for single-species mode."""
    from omegaconf import OmegaConf

    config = {
        "mode": "single-species",
        "species": "Homo_sapiens",
        "target_names": ["track1", "track2", "track3"],
        "model_config": {
            "_target_": "regrex.models.enformer.create_enformer",
        },
        "optimizer_config": {
            "_target_": "torch.optim.AdamW",
            "lr": 1e-4,
            "betas": [0.9, 0.999],
            "eps": 1e-08,
            "weight_decay": 1e-8,
            "amsgrad": False,
        },
        "scheduler_config": {
            "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
            "mode": "min",
            "factor": 0.5,
            "patience": 2,
        },
        "loss_fn_config": {"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
        "learning_rate": 1e-4,
        "train_metrics_config": [{"_target_": "regrex.training.metrics.PearsonCorrPerSequencePerTarget"}],
        "val_metrics_config": [
            {"_target_": "regrex.training.metrics.MaskedMeanAbsoluteError"},
            {"_target_": "regrex.training.metrics.PearsonCorrPerSequencePerTarget"},
        ],
    }
    return OmegaConf.create(config)


@pytest.fixture
def multi_species_config():
    """Configuration for multi-species mode."""
    from omegaconf import OmegaConf

    config = {
        "mode": "multi-species",
        "species": ["human", "mouse"],
        "target_names": {"human": ["track1", "track2"], "mouse": ["trackA", "trackB", "trackC"]},
        "model_config": {
            "_target_": "regrex.models.enformer.create_enformer",
        },
        "optimizer_config": {
            "_target_": "torch.optim.AdamW",
            "lr": 1e-4,
            "betas": [0.9, 0.999],
            "eps": 1e-08,
            "weight_decay": 1e-8,
            "amsgrad": False,
        },
        "scheduler_config": {
            "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
            "mode": "min",
            "factor": 0.5,
            "patience": 2,
        },
        "loss_fn_config": {"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
        "learning_rate": 1e-4,
        "train_metrics_config": [{"_target_": "regrex.training.metrics.PearsonCorrPerSequencePerTarget"}],
        "val_metrics_config": [
            {"_target_": "regrex.training.metrics.MaskedMeanAbsoluteError"},
            {"_target_": "regrex.training.metrics.PearsonCorrPerSequencePerTarget"},
        ],
    }

    return OmegaConf.create(config)


@pytest.fixture
def single_species_batch():
    """Single-species training batch."""
    B = 2
    return {
        "seq": torch.randint(0, 5, (B, 196608)),
        "target": torch.randn(B, 896, 3).abs() * 10,
        "mask": torch.ones(B, 896, 3),
    }


@pytest.fixture
def multi_species_batch():
    """Multi-species training batch."""
    B = 2
    return {
        "human": {
            "seq": torch.randint(0, 5, (B, 196608)),
            "target": torch.randn(B, 896, 2).abs() * 10,
            "mask": torch.ones(B, 896, 2),
        },
        "mouse": {
            "seq": torch.randint(0, 5, (B, 196608)),
            "target": torch.randn(B, 896, 3).abs() * 10,
            "mask": torch.ones(B, 896, 3),
        },
    }


@pytest.fixture(autouse=True)
def mock_create_model(monkeypatch: pytest.MonkeyPatch):
    """Automatically replace create_enformer with mock version."""

    def _mock_create_enformer(target_names, *, species_list=None, **kwargs):
        if species_list is None:
            species_list = list(target_names.keys()) if isinstance(target_names, dict) else ["Homo_sapiens"]
        return MockEnformerModel(species_list, target_names)

    monkeypatch.setattr("regrex.models.enformer.create_enformer", _mock_create_enformer)


class TestInitialization:
    """Test BaseLightningModule initialization."""

    def test_single_species_init(self, single_species_config: DictConfig):
        """Test single-species initialization."""
        module = BaseLightningModule(**single_species_config)

        assert module.mode == "single-species"
        assert module.species == ["Homo_sapiens"]
        assert module.model is not None
        assert module.loss_fn is not None
        assert hasattr(module, "optimizer_config")
        assert hasattr(module, "scheduler_config")

    def test_multi_species_init(self, multi_species_config: DictConfig):
        """Test multi-species initialization."""
        module = BaseLightningModule(**multi_species_config)

        assert module.mode == "multi-species"
        assert set(module.species) == {"human", "mouse"}
        assert module.model is not None
        assert module.loss_fn is not None

    def test_model_species_can_preserve_checkpoint_heads(self, multi_species_config: DictConfig):
        """Training one species can retain every head represented in a checkpoint."""
        multi_species_config.species = ["human"]
        multi_species_config.model_species = ["human", "mouse"]

        module = BaseLightningModule(**multi_species_config)

        assert module.species == ["human"]
        assert module.model.species_list == ["human", "mouse"]

    def test_hyperparameters_saved(self, single_species_config: DictConfig):
        """Test that hyperparameters are saved."""
        module = BaseLightningModule(**single_species_config)

        # Lightning automatically saves hparams
        assert hasattr(module, "hparams")
        assert module.hparams.mode == "single-species"
        assert module.hparams.species == ["Homo_sapiens"]
        assert module.hparams.model_species == ["Homo_sapiens"]

    def test_species_list_conversion(self, single_species_config: DictConfig):
        """Test that single species is converted to list."""
        module = BaseLightningModule(**single_species_config)

        # Even single species should be a list internally
        assert isinstance(module.species, list)
        assert len(module.species) == 1

    def test_with_omegaconf_listconfig(self, multi_species_config: DictConfig):
        """Test initialization with OmegaConf ListConfig."""
        # Convert species list to ListConfig
        from omegaconf import ListConfig

        multi_species_config["species"] = OmegaConf.create(multi_species_config["species"])

        # Verify it's a ListConfig before passing
        assert isinstance(multi_species_config["species"], ListConfig), "Expected ListConfig"

        module = BaseLightningModule(**multi_species_config)
        assert set(module.species) == {"human", "mouse"}, "Expected species list to match"

    def test_hparams_are_plain_python_types(self, single_species_config: DictConfig):
        """All hparams values must be plain Python types (no OmegaConf containers)."""
        # Wrap configs in OmegaConf to simulate what Hydra passes at runtime.
        single_species_config["model_config"] = OmegaConf.create(dict(single_species_config["model_config"]))
        single_species_config["optimizer_config"] = OmegaConf.create(dict(single_species_config["optimizer_config"]))

        module = BaseLightningModule(**single_species_config)

        for key, value in module.hparams.items():
            assert not OmegaConf.is_config(value), (
                f"hparams['{key}'] is still an OmegaConf container ({type(value).__name__}); "
                "it must be a plain Python type for weights_only=True checkpoint loading."
            )

    def test_hparams_species_always_list(self, single_species_config: DictConfig):
        """hparams.species must be a plain list even when a bare string is passed."""
        module = BaseLightningModule(**single_species_config)
        assert isinstance(module.hparams.species, list)
        assert module.hparams.species == ["Homo_sapiens"]

    def test_hparams_omegaconf_species_stored_as_list(self, multi_species_config: DictConfig):
        """hparams.species must be a plain list when a ListConfig is passed."""
        multi_species_config["species"] = OmegaConf.create(multi_species_config["species"])
        module = BaseLightningModule(**multi_species_config)
        assert isinstance(module.hparams.species, list)
        assert not OmegaConf.is_config(module.hparams.species)


class TestForward:
    """Test forward pass."""

    def test_single_species_forward(self, single_species_config: DictConfig):
        """Test forward pass in single-species mode."""
        module = BaseLightningModule(**single_species_config)
        seq = torch.randint(0, 5, (2, 196608))

        output = module(seq)

        assert output.shape == (2, 896, 3)
        assert torch.all(torch.isfinite(output))
        assert torch.all(output >= 0)  # Softplus ensures positive

    def test_multi_species_forward(self, multi_species_config: DictConfig):
        """Test forward pass in multi-species mode."""
        module = BaseLightningModule(**multi_species_config)
        seq = torch.randint(0, 5, (2, 196608))

        output = module(seq)

        assert isinstance(output, dict)
        assert set(output.keys()) == {"human", "mouse"}
        assert output["human"].shape == (2, 896, 2)
        assert output["mouse"].shape == (2, 896, 3)


class TestTrainingStep:
    def test_single_species_training_step(
        self, single_species_config: DictConfig, single_species_batch: dict[str, Tensor]
    ):
        module = BaseLightningModule(**single_species_config)

        # Training step returns loss
        loss = module.training_step(single_species_batch, batch_idx=0)

        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar
        assert torch.isfinite(loss)

    def test_multi_species_training_step(
        self, multi_species_config: DictConfig, multi_species_batch: dict[str, dict[str, Tensor]]
    ):
        """Test training step for multi-species."""
        module = BaseLightningModule(**multi_species_config)

        loss = module.training_step(multi_species_batch, batch_idx=0)

        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0
        assert torch.isfinite(loss)

    def test_training_logs_metrics(self, single_species_config: DictConfig, single_species_batch: dict[str, Tensor]):
        """Test that training step logs metrics."""
        module = BaseLightningModule(**single_species_config)

        # Enable logging to dictionary (simulate trainer behavior)
        module._current_fx_name = "training_step"

        module.training_step(single_species_batch, batch_idx=0)

        # Can't easily check logged values without full trainer, but no error is good

    def test_cross_species_not_implemented(
        self, single_species_config: DictConfig, single_species_batch: dict[str, Tensor]
    ):
        """Test that cross-species mode raises NotImplementedError."""
        single_species_config["mode"] = "cross-species"
        module = BaseLightningModule(**single_species_config)

        with pytest.raises(NotImplementedError, match="cross-species training not yet implemented"):
            module.training_step(single_species_batch, batch_idx=0)

    def test_gradient_computation(self, single_species_config: DictConfig, single_species_batch: dict[str, Tensor]):
        """Test that gradients are computed during training step."""
        module = BaseLightningModule(**single_species_config)

        # Ensure parameters require grad
        for param in module.parameters():
            param.requires_grad = True

        loss = module.training_step(single_species_batch, batch_idx=0)
        loss.backward()

        # At least some parameters should have gradients
        has_grad = any(p.grad is not None for p in module.parameters() if p.requires_grad)
        assert has_grad, "Gradients should be computed"


class TestValidationStep:
    """Test validation_step method."""

    def test_single_species_validation_step(
        self, single_species_config: DictConfig, single_species_batch: dict[str, Tensor]
    ):
        """Test validation step for single-species."""
        module = BaseLightningModule(**single_species_config)
        module.eval()  # Set to eval mode

        loss = module.validation_step(single_species_batch, batch_idx=0)

        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0
        assert torch.isfinite(loss)

    def test_multi_species_validation_step(
        self, multi_species_config: DictConfig, multi_species_batch: dict[str, dict[str, Tensor]]
    ):
        """Test validation step for multi-species."""
        module = BaseLightningModule(**multi_species_config)
        module.eval()

        loss = module.validation_step(multi_species_batch, batch_idx=0)

        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0
        assert torch.isfinite(loss)

    def test_validation_no_gradient_update(
        self, single_species_config: DictConfig, single_species_batch: dict[str, Tensor]
    ):
        """Test that validation doesn't compute gradients."""
        module = BaseLightningModule(**single_species_config)
        module.eval()

        # Store initial parameters
        initial_params = [p.clone() for p in module.parameters()]

        with torch.no_grad():
            module.validation_step(single_species_batch, batch_idx=0)

        # Parameters should not change
        for initial, current in zip(initial_params, module.parameters(), strict=False):
            assert torch.allclose(initial, current)


class TestConfigureOptimizers:
    """Test configure_optimizers method."""

    def test_optimizer_creation(self, single_species_config: DictConfig):
        """Test that optimizer is created correctly."""
        module = BaseLightningModule(**single_species_config)

        optimizer_config = module.configure_optimizers()

        assert "optimizer" in optimizer_config
        assert "lr_scheduler" in optimizer_config
        assert isinstance(optimizer_config["optimizer"], torch.optim.AdamW)

    def test_scheduler_configuration(self, single_species_config: DictConfig):
        """Test that scheduler is configured correctly."""
        module = BaseLightningModule(**single_species_config)

        optimizer_config = module.configure_optimizers()

        lr_scheduler = optimizer_config["lr_scheduler"]
        assert "scheduler" in lr_scheduler
        assert "monitor" in lr_scheduler
        assert lr_scheduler["monitor"] == "val__loss"
        assert lr_scheduler["interval"] == "epoch"
        assert lr_scheduler["frequency"] == 1

    def test_optimizer_parameters_linked(self, single_species_config: DictConfig):
        """Test that optimizer is linked to model parameters."""
        module = BaseLightningModule(**single_species_config)

        optimizer_config = module.configure_optimizers()
        optimizer = optimizer_config["optimizer"]

        # Get parameter groups
        param_groups = optimizer.param_groups
        assert len(param_groups) > 0

        # Check that optimizer has model parameters
        optimizer_params = {id(p) for group in param_groups for p in group["params"]}
        model_params = {id(p) for p in module.parameters()}

        assert optimizer_params == model_params

    def test_different_optimizer(self, single_species_config: DictConfig):
        """Test with different optimizer configuration."""
        single_species_config.optimizer_config = {
            "_target_": "torch.optim.Adam",
            "lr": "${learning_rate}",
            "betas": [0.9, 0.999],
            "eps": 1e-08,
            "weight_decay": 0,
            "amsgrad": False,
        }

        module = BaseLightningModule(**single_species_config)
        optimizer_config = module.configure_optimizers()

        assert isinstance(optimizer_config["optimizer"], torch.optim.Adam)


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_empty_batch(self, single_species_config: DictConfig):
        """Test behavior with batch size 1."""
        module = BaseLightningModule(**single_species_config)

        batch = {
            "seq": torch.randint(0, 5, (1, 196608)),
            "target": torch.randn(1, 896, 3).abs() * 10,
            "mask": torch.ones(1, 896, 3),
        }

        loss = module.training_step(batch, batch_idx=0)
        assert torch.isfinite(loss)

    def test_partial_masking(self, single_species_config: DictConfig):
        """Test with partial masking in batch."""
        module = BaseLightningModule(**single_species_config)

        batch = {
            "seq": torch.randint(0, 5, (2, 196608)),
            "target": torch.randn(2, 896, 3).abs() * 10,
        }
        # Mask out some sequence positions by setting them to -1 (padding)
        seq_len = batch["seq"].size(1)
        batch["seq"][:, : seq_len // 10] = -1
        batch["seq"][:, -seq_len // 10 :] = -1

        loss = module.training_step(batch, batch_idx=0)
        assert torch.isfinite(loss)


class TestLightningIntegration:
    """Test integration with Lightning Trainer components."""

    def test_module_has_required_methods(self, single_species_config: DictConfig):
        """Test that module has all required Lightning methods."""
        module = BaseLightningModule(**single_species_config)

        # Check required methods exist
        assert hasattr(module, "forward")
        assert hasattr(module, "training_step")
        assert hasattr(module, "validation_step")
        assert hasattr(module, "configure_optimizers")

        # Check they are callable
        assert callable(module.forward)
        assert callable(module.training_step)
        assert callable(module.validation_step)
        assert callable(module.configure_optimizers)

    def test_hparams_type(self, single_species_config: DictConfig):
        """Test that hparams is saved correctly."""
        module = BaseLightningModule(**single_species_config)

        # hparams should be accessible
        assert hasattr(module, "hparams")

        # Can access individual hyperparameters
        assert module.hparams.mode == "single-species"

    def test_state_dict_save_load(self, single_species_config: DictConfig):
        """Test that module can be saved and loaded."""
        module1 = BaseLightningModule(**single_species_config)

        # Get state dict
        state_dict = module1.state_dict()

        # Create new module and load state
        module2 = BaseLightningModule(**single_species_config)
        module2.load_state_dict(state_dict)

        # Parameters should match
        for p1, p2 in zip(module1.parameters(), module2.parameters(), strict=False):
            assert torch.allclose(p1, p2)


class TestMultiSpeciesMetrics:
    """Test that multi-species mode uses config-driven metrics correctly."""

    def test_multi_species_train_logs_per_species_corr(
        self, multi_species_config: DictConfig, multi_species_batch: dict
    ):
        """Training step should log per-species correlation from metrics config."""
        module = BaseLightningModule(**multi_species_config)
        logged = {}
        module.log = lambda name, value, **kw: logged.update({name: value})
        module.training_step(multi_species_batch, 0)

        assert "train__corr__human" in logged
        assert "train__corr__mouse" in logged
        # Per-target keys (PearsonCorrPerSequencePerTarget is is_per_target=True)
        assert "train__corr__human__track1" in logged
        assert "train__corr__mouse__trackA" in logged

    def test_multi_species_val_metrics_logged(self, multi_species_config: DictConfig, multi_species_batch: dict):
        """Validation epoch end should log per-species metrics."""
        module = BaseLightningModule(**multi_species_config)
        logged = {}
        module.log = lambda name, value, **kw: logged.update({name: value})

        module.validation_step(multi_species_batch, 0)
        module.on_validation_epoch_end()

        assert "val__mae__human" in logged
        assert "val__mae__mouse" in logged
        assert "val__corr__human" in logged
        assert "val__corr__mouse" in logged
