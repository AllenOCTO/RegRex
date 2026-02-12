"""
Integration tests for finetuning workflow.

Tests the complete finetuning pipeline including data loading, model training,
and evaluation.
"""

from unittest.mock import patch

import lightning as L
import pytest
import torch
from lightning import Trainer
from omegaconf import OmegaConf

from enhancerdesigner.models.lightning_enformer_finetune import EnformerFinetuningModule


class MockHeadAdapterWrapper(torch.nn.Module):
    """
    Mock HeadAdapterWrapper for integration testing.
    Simulates the dual-mode forward signature of HeadAdapterWrapper.
    """

    def __init__(self, enformer, num_tracks, post_transformer_embed=False):
        super().__init__()
        self.enformer = enformer
        self.num_tracks = num_tracks
        self.post_transformer_embed = post_transformer_embed
        self.dummy_param = torch.nn.Parameter(torch.randn(1))

    def forward(self, seq_one_hot, target=None):
        """
        Simulate HeadAdapterWrapper forward pass.

        Args:
            seq_one_hot: One-hot encoded sequence [B, L, 4]
            target: Optional target for loss calculation [B, bins, C]

        Returns:
            If target provided: loss tensor
            If target is None: predictions [B, bins, C]
        """
        B = seq_one_hot.size(0)
        # Generate predictions (896 bins for Enformer)
        base = torch.rand(B, 896, self.num_tracks, device=seq_one_hot.device) * self.dummy_param.abs()
        output = torch.nn.functional.softplus(base) + 1e-6

        if target is not None:
            # Return loss when target is provided
            loss_fn = torch.nn.PoissonNLLLoss(log_input=False, reduction="mean")
            # Center crop target if needed
            if output.size(1) < target.size(1):
                target_center = target.size(1) // 2
                half_output_len = output.size(1) // 2
                start = target_center - half_output_len
                end = target_center + half_output_len
                target = target[:, start:end, :]
            return loss_fn(output, target)
        else:
            # Return predictions when no target
            return output


class MockEnformerWrapper:
    """Mock EnformerWrapper for testing."""

    def __init__(self):
        self.model = MockEnformer()

    @classmethod
    def from_pretrained(cls, model_name, use_tf_gamma=True):
        """Mock from_pretrained method."""
        return cls()


class MockEnformer(torch.nn.Module):
    """Mock Enformer model for testing."""

    def __init__(self):
        super().__init__()
        self.use_checkpointing = False
        self.dummy_param = torch.nn.Parameter(torch.randn(1))


class MockDataModule(L.LightningDataModule):
    """Mock DataModule for integration testing."""

    def __init__(self, num_tracks=3, batch_size=2):
        super().__init__()
        self.batch_size = batch_size
        self.num_tracks = num_tracks
        self.train_dataset = self._create_mock_dataset()

    def _create_mock_dataset(self):
        """Create mock dataset with celltype_names attribute."""

        class MockDataset:
            def __init__(self, num_tracks):
                self.celltype_names = [f"track{i}" for i in range(num_tracks)]

            def __len__(self):
                return 10

            def __getitem__(self, idx):
                return {
                    "seq": torch.randint(0, 4, (196608,)),
                    "target": torch.randn(896, 3).abs() * 10,
                }

        return MockDataset(self.num_tracks)

    def setup(self, stage=None):
        """Setup method required by Lightning."""
        pass

    def train_dataloader(self):
        """Create training dataloader."""
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
        )

    def val_dataloader(self):
        """Create validation dataloader."""
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=False,
        )

    def test_dataloader(self):
        """Create test dataloader."""
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=False,
        )


@pytest.fixture
def mock_datamodule():
    """Fixture providing mock datamodule."""
    return MockDataModule(num_tracks=3, batch_size=2)


@pytest.fixture
def finetuning_config():
    """Configuration for integration testing."""
    config = {
        "target_names": ["track0", "track1", "track2"],
        "model_config": {
            "pretrained_model_name": "EleutherAI/enformer-official-rough",
            "freeze_n_layers": 2,
            "use_checkpointing": False,
            "post_transformer_embed": False,
        },
        "optimizer_config": {
            "_target_": "torch.optim.Adam",
            "lr": 1e-3,
            "betas": [0.9, 0.999],
        },
        "scheduler_config": {
            "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
            "mode": "min",
            "factor": 0.5,
            "patience": 2,
        },
        "loss_fn_config": {"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
        "learning_rate": 1e-3,
        "mode": "single-species",
        "species": "Homo_sapiens",
    }
    return OmegaConf.create(config)


class TestFinetuningIntegration:
    """Integration tests for finetuning workflow."""

    @patch("enhancerdesigner.models.lightning_enformer_finetune.EnformerWrapper", new=MockEnformerWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.HeadAdapterWrapper", new=MockHeadAdapterWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.freeze_all_but_last_n_layers_")
    def test_single_training_step(self, mock_freeze, finetuning_config, mock_datamodule):
        """Test a single training step end-to-end."""
        # Create module
        module = EnformerFinetuningModule(**finetuning_config)

        # Get a batch
        dataloader = mock_datamodule.train_dataloader()
        batch = next(iter(dataloader))

        # Execute training step
        loss = module.training_step(batch, batch_idx=0)

        # Verify loss
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)

    @patch("enhancerdesigner.models.lightning_enformer_finetune.EnformerWrapper", new=MockEnformerWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.HeadAdapterWrapper", new=MockHeadAdapterWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.freeze_all_but_last_n_layers_")
    def test_validation_step(self, mock_freeze, finetuning_config, mock_datamodule):
        """Test a validation step end-to-end."""
        # Create module
        module = EnformerFinetuningModule(**finetuning_config)

        # Get a batch
        dataloader = mock_datamodule.val_dataloader()
        batch = next(iter(dataloader))

        # Execute validation step
        loss = module.validation_step(batch, batch_idx=0)

        # Verify loss
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)

    @patch("enhancerdesigner.models.lightning_enformer_finetune.EnformerWrapper", new=MockEnformerWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.HeadAdapterWrapper", new=MockHeadAdapterWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.freeze_all_but_last_n_layers_")
    def test_full_training_loop(self, mock_freeze, finetuning_config, mock_datamodule):
        """Test a complete training loop with Lightning Trainer."""
        # Create module
        module = EnformerFinetuningModule(**finetuning_config)

        # Create trainer with minimal configuration
        trainer = Trainer(
            max_epochs=2,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )

        # Run training
        trainer.fit(module, mock_datamodule)

        # Verify training completed
        assert trainer.current_epoch == 2
        assert trainer.global_step > 0

    @patch("enhancerdesigner.models.lightning_enformer_finetune.EnformerWrapper", new=MockEnformerWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.HeadAdapterWrapper", new=MockHeadAdapterWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.freeze_all_but_last_n_layers_")
    def test_optimizer_step(self, mock_freeze, finetuning_config, mock_datamodule):
        """Test that optimizer updates parameters during training."""
        # Create module
        module = EnformerFinetuningModule(**finetuning_config)

        # Store initial parameter values
        initial_params = {name: param.clone() for name, param in module.named_parameters() if param.requires_grad}

        # Create trainer
        trainer = Trainer(
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )

        # Run training
        trainer.fit(module, mock_datamodule)

        # Check that at least some parameters changed
        params_changed = False
        for name, param in module.named_parameters():
            if param.requires_grad and name in initial_params:
                if not torch.allclose(param, initial_params[name]):
                    params_changed = True
                    break

        assert params_changed, "Expected parameters to be updated during training"

    @patch("enhancerdesigner.models.lightning_enformer_finetune.EnformerWrapper", new=MockEnformerWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.HeadAdapterWrapper", new=MockHeadAdapterWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.freeze_all_but_last_n_layers_")
    def test_learning_rate_scheduler(self, mock_freeze, finetuning_config, mock_datamodule):
        """Test that learning rate scheduler is properly configured."""
        # Create module
        module = EnformerFinetuningModule(**finetuning_config)

        # Get optimizer configuration
        opt_config = module.configure_optimizers()

        # Verify scheduler configuration
        assert "lr_scheduler" in opt_config
        assert "scheduler" in opt_config["lr_scheduler"]
        assert "monitor" in opt_config["lr_scheduler"]
        assert opt_config["lr_scheduler"]["monitor"] == "val__loss"

    @patch("enhancerdesigner.models.lightning_enformer_finetune.EnformerWrapper", new=MockEnformerWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.HeadAdapterWrapper", new=MockHeadAdapterWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.freeze_all_but_last_n_layers_")
    def test_gradient_flow(self, mock_freeze, finetuning_config, mock_datamodule):
        """Test that gradients flow through the model."""
        # Create module
        module = EnformerFinetuningModule(**finetuning_config)

        # Get a batch
        dataloader = mock_datamodule.train_dataloader()
        batch = next(iter(dataloader))

        # Manual training step
        optimizer_config = module.configure_optimizers()
        optimizer = optimizer_config["optimizer"]

        # Forward pass
        loss = module.training_step(batch, batch_idx=0)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Check that gradients exist
        has_gradients = False
        for param in module.parameters():
            if param.requires_grad and param.grad is not None:
                if torch.any(param.grad != 0):
                    has_gradients = True
                    break

        assert has_gradients, "Expected gradients to flow through the model"

    @patch("enhancerdesigner.models.lightning_enformer_finetune.EnformerWrapper", new=MockEnformerWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.HeadAdapterWrapper", new=MockHeadAdapterWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.freeze_all_but_last_n_layers_")
    def test_different_batch_sizes(self, mock_freeze, finetuning_config):
        """Test finetuning with different batch sizes."""
        # Create module
        module = EnformerFinetuningModule(**finetuning_config)

        # Test with different batch sizes
        for batch_size in [1, 2, 4]:
            datamodule = MockDataModule(num_tracks=3, batch_size=batch_size)
            dataloader = datamodule.train_dataloader()
            batch = next(iter(dataloader))

            loss = module.training_step(batch, batch_idx=0)

            assert isinstance(loss, torch.Tensor)
            assert not torch.isnan(loss)

    @patch("enhancerdesigner.models.lightning_enformer_finetune.EnformerWrapper", new=MockEnformerWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.HeadAdapterWrapper", new=MockHeadAdapterWrapper)
    @patch("enhancerdesigner.models.lightning_enformer_finetune.freeze_all_but_last_n_layers_")
    def test_logging_metrics(self, mock_freeze, finetuning_config, mock_datamodule):
        """Test that metrics are properly logged during training."""
        # Create module
        module = EnformerFinetuningModule(**finetuning_config)

        # Mock the log method to capture logged metrics
        logged_metrics = {}

        def mock_log(name, value, **kwargs):
            logged_metrics[name] = value

        module.log = mock_log

        # Get a batch
        dataloader = mock_datamodule.train_dataloader()
        batch = next(iter(dataloader))

        # Execute training step
        module.training_step(batch, batch_idx=0)

        # Check that expected metrics were logged
        assert "train__loss" in logged_metrics
        assert "train__corr" in logged_metrics

        # Check per-celltype correlations
        for track_name in ["track0", "track1", "track2"]:
            assert f"train__corr__{track_name}" in logged_metrics
