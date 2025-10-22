"""
Tests for the SequenceToFunctionTrainer class in enhancerdesigner.training.trainer.
"""

from unittest.mock import Mock

import pytest
import torch

from enhancerdesigner.losses import MultiHeadConservationLoss, PoissonLoss
from enhancerdesigner.training.trainer import SequenceToFunctionTrainer


class MockModel(torch.nn.Module):
    """Mock model for testing."""

    def __init__(self, mode="single"):
        super().__init__()
        self.mode = mode
        self.dummy_param = torch.nn.Parameter(torch.randn(1))

    def forward(self, seq):
        B = seq.size(0)
        base = torch.rand(B, 896, 5313) * self.dummy_param.abs()
        out = torch.nn.functional.softplus(base) + 1e-6

        if self.mode == "single":
            return out
        else:  # multi
            return {
                "human": out,
                "mouse": out * 1.1,
                "rat": out * 0.9,
            }


class MockDataLoader:
    """Mock data loader for testing."""

    def __init__(self, mode="single", num_batches=5, empty=False):
        self.mode = mode
        self.num_batches = num_batches
        self.empty = empty

    def __len__(self):
        return self.num_batches if not self.empty else 0

    def __iter__(self):
        if self.empty:
            return iter([])

        for _ in range(self.num_batches):
            if self.mode == "single":
                yield {
                    "seq": torch.randint(0, 5, (2, 196608)),
                    "target": torch.randn(2, 896, 5313).abs(),
                    "mask": torch.ones(2, 896, 5313),
                }
            else:  # multi or multi_all_heads
                yield {
                    "human": {
                        "seq": torch.randint(0, 5, (2, 196608)),
                        "target": torch.randn(2, 896, 5313).abs(),
                        "mask": torch.ones(2, 896, 5313),
                        "similarity_mouse": torch.tensor([85.0, 85.0]),
                    },
                    "mouse": {
                        "seq": torch.randint(0, 5, (2, 196608)),
                        "target": torch.randn(2, 896, 5313).abs(),
                        "mask": torch.ones(2, 896, 5313),
                        "similarity_human": torch.tensor([85.0, 85.0]),
                    },
                }


# ============================================================================
# Fixtures for reduced redundancy
# ============================================================================


@pytest.fixture
def single_species_components():
    """Components for single species training."""
    model = MockModel(mode="single")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = PoissonLoss()
    return model, optimizer, loss_fn


@pytest.fixture
def multi_species_components():
    """Components for multi-species training."""
    model = MockModel(mode="multi")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = PoissonLoss()
    return model, optimizer, loss_fn


@pytest.fixture
def multi_all_heads_components():
    """Components for multi-species all heads training."""
    model = MockModel(mode="multi")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = MultiHeadConservationLoss(
        base_loss=PoissonLoss(),
        species_list=["human", "mouse"],
    )
    return model, optimizer, loss_fn


# ============================================================================
# Parametrized tests to reduce redundancy
# ============================================================================


class TestTrainerInitialization:
    """Test trainer initialization for different modes."""

    @pytest.mark.parametrize(
        "mode,species_list,model_mode",
        [
            ("single", ["Homo sapiens"], "single"),
            ("multi", ["human", "mouse"], "multi"),
            ("multi", ["human", "mouse", "rat"], "multi"),
            ("multi_all_heads", ["human", "mouse"], "multi"),
        ],
    )
    def test_valid_initialization(self, mode, species_list, model_mode):
        """Test trainer initialization with valid configurations."""
        model = MockModel(mode=model_mode)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        if mode == "multi_all_heads":
            loss_fn = MultiHeadConservationLoss(
                base_loss=PoissonLoss(),
                species_list=species_list,
            )
        else:
            loss_fn = PoissonLoss()

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode=mode,
            species_list=species_list,
        )

        assert trainer.mode == mode
        assert trainer.species_list == species_list
        assert trainer.model is model
        assert trainer.optimizer is optimizer
        assert trainer.loss_fn is loss_fn

    @pytest.mark.parametrize(
        "invalid_mode",
        [
            "invalid",
            "single_multi",
            "",
            "SINGLE",  # Case sensitivity
            None,
        ],
    )
    def test_invalid_mode_raises_error(self, invalid_mode):
        """Test that invalid modes raise appropriate errors."""
        model = MockModel()
        optimizer = torch.optim.Adam(model.parameters())
        loss_fn = PoissonLoss()

        with pytest.raises((ValueError, TypeError)):
            SequenceToFunctionTrainer(
                model=model,
                optimizer=optimizer,
                loss_fn=loss_fn,
                device=torch.device("cpu"),
                mode=invalid_mode,
                species_list=["human"],
            )

    def test_empty_species_list(self):
        """Test initialization with empty species list."""
        model = MockModel()
        optimizer = torch.optim.Adam(model.parameters())
        loss_fn = PoissonLoss()

        # Should either raise error or handle gracefully
        with pytest.raises((ValueError, AssertionError)):
            SequenceToFunctionTrainer(
                model=model,
                optimizer=optimizer,
                loss_fn=loss_fn,
                device=torch.device("cpu"),
                mode="single",
                species_list=[],
            )


# ============================================================================
# Training tests with better coverage
# ============================================================================


class TestTraining:
    """Test training functionality."""

    @pytest.mark.parametrize(
        "mode,loader_mode,species",
        [
            ("single", "single", ["Homo_sapiens"]),
            ("multi", "multi", ["human", "mouse"]),
        ],
    )
    def test_train_epoch_returns_valid_loss(self, mode, loader_mode, species, request):
        """Test that training returns valid loss values."""
        # Get appropriate components
        if mode == "single":
            model, optimizer, loss_fn = request.getfixturevalue("single_species_components")
        else:
            model, optimizer, loss_fn = request.getfixturevalue("multi_species_components")

        loader = MockDataLoader(mode=loader_mode, num_batches=3)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode=mode,
            species_list=species,
        )

        avg_loss, global_step = trainer.train_epoch(loader, epoch=1, log_interval=1)

        assert isinstance(avg_loss, float)
        assert avg_loss > 0
        assert avg_loss < float("inf")
        assert not torch.isnan(torch.tensor(avg_loss))

    def test_gradient_accumulation(self, single_species_components):
        """Test that gradients accumulate properly during training."""
        model, optimizer, loss_fn = single_species_components
        loader = MockDataLoader(mode="single", num_batches=2)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        # Zero gradients
        optimizer.zero_grad()

        # Manually call backward on a batch
        batch = next(iter(loader))
        predictions = model(batch["seq"])
        loss = loss_fn(predictions, batch["target"], batch["mask"])
        loss.backward()

        # Check that gradients exist
        has_gradients = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        assert has_gradients, "Model should have gradients after backward pass"

    def test_loss_decreases_over_epochs(self, single_species_components):
        """Test that loss generally decreases with training."""
        model, optimizer, loss_fn = single_species_components
        loader = MockDataLoader(mode="single", num_batches=5)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        losses = []
        for epoch in range(3):
            avg_loss, _ = trainer.train_epoch(loader, epoch=epoch)
            losses.append(avg_loss)

        # Loss should trend downward (allowing some variance)
        # Check that last loss is less than first loss
        assert losses[-1] <= losses[0] * 1.1, "Loss should decrease or stay similar"

    @pytest.mark.parametrize("log_interval", [1, 5, 10])
    def test_different_log_intervals(self, single_species_components, log_interval):
        """Test training with different logging intervals."""
        model, optimizer, loss_fn = single_species_components
        loader = MockDataLoader(mode="single", num_batches=10)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        # Should complete without error regardless of log_interval
        avg_loss, _ = trainer.train_epoch(loader, epoch=1, log_interval=log_interval)
        assert isinstance(avg_loss, float)

    def test_global_step_tracking_multiple_epochs(self, single_species_components):
        """Test global step tracking across multiple epochs."""
        model, optimizer, loss_fn = single_species_components
        loader = MockDataLoader(mode="single", num_batches=3)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        global_step = 0
        expected_steps = [3, 6, 9]

        for epoch, expected in enumerate(expected_steps):
            _, global_step = trainer.train_epoch(loader, epoch=epoch, global_step=global_step)
            assert global_step == expected, f"Global step should be {expected}"

    def test_nan_loss_handling(self, single_species_components):
        """Test behavior when loss becomes NaN."""
        model, optimizer, loss_fn = single_species_components

        # Create a mock loss function that returns NaN
        mock_loss = Mock(return_value=torch.tensor(float("nan")))

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=mock_loss,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        loader = MockDataLoader(mode="single", num_batches=2)

        # Should either handle NaN or raise appropriate error
        with pytest.raises((RuntimeError, ValueError)):
            trainer.train_epoch(loader, epoch=1)


# ============================================================================
# Validation tests
# ============================================================================


class TestValidation:
    """Test validation functionality."""

    @pytest.mark.parametrize(
        "mode,loader_mode,species",
        [
            ("single", "single", ["Homo_sapiens"]),
            ("multi", "multi", ["human", "mouse"]),
        ],
    )
    def test_validation_returns_valid_loss(self, mode, loader_mode, species, request):
        """Test that validation returns valid loss values."""
        if mode == "single":
            model, optimizer, loss_fn = request.getfixturevalue("single_species_components")
        else:
            model, optimizer, loss_fn = request.getfixturevalue("multi_species_components")

        loader = MockDataLoader(mode=loader_mode, num_batches=3)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode=mode,
            species_list=species,
        )

        val_loss = trainer.validate(loader, epoch=1)

        assert isinstance(val_loss, float)
        assert val_loss > 0
        assert not torch.isnan(torch.tensor(val_loss))

    def test_validation_no_gradient_updates(self, single_species_components):
        """Test that validation doesn't update parameters."""
        model, optimizer, loss_fn = single_species_components
        loader = MockDataLoader(mode="single", num_batches=2)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        initial_params = [p.clone() for p in model.parameters()]
        trainer.validate(loader, epoch=1)

        for initial, current in zip(initial_params, model.parameters(), strict=False):
            assert torch.allclose(initial, current), "Parameters shouldn't change during validation"

    def test_validation_model_in_eval_mode(self, single_species_components):
        """Test that model is in eval mode during validation."""
        model, optimizer, loss_fn = single_species_components
        loader = MockDataLoader(mode="single", num_batches=1)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        # Mock the eval method to check it's called
        original_eval = model.eval
        eval_called = []

        def mock_eval():
            eval_called.append(True)
            return original_eval()

        model.eval = mock_eval

        trainer.validate(loader, epoch=1)

        assert len(eval_called) > 0, "Model.eval() should be called during validation"

    def test_validation_no_gradient_computation(self, single_species_components):
        """Test that gradients are not computed during validation."""
        model, optimizer, loss_fn = single_species_components
        loader = MockDataLoader(mode="single", num_batches=2)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        # Ensure all parameters require grad initially
        for p in model.parameters():
            p.requires_grad = True

        trainer.validate(loader, epoch=1)

        # Check no gradients were accumulated
        for p in model.parameters():
            assert p.grad is None or p.grad.abs().sum() == 0, "No gradients should accumulate during validation"


# ============================================================================
# Checkpoint tests
# ============================================================================


class TestCheckpoints:
    """Test checkpoint saving and loading."""

    def test_save_checkpoint_basic(self, tmp_path, single_species_components):
        """Test basic checkpoint saving."""
        model, optimizer, loss_fn = single_species_components

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        checkpoint_path = tmp_path / "checkpoint.pt"

        trainer.save_checkpoint(
            epoch=5,
            checkpoint_path=checkpoint_path,
            train_loss=0.5,
            val_loss=0.6,
            config={"test": "config"},
        )

        assert checkpoint_path.exists()

    def test_checkpoint_contents(self, tmp_path, single_species_components):
        """Test that checkpoint contains all required information."""
        model, optimizer, loss_fn = single_species_components

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        checkpoint_path = tmp_path / "checkpoint.pt"
        config = {"learning_rate": 1e-4, "batch_size": 32}

        trainer.save_checkpoint(
            epoch=10,
            checkpoint_path=checkpoint_path,
            train_loss=0.3,
            val_loss=0.4,
            config=config,
        )

        checkpoint = torch.load(checkpoint_path)

        # Check all expected keys
        assert "epoch" in checkpoint
        assert "train_loss" in checkpoint
        assert "val_loss" in checkpoint
        assert "model_state_dict" in checkpoint
        assert "optimizer_state_dict" in checkpoint
        assert "config" in checkpoint

        # Check values
        assert checkpoint["epoch"] == 10
        assert checkpoint["train_loss"] == 0.3
        assert checkpoint["val_loss"] == 0.4
        assert checkpoint["config"]["learning_rate"] == 1e-4

    def test_checkpoint_model_state_loadable(self, tmp_path, single_species_components):
        """Test that saved model state can be loaded back."""
        model, optimizer, loss_fn = single_species_components

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        checkpoint_path = tmp_path / "checkpoint.pt"

        # Save checkpoint
        trainer.save_checkpoint(
            epoch=1,
            checkpoint_path=checkpoint_path,
            train_loss=0.5,
            val_loss=0.6,
            config={"learning_rate": 1e-4, "batch_size": 32},
        )

        # Create new model and load state
        new_model = MockModel(mode="single")
        checkpoint = torch.load(checkpoint_path)
        new_model.load_state_dict(checkpoint["model_state_dict"])

        # Check parameters match
        for p1, p2 in zip(model.parameters(), new_model.parameters(), strict=False):
            assert torch.allclose(p1, p2), "Loaded parameters should match saved"

    def test_checkpoint_optimizer_state_loadable(self, tmp_path, single_species_components):
        """Test that saved optimizer state can be loaded back."""
        model, optimizer, loss_fn = single_species_components

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        checkpoint_path = tmp_path / "checkpoint.pt"

        # Train a bit to create optimizer state
        loader = MockDataLoader(mode="single", num_batches=2)
        trainer.train_epoch(loader, epoch=1)

        # Save checkpoint
        trainer.save_checkpoint(
            epoch=1,
            checkpoint_path=checkpoint_path,
            train_loss=0.5,
            val_loss=0.6,
            config={"learning_rate": 1e-4, "batch_size": 32},
        )

        # Create new optimizer and load state
        new_optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        checkpoint = torch.load(checkpoint_path)
        new_optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # Basic check that optimizer state was loaded
        assert len(new_optimizer.state_dict()["state"]) > 0

    def test_save_checkpoint_creates_directory(self, tmp_path, single_species_components):
        """Test that checkpoint saving creates parent directories."""
        model, optimizer, loss_fn = single_species_components

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        # Create nested path that doesn't exist
        checkpoint_path = tmp_path / "nested" / "dir" / "checkpoint.pt"

        trainer.save_checkpoint(
            epoch=1,
            checkpoint_path=checkpoint_path,
            train_loss=0.5,
            val_loss=0.6,
            config={"learning_rate": 1e-4, "batch_size": 32},
        )

        assert checkpoint_path.exists()

    def test_multiple_checkpoints(self, tmp_path, single_species_components):
        """Test saving multiple checkpoints."""
        model, optimizer, loss_fn = single_species_components

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        # Save multiple checkpoints
        for epoch in range(3):
            checkpoint_path = tmp_path / f"checkpoint_epoch_{epoch}.pt"
            trainer.save_checkpoint(
                epoch=epoch,
                checkpoint_path=checkpoint_path,
                train_loss=0.5 - epoch * 0.1,
                val_loss=0.6 - epoch * 0.1,
                config={"learning_rate": 1e-4, "batch_size": 32},
            )

        # Check all exist and have correct epochs
        for epoch in range(3):
            checkpoint_path = tmp_path / f"checkpoint_epoch_{epoch}.pt"
            assert checkpoint_path.exists()

            checkpoint = torch.load(checkpoint_path)
            assert checkpoint["epoch"] == epoch


# ============================================================================
# Edge cases and error conditions
# ============================================================================


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_mismatched_mode_and_model_output(self):
        """Test error when mode doesn't match model output format."""
        # Single mode trainer with multi-output model
        model = MockModel(mode="multi")
        optimizer = torch.optim.Adam(model.parameters())
        loss_fn = PoissonLoss()

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",  # Mismatch!
            species_list=["human"],
        )

        loader = MockDataLoader(mode="single", num_batches=1)

        # Should raise error during training
        with pytest.raises((KeyError, TypeError, AttributeError)):
            trainer.train_epoch(loader, epoch=1)

    def test_device_consistency(self, single_species_components):
        """Test that model and data stay on correct device."""
        model, optimizer, loss_fn = single_species_components
        device = torch.device("cpu")

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            mode="single",
            species_list=["Homo_sapiens"],
        )

        loader = MockDataLoader(mode="single", num_batches=1)
        trainer.train_epoch(loader, epoch=1)

        # Check model is on correct device
        for p in model.parameters():
            assert p.device == device

    def test_zero_learning_rate(self, single_species_components):
        """Test behavior with zero learning rate."""
        model, optimizer, loss_fn = single_species_components

        # Create optimizer with zero learning rate
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        loader = MockDataLoader(mode="single", num_batches=2)

        initial_params = [p.clone() for p in model.parameters()]
        trainer.train_epoch(loader, epoch=1)

        # Parameters shouldn't change with zero learning rate
        for initial, current in zip(initial_params, model.parameters(), strict=False):
            assert torch.allclose(initial, current, atol=1e-7), "Parameters shouldn't change with zero learning rate"


# ============================================================================
# Integration tests
# ============================================================================


class TestFullTrainingLoop:
    """Test complete training scenarios."""

    def test_full_train_val_loop(self, single_species_components):
        """Test complete training and validation loop."""
        model, optimizer, loss_fn = single_species_components

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        train_loader = MockDataLoader(mode="single", num_batches=5)
        val_loader = MockDataLoader(mode="single", num_batches=3)

        train_losses = []
        val_losses = []

        for epoch in range(3):
            train_loss, _ = trainer.train_epoch(train_loader, epoch=epoch)
            val_loss = trainer.validate(val_loader, epoch=epoch)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

        # Check reasonable values
        assert all(loss > 0 for loss in train_losses)
        assert all(loss > 0 for loss in val_losses)
        assert len(train_losses) == 3
        assert len(val_losses) == 3

    def test_train_validate_checkpoint_workflow(self, tmp_path, single_species_components):
        """Test complete workflow with checkpointing."""
        model, optimizer, loss_fn = single_species_components

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        train_loader = MockDataLoader(mode="single", num_batches=5)
        val_loader = MockDataLoader(mode="single", num_batches=3)

        best_val_loss = float("inf")

        for epoch in range(3):
            train_loss, _ = trainer.train_epoch(train_loader, epoch=epoch)
            val_loss = trainer.validate(val_loader, epoch=epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint_path = tmp_path / "best_model.pt"
                trainer.save_checkpoint(
                    epoch=epoch,
                    checkpoint_path=checkpoint_path,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    config={"epochs": 3},
                )

        # Check best checkpoint exists
        assert (tmp_path / "best_model.pt").exists()

        checkpoint = torch.load(tmp_path / "best_model.pt")
        assert checkpoint["val_loss"] == best_val_loss
