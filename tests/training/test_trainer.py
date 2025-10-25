"""
Tests for the SequenceToFunctionTrainer class in enhancerdesigner.training.trainer.
"""

import pytest
import torch

from enhancerdesigner.losses import MultiHeadConservationLoss, PoissonLoss
from enhancerdesigner.training.trainer import SequenceToFunctionTrainer


class MockModel(torch.nn.Module):
    """Lightweight mock model for testing."""

    def __init__(self, mode="single-species"):
        super().__init__()
        self.mode = mode
        self.dummy_param = torch.nn.Parameter(torch.randn(1))
        if mode == "single-species":
            self.target_names = ["ct1", "ct2", "ct3"]
        else:
            self.target_names = {"human": ["ct1", "ct2"], "mouse": ["ctA", "ctB", "ctC"]}

    def forward(self, seq):
        B = seq.size(0)
        # Smaller tensors for faster tests: 10x10 instead of 896x5313
        base = torch.rand(B, 10, 10) * self.dummy_param.abs()
        out = torch.nn.functional.softplus(base) + 1e-6

        if self.mode == "single-species":
            return out
        return {"human": out, "mouse": out * 1.1}


class MockDataLoader:
    """Lightweight mock data loader."""

    def __init__(self, mode="single-species", num_batches=2):
        self.mode = mode
        self.num_batches = num_batches

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            if self.mode == "single-species":
                yield {
                    "seq": torch.randint(0, 5, (2, 100)),  # Smaller seq
                    "target": torch.randn(2, 10, 10).abs(),
                    "mask": torch.ones(2, 10, 10),
                }
            else:
                yield {
                    "human": {
                        "seq": torch.randint(0, 5, (2, 100)),
                        "target": torch.randn(2, 10, 10).abs(),
                        "mask": torch.ones(2, 10, 10),
                        "similarity_mouse": torch.tensor([85.0, 85.0]),
                    },
                    "mouse": {
                        "seq": torch.randint(0, 5, (2, 100)),
                        "target": torch.randn(2, 10, 10).abs(),
                        "mask": torch.ones(2, 10, 10),
                        "similarity_human": torch.tensor([85.0, 85.0]),
                    },
                }


@pytest.fixture
def single_trainer():
    """Single-species trainer setup."""
    model = MockModel(mode="single-species")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = PoissonLoss()
    return SequenceToFunctionTrainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=torch.device("cpu"),
        mode="single-species",
        species_list=["Homo_sapiens"],
    )


@pytest.fixture
def multi_trainer():
    """Multi-species trainer setup."""
    model = MockModel(mode="multi-species")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = PoissonLoss()
    return SequenceToFunctionTrainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=torch.device("cpu"),
        mode="multi-species",
        species_list=["human", "mouse"],
    )


# ============================================================================
# CRITICAL: Initialization tests - ensure trainer is set up correctly
# ============================================================================


class TestInitialization:
    """Test trainer initialization (CRITICAL)."""

    @pytest.mark.parametrize(
        "mode,species,model_mode",
        [
            ("single-species", ["Homo_sapiens"], "single-species"),
            ("multi-species", ["human", "mouse"], "multi-species"),
            ("multi_all_heads", ["human", "mouse"], "multi-species"),
        ],
    )
    def test_valid_modes(self, mode, species, model_mode):
        """Verify all valid modes initialize correctly."""
        model = MockModel(mode=model_mode)
        optimizer = torch.optim.Adam(model.parameters())

        if mode == "multi_all_heads":
            loss_fn = MultiHeadConservationLoss(base_loss=PoissonLoss(), species_list=species)
        else:
            loss_fn = PoissonLoss()

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode=mode,
            species_list=species,
        )

        assert trainer.mode == mode
        assert trainer.species_list == species

    def test_invalid_mode_raises_error(self):
        """Verify invalid mode raises error."""
        model = MockModel()
        optimizer = torch.optim.Adam(model.parameters())
        loss_fn = PoissonLoss()

        with pytest.raises((ValueError, TypeError)):
            SequenceToFunctionTrainer(
                model=model,
                optimizer=optimizer,
                loss_fn=loss_fn,
                device=torch.device("cpu"),
                mode="invalid_mode",
                species_list=["human"],
            )


# ============================================================================
# CRITICAL: Training tests - core functionality
# ============================================================================


class TestTraining:
    """Test training loop (CRITICAL)."""

    def test_single_species_training(self, single_trainer):
        """Test basic single-species training works."""
        loader = MockDataLoader(mode="single-species", num_batches=2)

        avg_loss, global_step = single_trainer.train_epoch(loader, epoch=1, log_interval=1)

        assert isinstance(avg_loss, float)
        assert 0 < avg_loss < float("inf")
        assert not torch.isnan(torch.tensor(avg_loss))

    def test_multi_species_training(self, multi_trainer):
        """Test basic multi-species training works."""
        loader = MockDataLoader(mode="multi-species", num_batches=2)

        avg_loss, global_step = multi_trainer.train_epoch(loader, epoch=1, log_interval=1)

        assert isinstance(avg_loss, float)
        assert 0 < avg_loss < float("inf")

    def test_parameters_update(self, single_trainer):
        """Verify parameters actually change during training."""
        loader = MockDataLoader(mode="single-species", num_batches=2)

        initial_params = [p.clone() for p in single_trainer.model.parameters()]
        single_trainer.train_epoch(loader, epoch=1)

        # At least one parameter should change
        changed = any(
            not torch.allclose(initial, current)
            for initial, current in zip(initial_params, single_trainer.model.parameters(), strict=False)
        )
        assert changed, "Parameters should update during training"

    def test_global_step_tracking(self, single_trainer):
        """Verify global step increments correctly."""
        loader = MockDataLoader(mode="single-species", num_batches=2)

        _, global_step = single_trainer.train_epoch(loader, epoch=1, global_step=10)

        assert global_step == 12  # 10 + 2 batches


# ============================================================================
# CRITICAL: Validation tests - ensure eval mode and no gradient updates
# ============================================================================


class TestValidation:
    """Test validation (CRITICAL)."""

    def test_single_species_validation(self, single_trainer):
        """Test basic validation works."""
        loader = MockDataLoader(mode="single-species", num_batches=2)

        val_loss = single_trainer.validate(loader, epoch=1)

        assert isinstance(val_loss, float)
        assert val_loss > 0

    def test_no_gradient_updates(self, single_trainer):
        """Verify validation doesn't modify parameters."""
        loader = MockDataLoader(mode="single-species", num_batches=2)

        initial_params = [p.clone() for p in single_trainer.model.parameters()]
        single_trainer.validate(loader, epoch=1)

        for initial, current in zip(initial_params, single_trainer.model.parameters(), strict=False):
            assert torch.allclose(initial, current), "Parameters shouldn't change during validation"

    def test_multi_species_validation(self, multi_trainer):
        """Test multi-species validation works."""
        loader = MockDataLoader(mode="multi-species", num_batches=2)

        val_loss = multi_trainer.validate(loader, epoch=1)

        assert isinstance(val_loss, float)
        assert val_loss > 0


# ============================================================================
# CRITICAL: Checkpoint tests - save/load functionality
# ============================================================================


class TestCheckpoints:
    """Test checkpointing (CRITICAL)."""

    def test_save_checkpoint(self, tmp_path, single_trainer):
        """Verify checkpoint saving works."""
        checkpoint_path = tmp_path / "checkpoint.pt"

        single_trainer.save_checkpoint(
            epoch=5,
            checkpoint_path=checkpoint_path,
            train_loss=0.5,
            val_loss=0.6,
            config={"test": "config"},
        )

        assert checkpoint_path.exists()

    def test_checkpoint_contents(self, tmp_path, single_trainer):
        """Verify checkpoint has all required fields."""
        checkpoint_path = tmp_path / "checkpoint.pt"

        single_trainer.save_checkpoint(
            epoch=10,
            checkpoint_path=checkpoint_path,
            train_loss=0.3,
            val_loss=0.4,
            config={"lr": 1e-4},
        )

        checkpoint = torch.load(checkpoint_path)

        # Check all required keys exist
        required_keys = ["epoch", "train_loss", "val_loss", "model_state_dict", "optimizer_state_dict", "config"]
        for key in required_keys:
            assert key in checkpoint, f"Missing required key: {key}"

        # Verify values
        assert checkpoint["epoch"] == 10
        assert checkpoint["train_loss"] == 0.3
        assert checkpoint["val_loss"] == 0.4

    def test_load_checkpoint(self, tmp_path, single_trainer):
        """Verify saved checkpoint can be loaded."""
        checkpoint_path = tmp_path / "checkpoint.pt"

        # Save checkpoint
        single_trainer.save_checkpoint(
            epoch=1,
            checkpoint_path=checkpoint_path,
            train_loss=0.5,
            val_loss=0.6,
            config={"test": "config"},
        )

        # Create new model and load
        new_model = MockModel(mode="single-species")
        checkpoint = torch.load(checkpoint_path)
        new_model.load_state_dict(checkpoint["model_state_dict"])

        # Verify parameters match
        for p1, p2 in zip(single_trainer.model.parameters(), new_model.parameters(), strict=False):
            assert torch.allclose(p1, p2), "Loaded params should match saved"


# ============================================================================
# IMPORTANT: Edge cases and error handling
# ============================================================================


class TestEdgeCases:
    """Test error conditions (IMPORTANT)."""

    def test_mismatched_mode_and_model(self):
        """Verify error when mode doesn't match model output."""
        model = MockModel(mode="multi-species")
        optimizer = torch.optim.Adam(model.parameters())
        loss_fn = PoissonLoss()

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single-species",  # Wrong mode for multi model!
            species_list=["human"],
        )

        loader = MockDataLoader(mode="single-species", num_batches=1)

        with pytest.raises((KeyError, TypeError, AttributeError)):
            trainer.train_epoch(loader, epoch=1)

    def test_zero_learning_rate(self):
        """Verify zero LR doesn't update parameters."""
        model = MockModel(mode="single-species")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0)
        loss_fn = PoissonLoss()

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single-species",
            species_list=["Homo_sapiens"],
        )

        loader = MockDataLoader(mode="single-species", num_batches=2)

        initial_params = [p.clone() for p in model.parameters()]
        trainer.train_epoch(loader, epoch=1)

        for initial, current in zip(initial_params, model.parameters(), strict=False):
            assert torch.allclose(initial, current, atol=1e-7)


# ============================================================================
# IMPORTANT: Integration test - realistic workflow
# ============================================================================


class TestIntegration:
    """Test complete workflow (IMPORTANT)."""

    def test_full_training_workflow(self, tmp_path, single_trainer):
        """Test realistic train-validate-checkpoint loop."""
        train_loader = MockDataLoader(mode="single-species", num_batches=3)
        val_loader = MockDataLoader(mode="single-species", num_batches=2)

        best_val_loss = float("inf")

        # Run 2 epochs (fast but realistic)
        for epoch in range(2):
            train_loss, _ = single_trainer.train_epoch(train_loader, epoch=epoch)
            val_loss = single_trainer.validate(val_loader, epoch=epoch)

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint_path = tmp_path / "best.pt"
                single_trainer.save_checkpoint(
                    epoch=epoch,
                    checkpoint_path=checkpoint_path,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    config={"epochs": 2},
                )

        # Verify checkpoint exists and is valid
        assert (tmp_path / "best.pt").exists()
        checkpoint = torch.load(tmp_path / "best.pt")
        assert checkpoint["val_loss"] == best_val_loss
        assert "model_state_dict" in checkpoint
