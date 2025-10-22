"""
Integration tests for SequenceToFunctionTrainer.

Tests the trainer with mock components.
"""

import pytest
import torch

from enhancerdesigner.losses import MultiHeadConservationLoss, PoissonLoss
from enhancerdesigner.training.trainer import SequenceToFunctionTrainer


class MockModel(torch.nn.Module):
    """Mock model for testing."""

    def __init__(self, mode="single"):
        super().__init__()
        self.mode = mode
        self.dummy_param = torch.nn.Parameter(torch.randn(1))  # Dummy param for optimizer

    def forward(self, seq):
        B = seq.size(0)

        # Create positive random predictions (scaled by dummy_param for gradient flow)
        # Add small dependency on dummy_param so gradients flow
        base = torch.rand(B, 896, 5313) * self.dummy_param.abs()
        out = torch.nn.functional.softplus(base) + 1e-6

        if self.mode == "single":
            return out
        else:  # multi
            return {
                "human": out,
                "mouse": out * 1.1,  # Slightly different for variety
                "rat": out * 0.9,
            }


class MockDataLoader:
    """Mock data loader for testing."""

    def __init__(self, mode="single", num_batches=5):
        self.mode = mode
        self.num_batches = num_batches

    def __len__(self):
        return self.num_batches

    def __iter__(self):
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


class TestSequenceToFunctionTrainer:
    """Test SequenceToFunctionTrainer class."""

    def test_single_species_initialization(self):
        """Test trainer initialization for single species."""
        model = MockModel(mode="single")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss_fn = PoissonLoss()

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo sapiens"],
        )

        assert trainer.mode == "single"
        assert trainer.species_list == ["Homo sapiens"]

    def test_mulit_species_initialization(self):
        """Test trainer initialization for multi-species."""
        model = MockModel(mode="multi")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss_fn = PoissonLoss()

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="multi",
            species_list=["human", "mouse"],
        )

        assert trainer.mode == "multi"
        assert trainer.species_list == ["human", "mouse"]

    def test_multi_species_all_heads_initialization(self):
        """Test trainer initialization for multi-species (all heads)."""
        model = MockModel(mode="multi")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss_fn = MultiHeadConservationLoss(
            base_loss=PoissonLoss(),
            species_list=["human", "mouse"],
        )

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="multi_all_heads",
            species_list=["human", "mouse"],
        )

        assert trainer.mode == "multi_all_heads"

    def test_invalid_mode(self):
        """Test that invalid mode raises error."""
        model = MockModel()
        optimizer = torch.optim.Adam(model.parameters())
        loss_fn = PoissonLoss()

        with pytest.raises(ValueError, match="Unsupported mode"):
            SequenceToFunctionTrainer(
                model=model,
                optimizer=optimizer,
                loss_fn=loss_fn,
                device=torch.device("cpu"),
                mode="invalid",
                species_list=["human", "mouse"],
            )

    def test_single_species_train_epoch(self):
        """Test training one epoch in single species."""
        model = MockModel(mode="single")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss_fn = PoissonLoss()
        loader = MockDataLoader(mode="single", num_batches=3)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        avg_loss, global_step = trainer.train_epoch(loader, epoch=1, log_interval=1)

        assert isinstance(avg_loss, float)
        assert avg_loss > 0
        assert avg_loss < float("inf")
        assert global_step is None  # Should be None when not provided

    def test_mulit_species_train_epoch(self):
        """Test training one epoch in multi-species."""
        model = MockModel(mode="multi")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss_fn = PoissonLoss()
        loader = MockDataLoader(mode="multi", num_batches=3)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="multi",
            species_list=["human", "mouse"],
        )

        avg_loss, global_step = trainer.train_epoch(loader, epoch=1, log_interval=1)

        assert isinstance(avg_loss, float)
        assert avg_loss > 0
        assert global_step is None  # Should be None when not provided

    def test_single_species_validate(self):
        """Test validation in single species."""
        model = MockModel(mode="single")
        optimizer = torch.optim.Adam(model.parameters())
        loss_fn = PoissonLoss()
        loader = MockDataLoader(mode="single", num_batches=3)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        val_loss = trainer.validate(loader, epoch=1)

        assert isinstance(val_loss, float)
        assert val_loss > 0

    def test_mulit_species_validate(self):
        """Test validation in multi-species."""
        model = MockModel(mode="multi")
        optimizer = torch.optim.Adam(model.parameters())
        loss_fn = PoissonLoss()
        loader = MockDataLoader(mode="multi", num_batches=3)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="multi",
            species_list=["human", "mouse"],
        )

        val_loss = trainer.validate(loader, epoch=1)

        assert isinstance(val_loss, float)
        assert val_loss > 0

    def test_parameters_update_after_training(self):
        """Test that model parameters are updated after training."""
        model = MockModel(mode="single")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss_fn = PoissonLoss()
        loader = MockDataLoader(mode="single", num_batches=2)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        # Get initial parameters
        initial_params = [p.clone() for p in model.parameters()]

        # Train
        avg_loss, global_step = trainer.train_epoch(loader, epoch=1)

        # Check parameters changed
        for initial, current in zip(initial_params, model.parameters(), strict=False):
            assert not torch.allclose(initial, current), "Parameters should be updated"

    def test_global_step_tracking(self):
        """Test that global step is correctly tracked."""
        model = MockModel(mode="single")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss_fn = PoissonLoss()
        loader = MockDataLoader(mode="single", num_batches=3)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        # Test with initial global_step
        avg_loss, global_step = trainer.train_epoch(loader, epoch=1, log_interval=1, global_step=10)

        assert isinstance(avg_loss, float)
        assert global_step == 13  # 10 + 3 batches

    def test_validation_no_gradient_updates(self):
        """Test that validation doesn't update parameters."""
        model = MockModel(mode="single")
        optimizer = torch.optim.Adam(model.parameters())
        loss_fn = PoissonLoss()
        loader = MockDataLoader(mode="single", num_batches=2)

        trainer = SequenceToFunctionTrainer(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch.device("cpu"),
            mode="single",
            species_list=["Homo_sapiens"],
        )

        # Get initial parameters
        initial_params = [p.clone() for p in model.parameters()]

        # Validate
        trainer.validate(loader, epoch=1)

        # Check parameters didn't change
        for initial, current in zip(initial_params, model.parameters(), strict=False):
            assert torch.allclose(initial, current), "Parameters shouldn't change during validation"

    def test_save_checkpoint(self, tmp_path):
        """Test checkpoint saving."""
        model = MockModel(mode="single")
        optimizer = torch.optim.Adam(model.parameters())
        loss_fn = PoissonLoss()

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

        # Load and check
        checkpoint = torch.load(checkpoint_path)
        assert checkpoint["epoch"] == 5
        assert checkpoint["train_loss"] == 0.5
        assert checkpoint["val_loss"] == 0.6
        assert checkpoint["config"]["test"] == "config"
        assert "model_state_dict" in checkpoint
        assert "optimizer_state_dict" in checkpoint
