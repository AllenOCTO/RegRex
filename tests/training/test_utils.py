"""
Test suite for training/utils.py module.

Tests batch processing functions for all modes.
"""

import pytest
import torch

from enhancerdesigner.losses import MultiHeadConservationLoss, PoissonLoss
from enhancerdesigner.training.utils import (
    center_crop_target,
    process_multi_batch,
    process_multi_batch_all_heads,
    process_single_batch,
)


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


class TestCenterCropTarget:
    """Test center_crop_target function."""

    def test_basic_cropping(self):
        """Test basic center cropping."""
        target = torch.randn(2, 1000, 5313)
        mask = torch.ones_like(target)
        output_length = 896

        target_cropped, mask_cropped = center_crop_target(target, mask, output_length)

        assert target_cropped.shape == (2, 896, 5313)
        assert mask_cropped.shape == (2, 896, 5313)

    def test_cropping_preserves_center(self):
        """Test that cropping preserves center positions."""
        target = torch.arange(100).view(1, 100, 1).float()
        mask = torch.ones_like(target)

        target_cropped, _ = center_crop_target(target, mask, output_length=10)

        # Center 10 elements of 100 should be [45, 46, ..., 54]
        expected_center = torch.arange(45, 55).view(1, 10, 1).float()
        assert torch.allclose(target_cropped, expected_center)

    def test_no_crop_needed(self):
        """Test when target is already correct length."""
        target = torch.randn(2, 896, 5313)
        mask = torch.ones_like(target)

        target_cropped, mask_cropped = center_crop_target(target, mask, output_length=896)

        assert torch.allclose(target_cropped, target)
        assert torch.allclose(mask_cropped, mask)


class TestProcessSingleBatch:
    """Test process_single_batch function (Mode 1)."""

    def test_basic_processing(self):
        """Test basic single batch processing."""
        model = MockModel(mode="single")
        loss_fn = PoissonLoss()
        device = torch.device("cpu")

        batch = {
            "seq": torch.randint(0, 5, (2, 196608)),
            "target": torch.randn(2, 896, 5313).abs() * 10,  # TODO: figure out better way to simulate realistic targets
            "mask": torch.ones(2, 896, 5313),
        }

        loss, output, target, mask = process_single_batch(batch, model, loss_fn, device)

        assert loss.dim() == 0, "Should return scalar loss"
        # assert loss.item() > 0, "Loss should be positive"
        assert torch.isfinite(loss), "Loss should be finite"

        assert output.shape == (2, 896, 5313), "Output shape is incorrect"
        assert target.shape == (2, 896, 5313), "Target shape is incorrect"
        assert mask.shape == (2, 896, 5313), "Mask shape is incorrect"

    def test_with_cropping(self):
        """Test processing when target needs cropping."""
        model = MockModel(mode="single")
        loss_fn = PoissonLoss()
        device = torch.device("cpu")

        batch = {
            "seq": torch.randint(0, 5, (2, 196608)),
            "target": torch.randn(2, 1000, 5313).abs(),  # Longer than model output
            "mask": torch.ones(2, 1000, 5313),
        }

        loss, output, target, mask = process_single_batch(batch, model, loss_fn, device)

        assert torch.isfinite(loss)
        # assert loss.item() > 0, "Loss should be positive"

        assert output.shape == (2, 896, 5313), f"Output shape {output.shape} is incorrect"
        assert target.shape == (2, 896, 5313), f"Target shape {target.shape} is incorrect"
        assert mask.shape == (2, 896, 5313), f"Mask shape {mask.shape} is incorrect"

    def test_gradient_flow(self):
        """Test that gradients flow through processing."""
        model = MockModel(mode="single")
        # Make model parameters require grad
        for param in model.parameters():
            param.requires_grad = True

        loss_fn = PoissonLoss()
        device = torch.device("cpu")

        batch = {
            "seq": torch.randint(0, 5, (2, 196608)),
            "target": torch.randn(2, 896, 5313).abs(),
            "mask": torch.ones(2, 896, 5313),
        }

        loss, _, _, _ = process_single_batch(batch, model, loss_fn, device)
        loss.backward()

        # At least some parameters should have gradients
        has_grad = any(p.grad is not None for p in model.parameters() if p.requires_grad)
        assert has_grad, "Gradients should flow to model parameters"


class TestProcessMultiBatch:
    """Test process_multi_batch function (Mode 2)."""

    def test_basic_processing(self):
        """Test basic multi-species batch processing."""
        model = MockModel(mode="multi")
        loss_fn = PoissonLoss()
        device = torch.device("cpu")
        species_list = ["human", "mouse", "rat"]

        batch_dict = {
            "human": {
                "seq": torch.randint(0, 5, (2, 196608)),
                "target": torch.randn(2, 896, 5313).abs()
                * 10,  # TODO: figure out better way to simulate realistic targets
                "mask": torch.ones(2, 896, 5313),
            },
            "mouse": {
                "seq": torch.randint(0, 5, (2, 196608)),
                "target": torch.randn(2, 896, 5313).abs() * 10,
                "mask": torch.ones(2, 896, 5313),
            },
        }

        losses, outputs, targets, masks = process_multi_batch(batch_dict, model, loss_fn, device, species_list)

        for out_name, out in {"outputs": outputs, "losses": losses, "targets": targets, "masks": masks}.items():
            assert len(out.keys()) == len(batch_dict.keys()), f"{out_name} should have 2 species"
            for species in ["human", "mouse"]:
                assert species in out, f"{species} should be in {out_name}"

    def test_missing_species(self):
        """Test processing when some species are missing from batch."""
        model = MockModel(mode="multi")
        loss_fn = PoissonLoss()
        device = torch.device("cpu")
        species_list = ["human", "mouse", "rat"]

        batch_dict = {
            "human": {
                "seq": torch.randint(0, 5, (2, 196608)),
                "target": torch.randn(2, 896, 5313).abs(),
                "mask": torch.ones(2, 896, 5313),
            },
            # mouse and rat missing
        }

        losses, outputs, targets, masks = process_multi_batch(batch_dict, model, loss_fn, device, species_list)

        for out_name, out in {"outputs": outputs, "losses": losses, "targets": targets, "masks": masks}.items():
            assert len(out.keys()) == len(batch_dict.keys()), f"{out_name} should have 2 species"
            assert "human" in out, f"human should be in {out_name}"
            assert "mouse" not in out, f"mouse should not be in {out_name}"

    def test_with_cropping(self):
        """Test multi-batch processing with target cropping."""
        model = MockModel(mode="multi")
        loss_fn = PoissonLoss()
        device = torch.device("cpu")
        species_list = ["human", "mouse"]

        batch_dict = {
            "human": {
                "seq": torch.randint(0, 5, (2, 196608)),
                "target": torch.randn(2, 1000, 5313).abs() * 10,  # Needs cropping
                "mask": torch.ones(2, 1000, 5313),
            },
            "mouse": {
                "seq": torch.randint(0, 5, (2, 196608)),
                "target": torch.randn(2, 896, 5313).abs() * 10,
                "mask": torch.ones(2, 896, 5313),
            },
        }

        losses, outputs, targets, masks = process_multi_batch(batch_dict, model, loss_fn, device, species_list)

        for out_name, out in {"outputs": outputs, "losses": losses, "targets": targets, "masks": masks}.items():
            assert len(out.keys()) == len(batch_dict.keys()), f"{out_name} should have 2 species"
            for species in ["human", "mouse"]:
                assert species in out, f"{species} should be in {out_name}"
                if out_name != "losses":
                    assert out[species].shape[1] == 896, f"{species} target should be cropped to 896"
                    assert out[species].shape[2] == 5313, f"{species} target should have tracks channels"


class TestProcessMultiBatchAllHeads:
    """Test process_multi_batch_all_heads function (Mode 3)."""

    def test_basic_processing(self):
        """Test basic all-heads processing."""
        model = MockModel(mode="multi")
        loss_fn = MultiHeadConservationLoss(
            base_loss=PoissonLoss(),
            species_list=["human", "mouse", "rat"],
            weight_mode="adaptive",
        )
        device = torch.device("cpu")
        species_list = ["human", "mouse", "rat"]

        batch_dict = {
            "human": {
                "seq": torch.randint(0, 5, (2, 196608)),
                "target": torch.randn(2, 896, 5313).abs(),
                "mask": torch.ones(2, 896, 5313),
                "similarity_mouse": torch.tensor([85.0, 85.0]),
                "similarity_rat": torch.tensor([75.0, 75.0]),
            },
        }

        losses, outputs, targets, masks = process_multi_batch_all_heads(
            batch_dict, model, loss_fn, device, species_list
        )

        for out_name, out in {"outputs": outputs, "losses": losses, "targets": targets, "masks": masks}.items():
            assert len(out.keys()) == len(batch_dict.keys()), f"{out_name} should have 2 species"
            assert "human" in out, f"human should be in {out_name}"
            assert "mouse" not in out, f"mouse should not be in {out_name}"

    def test_multiple_input_species(self):
        """Test with multiple input species."""
        model = MockModel(mode="multi")
        loss_fn = MultiHeadConservationLoss(
            base_loss=PoissonLoss(),
            species_list=["human", "mouse"],
            weight_mode="adaptive",
        )
        device = torch.device("cpu")
        species_list = ["human", "mouse"]

        batch_dict = {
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

        losses, outputs, targets, masks = process_multi_batch_all_heads(
            batch_dict, model, loss_fn, device, species_list
        )

        for out_name, out in {"outputs": outputs, "losses": losses, "targets": targets, "masks": masks}.items():
            assert len(out.keys()) == len(batch_dict.keys()), f"{out_name} should have 2 species"
            for species in ["human", "mouse"]:
                assert species in out, f"{species} should be in {out_name}"
                if out_name != "losses":
                    assert out[species].shape[1] == 896, f"{species} target should be cropped to 896"
                    assert out[species].shape[2] == 5313, f"{species} target should have tracks channels"

    def test_without_similarity_scores(self):
        """Test that missing similarity scores raises error in loss function."""
        model = MockModel(mode="multi")
        loss_fn = MultiHeadConservationLoss(
            base_loss=PoissonLoss(),
            species_list=["human", "mouse"],
            weight_mode="adaptive",
        )
        device = torch.device("cpu")
        species_list = ["human", "mouse"]

        batch_dict = {
            "human": {
                "seq": torch.randint(0, 5, (2, 196608)),
                "target": torch.randn(2, 896, 5313).abs(),
                "mask": torch.ones(2, 896, 5313),
                # No similarity scores
            },
        }

        with pytest.raises(ValueError, match="No similarity score"):
            process_multi_batch_all_heads(batch_dict, model, loss_fn, device, species_list)

    def test_with_cropping(self):
        """Test all-heads processing with target cropping."""
        model = MockModel(mode="multi")
        loss_fn = MultiHeadConservationLoss(
            base_loss=PoissonLoss(),
            species_list=["human", "mouse"],
            weight_mode="adaptive",
        )
        device = torch.device("cpu")
        species_list = ["human", "mouse"]

        batch_dict = {
            "human": {
                "seq": torch.randint(0, 5, (2, 196608)),
                "target": torch.randn(2, 1000, 5313).abs(),  # Needs cropping
                "mask": torch.ones(2, 1000, 5313),
                "similarity_mouse": torch.tensor([85.0, 85.0]),
            },
        }

        losses, outputs, targets, masks = process_multi_batch_all_heads(
            batch_dict, model, loss_fn, device, species_list
        )

        for out_name, out in {"outputs": outputs, "losses": losses, "targets": targets, "masks": masks}.items():
            assert len(out.keys()) == len(batch_dict.keys()), f"{out_name} should have 2 species"
            for species in ["human"]:
                assert species in out, f"{species} should be in {out_name}"
                if out_name != "losses":
                    assert out[species].shape[1] == 896, f"{species} target should be cropped to 896"
                    assert out[species].shape[2] == 5313, f"{species} target should have tracks channels"

    def test_gradient_flow(self):
        """Test that gradients flow through all-heads processing."""
        model = MockModel(mode="multi")
        for param in model.parameters():
            param.requires_grad = True

        loss_fn = MultiHeadConservationLoss(
            base_loss=PoissonLoss(),
            species_list=["human", "mouse"],
            weight_mode="adaptive",
        )
        device = torch.device("cpu")
        species_list = ["human", "mouse"]

        batch_dict = {
            "human": {
                "seq": torch.randint(0, 5, (2, 196608)),
                "target": torch.randn(2, 896, 5313).abs(),
                "mask": torch.ones(2, 896, 5313),
                "similarity_mouse": torch.tensor([85.0, 85.0]),
            },
        }

        losses, _, _, _ = process_multi_batch_all_heads(batch_dict, model, loss_fn, device, species_list)
        losses["human"].backward()

        # Check that gradients flow to model
        has_grad = any(p.grad is not None for p in model.parameters() if p.requires_grad)
        assert has_grad, "Gradients should flow to model parameters"
