"""
test batch_utils.py functions.
"""

import pytest
import torch

from regrex.training.batch_utils import (
    center_crop_target,
    compute_masked_loss,
    process_multi_batch,
    process_multi_batch_cross_species,
    process_single_batch,
    select_valid_bins,
)
from regrex.utils.sequence_encoding import NUM_BASES, PADDING_INDEX


class MockModel(torch.nn.Module):
    """Mock model for testing batch processing."""

    def __init__(self, mode="single-species"):
        super().__init__()
        self.mode = mode
        self.dummy_param = torch.nn.Parameter(torch.randn(1))

    def forward(self, seq):
        B = seq.size(0)
        base = torch.rand(B, 896, 5313) * self.dummy_param.abs()
        out = torch.nn.functional.softplus(base) + 1e-6

        if self.mode == "single-species":
            return out

        # Multi-species: return dict
        return {
            "human": out,
            "mouse": out * 1.1,
            "rat": out * 0.9,
        }


@pytest.fixture
def device():
    """Torch device for testing."""
    return torch.device("cpu")


@pytest.fixture
def single_model():
    """Mock single-species model."""
    return MockModel(mode="single-species")


@pytest.fixture
def multi_model():
    """Mock multi-species model."""
    return MockModel(mode="multi-species")


@pytest.fixture
def poisson_loss():
    """Poisson loss function."""
    return torch.nn.PoissonNLLLoss(log_input=False, reduction="mean")


@pytest.fixture
def species_list():
    """List of species for multi-species testing."""
    return ["human", "mouse", "rat"]


def create_batch(target_length=896, batch_size=2, num_tracks=5313):
    """
    Create a single-species batch.

    Args:
        target_length: Length of target sequence
        batch_size: Batch size
        num_tracks: Number of output tracks

    Returns:
        Dictionary with seq, target, and mask
    """
    return {
        "seq": torch.randint(0, 5, (batch_size, 196608)),
        "target": torch.randn(batch_size, target_length, num_tracks).abs() * 10,
        "mask": torch.ones(batch_size, target_length, num_tracks),
    }


def create_multi_batch(species_configs, batch_size=2):
    """
    Create multi-species batch dictionary.

    Args:
        species_configs: Dict mapping species name to config dict with keys:
            - target_length: int (default 896)
            - similarity_targets: list of species names for similarity scores
        batch_size: Batch size

    Returns:
        Dictionary mapping species to batch dictionaries

    Example:
        create_multi_batch({
            "human": {"target_length": 1000, "similarity_targets": ["mouse"]},
            "mouse": {},
        })
    """
    batch_dict = {}

    for species, config in species_configs.items():
        target_length = config.get("target_length", 896)
        batch_dict[species] = create_batch(target_length, batch_size)

        # Add similarity scores if requested
        for target_species in config.get("similarity_targets", []):
            key = f"similarity_{target_species}"
            batch_dict[species][key] = torch.tensor([85.0] * batch_size)

    return batch_dict


def assert_valid_loss(loss):
    """Assert loss is scalar and finite."""
    assert loss.dim() == 0, "Loss should be scalar"
    assert torch.isfinite(loss), "Loss should be finite"


def assert_shapes_match(output, target, mask, expected_shape):
    """Assert all tensors have expected shape."""
    assert output.shape == expected_shape, f"Output shape {output.shape} incorrect"
    assert target.shape == expected_shape, f"Target shape {target.shape} incorrect"
    assert mask.shape == expected_shape, f"Mask shape {mask.shape} incorrect"


def assert_multi_output_structure(outputs, losses, targets, masks, expected_species):
    """
    Assert multi-species output dictionaries have correct structure.

    Args:
        outputs: Dictionary of output tensors by species
        losses: Dictionary of loss tensors by species
        targets: Dictionary of target tensors by species
        masks: Dictionary of mask tensors by species
        expected_species: List of species names that should be present
    """
    for name, dictionary in [("outputs", outputs), ("losses", losses), ("targets", targets), ("masks", masks)]:
        assert set(dictionary.keys()) == set(expected_species), (
            f"{name} should contain exactly {expected_species}, got {set(dictionary.keys())}"
        )

        # Check tensor shapes for non-loss outputs
        if name != "losses":
            for species, tensor in dictionary.items():
                assert tensor.shape[1] == 896, f"{species} {name} should have 896 positions, got {tensor.shape[1]}"
                assert tensor.shape[2] == 5313, f"{species} {name} should have 5313 tracks, got {tensor.shape[2]}"


def assert_gradients_flow(model):
    """Assert that at least some model parameters have gradients."""
    has_grad = any(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert has_grad, "Gradients should flow to model parameters"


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

    def test_single_bin_cropping(self):
        """Test center cropping to output_length=1 (reproduces bug fix)."""
        target = torch.randn(2, 2114, 41)
        mask = torch.ones_like(target)
        output_length = 1

        target_cropped, mask_cropped = center_crop_target(target, mask, output_length)

        # Should produce exactly 1 bin, not 0
        assert target_cropped.shape == (2, 1, 41), f"Expected (2, 1, 41), got {target_cropped.shape}"
        assert mask_cropped.shape == (2, 1, 41)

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

    def test_even_odd_lengths(self):
        """Test cropping with even and odd lengths."""
        # Even length target, even output
        target_even = torch.randn(1, 100, 1)
        mask_even = torch.ones_like(target_even)
        target_cropped, _ = center_crop_target(target_even, mask_even, output_length=10)
        assert target_cropped.shape == (1, 10, 1)

        # Odd length target, even output
        # 101 // 2 = 50, 10 // 2 = 5, so [50-5:50+5] = [45:55] = 10 elements
        target_odd = torch.randn(1, 101, 1)
        mask_odd = torch.ones_like(target_odd)
        target_cropped, _ = center_crop_target(target_odd, mask_odd, output_length=10)
        assert target_cropped.shape == (1, 10, 1)


class TestProcessSingleBatch:
    """Test process_single_batch function."""

    @pytest.mark.parametrize(
        "target_length,description",
        [
            (896, "no cropping"),
            (1000, "with cropping"),
        ],
    )
    def test_processing_various_lengths(self, single_model, poisson_loss, device, target_length, description):
        """Test batch processing with different target lengths."""
        batch = create_batch(target_length=target_length)

        loss, output, target, mask = process_single_batch(batch, single_model, poisson_loss, device)

        assert_valid_loss(loss)
        assert_shapes_match(output, target, mask, (2, 896, 5313))

    def test_gradient_flow(self, single_model, poisson_loss, device):
        """Test that gradients flow through processing."""
        for param in single_model.parameters():
            param.requires_grad = True

        batch = create_batch()
        loss, _, _, _ = process_single_batch(batch, single_model, poisson_loss, device)
        loss.backward()

        assert_gradients_flow(single_model)

    def test_adds_model_regularization_loss(self, single_model, poisson_loss, device):
        """Model-specific regularization is included in the returned loss."""
        regularization = single_model.dummy_param.new_tensor(0.25)
        single_model.regularization_loss = lambda: regularization
        batch = create_batch()

        loss, output, target, mask = process_single_batch(batch, single_model, poisson_loss, device)

        task_loss = compute_masked_loss(poisson_loss, output, target, mask)
        torch.testing.assert_close(loss, task_loss + regularization)

    def test_mask_as_boolean(self, single_model, poisson_loss, device):
        """Test that mask is converted to boolean."""
        batch = create_batch()

        loss, output, target, mask = process_single_batch(batch, single_model, poisson_loss, device)

        # Mask should be boolean after processing
        assert mask.dtype == torch.bool

    def test_batch_size_one(self, single_model, poisson_loss, device):
        """Test with batch size 1."""
        batch = create_batch(batch_size=1)

        loss, output, target, mask = process_single_batch(batch, single_model, poisson_loss, device)

        assert_valid_loss(loss)
        assert output.shape[0] == 1

    def test_partial_masking(self, single_model, poisson_loss, device):
        """Test with partial masking inside the target window.

        MockModel: 196,608 bp input, 896×128=114,688 bp target centred at index
        40,960 of the sequence.  Padding outside [40960, 155648) must NOT mask
        target bins (correct Enformer-like behaviour); padding inside MUST.
        """
        batch = create_batch()
        # seq length 196608 → target window [40960, 155648)
        # Set a range well inside the target window to -1 so bins get masked.
        # bin_size defaults to 128 → ~78 bins are affected.
        target_win_start = 40960
        batch["seq"][:, target_win_start + 1000 : target_win_start + 11000] = PADDING_INDEX

        loss, output, target, mask = process_single_batch(batch, single_model, poisson_loss, device)

        assert_valid_loss(loss)
        # Some bins inside the target window must be masked
        assert not torch.all(mask)
        assert torch.any(mask)  # Not everything masked


class TestProcessMultiBatch:
    """Test process_multi_batch function."""

    def test_basic_processing(self, multi_model, poisson_loss, device, species_list):
        """Test basic multi-species batch processing."""
        batch_dict = create_multi_batch(
            {
                "human": {},
                "mouse": {},
            }
        )

        losses, outputs, targets, masks = process_multi_batch(
            batch_dict, multi_model, poisson_loss, device, species_list
        )

        assert_multi_output_structure(outputs, losses, targets, masks, expected_species=["human", "mouse"])

    def test_missing_species(self, multi_model, poisson_loss, device, species_list):
        """Test processing when some species are missing from batch."""
        batch_dict = create_multi_batch(
            {
                "human": {},
                # mouse and rat missing
            }
        )

        losses, outputs, targets, masks = process_multi_batch(
            batch_dict, multi_model, poisson_loss, device, species_list
        )

        assert_multi_output_structure(outputs, losses, targets, masks, expected_species=["human"])

    def test_with_cropping(self, multi_model, poisson_loss, device, species_list):
        """Test multi-batch processing with target cropping."""
        batch_dict = create_multi_batch(
            {
                "human": {"target_length": 1000},
                "mouse": {},
            }
        )

        losses, outputs, targets, masks = process_multi_batch(
            batch_dict, multi_model, poisson_loss, device, species_list
        )

        assert_multi_output_structure(outputs, losses, targets, masks, expected_species=["human", "mouse"])

    def test_all_species(self, multi_model, poisson_loss, device, species_list):
        """Test with all species present."""
        batch_dict = create_multi_batch(
            {
                "human": {},
                "mouse": {},
                "rat": {},
            }
        )

        losses, outputs, targets, masks = process_multi_batch(
            batch_dict, multi_model, poisson_loss, device, species_list
        )

        assert_multi_output_structure(outputs, losses, targets, masks, expected_species=["human", "mouse", "rat"])

    def test_gradient_flow(self, multi_model, poisson_loss, device, species_list):
        """Test that gradients flow through multi-species processing."""
        for param in multi_model.parameters():
            param.requires_grad = True

        batch_dict = create_multi_batch(
            {
                "human": {},
                "mouse": {},
            }
        )

        losses, _, _, _ = process_multi_batch(batch_dict, multi_model, poisson_loss, device, species_list)

        # Backward on one species loss
        losses["human"].backward()

        assert_gradients_flow(multi_model)

    def test_masks_converted_to_boolean(self, multi_model, poisson_loss, device, species_list):
        """Test that masks are converted to boolean."""
        batch_dict = create_multi_batch(
            {
                "human": {},
                "mouse": {},
            }
        )

        _, _, _, masks = process_multi_batch(batch_dict, multi_model, poisson_loss, device, species_list)

        for species, mask in masks.items():
            assert mask.dtype == torch.bool, f"Mask for {species} should be boolean"

    def test_individual_losses_computed(self, multi_model, poisson_loss, device, species_list):
        """Test that individual losses are computed for each species."""
        batch_dict = create_multi_batch(
            {
                "human": {},
                "mouse": {},
            }
        )

        losses, _, _, _ = process_multi_batch(batch_dict, multi_model, poisson_loss, device, species_list)

        # Each loss should be independent
        assert "human" in losses
        assert "mouse" in losses
        assert_valid_loss(losses["human"])
        assert_valid_loss(losses["mouse"])

        # Losses should be different (high probability)
        assert not torch.allclose(losses["human"], losses["mouse"])


class TestProcessMultiBatchCrossSpecies:
    """Test process_multi_batch_cross_species stub."""

    def test_not_implemented(self):
        # placeholder while cross-species processing is not implemented
        """Test that cross-species processing raises NotImplementedError."""
        with pytest.raises(NotImplementedError, match="Mode 4 requires data loader modifications"):
            process_multi_batch_cross_species()


class TestIntegration:
    """Test integration scenarios."""

    def test_single_batch_pipeline(self, single_model, poisson_loss, device):
        """Test complete single-species pipeline."""
        # Create batch
        batch = create_batch()

        # Process
        loss, output, target, mask = process_single_batch(batch, single_model, poisson_loss, device)

        # Verify all outputs
        assert_valid_loss(loss)
        assert output.shape == (2, 896, 5313)
        assert target.shape == (2, 896, 5313)
        assert mask.shape == (2, 896, 5313)
        assert mask.dtype == torch.bool

    def test_multi_batch_pipeline(self, multi_model, poisson_loss, device, species_list):
        """Test complete multi-species pipeline."""
        # Create batch with all species
        batch_dict = create_multi_batch(
            {
                "human": {},
                "mouse": {},
                "rat": {},
            }
        )

        # Process
        losses, outputs, targets, masks = process_multi_batch(
            batch_dict, multi_model, poisson_loss, device, species_list
        )

        # Verify all outputs
        for species in ["human", "mouse", "rat"]:
            assert species in losses
            assert species in outputs
            assert species in targets
            assert species in masks

            assert_valid_loss(losses[species])
            assert outputs[species].shape == (2, 896, 5313)
            assert targets[species].shape == (2, 896, 5313)
            assert masks[species].shape == (2, 896, 5313)
            assert masks[species].dtype == torch.bool


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_large_target_crop(self, single_model, poisson_loss, device):
        """Test with very large target that needs significant cropping."""
        batch = create_batch(target_length=1536)  # Full 196608 bp input at 128 bp/bin.

        loss, output, target, mask = process_single_batch(batch, single_model, poisson_loss, device)

        assert_valid_loss(loss)
        assert target.shape == (2, 896, 5313)

    def test_fully_masked_batch(self, single_model, poisson_loss, device):
        """Test behavior when all positions are masked."""
        batch = create_batch()
        # Set all sequence positions to -1 (padding)
        batch["seq"][:, :] = -1

        # When all positions are masked, indexing with boolean mask gives empty tensor
        # PoissonNLLLoss with empty tensor returns NaN with reduction='mean'
        loss, output, target, mask = process_single_batch(batch, single_model, poisson_loss, device)

        # With all zeros mask and empty tensors, loss will be NaN
        # This is expected behavior - in practice we'd skip such batches
        assert torch.isnan(loss), "Expected NaN loss for fully masked batch"

    def test_mixed_target_lengths(self, multi_model, poisson_loss, device, species_list):
        """Test multi-species with different target lengths."""
        batch_dict = create_multi_batch(
            {
                "human": {"target_length": 1000},
                "mouse": {"target_length": 896},
                "rat": {"target_length": 1200},
            }
        )

        losses, outputs, targets, masks = process_multi_batch(
            batch_dict, multi_model, poisson_loss, device, species_list
        )

        # All should be cropped to 896
        for species in ["human", "mouse", "rat"]:
            assert targets[species].shape[1] == 896

    def test_non_blocking_transfer(self, single_model, poisson_loss, device):
        """Test that non_blocking=True works correctly."""
        batch = create_batch()

        # Should work even with non_blocking (though on CPU it doesn't matter)
        loss, _, _, _ = process_single_batch(batch, single_model, poisson_loss, device)
        assert_valid_loss(loss)


class MockHeadAdapterWrapper(torch.nn.Module):
    """
    Mock HeadAdapterWrapper for testing process_finetune_batch.
    Mimics the dual-mode forward signature (returns loss when target provided).
    """

    def __init__(self, num_tracks=3):
        super().__init__()
        self.num_tracks = num_tracks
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
        base = torch.rand(B, 896, self.num_tracks) * self.dummy_param.abs()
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


class TestProcessFinetuneBatch:
    """Test suite for process_finetune_batch function."""

    @pytest.fixture
    def finetune_model(self):
        """Mock HeadAdapterWrapper model."""
        return MockHeadAdapterWrapper(num_tracks=3)

    @pytest.fixture
    def finetune_loss(self):
        """Loss function for finetuning."""
        return torch.nn.PoissonNLLLoss(log_input=False, reduction="mean")

    @pytest.fixture
    def finetune_batch(self):
        """Batch for finetuning testing."""
        B = 2
        return {
            "seq": torch.randint(0, 5, (B, 196608)),
            "target": torch.randn(B, 896, 3).abs() * 10,
        }

    def test_process_finetune_batch_basic(self, finetune_model, finetune_loss, finetune_batch, device):
        """Test basic process_finetune_batch functionality."""
        from regrex.training.batch_utils import process_finetune_batch

        loss, output, target, mask = process_finetune_batch(finetune_batch, finetune_model, finetune_loss, device)

        # Check loss
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)

        # Check output shape
        assert output.shape == (2, 896, 3)
        assert torch.all(output >= 0)  # Should be non-negative

        # Check target shape (should be center-cropped to match output)
        assert target.shape == (2, 896, 3)

        # Check mask shape and dtype
        assert mask.shape == (2, 896, 3)
        assert mask.dtype == torch.float32

    @pytest.mark.parametrize("padding_reaches_target", [False, True])
    def test_process_finetune_batch_with_padding(self, finetune_model, finetune_loss, device, padding_reaches_target):
        """Test process_finetune_batch with sequence padding."""
        from regrex.training.batch_utils import process_finetune_batch

        # Create batch with padding (-1 values)
        B = 2
        batch = {
            "seq": torch.randint(0, 5, (B, 196608)),
            "target": torch.randn(B, 896, 3).abs() * 10,
        }
        # The right crop margin is 40960 bp; only padding beyond it reaches targets.
        right_pad = 40960 + 1000 if padding_reaches_target else 1000
        batch["seq"][:, -right_pad:] = PADDING_INDEX

        loss, output, target, mask = process_finetune_batch(batch, finetune_model, finetune_loss, device)

        # Check that mask reflects padding
        # Last bins should have lower mask values
        assert bool(torch.any(mask < 1.0)) == padding_reaches_target

        # Check that valid positions have mask=1
        # First bins should be fully unmasked
        assert torch.all(mask[:, :800, :] == 1.0), "Expected early bins to be fully unmasked"

    def test_process_finetune_batch_one_hot_conversion(self, finetune_model, finetune_loss, finetune_batch, device):
        """Test that integer sequences are properly converted to one-hot."""
        from regrex.training.batch_utils import process_finetune_batch

        # Ensure we have valid integer-encoded sequences
        finetune_batch["seq"] = torch.randint(0, NUM_BASES, (2, 196608))

        loss, output, target, mask = process_finetune_batch(finetune_batch, finetune_model, finetune_loss, device)

        # Should execute without errors
        assert_valid_loss(loss)
        assert output.shape == (2, 896, 3)

    def test_process_finetune_batch_large_target(self, finetune_model, finetune_loss, device):
        """Test process_finetune_batch with target larger than output."""
        from regrex.training.batch_utils import process_finetune_batch

        B = 2
        batch = {
            "seq": torch.randint(0, 5, (B, 196608)),
            "target": torch.randn(B, 1536, 3).abs() * 10,  # Full input bin grid.
        }

        loss, output, target, mask = process_finetune_batch(batch, finetune_model, finetune_loss, device)

        # Target should be center-cropped to match output
        assert target.shape == (2, 896, 3)
        assert output.shape == (2, 896, 3)
        assert_valid_loss(loss)

    def test_process_finetune_batch_values_above_4(self, finetune_model, finetune_loss, device):
        """Test handling of sequence values > 4 (should be replaced with -1)."""
        from regrex.training.batch_utils import process_finetune_batch

        B = 2
        batch = {
            "seq": torch.randint(0, 10, (B, 196608)),  # Values 0-9, some > 4
            "target": torch.randn(B, 896, 3).abs() * 10,
        }

        # Should not raise an error, values > 4 should be treated as padding
        loss, output, target, mask = process_finetune_batch(batch, finetune_model, finetune_loss, device)

        assert_valid_loss(loss)
        # Mask should reflect that some positions were replaced
        assert torch.any(mask < 1.0), "Expected some masked positions for values > 4"

    def test_process_finetune_batch_all_valid_seq(self, finetune_model, finetune_loss, device):
        """Test with all valid sequence positions (no padding)."""
        from regrex.training.batch_utils import process_finetune_batch

        B = 2
        batch = {
            "seq": torch.randint(0, NUM_BASES, (B, 196608)),  # All valid nucleotides
            "target": torch.randn(B, 896, 3).abs() * 10,
        }

        loss, output, target, mask = process_finetune_batch(batch, finetune_model, finetune_loss, device)

        # All positions should be unmasked
        assert torch.all(mask == 1.0), "Expected all positions to be unmasked"
        assert_valid_loss(loss)

    def test_process_finetune_batch_different_num_tracks(self, finetune_loss, device):
        """Test process_finetune_batch with different number of output tracks."""
        from regrex.training.batch_utils import process_finetune_batch

        # Create model with 5 tracks instead of 3
        model = MockHeadAdapterWrapper(num_tracks=5)

        B = 2
        batch = {
            "seq": torch.randint(0, NUM_BASES, (B, 196608)),
            "target": torch.randn(B, 896, 5).abs() * 10,
        }

        loss, output, target, mask = process_finetune_batch(batch, model, finetune_loss, device)

        assert output.shape == (2, 896, 5)
        assert target.shape == (2, 896, 5)
        assert mask.shape == (2, 896, 5)
        assert_valid_loss(loss)


class TestCreateBinMask:
    """Test create_bin_mask_from_sequence function, especially the reshape optimization."""

    def test_exact_division_uses_reshape(self):
        """Test that exact division (L % n_bins == 0) uses efficient reshape."""
        from regrex.training.batch_utils import create_bin_mask_from_sequence

        # 262144 / 8192 = 32 (exact division)
        seq = torch.randint(0, NUM_BASES, (2, 262144))
        n_bins = 8192
        n_channels = 41
        bin_size = 32

        mask = create_bin_mask_from_sequence(seq, n_bins, n_channels, bin_size)

        assert mask.shape == (2, 8192, 41)
        assert mask.dtype == torch.float32
        # All positions should be valid (no padding)
        assert torch.all(mask == 1.0)

    def test_exact_division_with_padding(self):
        """Test reshape path with actual padding (-1 values)."""
        from regrex.training.batch_utils import create_bin_mask_from_sequence

        # Create sequence with padding at the end
        seq = torch.randint(0, NUM_BASES, (2, 1024))
        seq[:, 512:] = -1  # Second half is padding

        n_bins = 32  # 1024 / 32 = 32 (exact)
        n_channels = 10
        bin_size = 32

        mask = create_bin_mask_from_sequence(seq, n_bins, n_channels, bin_size)

        assert mask.shape == (2, 32, 10)
        # First 16 bins should be valid (512 bp / 32 = 16 bins)
        assert torch.all(mask[:, :16, :] == 1.0)
        # Last 16 bins should be invalid (all padding)
        assert torch.all(mask[:, 16:, :] == 0.0)

    def test_non_exact_division_uses_adaptive_pooling(self):
        """Test that non-exact division falls back to adaptive pooling."""
        from regrex.training.batch_utils import create_bin_mask_from_sequence

        # 196608 / 896 = 219.5 (non-exact)
        seq = torch.randint(0, NUM_BASES, (2, 196608))
        n_bins = 896
        n_channels = 100
        bin_size = 128

        mask = create_bin_mask_from_sequence(seq, n_bins, n_channels, bin_size)

        assert mask.shape == (2, 896, 100)
        assert mask.dtype == torch.float32
        # All positions should be valid (no padding)
        assert torch.all(mask == 1.0)

    def test_reshape_and_adaptive_pooling_equivalent(self):
        """Test that reshape and adaptive pooling produce same results for exact division."""
        import torch.nn.functional as F

        from regrex.training.batch_utils import create_bin_mask_from_sequence

        # Create test sequence
        seq = torch.randint(0, NUM_BASES, (3, 2048))
        seq[:, 1024:] = -1  # Half padding

        n_bins = 64  # 2048 / 64 = 32 (exact)
        n_channels = 5

        # Get result using the optimized function (will use reshape)
        mask_reshape = create_bin_mask_from_sequence(seq, n_bins, n_channels, bin_size=32)

        # Manually compute using adaptive pooling for comparison
        seq_mask = (seq != -1).float()
        seq_mask_pooled = F.adaptive_avg_pool1d(seq_mask.unsqueeze(1), n_bins)
        mask_adaptive = (seq_mask_pooled.squeeze(1) > 0.99).float()
        mask_adaptive = mask_adaptive.unsqueeze(-1).expand(3, n_bins, n_channels)

        # Results should be identical
        assert torch.allclose(mask_reshape, mask_adaptive)

    def test_large_pooling_ratio(self):
        """Test very large pooling ratios that could cause CUDA errors with adaptive pooling."""
        from regrex.training.batch_utils import create_bin_mask_from_sequence

        # 262144 / 8192 = 32x reduction
        seq = torch.randint(0, NUM_BASES, (4, 262144))
        n_bins = 8192
        n_channels = 50
        bin_size = 32

        # Should not raise CUDA error
        mask = create_bin_mask_from_sequence(seq, n_bins, n_channels, bin_size)

        assert mask.shape == (4, 8192, 50)
        assert torch.all(mask == 1.0)

    def test_partial_bin_masking(self):
        """Test that bins with partial padding are masked conservatively."""
        from regrex.training.batch_utils import create_bin_mask_from_sequence

        # Create sequence where padding doesn't align with bin boundaries
        seq = torch.randint(0, NUM_BASES, (1, 1024))
        # Set position 500 onwards to padding (doesn't align with 32bp bins)
        seq[:, 500:] = -1

        n_bins = 32  # 1024 / 32 = 32
        n_channels = 3
        bin_size = 32

        mask = create_bin_mask_from_sequence(seq, n_bins, n_channels, bin_size)

        # Bins 0-15 (0-511 bp) should mostly be valid
        # Bin 15 (480-511 bp) contains some padding, so might be masked
        # Bins 16+ (512+ bp) should definitely be masked
        assert torch.all(mask[:, :15, :] == 1.0), "Early bins should be valid"
        assert torch.all(mask[:, 17:, :] == 0.0), "Later bins should be masked"

    def test_base_pair_resolution(self):
        """Test base-pair resolution models (bin_size=1, L==n_bins)."""
        from regrex.training.batch_utils import create_bin_mask_from_sequence

        seq = torch.randint(0, NUM_BASES, (2, 1000))
        seq[:, 800:] = -1  # Last 200 bp are padding

        n_bins = 1000
        n_channels = 10
        bin_size = 1

        mask = create_bin_mask_from_sequence(seq, n_bins, n_channels, bin_size)

        assert mask.shape == (2, 1000, 10)
        assert torch.all(mask[:, :800, :] == 1.0)
        assert torch.all(mask[:, 800:, :] == 0.0)

    def test_cuda_compatibility(self):
        """Test that masking works on CUDA if available."""
        from regrex.training.batch_utils import create_bin_mask_from_sequence

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        seq = torch.randint(0, NUM_BASES, (2, 262144)).cuda()
        n_bins = 8192
        n_channels = 41
        bin_size = 32

        mask = create_bin_mask_from_sequence(seq, n_bins, n_channels, bin_size)

        assert mask.device.type == "cuda"
        assert mask.shape == (2, 8192, 41)


class TestBinMaskFromContentMask:
    """bin_mask_from_content_mask: geometry-aware bp→bin reduction over a content mask."""

    def test_multibin_exact_matches_legacy_formula(self):
        """Multi-bin, exact division: identical to the pre-PR sentinel reshape rule."""
        from regrex.training.batch_utils import bin_mask_from_content_mask
        from regrex.utils.sequence_encoding import PADDING_INDEX

        seq = torch.randint(0, 4, (2, 1024))
        seq[:, 500:] = PADDING_INDEX  # padding misaligned with 32bp bins
        n_bins, n_channels, bin_width = 32, 3, 32

        legacy = (seq != PADDING_INDEX).float().view(2, n_bins, bin_width).mean(dim=2)
        legacy = (legacy > 0.99).float().unsqueeze(-1).expand(2, n_bins, n_channels)

        new = bin_mask_from_content_mask(seq != PADDING_INDEX, n_bins, n_channels, bin_size=bin_width)
        torch.testing.assert_close(new, legacy)

    def test_multibin_non_exact_matches_legacy_formula(self):
        """Multi-bin, non-exact division (genomic path): identical to the pre-PR pooling rule."""
        import torch.nn.functional as F

        from regrex.training.batch_utils import bin_mask_from_content_mask
        from regrex.utils.sequence_encoding import PADDING_INDEX

        seq = torch.randint(0, 4, (2, 4000))
        seq[:, 3000:] = PADDING_INDEX
        n_bins, n_channels = 30, 4  # 4000 % 30 != 0 → adaptive pooling path

        seq_mask = (seq != PADDING_INDEX).float()
        legacy = F.adaptive_avg_pool1d(seq_mask.unsqueeze(1), n_bins).squeeze(1)
        legacy = (legacy > 0.99).float().unsqueeze(-1).expand(2, n_bins, n_channels)

        new = bin_mask_from_content_mask(seq != PADDING_INDEX, n_bins, n_channels, bin_size=128)
        torch.testing.assert_close(new, legacy)

    def test_gap_single_bin_keeps_short_padded_construct(self):
        """Single-bin/GAP: a mostly-padded construct is kept (any-content), not dropped.

        The naive ``>0.99`` multi-bin rule would drop it — this is the classification trap.
        """
        from regrex.training.batch_utils import bin_mask_from_content_mask

        content_mask = torch.zeros(1, 16, dtype=torch.bool)
        content_mask[:, :4] = True  # only 4/16 positions are real content

        mask = bin_mask_from_content_mask(content_mask, n_bins=1, n_channels=3, bin_size=1)
        torch.testing.assert_close(mask, torch.ones(1, 1, 3))

        # The conservative fraction rule would have dropped the single bin.
        assert content_mask.float().mean() <= 0.99

    def test_gap_single_bin_fully_padded_is_dropped(self):
        """Single-bin/GAP with no content at all is still masked out (nothing to supervise)."""
        from regrex.training.batch_utils import bin_mask_from_content_mask

        content_mask = torch.zeros(2, 16, dtype=torch.bool)  # no real content
        mask = bin_mask_from_content_mask(content_mask, n_bins=1, n_channels=3, bin_size=1)
        torch.testing.assert_close(mask, torch.zeros(2, 1, 3))

    def test_cuda_non_exact_division(self):
        """CPU-computed workaround for the adaptive_avg_pool1d GPU kernel bug is preserved."""
        from regrex.training.batch_utils import bin_mask_from_content_mask

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        content_mask = torch.ones(2, 4000, dtype=torch.bool).cuda()  # 4000 % 30 != 0
        mask = bin_mask_from_content_mask(content_mask, n_bins=30, n_channels=5, bin_size=128)

        assert mask.device.type == "cuda"
        assert mask.shape == (2, 30, 5)


class TestSelectValidBins:
    """select_valid_bins preserves the track axis for profile losses."""

    def test_preserves_track_axis(self):
        output = torch.randn(2, 3, 5)  # [B, L, C]
        target = torch.randn(2, 3, 5)
        mask = torch.ones(2, 3, 5, dtype=torch.bool)
        mask[0, 1, :] = False  # drop one whole bin
        out_v, tgt_v = select_valid_bins(output, target, mask)
        assert out_v.shape == (5, 5)  # 6 bins - 1 dropped = 5, C kept
        assert tgt_v.shape == (5, 5)

    def test_elementwise_loss_matches_flattened(self):
        """For element-wise losses, bin-selection == old flatten (uniform mask)."""
        torch.manual_seed(0)
        output = torch.rand(4, 1, 8) + 0.1
        target = torch.rand(4, 1, 8) + 0.1
        mask = torch.ones(4, 1, 8, dtype=torch.bool)
        loss_fn = torch.nn.PoissonNLLLoss(log_input=False, full=False, reduction="mean")
        out_v, tgt_v = select_valid_bins(output, target, mask)
        new = loss_fn(out_v, tgt_v)
        old = loss_fn(output[mask], target[mask])  # legacy flattened form
        torch.testing.assert_close(new, old)

    def test_cosine_loss_sees_celltype_axis(self):
        """CosineMSELogLoss on selected bins == manual call on [N, C]; not degenerate."""
        from regrex.losses import CosineMSELogLoss

        torch.manual_seed(1)
        output = torch.rand(4, 1, 6) + 0.1
        target = torch.rand(4, 1, 6) + 0.1
        mask = torch.ones(4, 1, 6, dtype=torch.bool)
        loss_fn = CosineMSELogLoss()

        out_v, tgt_v = select_valid_bins(output, target, mask)  # [4, 6]
        via_helper = loss_fn(out_v, tgt_v)
        manual = loss_fn(output.squeeze(1), target.squeeze(1))  # [4, 6]
        torch.testing.assert_close(via_helper, manual)

        # Flattening (the old path) collapses C -> a different, degenerate value.
        flattened = loss_fn(output[mask], target[mask])  # 1-D, single cosine
        assert not torch.allclose(via_helper, flattened)


class TestProcessSingleBatchCosineLoss:
    """process_single_batch wires CosineMSELogLoss with the track axis intact."""

    def test_cosine_loss_runs_and_is_finite(self, single_model, device):
        from regrex.losses import CosineMSELogLoss

        batch = create_batch(target_length=896, batch_size=4)
        loss, output, target, mask = process_single_batch(batch, single_model, CosineMSELogLoss(), device)
        assert torch.isfinite(loss)
        assert loss.requires_grad


class TestResolveContentMask:
    """resolve_content_mask prefers an explicit mask and warns once on the fallback."""

    def _reset_warning_flag(self):
        import regrex.training.batch_utils as bu

        bu._CONTENT_MASK_FALLBACK_WARNED = False

    def test_prefers_explicit_content_mask(self):
        from regrex.training.batch_utils import resolve_content_mask

        seq = torch.randint(0, 5, (2, 8))
        explicit = torch.zeros(2, 8, dtype=torch.bool)
        explicit[:, 2:6] = True
        out = resolve_content_mask({"seq": seq, "content_mask": explicit}, seq)
        assert out.dtype == torch.bool
        assert torch.equal(out, explicit)

    def test_fallback_equals_legacy_seq_neq_pad(self):
        from regrex.training.batch_utils import resolve_content_mask

        self._reset_warning_flag()
        seq = torch.randint(0, 4, (2, 8))
        seq[:, :2] = -1  # padding
        out = resolve_content_mask({"seq": seq}, seq)
        assert torch.equal(out, seq != -1)

    def test_fallback_warns_exactly_once(self, caplog):
        from regrex.training.batch_utils import resolve_content_mask

        self._reset_warning_flag()
        seq = torch.randint(0, 4, (2, 8))
        with caplog.at_level("WARNING"):
            resolve_content_mask({"seq": seq}, seq)
            resolve_content_mask({"seq": seq}, seq)  # second call must not re-warn
        warnings = [r for r in caplog.records if "content_mask" in r.message]
        assert len(warnings) == 1
        assert "ONLY for pad-token" in caplog.text or "pad-token" in caplog.text

    def test_explicit_mask_never_warns(self, caplog):
        from regrex.training.batch_utils import resolve_content_mask

        self._reset_warning_flag()
        seq = torch.randint(0, 5, (2, 8))
        cm = torch.ones(2, 8, dtype=torch.bool)
        with caplog.at_level("WARNING"):
            resolve_content_mask({"seq": seq, "content_mask": cm}, seq)
        assert not [r for r in caplog.records if "content_mask" in r.message]


class _TinyMaskedGAPModel(torch.nn.Module):
    """Single-bin GAP classifier that excludes fill via masked_mean, like DilatedCNN.

    Consumes ``content_mask``: when given, the mean pools over real positions only;
    when ``None`` it is the plain (diluted) mean.
    """

    consumes_content_mask = True

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.bin_size = 1
        self.output_bins = 1
        torch.manual_seed(0)
        self.linear = torch.nn.Linear(4, num_classes)

    def forward(self, seq, content_mask=None):
        from regrex.models.pooling import masked_mean
        from regrex.utils.sequence_encoding import indices_to_onehot

        onehot = indices_to_onehot(seq).float()  # (B, L, 4)
        if content_mask is not None:
            pooled = masked_mean(onehot, content_mask.unsqueeze(-1), dim=1)  # (B, 4)
        else:
            pooled = onehot.mean(dim=1)  # (B, 4)
        return self.linear(pooled).unsqueeze(1)  # (B, 1, C)


class _SpyGAPModel(torch.nn.Module):
    """GAP classifier recording whether the processor forwarded a ``content_mask``."""

    def __init__(self, consumes: bool, num_classes: int = 3):
        super().__init__()
        self.bin_size = 1
        self.output_bins = 1
        self._consumes = consumes
        self.received_mask = "UNSET"
        torch.manual_seed(0)
        self.linear = torch.nn.Linear(4, num_classes)

    @property
    def consumes_content_mask(self) -> bool:
        return self._consumes

    def forward(self, seq, content_mask="UNSET"):
        self.received_mask = content_mask
        from regrex.utils.sequence_encoding import indices_to_onehot

        pooled = indices_to_onehot(seq).float().mean(dim=1)  # (B, 4)
        return self.linear(pooled).unsqueeze(1)  # (B, 1, C)


def _classification_batch(sequences, labels):
    """Build a classification batch (seq, target, content_mask) from raw sequences."""
    from regrex.data.labeled_sequence_data import LabeledSequenceData
    from regrex.data.sequence_classification import SequenceClassificationDataset

    data = LabeledSequenceData(
        sequences=sequences,
        labels=labels,
        class_names=["a", "b", "c"],
        input_length=16,
    )
    ds = SequenceClassificationDataset(data)
    items = [ds[i] for i in range(len(ds))]
    return {
        "seq": torch.stack([it["seq"] for it in items]),
        "target": torch.stack([it["target"] for it in items]),
        "content_mask": torch.stack([it["content_mask"] for it in items]),
    }


class TestContentMaskConsumedByGAP:
    """A masked-GAP model de-dilutes padded inputs when the content_mask is carried."""

    def test_padded_batch_changes_with_content_mask(self, device):
        """Padded (N-filled) classification: carrying content_mask MUST change the GAP output.

        Without an explicit mask the processor infers ``seq != -1``, which cannot tell an
        N pad from a real N base, so pooling stays diluted; the explicit content_mask
        excludes the N fill and de-dilutes the logits.
        """
        batch = _classification_batch(["ACGT", "AACCGGTT", "AC"], [0, 1, 2])  # all shorter than 16 → padded
        batch_with = {"seq": batch["seq"], "target": batch["target"], "content_mask": batch["content_mask"]}
        batch_without = {"seq": batch["seq"].clone(), "target": batch["target"].clone()}

        model = _TinyMaskedGAPModel(num_classes=3)
        loss_fn = torch.nn.MSELoss()

        _, out_with, _, _ = process_single_batch(batch_with, model, loss_fn, device)
        _, out_without, _, _ = process_single_batch(batch_without, model, loss_fn, device)

        assert not torch.allclose(out_with, out_without), "Padded GAP output must change once fill is masked"

    def test_unpadded_batch_identical_with_and_without_content_mask(self, device):
        """Full-length inputs (no fill) → all-content mask, so the step is unchanged."""
        batch = _classification_batch(["ACGTACGTACGTACGT", "AACCGGTTAACCGGTT", "TTTTGGGGCCCCAAAA"], [0, 1, 2])
        assert batch["content_mask"].all(), "Full-length sequences should have an all-content mask"
        batch_with = {"seq": batch["seq"], "target": batch["target"], "content_mask": batch["content_mask"]}
        batch_without = {"seq": batch["seq"].clone(), "target": batch["target"].clone()}

        model = _TinyMaskedGAPModel(num_classes=3)
        loss_fn = torch.nn.MSELoss()

        loss_with, out_with, _, _ = process_single_batch(batch_with, model, loss_fn, device)
        loss_without, out_without, _, _ = process_single_batch(batch_without, model, loss_fn, device)

        torch.testing.assert_close(loss_with, loss_without)
        torch.testing.assert_close(out_with, out_without)

    def test_mask_forwarded_only_to_consuming_models(self, device):
        """The processor passes content_mask to consuming models and only ``seq`` to others."""
        batch = _classification_batch(["ACGT", "AACCGGTT", "AC"], [0, 1, 2])
        loss_fn = torch.nn.MSELoss()

        consuming = _SpyGAPModel(consumes=True)
        process_single_batch(dict(batch), consuming, loss_fn, device)
        assert isinstance(consuming.received_mask, torch.Tensor)
        assert consuming.received_mask.shape == batch["seq"].shape

        non_consuming = _SpyGAPModel(consumes=False)
        process_single_batch(dict(batch), non_consuming, loss_fn, device)
        assert non_consuming.received_mask == "UNSET", "Non-consuming model must receive only seq"

    def test_padded_classification_sample_survives_loss(self, device):
        """N-padded GAP classification: every short/padded sample stays in the loss.

        The explicit content_mask marks N fill as non-content, so a short construct has
        content fraction < 0.99. The geometry-aware single-bin rule keeps it (any-content);
        the conservative >0.99 rule would have dropped the whole sample from the loss.
        """
        from regrex.training.batch_utils import _MULTI_BIN_CONTENT_THRESHOLD

        batch = _classification_batch(["ACGT", "AACCGGTT", "AC"], [0, 1, 2])  # all shorter than 16
        model = _TinyMaskedGAPModel(num_classes=3)
        loss_fn = torch.nn.MSELoss()

        loss, output, target, mask = process_single_batch(dict(batch), model, loss_fn, device)

        assert mask.shape == (3, 1, 3)
        assert mask.all(), "Every padded sample's single bin must be kept by the any-content rule"
        assert torch.isfinite(loss) and loss.requires_grad

        # The conservative multi-bin rule, applied to the same content mask, would drop them.
        content_fraction = batch["content_mask"].float().mean(dim=1)  # (B,)
        assert (content_fraction <= _MULTI_BIN_CONTENT_THRESHOLD).all()


class _TinyMultiBinModel(torch.nn.Module):
    """Deterministic multi-bin model whose bin mask is derived from ``seq`` padding."""

    def __init__(self, n_bins: int, n_channels: int, bin_width: int):
        super().__init__()
        self.output_bins = n_bins
        self.bin_size = bin_width
        self._n_bins = n_bins
        self._n_channels = n_channels
        self.dummy_param = torch.nn.Parameter(torch.ones(1))

    def forward(self, seq):
        B = seq.size(0)
        return torch.rand(B, self._n_bins, self._n_channels).abs() * self.dummy_param.abs() + 0.1


class TestGenomicMultiBinBehaviorNeutral:
    """The sentinel-padded genomic multi-bin path is unchanged: mask == pre-PR sequence rule."""

    def test_multibin_step_mask_matches_legacy(self, device):
        from regrex.utils.sequence_encoding import PADDING_INDEX

        torch.manual_seed(0)
        L, n_bins, n_channels, bin_width = 32, 8, 2, 4  # 32 / 8 = 4 (exact division)
        seq = torch.randint(0, 4, (2, L))
        seq[:, 20:] = PADDING_INDEX  # padded tail
        batch = {"seq": seq, "target": torch.rand(2, n_bins, n_channels).abs() + 0.1}

        model = _TinyMultiBinModel(n_bins=n_bins, n_channels=n_channels, bin_width=bin_width)
        loss_fn = torch.nn.PoissonNLLLoss(log_input=False, reduction="mean")

        loss, _, _, mask = process_single_batch(batch, model, loss_fn, device)

        legacy = (seq != PADDING_INDEX).float().view(2, n_bins, bin_width).mean(dim=2)
        legacy = (legacy > 0.99).float().unsqueeze(-1).expand(2, n_bins, n_channels).bool()
        torch.testing.assert_close(mask.cpu(), legacy)
        assert torch.isfinite(loss)


class TestCentralWindowTargetMask:
    """batch_utils must not pool the full input content_mask when seq > target window."""

    def _make_enformer_like_model(self, output_bins: int = 8, n_channels: int = 2, bin_size: int = 100):
        """Model whose output covers output_bins * bin_size bases centered in a wider input."""

        class _M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bin_size = bin_size
                self.p = torch.nn.Parameter(torch.ones(1))

            def forward(self, seq):
                B = seq.size(0)
                return torch.rand(B, output_bins, n_channels).abs() * self.p.abs() + 0.1

        return _M()

    def test_explicit_target_mask_used_over_content_mask(self):
        """When batch carries target_mask, it is used directly without content_mask pooling."""
        from regrex.training.batch_utils import process_single_batch

        device = torch.device("cpu")
        B, n_bins, C, bin_size = 2, 4, 2, 100

        target_mask = torch.ones(B, n_bins, dtype=torch.bool)
        target_mask[:, -1] = False  # last bin invalid

        batch = {
            "seq": torch.randint(0, 5, (B, n_bins * bin_size)),
            "target": torch.rand(B, n_bins, C).abs() + 0.1,
            "target_mask": target_mask,
        }
        model = self._make_enformer_like_model(output_bins=n_bins, n_channels=C, bin_size=bin_size)
        loss_fn = torch.nn.PoissonNLLLoss(log_input=False, reduction="mean")

        _, _, _, mask = process_single_batch(batch, model, loss_fn, device)
        # mask should expand target_mask to (B, n_bins, C)
        expected = target_mask.unsqueeze(-1).expand(B, n_bins, C)
        torch.testing.assert_close(mask.cpu(), expected)

    def test_content_mask_cropped_for_wider_input(self):
        """When seq is wider than output_bins * bin_size, content_mask is center-cropped."""
        from regrex.training.batch_utils import process_single_batch
        from regrex.utils.sequence_encoding import PADDING_INDEX

        device = torch.device("cpu")
        B, n_bins, C, bin_size = 2, 4, 1, 100
        total_len = 800  # input is 2× the output coverage (n_bins * bin_size = 400)

        # Padding only in the outer flanks — never inside the target window.
        seq = torch.randint(0, 4, (B, total_len))
        seq[:, :200] = PADDING_INDEX  # first 200 bp padded (outer left flank)

        # No explicit target_mask: should derive from content_mask with central crop.
        batch = {
            "seq": seq,
            "target": torch.rand(B, n_bins, C).abs() + 0.1,
        }
        model = self._make_enformer_like_model(output_bins=n_bins, n_channels=C, bin_size=bin_size)
        loss_fn = torch.nn.PoissonNLLLoss(log_input=False, reduction="mean")

        _, _, _, mask = process_single_batch(batch, model, loss_fn, device)

        # The central 400 bp of the 800-bp seq starts at offset 200, which is where
        # the padding ends.  The central window [200, 600) has no padding, so all
        # 4 target bins should be valid.
        assert mask.all(), "All target bins must be valid when padding is outside the target window"


class TestCropGeometryAgreement:
    """Targets, masks and predictions select the same positions."""

    @pytest.mark.parametrize("input_bins, stored_bins, output_bins", [(16, 7, 4), (15, 8, 3), (16, 8, 4), (16, 7, 1)])
    @pytest.mark.parametrize("mask_ndim", [2, 3])
    def test_already_cropped_targets_use_input_relative_origins(self, input_bins, stored_bins, output_bins, mask_ndim):
        from regrex.models.output_crop import ExactOutputCrop

        full = torch.arange(input_bins, dtype=torch.float32).view(1, input_bins, 1)
        stored = ExactOutputCrop(stored_bins)(full)
        mask = stored.squeeze(-1) if mask_ndim == 2 else stored.clone()
        target, cropped_mask = center_crop_target(stored, mask, output_bins, input_bins=input_bins)
        expected = ExactOutputCrop(output_bins)(full)
        torch.testing.assert_close(target, expected)
        torch.testing.assert_close(cropped_mask, expected.squeeze(-1) if mask_ndim == 2 else expected)

    @pytest.mark.parametrize("mode", ["single", "multi", "finetune", "plot_single", "plot_multi"])
    def test_processors_align_already_cropped_target_and_mask(self, mode):
        from regrex.training.batch_utils import process_finetune_batch
        from regrex.training.callbacks.visualize_tracks import VisualizeTracksCallback

        class FourBinModel(torch.nn.Module):
            bin_size = 128

            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(()))
                self.loss_target = None

            def forward(self, seq, target=None):
                output = torch.arange(6, 10, dtype=torch.float32).view(1, 4, 1) * self.scale
                if target is not None:
                    self.loss_target = target
                    return torch.nn.functional.mse_loss(output, target)
                return {"human": output} if mode in ("multi", "plot_multi") else output

        # Stored bins [4, 11); model bins [6, 10). Bin 6 alone is invalid.
        batch = {
            "seq": torch.zeros(1, 2048, dtype=torch.long),
            "content_mask": torch.ones(1, 2048, dtype=torch.bool),
            "target": torch.arange(4, 11, dtype=torch.float32).view(1, 7, 1),
            "target_mask": torch.tensor([[True, True, False, True, True, True, True]]),
        }
        model = FourBinModel()
        device = torch.device("cpu")
        if mode.startswith("plot"):
            callback = VisualizeTracksCallback(n_samples=1)
            callback.sample_data = {"human": []} if mode == "plot_multi" else []
            callback.batches_seen = 1

            class PlotModule:
                def __init__(self):
                    self.model = model
                    self.device = device
                    self.species = ["human"]

                def __call__(self, seq):
                    return self.model(seq)

            module = PlotModule()
            if mode == "plot_multi":
                callback._process_multi_species_batch(module, {"human": batch})
                item = callback.sample_data["human"][0]
            else:
                callback._process_single_species_batch(module, batch)
                item = callback.sample_data[0]
            assert item["target"].flatten().tolist() == [6, 7, 8, 9]
            return
        if mode == "multi":
            results = process_multi_batch({"human": batch}, model, torch.nn.MSELoss(), device, ["human"])
            loss, output, target, mask = (result["human"] for result in results)
        else:
            processor = process_finetune_batch if mode == "finetune" else process_single_batch
            loss, output, target, mask = processor(batch, model, torch.nn.MSELoss(), device)
        torch.testing.assert_close(target, torch.arange(6, 10, dtype=torch.float32).view(1, 4, 1))
        assert mask.flatten().tolist() == [False, True, True, True]
        torch.testing.assert_close(loss, torch.zeros(()))
        loss.backward()
        assert model.scale.grad is not None
        if mode == "finetune":
            torch.testing.assert_close(model.loss_target, target)

    def test_target_crop_matches_the_model_output_crop(self):
        from regrex.models.output_crop import ExactOutputCrop

        bins = torch.arange(16, dtype=torch.float32).view(1, 16, 1)
        mask = torch.arange(16).view(1, 16)
        for output_bins in (7, 8, 1, 16):
            predictions = ExactOutputCrop(output_bins)(bins)
            targets, cropped_mask = center_crop_target(bins, mask, output_bins)
            assert targets.flatten().tolist() == predictions.flatten().tolist()
            assert cropped_mask.flatten().tolist() == predictions.flatten().tolist()

    def test_target_crop_keeps_3d_mask_layout(self):
        target = torch.arange(16, dtype=torch.float32).view(1, 16, 1).expand(1, 16, 3).clone()
        mask = torch.ones(1, 16, 3, dtype=torch.bool)
        cropped, cropped_mask = center_crop_target(target, mask, 7)
        assert cropped.shape == (1, 7, 3) and cropped_mask.shape == (1, 7, 3)
        assert cropped[0, :, 2].tolist() == list(range(4, 11))

    def test_target_crop_rejects_more_bins_than_stored(self):
        with pytest.raises(ValueError, match="exceeds the source"):
            center_crop_target(torch.zeros(1, 8, 1), None, 16)

    def test_target_crop_rejects_more_stored_bins_than_input(self):
        with pytest.raises(ValueError, match="exceeds the source"):
            center_crop_target(torch.zeros(1, 17, 1), None, 4, input_bins=16)

    def test_content_mask_is_cropped_on_the_bin_grid(self):
        from regrex.training.batch_utils import content_mask_for_output

        positions = torch.arange(2048).view(1, 2048)
        cropped = content_mask_for_output(positions, output_bins=7, bin_size=128)
        assert cropped.shape == (1, 896)
        assert cropped[0, 0].item() == 512  # bins [4, 11) of 16; a bp-centred crop would start at 576
        assert cropped[0, -1].item() == 1407

    def test_content_mask_covering_the_output_is_unchanged(self):
        from regrex.training.batch_utils import content_mask_for_output

        mask = torch.ones(1, 896, dtype=torch.bool)
        assert content_mask_for_output(mask, output_bins=7, bin_size=128) is mask

    def test_derived_mask_follows_a_real_enformer_bin_grid(self):
        """Padding up to bp 550 masks exactly the first output bin (bp 512-640), not the first two."""
        from regrex.models.enformer import create_enformer
        from regrex.training.batch_utils import bin_mask_from_content_mask

        torch.manual_seed(0)
        model = create_enformer(
            target_names=["a"],
            input_length=2048,
            output_bins=7,
            dim=48,
            dim_divisible_by=8,
            depth=1,
            heads=2,
            attn_dim_key=8,
        ).eval()
        content_mask = torch.ones(1, 2048, dtype=torch.bool)
        content_mask[:, :550] = False
        batch = {
            "seq": torch.randint(0, NUM_BASES, (1, 2048)),
            "target": torch.ones(1, 7, 1),
            "content_mask": content_mask,
        }
        with torch.no_grad():
            _, _, _, mask = process_single_batch(batch, model, torch.nn.MSELoss(), torch.device("cpu"))
        expected = bin_mask_from_content_mask(content_mask[:, 512 : 512 + 896], 7, 1, 128)
        assert mask.flatten().tolist() == expected.flatten().tolist() == [False] + [True] * 6

    def test_explicit_target_mask_is_cropped_with_the_target(self):
        """A stored 16-bin target and mask are cropped to the same 7 bins the model predicts."""

        class SevenBinModel(torch.nn.Module):
            bin_size = 128

            def __init__(self):
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.ones(1))

            def forward(self, seq):
                return torch.ones(seq.size(0), 7, 1) * self.dummy

        target = torch.arange(16, dtype=torch.float32).view(1, 16, 1)
        target_mask = torch.zeros(1, 16, dtype=torch.bool)
        target_mask[:, 4:11] = True
        target_mask[:, 4] = False  # only bin 4 (first kept bin) is invalid
        batch = {"seq": torch.zeros(1, 2048, dtype=torch.long), "target": target, "target_mask": target_mask}
        _, _, cropped_target, mask = process_single_batch(
            batch, SevenBinModel(), torch.nn.MSELoss(), torch.device("cpu")
        )
        assert cropped_target.flatten().tolist() == list(range(4, 11))
        assert mask.flatten().tolist() == [False] + [True] * 6


class TestFinetuneBatchWithRealAdapter:
    """The adapter's target-driven crop is settled before predictions and masks are collected."""

    TINY = {"dim": 48, "dim_divisible_by": 8, "depth": 1, "heads": 2, "attn_dim_key": 8}

    def _adapter(self, output_bins: int, **kwargs):
        from regrex.models.enformer import create_enformer

        torch.manual_seed(0)
        model = create_enformer(target_names=["a"], input_length=2048, output_bins=output_bins, **self.TINY).eval()
        return model, model.get_finetuning_wrapper(num_tracks=1, **kwargs).eval()

    @pytest.mark.parametrize("explicit_mask", [False, True])
    @pytest.mark.slow
    def test_target_bin_counts_can_change_between_steps(self, explicit_mask):
        from regrex.training.batch_utils import process_finetune_batch

        model, adapter = self._adapter(8)
        seq = torch.randint(0, NUM_BASES, (2, 2048))
        for bins in (4, 1, 8, 4):
            target = torch.arange(bins, dtype=torch.float32).view(1, bins, 1).expand(2, bins, 1).clone()
            batch = {"seq": seq, "target": target, "content_mask": torch.ones(2, 2048, dtype=torch.bool)}
            if explicit_mask:
                target_mask = torch.ones(2, bins, dtype=torch.bool)
                target_mask[:, 0] = False
                batch["target_mask"] = target_mask
            loss, output, aligned, mask = process_finetune_batch(batch, adapter, None, torch.device("cpu"))
            assert torch.isfinite(loss)
            assert output.shape == aligned.shape == mask.shape == (2, bins, 1)
            assert aligned[0, :, 0].tolist() == list(range(bins))
            assert model.model.crop_final.target_length == bins
            if explicit_mask:
                assert mask[0, :, 0].tolist() == [False] + [True] * (bins - 1)
            else:
                assert mask.all()

    def test_fixed_crop_maps_a_wider_stored_target_onto_the_model_grid(self):
        from regrex.training.batch_utils import process_finetune_batch

        _, adapter = self._adapter(4, auto_set_target_length=False)
        labels = torch.arange(16, dtype=torch.float32).view(1, 16, 1).expand(2, 16, 1).clone()
        target_mask = torch.ones(2, 16, dtype=torch.bool)
        target_mask[:, 6] = False  # input bin 6 is the first kept bin
        batch = {
            "seq": torch.randint(0, NUM_BASES, (2, 2048)),
            "target": labels,
            "target_mask": target_mask,
            "content_mask": torch.ones(2, 2048, dtype=torch.bool),
        }
        _, output, aligned, mask = process_finetune_batch(batch, adapter, None, torch.device("cpu"))
        assert output.shape == aligned.shape == (2, 4, 1)
        assert aligned[0, :, 0].tolist() == [6.0, 7.0, 8.0, 9.0]
        assert mask[0, :, 0].tolist() == [False, True, True, True]

    def test_fixed_crop_rejects_a_narrower_target(self):
        from regrex.training.batch_utils import process_finetune_batch

        _, adapter = self._adapter(8, auto_set_target_length=False)
        batch = {"seq": torch.randint(0, NUM_BASES, (1, 2048)), "target": torch.ones(1, 4, 1)}
        with pytest.raises(ValueError, match="fixed crop cannot be supervised by fewer bins"):
            process_finetune_batch(batch, adapter, None, torch.device("cpu"))
