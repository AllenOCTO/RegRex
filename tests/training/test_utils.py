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

# ============================================================================
# Mock Model
# ============================================================================


class MockModel(torch.nn.Module):
    """Mock model for testing."""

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
        else:  # multi
            return {
                "human": out,
                "mouse": out * 1.1,
                "rat": out * 0.9,
            }


# ============================================================================
# Fixtures
# ============================================================================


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
    return PoissonLoss()


@pytest.fixture
def multi_head_loss():
    """Multi-head conservation loss function."""
    return MultiHeadConservationLoss(
        base_loss=PoissonLoss(),
        species_list=["human", "mouse", "rat"],
        weight_mode="adaptive",
    )


@pytest.fixture
def species_list():
    """List of species for multi-species testing."""
    return ["human", "mouse", "rat"]


# ============================================================================
# Helper Functions
# ============================================================================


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


# ============================================================================
# Tests: center_crop_target
# ============================================================================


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


# ============================================================================
# Tests: process_single_batch (Mode 1)
# ============================================================================


class TestProcessSingleBatch:
    """Test process_single_batch function (Mode 1)."""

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


# ============================================================================
# Tests: process_multi_batch (Mode 2)
# ============================================================================


class TestProcessMultiBatch:
    """Test process_multi_batch function (Mode 2)."""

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


# ============================================================================
# Tests: process_multi_batch_all_heads (Mode 3)
# ============================================================================


class TestProcessMultiBatchAllHeads:
    """Test process_multi_batch_all_heads function (Mode 3)."""

    def test_basic_processing(self, multi_model, multi_head_loss, device, species_list):
        """Test basic all-heads processing."""
        batch_dict = create_multi_batch(
            {
                "human": {"similarity_targets": ["mouse", "rat"]},
            }
        )

        losses, outputs, targets, masks = process_multi_batch_all_heads(
            batch_dict, multi_model, multi_head_loss, device, species_list
        )

        assert_multi_output_structure(outputs, losses, targets, masks, expected_species=["human"])

    @pytest.mark.parametrize(
        "species_config,expected_species",
        [
            ({"human": {"similarity_targets": ["mouse"]}}, ["human"]),
            (
                {
                    "human": {"similarity_targets": ["mouse"]},
                    "mouse": {"similarity_targets": ["human"]},
                },
                ["human", "mouse"],
            ),
        ],
    )
    def test_various_species_combinations(self, multi_model, device, species_list, species_config, expected_species):
        """Test with different combinations of input species."""
        # Create loss with appropriate species list
        loss_fn = MultiHeadConservationLoss(
            base_loss=PoissonLoss(),
            species_list=expected_species,
            weight_mode="adaptive",
        )

        batch_dict = create_multi_batch(species_config)

        losses, outputs, targets, masks = process_multi_batch_all_heads(
            batch_dict, multi_model, loss_fn, device, species_list
        )

        assert_multi_output_structure(outputs, losses, targets, masks, expected_species=expected_species)

    def test_without_similarity_scores(self, multi_model, multi_head_loss, device, species_list):
        """Test that missing similarity scores raises error."""
        batch_dict = create_multi_batch(
            {
                "human": {},  # No similarity targets
            }
        )

        with pytest.raises(ValueError, match="No similarity score"):
            process_multi_batch_all_heads(batch_dict, multi_model, multi_head_loss, device, species_list)

    def test_with_cropping(self, multi_model, device, species_list):
        """Test all-heads processing with target cropping."""
        loss_fn = MultiHeadConservationLoss(
            base_loss=PoissonLoss(),
            species_list=["human", "mouse"],
            weight_mode="adaptive",
        )

        batch_dict = create_multi_batch(
            {
                "human": {"target_length": 1000, "similarity_targets": ["mouse"]},
            }
        )

        losses, outputs, targets, masks = process_multi_batch_all_heads(
            batch_dict, multi_model, loss_fn, device, species_list
        )

        assert_multi_output_structure(outputs, losses, targets, masks, expected_species=["human"])

    def test_gradient_flow(self, multi_model, device, species_list):
        """Test that gradients flow through all-heads processing."""
        for param in multi_model.parameters():
            param.requires_grad = True

        loss_fn = MultiHeadConservationLoss(
            base_loss=PoissonLoss(),
            species_list=["human", "mouse"],
            weight_mode="adaptive",
        )

        batch_dict = create_multi_batch(
            {
                "human": {"similarity_targets": ["mouse"]},
            }
        )

        losses, _, _, _ = process_multi_batch_all_heads(batch_dict, multi_model, loss_fn, device, species_list)
        losses["human"].backward()

        assert_gradients_flow(multi_model)
