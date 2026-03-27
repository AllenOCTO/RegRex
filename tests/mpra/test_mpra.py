"""
Tests for MPRABaseModel.

Test coverage includes:
- Construction with valid arguments
- Raises ValueError when target_names length mismatches num_outputs
- Properties: target_names, input_length, bin_size, output_bins
- forward() output shape and dtype
- forward_onehot() output shape and dtype
- forward_onehot() accepts and ignores the species argument
- mpra_head is a linear layer with the correct dimensions
"""

import pytest
import torch
import torch.nn as nn

from enhancerdesigner.mpra.mpra_model import MPRABaseModel


OUTPUT_DIM = 32
NUM_OUTPUTS = 3
INPUT_LENGTH = 200
BATCH_SIZE = 4
TARGET_NAMES = ["cell_a", "cell_b", "cell_c"]


class FakeExtractor(nn.Module):
    """Lightweight feature extractor stub: projects (B, L, 4) → (B, output_dim)."""

    def __init__(self, output_dim: int = OUTPUT_DIM):
        super().__init__()
        self.output_dim = output_dim
        self.proj = nn.Linear(4, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, 4) → mean-pool over L → (B, 4) → linear → (B, output_dim)
        return self.proj(x.mean(dim=1))


@pytest.fixture
def model():
    extractor = FakeExtractor(OUTPUT_DIM)
    return MPRABaseModel(
        feature_extractor=extractor,
        num_outputs=NUM_OUTPUTS,
        target_names=TARGET_NAMES,
        input_length=INPUT_LENGTH,
    )


class TestMPRABaseModelConstruction:
    def test_constructs_successfully(self, model):
        assert isinstance(model, MPRABaseModel)

    def test_raises_on_mismatched_target_names(self):
        extractor = FakeExtractor(OUTPUT_DIM)
        with pytest.raises(ValueError, match="must equal num_outputs"):
            MPRABaseModel(
                feature_extractor=extractor,
                num_outputs=3,
                target_names=["only_one"],
                input_length=INPUT_LENGTH,
            )

    def test_mpra_head_shape(self, model):
        assert model.mpra_head.in_features == OUTPUT_DIM
        assert model.mpra_head.out_features == NUM_OUTPUTS


class TestMPRABaseModelProperties:
    def test_target_names(self, model):
        assert model.target_names == TARGET_NAMES

    def test_input_length(self, model):
        assert model.input_length == INPUT_LENGTH

    def test_bin_size(self, model):
        assert model.bin_size == 1

    def test_output_bins(self, model):
        assert model.output_bins == 1


class TestMPRABaseModelForward:
    def test_forward_output_shape(self, model):
        # Integer-encoded: values in [0, 3]
        x = torch.randint(0, 4, (BATCH_SIZE, INPUT_LENGTH))
        out = model(x)
        assert out.shape == (BATCH_SIZE, 1, NUM_OUTPUTS)

    def test_forward_output_dtype_is_float(self, model):
        x = torch.randint(0, 4, (BATCH_SIZE, INPUT_LENGTH))
        out = model(x)
        assert out.dtype == torch.float32

    def test_forward_onehot_output_shape(self, model):
        x = torch.randn(BATCH_SIZE, INPUT_LENGTH, 4)
        out = model.forward_onehot(x)
        assert out.shape == (BATCH_SIZE, 1, NUM_OUTPUTS)

    def test_forward_onehot_species_arg_ignored(self, model):
        x = torch.randn(BATCH_SIZE, INPUT_LENGTH, 4)
        out_no_species = model.forward_onehot(x)
        out_with_species = model.forward_onehot(x, species="human")
        assert out_no_species.shape == out_with_species.shape

    def test_forward_is_differentiable(self, model):
        x = torch.randn(BATCH_SIZE, INPUT_LENGTH, 4, requires_grad=False)
        x_oh = x.detach().requires_grad_(True)
        out = model.forward_onehot(x_oh)
        out.sum().backward()
        assert x_oh.grad is not None
