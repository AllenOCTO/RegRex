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

from regrex.mpra.mpra_model import MPRABaseModel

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


class TestMPRABaseModelFreezeBackbone:
    def _build(self, freeze: bool) -> MPRABaseModel:
        return MPRABaseModel(
            feature_extractor=FakeExtractor(OUTPUT_DIM),
            num_outputs=NUM_OUTPUTS,
            target_names=TARGET_NAMES,
            input_length=INPUT_LENGTH,
            freeze_backbone=freeze,
        )

    def test_default_is_full_finetune(self):
        model = self._build(freeze=False)
        assert model.freeze_backbone is False
        assert all(p.requires_grad for p in model.feature_extractor.parameters())
        assert all(p.requires_grad for p in model.mpra_head.parameters())

    def test_freeze_backbone_freezes_extractor_only(self):
        model = self._build(freeze=True)
        assert model.freeze_backbone is True
        # Backbone frozen, head still trainable (head-only probing)
        assert not any(p.requires_grad for p in model.feature_extractor.parameters())
        assert all(p.requires_grad for p in model.mpra_head.parameters())

    def test_frozen_backbone_stays_in_eval_after_train(self):
        model = self._build(freeze=True)
        model.train()  # Lightning calls this at each epoch start
        assert model.feature_extractor.training is False
        assert model.mpra_head.training is True

    def test_unfrozen_backbone_follows_train_mode(self):
        model = self._build(freeze=False)
        model.train()
        assert model.feature_extractor.training is True

    def test_frozen_backbone_gets_no_gradients(self):
        model = self._build(freeze=True)
        x = torch.randint(0, 4, (BATCH_SIZE, INPUT_LENGTH))
        model(x).sum().backward()
        assert all(p.grad is None for p in model.feature_extractor.parameters())
        assert any(p.grad is not None for p in model.mpra_head.parameters())

    def test_unfreeze_backbone(self):
        model = self._build(freeze=True)
        assert not any(p.requires_grad for p in model.feature_extractor.parameters())
        model.unfreeze_backbone()
        assert model.freeze_backbone is False
        assert all(p.requires_grad for p in model.feature_extractor.parameters())
        model.train()  # backbone now follows train mode (not forced eval)
        assert model.feature_extractor.training is True


class TestMPRABaseModelHead:
    def _build(self, **kw):
        return MPRABaseModel(
            feature_extractor=FakeExtractor(OUTPUT_DIM),
            num_outputs=NUM_OUTPUTS,
            target_names=TARGET_NAMES,
            input_length=INPUT_LENGTH,
            **kw,
        )

    def test_default_head_is_single_linear(self):
        model = self._build()
        assert isinstance(model.mpra_head, nn.Linear)
        assert model.mpra_head.in_features == OUTPUT_DIM and model.mpra_head.out_features == NUM_OUTPUTS
        assert model(torch.randint(0, 4, (BATCH_SIZE, INPUT_LENGTH))).shape == (BATCH_SIZE, 1, NUM_OUTPUTS)

    def test_mlp_head_layers_and_shape(self):
        model = self._build(hidden_sizes=[16, 8], dropout=0.1, activation="relu")
        linears = [m for m in model.mpra_head if isinstance(m, nn.Linear)]
        assert [lin.in_features for lin in linears] == [OUTPUT_DIM, 16, 8]
        assert linears[-1].out_features == NUM_OUTPUTS
        assert any(isinstance(m, nn.Dropout) for m in model.mpra_head)
        assert model(torch.randint(0, 4, (BATCH_SIZE, INPUT_LENGTH))).shape == (BATCH_SIZE, 1, NUM_OUTPUTS)

    def test_invalid_activation_raises(self):
        with pytest.raises(ValueError, match="activation"):
            self._build(hidden_sizes=[8], activation="silu")
