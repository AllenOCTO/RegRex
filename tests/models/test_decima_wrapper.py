"""Tests for DecimaWrapper model properties, forward paths, and create_decima factory."""

import sys
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from enhancerdesigner.models.base import BaseModel

# ---------------------------------------------------------------------------
# Mock gReLU — avoids requiring the package during unit tests
# ---------------------------------------------------------------------------


class _MockConvTowerBlock:
    def __init__(self):
        # Mimic BorzoiTrunk.conv_tower.blocks[0].conv.weight: (out, in, k)
        self.conv = MagicMock()
        self.conv.weight = nn.Parameter(torch.zeros(512, 4, 15))


class _MockConvTower:
    def __init__(self):
        self.blocks = [_MockConvTowerBlock()]


class _MockEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_tower = _MockConvTower()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Preserve requires_grad so forward_onehot gradient tests work.
        out = torch.zeros(x.shape[0], 1920, 1, dtype=x.dtype, device=x.device)
        if x.requires_grad:
            out = out + 0 * x.sum()
        return out


class _MockBorzoiModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.embedding = _MockEmbedding()


class _MockConvHead(nn.Module):
    def __init__(self, n_tasks: int, in_channels: int, pool_func: str | None = None):
        super().__init__()
        self._n_tasks = n_tasks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[0], self._n_tasks, 1, dtype=x.dtype, device=x.device)
        if x.requires_grad:
            out = out + 0 * x.sum()
        return out


@pytest.fixture(autouse=True)
def mock_grelu():
    """Patch sys.modules so grelu imports resolve to lightweight mocks."""
    grelu_models_mod = MagicMock()
    grelu_models_mod.BorzoiModel = _MockBorzoiModel

    grelu_heads_mod = MagicMock()
    grelu_heads_mod.ConvHead = _MockConvHead

    grelu_model_mod = MagicMock()
    grelu_model_mod.models = grelu_models_mod
    grelu_model_mod.heads = grelu_heads_mod

    grelu_mod = MagicMock()
    grelu_mod.model = grelu_model_mod

    with patch.dict(
        sys.modules,
        {
            "grelu": grelu_mod,
            "grelu.model": grelu_model_mod,
            "grelu.model.models": grelu_models_mod,
            "grelu.model.heads": grelu_heads_mod,
        },
    ):
        yield


# Import after fixture is registered so grelu is already mocked.
from enhancerdesigner.models.decima import DecimaWrapper, create_decima  # noqa: E402

# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


class TestDecimaWrapperProperties:
    def test_inherits_base_model(self):
        wrapper = DecimaWrapper(n_tasks=10, input_length=128)
        assert isinstance(wrapper, BaseModel)

    def test_input_length(self):
        wrapper = DecimaWrapper(n_tasks=10, input_length=4096)
        assert wrapper.input_length == 4096

    def test_bin_size_equals_input_length(self):
        wrapper = DecimaWrapper(n_tasks=10, input_length=4096)
        assert wrapper.bin_size == wrapper.input_length

    def test_output_bins_is_one(self):
        wrapper = DecimaWrapper(n_tasks=10, input_length=4096)
        assert wrapper.output_bins == 1

    def test_target_names_default_empty(self):
        wrapper = DecimaWrapper(n_tasks=10)
        assert wrapper.target_names == []

    def test_target_names_set_via_constructor(self):
        names = ["cell_A", "cell_B"]
        wrapper = DecimaWrapper(n_tasks=2, target_names=names)
        assert wrapper.target_names == names

    def test_target_names_setter(self):
        wrapper = DecimaWrapper(n_tasks=10)
        wrapper.target_names = ["cell_A", "cell_B"]
        assert wrapper.target_names == ["cell_A", "cell_B"]

    def test_freezing_structure_keys(self):
        wrapper = DecimaWrapper(n_tasks=10)
        keys = set(wrapper.freezing_structure.keys())
        assert {"backbone", "conv_tower", "transformer", "head"} == keys


# ---------------------------------------------------------------------------
# _build_input
# ---------------------------------------------------------------------------


class TestBuildInput:
    """Test internal input-preparation helper."""

    def test_no_mask_shape(self):
        # mask=False: output should be (B, 4, L)
        wrapper = DecimaWrapper(n_tasks=10, mask=False)
        x = torch.zeros(2, 8, 4)  # (B, L, 4) one-hot
        out = wrapper._build_input(x, gene_mask=None)
        assert out.shape == (2, 4, 8)

    def test_with_mask_shape_no_gene_mask(self):
        # mask=True, no gene_mask provided: zero mask appended → (B, 5, L)
        wrapper = DecimaWrapper(n_tasks=10, mask=True)
        x = torch.zeros(2, 8, 4)
        out = wrapper._build_input(x, gene_mask=None)
        assert out.shape == (2, 5, 8)
        # Mask channel should be all zeros
        torch.testing.assert_close(out[:, 4, :], torch.zeros(2, 8))

    def test_with_mask_shape_gene_mask_provided(self):
        wrapper = DecimaWrapper(n_tasks=10, mask=True)
        x = torch.zeros(2, 8, 4)
        gene_mask = torch.ones(2, 8)  # gene body spans whole window
        out = wrapper._build_input(x, gene_mask=gene_mask)
        assert out.shape == (2, 5, 8)
        torch.testing.assert_close(out[:, 4, :], torch.ones(2, 8))

    def test_gene_mask_dtype_cast(self):
        wrapper = DecimaWrapper(n_tasks=10, mask=True)
        x = torch.zeros(2, 8, 4, dtype=torch.float32)
        gene_mask = torch.ones(2, 8, dtype=torch.bool)
        out = wrapper._build_input(x, gene_mask=gene_mask)
        assert out.dtype == torch.float32


# ---------------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------------


class TestDecimaWrapperForward:
    def test_output_shape_onehot_input(self):
        wrapper = DecimaWrapper(n_tasks=10, input_length=8)
        x = torch.zeros(2, 8, 4)  # (B, L, 4)
        out = wrapper.forward(x)
        assert out.shape == (2, 1, 10)

    def test_output_shape_integer_input(self):
        wrapper = DecimaWrapper(n_tasks=10, input_length=8)
        x = torch.zeros(2, 8, dtype=torch.long)  # (B, L) integer-encoded
        out = wrapper.forward(x)
        assert out.shape == (2, 1, 10)

    def test_output_shape_with_gene_mask(self):
        wrapper = DecimaWrapper(n_tasks=10, mask=True)
        x = torch.zeros(2, 8, 4)
        gene_mask = torch.ones(2, 8)
        out = wrapper.forward(x, gene_mask=gene_mask)
        assert out.shape == (2, 1, 10)

    def test_output_shape_no_mask_model(self):
        wrapper = DecimaWrapper(n_tasks=5, mask=False)
        x = torch.zeros(2, 8, 4)
        out = wrapper.forward(x)
        assert out.shape == (2, 1, 5)


# ---------------------------------------------------------------------------
# forward_onehot
# ---------------------------------------------------------------------------


class TestDecimaWrapperForwardOnehot:
    def test_output_shape(self):
        wrapper = DecimaWrapper(n_tasks=10)
        x = torch.zeros(2, 8, 4)
        out = wrapper.forward_onehot(x)
        assert out.shape == (2, 1, 10)

    def test_gradient_flows_through_sequence(self):
        """forward_onehot must preserve gradient flow for sequence design."""
        wrapper = DecimaWrapper(n_tasks=10)
        x = torch.zeros(2, 8, 4, requires_grad=True)
        out = wrapper.forward_onehot(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None

    def test_no_detach_in_forward_onehot(self):
        """Sanity check: output should retain grad_fn."""
        wrapper = DecimaWrapper(n_tasks=10)
        x = torch.zeros(2, 8, 4, requires_grad=True)
        out = wrapper.forward_onehot(x)
        assert out.grad_fn is not None


# ---------------------------------------------------------------------------
# create_decima factory
# ---------------------------------------------------------------------------


class TestCreateDecima:
    def test_creates_wrapper_from_target_names(self):
        names = [f"cell_{i}" for i in range(5)]
        wrapper = create_decima(target_names=names)
        assert isinstance(wrapper, DecimaWrapper)
        assert wrapper.target_names == names
        assert wrapper._n_tasks == 5

    def test_creates_wrapper_from_n_tasks(self):
        wrapper = create_decima(target_names=None, n_tasks=12)
        assert wrapper._n_tasks == 12

    def test_n_tasks_overrides_target_names_length(self):
        # When n_tasks is given explicitly, it takes precedence.
        names = ["a", "b"]
        wrapper = create_decima(target_names=names, n_tasks=10)
        assert wrapper._n_tasks == 10

    def test_raises_when_neither_provided(self):
        with pytest.raises(ValueError, match="n_tasks.*target_names"):
            create_decima(target_names=None, n_tasks=None)

    def test_mask_and_input_length_forwarded(self):
        wrapper = create_decima(target_names=["a"], mask=False, input_length=2048)
        assert wrapper.mask is False
        assert wrapper.input_length == 2048
