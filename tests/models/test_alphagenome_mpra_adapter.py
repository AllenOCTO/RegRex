"""Tests for AlphaGenomeMPRAAdapter (AlphaGenome encoder + pooling + scalar head).

Covers output shape (B, 1, num_tracks), mean/flatten pooling head widths, integer and
one-hot forward paths, gradient flow through forward_onehot, input_length override,
freezing structure, validation, and registry wiring.
"""

import pytest
import torch
import torch.nn as nn

from regrex.models.alphagenome import AlphaGenomeWrapper
from regrex.models.head_adapters import (
    ALPHAGENOME_ENCODER_DIM,
    AlphaGenomeMPRAAdapter,
    get_adapter_for_model,
)

from .test_alphagenome_wrapper import _BIN_SIZE, _TEST_BINS, _TEST_INPUT, mock_alphagenome_cls  # noqa: F401

_MPRA_LENGTH = 281  # lentiMPRA construct length
_ENCODER_BINS = 3  # bins the stub encoder emits


class _StubEncoder(nn.Module):
    """Differentiable stand-in for the AlphaGenome encoder: (B, L, 4) -> ((B, C, T), None)."""

    def __init__(self, out_dim: int = ALPHAGENOME_ENCODER_DIM, out_bins: int = _ENCODER_BINS) -> None:
        super().__init__()
        self.out_bins = out_bins
        self.proj = nn.Linear(4, out_dim)

    def forward(self, x: torch.Tensor):
        h = self.proj(x).transpose(1, 2)  # (B, C, L)
        trunk = nn.functional.adaptive_avg_pool1d(h, self.out_bins)  # (B, C, T)
        return trunk, None


@pytest.fixture
def ag_wrapper(mock_alphagenome_cls):  # noqa: F811
    """AlphaGenomeWrapper with a lightweight differentiable encoder stub."""
    wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
    wrapper.model.encoder = _StubEncoder()
    return wrapper


def _onehot(batch: int, length: int = _MPRA_LENGTH) -> torch.Tensor:
    return torch.randn(batch, length, 4)


class TestOutputShape:
    def test_flatten_output_shape(self, ag_wrapper):
        adapter = AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=2, pooling="flatten", n_bins=2)
        out = adapter.forward_onehot(_onehot(4))
        assert out.shape == (4, 1, 2)

    def test_mean_output_shape(self, ag_wrapper):
        adapter = AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=3, pooling="mean")
        out = adapter.forward_onehot(_onehot(4))
        assert out.shape == (4, 1, 3)

    def test_integer_forward_matches_shape(self, ag_wrapper):
        adapter = AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=1, pooling="flatten", n_bins=2)
        out = adapter.forward(torch.randint(0, 4, (5, _MPRA_LENGTH)))
        assert out.shape == (5, 1, 1)

    def test_output_bins_and_bin_size(self, ag_wrapper):
        adapter = AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=1)
        assert adapter.output_bins == 1
        assert adapter.bin_size == 1


class TestHeadWidth:
    def test_flatten_head_in_features(self, ag_wrapper):
        adapter = AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=2, pooling="flatten", n_bins=2)
        assert adapter.mpra_head.in_features == ALPHAGENOME_ENCODER_DIM * 2

    def test_mean_head_in_features(self, ag_wrapper):
        adapter = AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=2, pooling="mean")
        assert adapter.mpra_head.in_features == ALPHAGENOME_ENCODER_DIM

    def test_mlp_head_is_sequential(self, ag_wrapper):
        adapter = AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=2, pooling="mean", hidden_sizes=[64])
        assert isinstance(adapter.mpra_head, nn.Sequential)
        out = adapter.forward_onehot(_onehot(3))
        assert out.shape == (3, 1, 2)


class TestPoolingCropPad:
    def test_flatten_pads_when_bins_exceed_encoder(self, ag_wrapper):
        # n_bins > encoder bins (_ENCODER_BINS=3) exercises the pad branch.
        adapter = AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=1, pooling="flatten", n_bins=5)
        out = adapter.forward_onehot(_onehot(2))
        assert out.shape == (2, 1, 1)
        assert adapter.mpra_head.in_features == ALPHAGENOME_ENCODER_DIM * 5


class TestGradientFlow:
    def test_forward_onehot_preserves_gradients(self, ag_wrapper):
        adapter = AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=1, pooling="flatten", n_bins=2)
        x = _onehot(2).requires_grad_(True)
        adapter.forward_onehot(x).sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()


class TestInputLength:
    def test_override(self, ag_wrapper):
        adapter = AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=1, input_length=_MPRA_LENGTH)
        assert adapter.input_length == _MPRA_LENGTH

    def test_delegates_when_not_set(self, ag_wrapper):
        adapter = AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=1)
        assert adapter.input_length == ag_wrapper.input_length


class TestFreezingStructure:
    def test_groups(self, ag_wrapper):
        adapter = AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=1)
        structure = adapter.freezing_structure
        assert structure["head"] == ["mpra_head"]
        assert structure["encoder"] == ["base_model.model.encoder"]

    def test_head_path_resolves_to_a_module(self, ag_wrapper):
        adapter = AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=1)
        named = dict(adapter.named_modules())
        assert "mpra_head" in named


class TestValidation:
    def test_rejects_non_wrapper(self):
        with pytest.raises(ValueError, match="AlphaGenomeWrapper"):
            AlphaGenomeMPRAAdapter(nn.Linear(4, 4), num_tracks=1)  # type: ignore[arg-type]

    def test_rejects_bad_pooling(self, ag_wrapper):
        with pytest.raises(ValueError, match="pooling"):
            AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=1, pooling="max")

    def test_rejects_non_positive_n_bins(self, ag_wrapper):
        with pytest.raises(ValueError, match="n_bins"):
            AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=1, pooling="flatten", n_bins=0)

    def test_rejects_bad_activation(self, ag_wrapper):
        with pytest.raises(ValueError, match="activation"):
            AlphaGenomeMPRAAdapter(ag_wrapper, num_tracks=1, hidden_sizes=[16], activation="tanh")


class TestRegistry:
    def test_registered(self, ag_wrapper):
        adapter = get_adapter_for_model(ag_wrapper, model_type="alphagenome_mpra", num_tracks=2, pooling="mean")
        assert isinstance(adapter, AlphaGenomeMPRAAdapter)
        assert adapter.forward_onehot(_onehot(2)).shape == (2, 1, 2)
