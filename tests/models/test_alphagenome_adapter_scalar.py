"""Tests for AlphaGenomeAdapter's scalar (MPRA) readout mode.

Scope is the adapter's own responsibility in ``readout="scalar"``: extracting the
AlphaGenome encoder, transposing its channels-first ``(B, C, T)`` trunk to the
channels-last ``(B, T, C)`` the readout expects, output shape ``(B, 1, num_tracks)``,
scalar-mode freezing paths, input_length, and the ``alphagenome_mpra`` registry alias.
Pooling and the MLP head belong to ScalarReadoutHead and are covered by
``tests/models/test_readout_head.py``. Tracks-mode behavior is unchanged and covered by
``tests/integration/test_unified_finetuning.py``.
"""

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from regrex.models.alphagenome import AlphaGenomeWrapper
from regrex.models.head_adapters import (
    ALPHAGENOME_ENCODER_DIM,
    AlphaGenomeAdapter,
    get_adapter_for_model,
)
from regrex.models.pooling import AdaptiveAvgPoolFlatten, FlattenPool, MeanPool
from regrex.models.readout_head import ScalarReadoutHead

from .test_alphagenome_wrapper import _BIN_SIZE, _TEST_BINS, _TEST_INPUT, mock_alphagenome_cls  # noqa: F401

_MPRA_LENGTH = 281  # lentiMPRA construct length (illustrative; scalar mode assumes no fixed bin count)
_STUB_BINS = 4  # bins the stub encoder emits — deliberately != in_channels so a missing transpose would fail


class _StubEncoder(nn.Module):
    """Differentiable stand-in for the AlphaGenome encoder: (B, L, 4) -> ((B, C, T), None), channels-first."""

    def __init__(self, out_dim: int = ALPHAGENOME_ENCODER_DIM, out_bins: int = _STUB_BINS) -> None:
        super().__init__()
        self.out_bins = out_bins
        self.proj = nn.Linear(4, out_dim)

    def forward(self, x: torch.Tensor):
        h = self.proj(x).transpose(1, 2)  # (B, C, L)
        trunk = nn.functional.adaptive_avg_pool1d(h, self.out_bins)  # (B, C, T)
        return trunk, None


class _BinnedStubEncoder(nn.Module):
    """AlphaGenome-geometry stub with 128-bp, ceil-mode encoder bins."""

    def forward(self, x: torch.Tensor):
        trunk = nn.functional.max_pool1d(x.transpose(1, 2), kernel_size=128, stride=128, ceil_mode=True)
        return trunk, None


@pytest.fixture
def ag_wrapper(mock_alphagenome_cls):  # noqa: F811
    """AlphaGenomeWrapper with a lightweight differentiable encoder stub."""
    wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
    wrapper.model.encoder = _StubEncoder()
    return wrapper


def _scalar_adapter(wrapper, num_tracks: int = 1, **kwargs) -> AlphaGenomeAdapter:
    return AlphaGenomeAdapter(wrapper, num_tracks=num_tracks, readout="scalar", **kwargs)


def _onehot(batch: int, length: int = _MPRA_LENGTH) -> torch.Tensor:
    return torch.randn(batch, length, 4)


class TestOutputShape:
    def test_mean_output_shape(self, ag_wrapper):
        adapter = _scalar_adapter(ag_wrapper, num_tracks=3)  # default pooling: mean
        assert adapter.forward_onehot(_onehot(4)).shape == (4, 1, 3)

    def test_flatten_output_shape(self, ag_wrapper):
        adapter = _scalar_adapter(ag_wrapper, num_tracks=2, pooling=FlattenPool(_STUB_BINS))
        assert adapter.forward_onehot(_onehot(4)).shape == (4, 1, 2)

    def test_integer_forward_matches_shape(self, ag_wrapper):
        adapter = _scalar_adapter(ag_wrapper, num_tracks=1)
        assert adapter.forward(torch.randint(0, 4, (5, _MPRA_LENGTH))).shape == (5, 1, 1)

    def test_output_bins_and_bin_size(self, ag_wrapper):
        adapter = _scalar_adapter(ag_wrapper, num_tracks=1)
        assert adapter.output_bins == 1
        assert adapter.bin_size == 1


class TestTranspose:
    def test_channels_last_reaches_readout(self, ag_wrapper):
        # The stub emits (B, C=1536, T=4). Only after transposing to (B, T=4, C=1536)
        # do the channels match ScalarReadoutHead's in_channels; a missing/incorrect
        # transpose would surface as a channel-dim ValueError from the head.
        adapter = _scalar_adapter(ag_wrapper, num_tracks=2)
        assert adapter.forward_onehot(_onehot(3)).shape == (3, 1, 2)


class TestReadoutDelegation:
    def test_head_is_scalar_readout_head(self, ag_wrapper):
        assert isinstance(_scalar_adapter(ag_wrapper).readout, ScalarReadoutHead)

    def test_default_pooling_is_mean(self, ag_wrapper):
        adapter = _scalar_adapter(ag_wrapper, num_tracks=2)  # no pooling -> MeanPool
        assert isinstance(adapter.readout.pooling, MeanPool)
        assert adapter.readout.head.in_features == ALPHAGENOME_ENCODER_DIM

    def test_pooling_object_passed_through(self, ag_wrapper):
        adapter = _scalar_adapter(ag_wrapper, num_tracks=2, pooling=FlattenPool(_STUB_BINS))
        assert isinstance(adapter.readout.pooling, FlattenPool)
        assert adapter.readout.head.in_features == ALPHAGENOME_ENCODER_DIM * _STUB_BINS

    def test_pooling_config_dict_is_instantiated(self, ag_wrapper):
        # The finetuning config passes pooling as a plain {_target_: ...} mapping.
        adapter = _scalar_adapter(
            ag_wrapper,
            num_tracks=1,
            pooling={"_target_": "regrex.models.pooling.AdaptiveAvgPoolFlatten", "output_bins": 2},
        )
        assert isinstance(adapter.readout.pooling, AdaptiveAvgPoolFlatten)
        assert adapter.readout.head.in_features == ALPHAGENOME_ENCODER_DIM * 2

    def test_mpra_finetuning_config_uses_pooling_strategy(self, ag_wrapper):
        config_path = Path(__file__).parents[2] / "conf" / "config_finetune_alphagenome_mpra.yaml"
        config = OmegaConf.load(config_path)

        adapter = _scalar_adapter(ag_wrapper, pooling=config.finetuning.adapter.pooling)

        assert isinstance(adapter.readout.pooling, FlattenPool)
        assert adapter.readout.head.in_features == ALPHAGENOME_ENCODER_DIM * 3

    def test_mlp_head_is_sequential(self, ag_wrapper):
        adapter = _scalar_adapter(ag_wrapper, num_tracks=2, hidden_sizes=[64])
        assert isinstance(adapter.readout.head, nn.Sequential)
        assert adapter.forward_onehot(_onehot(3)).shape == (3, 1, 2)

    def test_custom_in_channels(self, ag_wrapper):
        ag_wrapper.model.encoder = _StubEncoder(out_dim=32)
        adapter = _scalar_adapter(ag_wrapper, num_tracks=1, in_channels=32)
        assert adapter.readout.head.in_features == 32
        assert adapter.forward_onehot(_onehot(2)).shape == (2, 1, 1)


class TestAdaptivePoolingContentMask:
    def test_bp_mask_maps_to_centered_span_and_keeps_partial_edge(self):
        mask = torch.zeros(1, 5 * 128, dtype=torch.bool)
        start = (mask.size(1) - _MPRA_LENGTH) // 2
        mask[:, start : start + _MPRA_LENGTH] = True  # final content bin represents only 25 bp

        actual = AlphaGenomeAdapter._encoder_bin_mask(mask, mask.shape, input_bins=5)

        assert actual.tolist() == [[False, True, True, True, False]]

        # In a 512-bp frame the 281-bp content overlaps all four physical bins.
        # Span mapping still selects ceil(281 / 128) == 3 centered encoder positions.
        frame_mask = torch.zeros(1, 512, dtype=torch.bool)
        start = (512 - _MPRA_LENGTH) // 2
        frame_mask[:, start : start + _MPRA_LENGTH] = True
        actual = AlphaGenomeAdapter._encoder_bin_mask(frame_mask, frame_mask.shape, input_bins=4)
        assert actual.tolist() == [[True, True, True, False]]

    def test_adaptive_pooling_is_the_only_new_mask_consumer(self, ag_wrapper):
        adaptive = _scalar_adapter(ag_wrapper, pooling=AdaptiveAvgPoolFlatten(2))
        fixed = _scalar_adapter(ag_wrapper, pooling=FlattenPool(_STUB_BINS))
        assert adaptive.consumes_content_mask is True
        assert fixed.consumes_content_mask is False

    def test_scalar_prediction_is_padding_invariant(self, ag_wrapper):
        ag_wrapper.model.encoder = _BinnedStubEncoder()
        adapter = _scalar_adapter(
            ag_wrapper,
            num_tracks=2,
            in_channels=4,
            pooling=AdaptiveAvgPoolFlatten(output_bins=2),
        )
        torch.manual_seed(7)
        content_value = torch.rand(1, 1, 4) + 1
        content = content_value.expand(1, _MPRA_LENGTH, 4)

        predictions = []
        for frame_length in (_MPRA_LENGTH, 512, 1024):
            left_padding = (frame_length - _MPRA_LENGTH) // 2
            frame = torch.zeros(1, frame_length, 4)
            frame[:, left_padding : left_padding + _MPRA_LENGTH] = content
            mask = torch.zeros(1, frame_length, dtype=torch.bool)
            mask[:, left_padding : left_padding + _MPRA_LENGTH] = True
            predictions.append(adapter.forward_onehot(frame, content_mask=mask))

        for prediction in predictions[1:]:
            torch.testing.assert_close(prediction, predictions[0], rtol=1e-6, atol=1e-7)

    def test_invalid_bp_mask_or_encoder_geometry_fails_clearly(self):
        mask = torch.ones(1, _MPRA_LENGTH, dtype=torch.bool)
        with pytest.raises(ValueError, match="content_mask shape"):
            AlphaGenomeAdapter._encoder_bin_mask(mask[:, :-1], mask.shape, input_bins=3)
        with pytest.raises(ValueError, match="dtype bool"):
            AlphaGenomeAdapter._encoder_bin_mask(mask.float(), mask.shape, input_bins=3)
        with pytest.raises(ValueError, match="non-empty"):
            AlphaGenomeAdapter._encoder_bin_mask(torch.zeros_like(mask), mask.shape, input_bins=3)
        disjoint = torch.zeros_like(mask)
        disjoint[:, 0] = True
        disjoint[:, -1] = True
        with pytest.raises(ValueError, match="centered contiguous"):
            AlphaGenomeAdapter._encoder_bin_mask(disjoint, mask.shape, input_bins=3)
        with pytest.raises(ValueError, match="encoder returned"):
            AlphaGenomeAdapter._encoder_bin_mask(mask, mask.shape, input_bins=4)


class TestGradientFlow:
    def test_forward_onehot_preserves_gradients(self, ag_wrapper):
        adapter = _scalar_adapter(ag_wrapper, num_tracks=1)
        x = _onehot(2).requires_grad_(True)
        adapter.forward_onehot(x).sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()


class TestInputLength:
    def test_override(self, ag_wrapper):
        assert _scalar_adapter(ag_wrapper, input_length=_MPRA_LENGTH).input_length == _MPRA_LENGTH

    def test_delegates_when_not_set(self, ag_wrapper):
        assert _scalar_adapter(ag_wrapper).input_length == ag_wrapper.input_length


class TestFreezingStructure:
    def test_groups(self, ag_wrapper):
        structure = _scalar_adapter(ag_wrapper).freezing_structure
        assert structure["head"] == ["readout"]
        assert structure["encoder"] == ["base_model.model.encoder"]
        assert "transformer" not in structure  # tracks-only group absent in scalar mode

    def test_head_path_resolves_to_a_module(self, ag_wrapper):
        # Adapter-owned head path must resolve; the inherited encoder path is validated
        # against a real backbone by the @slow AlphaGenome adapter test (the mock here
        # isn't an nn.Module, so it wouldn't register as a submodule).
        assert "readout" in dict(_scalar_adapter(ag_wrapper).named_modules())


class TestValidation:
    def test_rejects_non_wrapper(self):
        with pytest.raises(ValueError, match="AlphaGenomeWrapper"):
            AlphaGenomeAdapter(nn.Linear(4, 4), num_tracks=1, readout="scalar")  # type: ignore[arg-type]

    def test_rejects_bad_readout(self, ag_wrapper):
        with pytest.raises(ValueError, match="readout"):
            AlphaGenomeAdapter(ag_wrapper, num_tracks=1, readout="bogus")

    def test_rejects_non_strategy_pooling(self, ag_wrapper):
        # A legacy string is no longer accepted — pooling must be a PoolingStrategy or config.
        with pytest.raises(ValueError, match="PoolingStrategy"):
            _scalar_adapter(ag_wrapper, pooling="mean")

    def test_rejects_bad_activation(self, ag_wrapper):
        with pytest.raises(ValueError, match="activation"):
            _scalar_adapter(ag_wrapper, activation="tanh")


class TestRegistry:
    def test_mpra_alias_builds_scalar_adapter(self, ag_wrapper):
        adapter = get_adapter_for_model(ag_wrapper, model_type="alphagenome_mpra", num_tracks=2)
        assert isinstance(adapter, AlphaGenomeAdapter)
        assert adapter.output_bins == 1  # scalar readout
        assert adapter.forward_onehot(_onehot(2)).shape == (2, 1, 2)
