"""Tests for Basenji2Wrapper model properties and forward paths."""

from unittest.mock import Mock, patch

import pytest
import torch

from regrex.models.base import BaseModel
from regrex.models.basenji2 import (
    BASENJI2_DEFAULT_BIN_SIZE,
    BASENJI2_DEFAULT_INPUT_LENGTH,
    BASENJI2_DEFAULT_NUM_TRACKS,
    BASENJI2_DEFAULT_OUTPUT_BINS,
    Basenji2Wrapper,
    create_basenji2,
)
from regrex.utils.sequence_encoding import NUM_BASES

_INPUT_L = BASENJI2_DEFAULT_INPUT_LENGTH
_BINS = BASENJI2_DEFAULT_OUTPUT_BINS  # 896: Cropping1D(64) on 1024-position signal
_BIN = BASENJI2_DEFAULT_BIN_SIZE
_C = BASENJI2_DEFAULT_NUM_TRACKS


@pytest.fixture
def mock_basenji2_cls():
    """Patch the Basenji2 class so construction doesn't run torchinfo.summary."""
    with patch("regrex.models.basenji2.Basenji2") as mock_cls:
        mock_model = Mock()

        def _forward(x, return_only_embeddings=False):
            # Basenji2 takes (B, 4, L) and returns (B, output_bins, C).
            # Multiply by a per-batch scalar derived from x so autograd links the
            # output back to x — otherwise gradient-preservation tests trivially
            # pass on a disconnected zeros tensor.
            B = x.shape[0]
            scale = x.reshape(B, -1).sum(dim=-1).view(B, 1, 1)  # (B, 1, 1)
            return torch.zeros(B, _BINS, _C, device=x.device) + 0.0 * scale

        mock_model.side_effect = _forward

        # Multi-head construction reads trunk output width from the placeholder head
        # and swaps the head module out; provide a real int and a real callable trunk.
        _TRUNK_CHANNELS = 1536
        mock_model.model.head.final.block = [None, Mock(in_features=_TRUNK_CHANNELS), None]

        def _trunk(x):
            B = x.shape[0]
            scale = x.reshape(B, -1).sum(dim=-1).view(B, 1, 1)
            return torch.zeros(B, _TRUNK_CHANNELS, _BINS, device=x.device) + 0.0 * scale

        mock_model.model.trunk = _trunk

        mock_cls.return_value = mock_model
        yield mock_cls


class TestModelProperties:
    def test_input_length(self, mock_basenji2_cls):
        w = Basenji2Wrapper(input_length=_INPUT_L, bin_size=_BIN, output_bins=_BINS)
        assert w.input_length == _INPUT_L

    def test_bin_size(self, mock_basenji2_cls):
        w = Basenji2Wrapper(input_length=_INPUT_L, bin_size=_BIN, output_bins=_BINS)
        assert w.bin_size == _BIN

    def test_output_bins(self, mock_basenji2_cls):
        w = Basenji2Wrapper(input_length=_INPUT_L, bin_size=_BIN, output_bins=_BINS)
        assert w.output_bins == _BINS

    def test_output_length_bp(self, mock_basenji2_cls):
        w = Basenji2Wrapper(input_length=_INPUT_L, bin_size=_BIN, output_bins=_BINS)
        assert w.output_length_bp == _BINS * _BIN

    def test_receptive_field_equals_input_length(self, mock_basenji2_cls):
        w = Basenji2Wrapper(input_length=_INPUT_L, bin_size=_BIN, output_bins=_BINS)
        assert w.receptive_field == _INPUT_L

    def test_defaults(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        assert w.input_length == BASENJI2_DEFAULT_INPUT_LENGTH
        assert w.bin_size == BASENJI2_DEFAULT_BIN_SIZE
        assert w.output_bins == BASENJI2_DEFAULT_OUTPUT_BINS

    def test_custom_parameters(self, mock_basenji2_cls):
        w = Basenji2Wrapper(num_tracks=100, input_length=65536, bin_size=64, output_bins=1024)
        assert w.input_length == 65536
        assert w.bin_size == 64
        assert w.output_bins == 1024


class TestBaseModelInterface:
    def test_is_base_model(self, mock_basenji2_cls):
        assert isinstance(Basenji2Wrapper(), BaseModel)

    def test_target_names_settable(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        w.target_names = ["track_a", "track_b"]
        assert w.target_names == ["track_a", "track_b"]

    def test_num_tracks_from_target_names(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        w.target_names = ["a", "b", "c"]
        assert w.num_tracks == 3

    def test_target_names_empty_by_default(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        assert w.target_names == []


class TestForwardPass:
    def test_integer_input(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        x = torch.randint(0, 4, (2, _INPUT_L))
        out = w.forward(x)
        assert out.shape == (2, _BINS, _C)

    def test_channels_last_onehot(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        x = torch.randn(2, _INPUT_L, NUM_BASES)
        out = w.forward(x)
        assert out.shape == (2, _BINS, _C)

    def test_channels_first_onehot(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        x = torch.randn(2, NUM_BASES, _INPUT_L)
        out = w.forward(x)
        assert out.shape == (2, _BINS, _C)

    def test_wrong_length_raises(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        x = torch.randn(1, 50000, NUM_BASES)
        with pytest.raises(ValueError, match="does not match model's expected input_length"):
            w.forward(x)

    def test_batch_size_propagated(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        x = torch.randn(5, _INPUT_L, NUM_BASES)
        out = w.forward(x)
        assert out.shape[0] == 5


class TestForwardOnehot:
    def test_output_shape(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        x = torch.randn(1, _INPUT_L, NUM_BASES)
        out = w.forward_onehot(x)
        assert out.shape == (1, _BINS, _C)

    def test_species_arg_ignored(self, mock_basenji2_cls):
        """forward_onehot accepts species for API compatibility; it's ignored."""
        w = Basenji2Wrapper()
        x = torch.randn(1, _INPUT_L, NUM_BASES)
        out = w.forward_onehot(x, species="human")
        assert out.shape == (1, _BINS, _C)

    def test_gradient_preserved(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        x = torch.randn(1, _INPUT_L, NUM_BASES, requires_grad=True)
        out = w.forward_onehot(x)
        assert out.requires_grad
        out.sum().backward()
        assert x.grad is not None


class TestOutputShapeValidation:
    def test_wrong_bin_count_raises(self, mock_basenji2_cls):
        """If the underlying model returns a different bin count than configured,
        forward must raise rather than silently propagating a mis-shaped tensor."""
        w = Basenji2Wrapper()
        # Replace the mock's side_effect so the model returns the wrong bin count.
        mock_basenji2_cls.return_value.side_effect = lambda x, **_: torch.zeros(x.shape[0], _BINS + 1, _C)
        with pytest.raises(ValueError, match="Expected Basenji2 head output shape"):
            w.forward(torch.randn(2, _INPUT_L, NUM_BASES))


class TestMultiSpeciesForward:
    def test_forward_returns_dict_per_species(self, mock_basenji2_cls):
        w = Basenji2Wrapper(
            output_heads={"human": 5, "mouse": 3},
            input_length=_INPUT_L,
            bin_size=_BIN,
            output_bins=_BINS,
        )
        x = torch.randn(2, _INPUT_L, NUM_BASES)
        out = w.forward(x)
        assert isinstance(out, dict)
        assert set(out) == {"human", "mouse"}
        assert out["human"].shape == (2, _BINS, 5)
        assert out["mouse"].shape == (2, _BINS, 3)

    def test_forward_onehot_requires_species_for_multi_head(self, mock_basenji2_cls):
        w = Basenji2Wrapper(
            output_heads={"human": 5, "mouse": 3},
            input_length=_INPUT_L,
            bin_size=_BIN,
            output_bins=_BINS,
        )
        x = torch.randn(1, _INPUT_L, NUM_BASES)
        with pytest.raises(ValueError, match="requires 'species'"):
            w.forward_onehot(x)

    def test_forward_onehot_selects_species(self, mock_basenji2_cls):
        w = Basenji2Wrapper(
            output_heads={"human": 5, "mouse": 3},
            input_length=_INPUT_L,
            bin_size=_BIN,
            output_bins=_BINS,
        )
        x = torch.randn(2, _INPUT_L, NUM_BASES)
        out = w.forward_onehot(x, species="mouse")
        assert out.shape == (2, _BINS, 3)


class TestFreezingStructure:
    def test_keys_present(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        fs = w.freezing_structure
        assert "backbone" in fs
        assert "conv_tower" in fs
        assert "head" in fs

    def test_backbone_is_model(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        assert "model" in w.freezing_structure["backbone"]


class TestCreateBasenji2:
    def test_creates_wrapper(self, mock_basenji2_cls):
        names = [f"track_{i}" for i in range(10)]
        w = create_basenji2(target_names=names, input_length=_INPUT_L, bin_size=_BIN, output_bins=_BINS)
        assert isinstance(w, Basenji2Wrapper)
        assert w.target_names == names

    def test_num_tracks_from_names(self, mock_basenji2_cls):
        names = [f"t{i}" for i in range(42)]
        w = create_basenji2(target_names=names, input_length=_INPUT_L, bin_size=_BIN, output_bins=_BINS)
        assert w.num_tracks == 42

    def test_model_config_forwarded(self, mock_basenji2_cls):
        names = ["a"]
        w = create_basenji2(target_names=names, input_length=65536, bin_size=64, output_bins=1024)
        assert w.input_length == 65536
        assert w.bin_size == 64
        assert w.output_bins == 1024

    def test_species_list_accepted_and_ignored(self, mock_basenji2_cls):
        # BaseLightningModule injects species_list uniformly for all factories;
        # single-species Basenji2 must accept it and normalize the head name.
        names = [f"t{i}" for i in range(3)]
        w = create_basenji2(
            target_names=names,
            species_list=["head"],
            input_length=_INPUT_L,
            bin_size=_BIN,
            output_bins=_BINS,
        )
        assert isinstance(w, Basenji2Wrapper)
        assert w.target_names == names
        assert w.is_single_head is True

    def test_multi_species_dict_target_names(self, mock_basenji2_cls):
        # Multi-species barnyard-style config: dict target_names + species_list of length > 1.
        target_names = {"human": [f"h{i}" for i in range(4)], "mouse": [f"m{i}" for i in range(2)]}
        w = create_basenji2(
            target_names=target_names,
            species_list=["human", "mouse"],
            input_length=_INPUT_L,
            bin_size=_BIN,
            output_bins=_BINS,
        )
        assert isinstance(w, Basenji2Wrapper)
        assert w.is_single_head is False
        assert w.output_heads == {"human": 4, "mouse": 2}
        assert w.target_names == target_names

    def test_multi_species_list_raises(self, mock_basenji2_cls):
        with pytest.raises(ValueError, match="target_names must be a dict"):
            create_basenji2(
                target_names=["a", "b"],
                species_list=["human", "mouse"],
                input_length=_INPUT_L,
                bin_size=_BIN,
                output_bins=_BINS,
            )


class TestPredictOnSequence:
    def test_full_output(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        seq = torch.randn(1, _INPUT_L, NUM_BASES)
        metadata = {"original_length": 256, "left_pad": (_INPUT_L - 256) // 2}
        out, info = w.predict_on_sequence(seq, metadata, extract_design=False)
        assert out.shape == (1, _BINS, _C)
        assert info["extracted_design"] is False
        assert "bin_mapping" in info
        assert "metadata" in info

    def test_design_extraction(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        seq = torch.randn(1, _INPUT_L, NUM_BASES)
        # 256 bp = 2 bins at 128 bp/bin
        left_pad = ((_INPUT_L - 256) // 2 // _BIN) * _BIN
        metadata = {"original_length": 256, "left_pad": left_pad}
        out, info = w.predict_on_sequence(seq, metadata, extract_design=True)
        assert out.shape == (1, 2, _C)
        assert info["extracted_design"] is True

    def test_metadata_preserved(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        seq = torch.randn(1, _INPUT_L, NUM_BASES)
        metadata = {"original_length": 256, "left_pad": 65408, "chrom": "chr1"}
        _, info = w.predict_on_sequence(seq, metadata, extract_design=False)
        assert info["metadata"] is metadata


class TestPredictOnDesign:
    def test_output_shape_with_reduce(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 2048)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )  # (1, NUM_BASES, 2048)
        y = w.predict_on_design(x, reduce="mean")
        assert y.shape == (1, _C)

    def test_output_shape_no_reduce(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 2048)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )
        y = w.predict_on_design(x, reduce=None)
        # 2048 / 128 = 16 design bins
        assert y.shape == (1, 16, _C)

    def test_target_tracks_subset(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 2048)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )
        y = w.predict_on_design(x, target_tracks=[0, 10, 100], reduce="mean")
        assert y.shape == (1, 3)

    def test_batch_dimension(self, mock_basenji2_cls):
        w = Basenji2Wrapper()
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (4, 2048)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )
        y = w.predict_on_design(x, reduce="mean")
        assert y.shape == (4, _C)
