"""
Tests for BorzoiWrapper model properties and predict_on_sequence functionality.

Test coverage includes:
- Model properties (input_length, bin_size, output_bins, etc.)
- Input validation
- predict_on_sequence method (single and multi-species)
- Signal extraction with metadata
- Error handling
"""

import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from borzoi_pytorch import Borzoi
from borzoi_pytorch.pytorch_borzoi_utils import TargetLengthCrop
from omegaconf import OmegaConf

from regrex.losses.regularization import KernelL2
from regrex.models import _borzoi_loading
from regrex.models.base import BaseModel
from regrex.models.borzoi import (
    BORZOI_DEFAULT_BIN_SIZE,
    BORZOI_DEFAULT_INPUT_LENGTH,
    BORZOI_DEFAULT_OUTPUT_BINS,
    BORZOI_HEAD_IN_CHANNELS,
    BorzoiWrapper,
)
from regrex.models.head_adapters import BorzoiAdapter
from regrex.models.lightning_module import BaseLightningModule
from regrex.utils.sequence_encoding import NUM_BASES


class _FakeBorzoiTrunk(torch.nn.Module):
    """Stands in for upstream ``borzoi_pytorch.Borzoi`` built without its fixed heads.

    Provides what :class:`BorzoiWrapper` calls: ``get_embs_after_crop`` returning
    ``(B, 1920, bins)`` zeros that stay on the input's autograd graph,
    ``final_joined_convs``, ``final_softplus``, ``crop`` and ``use_checkpointing``.
    The wrapper attaches its own named heads as ``_heads``.
    """

    def __init__(self, bins: int = 8) -> None:
        super().__init__()
        self.bins = bins
        self.use_checkpointing = False
        self.crop = TargetLengthCrop(8)
        self.final_joined_convs = torch.nn.Identity()
        self.final_softplus = torch.nn.Softplus()
        # The segments gradient checkpointing wraps; empty, as the fake computes no trunk.
        self.res_tower = torch.nn.Sequential()
        self.unet1 = torch.nn.Identity()
        self.transformer = torch.nn.Sequential()

    def get_embs_after_crop(self, x: torch.Tensor) -> torch.Tensor:
        return (x.mean(dim=(1, 2)) * 0.0).view(-1, 1, 1).expand(-1, BORZOI_HEAD_IN_CHANNELS, self.bins)


def _fill_ones(module: torch.nn.Module) -> None:
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.fill_(1)


@pytest.fixture
def small_borzoi_kernels(monkeypatch: pytest.MonkeyPatch) -> torch.nn.Module:
    """A one-channel stand-in for the upstream Borzoi trunk, built without heads.

    :class:`BorzoiWrapper` attaches its own ``_heads``; the head width is patched to the
    trunk's single channel so the all-ones penalties stay small enough to check by hand.
    """
    model = torch.nn.Module()
    model.crop = TargetLengthCrop(8)
    model.conv_dna = torch.nn.Conv1d(NUM_BASES, 1, 1)
    model.transformer = torch.nn.Sequential(torch.nn.LayerNorm(1), torch.nn.Linear(1, 1))
    model.separable0 = torch.nn.Sequential(torch.nn.Conv1d(1, 1, 3), torch.nn.Conv1d(1, 1, 1))
    model.separable1 = torch.nn.Sequential(torch.nn.Conv1d(1, 1, 3), torch.nn.Conv1d(1, 1, 1))
    model.res_tower = torch.nn.Sequential()
    model.unet1 = torch.nn.Identity()
    model.get_embs_after_crop = model.conv_dna
    model.final_joined_convs = torch.nn.Identity()
    model.final_softplus = torch.nn.Identity()
    monkeypatch.setattr("regrex.models.borzoi.BORZOI_HEAD_IN_CHANNELS", 1)
    monkeypatch.setattr("regrex.models.borzoi.Borzoi.from_hparams", lambda **kwargs: model)
    return model


def _ones_wrapper() -> BorzoiWrapper:
    """A two-species wrapper over the ``small_borzoi_kernels`` trunk with every parameter set to one."""
    wrapper = BorzoiWrapper(output_heads={"human": 1, "mouse": 2}, input_length=8, bin_size=1, output_bins=8)
    _fill_ones(wrapper)
    return wrapper


class TestKernelRegularization:
    @pytest.mark.parametrize(
        ("species", "head_gradients", "expected"),
        [
            (None, {"human": 0.2, "mouse": 0.2}, 1.2),
            (["human"], {"human": 0.4}, 1.1),
            (["mouse"], {"mouse": 0.4}, 1.3),
        ],
    )
    def test_selected_kernel_penalties_and_gradients(
        self, small_borzoi_kernels, species, head_gradients, expected
    ) -> None:
        wrapper = _ones_wrapper()
        penalty = KernelL2({"l2": {"kernels": 0.2, "transformer": 0.1}})(wrapper, species=species)
        torch.testing.assert_close(penalty, torch.tensor(expected))
        penalty.backward()

        gradients = {"conv_dna.weight": 0.4, "transformer.1.weight": 0.2}
        gradients.update({f"_heads.{head}.weight": value for head, value in head_gradients.items()})
        for name, parameter in small_borzoi_kernels.named_parameters():
            if name in gradients:
                torch.testing.assert_close(parameter.grad, torch.full_like(parameter, gradients[name]))
            else:
                assert parameter.grad is None, name

    def test_default_has_no_kernel_penalty(self, small_borzoi_kernels) -> None:
        wrapper = _ones_wrapper()
        torch.testing.assert_close(KernelL2()(wrapper), torch.tensor(0.0))

    def test_pretrained_model_keeps_regularization_disabled(self, small_borzoi_kernels, monkeypatch, tmp_path) -> None:
        small_borzoi_kernels._heads = torch.nn.ModuleDict(
            {"human": torch.nn.Conv1d(1, 1, 1), "mouse": torch.nn.Conv1d(1, 2, 1)}
        )
        _fill_ones(small_borzoi_kernels)
        for species, tracks in {"human": 1, "mouse": 2}.items():
            rows = "".join(f"t{i}\ttrack {i}\n" for i in range(tracks))
            (tmp_path / f"targets_{species}.txt").write_text("identifier\tdescription\n" + rows)
        monkeypatch.setattr(
            _borzoi_loading, "load_verified_borzoi", lambda *args, **kwargs: (small_borzoi_kernels, None)
        )
        wrapper = BorzoiWrapper.from_pretrained(targets_dir=tmp_path, input_length=8, bin_size=1, output_bins=8)
        torch.testing.assert_close(KernelL2()(wrapper), torch.tensor(0.0))
        torch.testing.assert_close(KernelL2({"l2": {"kernels": 0.2}})(wrapper), torch.tensor(1.1))

    def test_adapter_regularizes_only_the_replacement_head_and_backbone(self, small_borzoi_kernels) -> None:
        wrapper = _ones_wrapper()
        old_head = small_borzoi_kernels._heads["human"]
        adapter = BorzoiAdapter(wrapper, num_tracks=3, species="human")
        with torch.no_grad():
            small_borzoi_kernels._heads["human"].weight.fill_(2)
        penalty = KernelL2({"l2": {"kernels": 0.2, "transformer": 0.1}})(adapter)
        torch.testing.assert_close(penalty, torch.tensor(3.3))
        penalty.backward()
        torch.testing.assert_close(
            small_borzoi_kernels._heads["human"].weight.grad,
            torch.full_like(small_borzoi_kernels._heads["human"].weight, 0.8),
        )
        assert old_head.weight.grad is None
        assert small_borzoi_kernels._heads["mouse"].weight.grad is None

    @pytest.mark.parametrize("prefix", ["train", "val"])
    @pytest.mark.parametrize("active", [["human"], ["human", "mouse"]])
    def test_multi_species_objective_weights_only_active_heads(
        self, small_borzoi_kernels, monkeypatch, prefix, active
    ) -> None:
        wrapper = _ones_wrapper()
        wrapper.target_names = {"human": ["h"], "mouse": ["m0", "m1"]}
        module = BaseLightningModule(
            mode="multi-species",
            species=["human", "mouse"],
            target_names=wrapper.target_names,
            model_config={},
            optimizer_config={},
            scheduler_config=None,
            loss_fn_config=None,
            learning_rate=1e-3,
            train_metrics_config=[],
            val_metrics_config=[],
            network=wrapper,
            loss_fn=torch.nn.MSELoss(),
            regularization_config={"l2": {"kernels": 0.2, "transformer": 0.1}},
        )
        batch = {
            species: {
                "seq": torch.zeros(1, 8, dtype=torch.long),
                "target": torch.full((1, 8, wrapper.output_heads[species]), float(species == "mouse")),
                "content_mask": torch.ones(1, 8, dtype=torch.bool),
            }
            for species in active
        }
        logged = {}
        monkeypatch.setattr(module, "log", lambda name, value, **kw: logged.__setitem__(name, value))
        objective = module.training_step(batch, 0) if prefix == "train" else module.validation_step(batch, 0)
        expected_penalty = 1.1 if len(active) == 1 else 1.2
        expected_data = 9.0 if len(active) == 1 else 6.5
        expected_log = 9.0 if len(active) == 1 else (9.0 + 2 * 4.0) / 3
        torch.testing.assert_close(objective, torch.tensor(expected_data + expected_penalty))
        torch.testing.assert_close(logged[f"{prefix}__loss"], torch.tensor(expected_log))
        torch.testing.assert_close(logged[f"{prefix}__regularization_loss"], torch.tensor(expected_penalty))
        objective.backward()
        torch.testing.assert_close(
            small_borzoi_kernels.transformer[1].weight.grad,
            torch.full_like(small_borzoi_kernels.transformer[1].weight, 0.2),
        )
        if len(active) == 1:
            assert small_borzoi_kernels._heads["mouse"].weight.grad is None


@pytest.fixture
def mock_borzoi_from_hparams():
    """Patch Borzoi.from_hparams with a small fake trunk that returns 8 bins."""
    with patch("regrex.models.borzoi.Borzoi.from_hparams") as mock:
        mock.return_value = _FakeBorzoiTrunk()
        yield mock


@pytest.fixture
def mock_borzoi_multi_species(mock_borzoi_from_hparams):
    """The same fake trunk; the wrapper attaches one head per species."""
    return mock_borzoi_from_hparams


class TestModelProperties:
    """Test model property accessors."""

    def test_input_length_property(self, mock_borzoi_from_hparams):
        """Test input_length property."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)
        assert wrapper.input_length == 256

    def test_bin_size_property(self, mock_borzoi_from_hparams):
        """Test bin_size property."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)
        assert wrapper.bin_size == 32

    def test_output_bins_property(self, mock_borzoi_from_hparams):
        """Test output_bins property."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)
        assert wrapper.output_bins == 8

    def test_output_length_bp_property(self, mock_borzoi_from_hparams):
        """Test output_length_bp computed property."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)
        # output_bins * bin_size
        assert wrapper.output_length_bp == 8 * 32
        assert wrapper.output_length_bp == 256

    def test_receptive_field_property(self, mock_borzoi_from_hparams):
        """Test receptive_field property."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)
        # Should equal input_length for Borzoi
        assert wrapper.receptive_field == 256

    def test_default_bin_size(self, mock_borzoi_from_hparams):
        """Test default bin_size when not specified."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, output_bins=8)
        assert wrapper.bin_size == 32  # Default

    def test_default_output_bins(self, mock_borzoi_from_hparams):
        """Test default output_bins when not specified."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=524288, bin_size=32)
        assert wrapper.output_bins == 6144  # BORZOI_DEFAULT_OUTPUT_BINS

    def test_custom_parameters(self, mock_borzoi_from_hparams):
        """Test custom bin_size and output_bins."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=262144, bin_size=64, output_bins=4096)
        assert wrapper.input_length == 262144
        assert wrapper.bin_size == 64
        assert wrapper.output_bins == 4096
        assert wrapper.output_length_bp == 4096 * 64


class TestForwardPass:
    """Test forward pass and input validation."""

    def test_basic_forward_pass(self, mock_borzoi_from_hparams):
        """Test basic forward pass with correct input size."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        seq = torch.randn(2, 256, NUM_BASES)  # [B, L, NUM_BASES]
        output = wrapper.forward(seq)

        # Should return single-species output (not dict)
        assert isinstance(output, torch.Tensor)
        assert output.shape == (2, 8, 4)

    def test_forward_pass_multi_species(self, mock_borzoi_multi_species):
        """Test forward pass with multi-species output."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 4, "mouse": 4},  # Multi-species output_heads
            input_length=256,
            bin_size=32,
            output_bins=8,
        )

        seq = torch.randn(2, 256, NUM_BASES)
        output = wrapper.forward(seq)

        # Should return dict for multi-species
        assert isinstance(output, dict)
        assert "human" in output
        assert "mouse" in output
        assert output["human"].shape == (2, 8, 4)
        assert output["mouse"].shape == (2, 8, 4)

    def test_input_length_validation(self, mock_borzoi_from_hparams):
        """Test input length validation."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        # Wrong input length
        seq = torch.randn(2, 50, NUM_BASES)

        with pytest.raises(ValueError, match="Input sequence length .* does not match"):
            wrapper.forward(seq)

    def test_forward_with_correct_input(self, mock_borzoi_from_hparams):
        """Test that correct input length passes validation."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        seq = torch.randn(1, 256, NUM_BASES)
        output = wrapper.forward(seq)

        assert output.shape == (1, 8, 4)

    def test_integer_input_conversion(self, mock_borzoi_from_hparams):
        """Test that integer-encoded input is converted to one-hot."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        # Integer-encoded input [B, L]
        seq = torch.randint(0, NUM_BASES, (2, 256))
        output = wrapper.forward(seq)

        assert output.shape == (2, 8, 4)


class TestPredictOnSequence:
    """Test predict_on_sequence method."""

    def test_predict_without_extraction(self, mock_borzoi_from_hparams):
        """Test predict_on_sequence without signal extraction."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        seq = torch.randn(1, 256, NUM_BASES)
        # The 128 bp input holds a 64 bp region centred with 32 bp of context on each side.
        metadata = {"original_length": 64, "left_pad": 32, "right_pad": 32}

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=False)

        # Should return full output
        assert output.shape == (1, 8, 4)
        assert info["extracted_design"] is False
        assert "bin_mapping" in info
        assert "metadata" in info

    def test_predict_with_extraction(self, mock_borzoi_from_hparams):
        """Test predict_on_sequence with signal extraction."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        seq = torch.randn(1, 256, NUM_BASES)
        # 64bp region = 2 bins at 32bp/bin (Borzoi output covers 256bp)
        # Center the region: left_pad = (256 - 64) / 2 = 96
        metadata = {
            "original_length": 64,
            "left_pad": 96,  # Centered within output range
            "right_pad": 96,
        }

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        # Should extract only 2 bins
        assert output.shape == (1, 2, 4)
        assert info["extracted_design"] is True
        assert info["bin_mapping"]["design_bins_count"] == 2

    def test_predict_multi_species_without_species_arg(self, mock_borzoi_multi_species):
        """Test multi-species prediction returning all species."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 4, "mouse": 4},  # Multi-species output_heads
            input_length=256,
            bin_size=32,
            output_bins=8,
        )

        seq = torch.randn(1, 256, NUM_BASES)
        metadata = {"original_length": 64, "left_pad": 96}

        output, info = wrapper.predict_on_sequence(seq, metadata, species=None, extract_design=True)

        # Should return dict with all species
        assert isinstance(output, dict)
        assert "human" in output
        assert "mouse" in output
        assert output["human"].shape == (1, 2, 4)
        assert output["mouse"].shape == (1, 2, 4)

    def test_predict_multi_species_specific_species(self, mock_borzoi_multi_species):
        """Test multi-species prediction for specific species."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 4, "mouse": 4},  # Multi-species output_heads
            input_length=256,
            bin_size=32,
            output_bins=8,
        )

        seq = torch.randn(1, 256, NUM_BASES)
        metadata = {"original_length": 64, "left_pad": 96}

        output, info = wrapper.predict_on_sequence(seq, metadata, species="human", extract_design=True)

        # Should return tensor for single species
        assert isinstance(output, torch.Tensor)
        assert output.shape == (1, 2, 4)

    def test_predict_invalid_species(self, mock_borzoi_multi_species):
        """Test error when requesting invalid species."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 4, "mouse": 4},  # Multi-species output_heads
            input_length=256,
            bin_size=32,
            output_bins=8,
        )

        seq = torch.randn(1, 256, NUM_BASES)
        metadata = {"original_length": 64, "left_pad": 96}

        with pytest.raises(ValueError, match="Species .* not in model outputs"):
            wrapper.predict_on_sequence(seq, metadata, species="dog", extract_design=True)

    def test_predict_batch(self, mock_borzoi_from_hparams):
        """Test prediction on batch of sequences."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        batch_size = 5
        seq = torch.randn(batch_size, 256, NUM_BASES)
        # Left pad within valid output range
        metadata = {"original_length": 128, "left_pad": 64}

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        # 128bp = 4 bins at 32bp/bin
        assert output.shape == (batch_size, 4, 4)

    def test_predict_different_sequence_lengths(self, mock_borzoi_from_hparams):
        """Test prediction with different sequence lengths."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        seq = torch.randn(1, 256, NUM_BASES)

        # Test with different original_length values
        # left_pad aligned to bin boundaries for exact bin counts
        test_cases = [
            (32, 64, 1),  # 1 bin
            (64, 64, 2),  # 2 bins
            (96, 64, 3),  # 3 bins
            (128, 32, 4),  # 4 bins
            (256, 0, 8),  # 8 bins (full output)
        ]

        for original_length, left_pad, expected_bins in test_cases:
            metadata = {"original_length": original_length, "left_pad": left_pad}

            output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

            assert output.shape == (1, expected_bins, 4), (
                f"Failed for length {original_length}: got {output.shape}, expected (1, {expected_bins}, 4)"
            )
            assert info["bin_mapping"]["design_bins_count"] == expected_bins


class TestBinMapping:
    """Test bin mapping information."""

    def test_bin_mapping_returned(self, mock_borzoi_from_hparams):
        """Test that bin mapping info is returned."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        seq = torch.randn(1, 256, NUM_BASES)
        metadata = {"original_length": 64, "left_pad": 96}

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        bin_mapping = info["bin_mapping"]
        assert "design_bin_start" in bin_mapping
        assert "design_bin_end" in bin_mapping
        assert "design_bins_count" in bin_mapping
        assert "bin_size" in bin_mapping
        assert "total_bins" in bin_mapping

    def test_bin_mapping_calculations(self, mock_borzoi_from_hparams):
        """Test bin mapping calculations are correct."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        seq = torch.randn(1, 256, NUM_BASES)
        # 128bp centered = 4 bins at 32bp/bin
        # Center within output range (256bp): left_pad = (256 - 128) / 2 = 64
        left_pad = (256 - 128) // 2
        left_pad = (left_pad // 32) * 32  # Align to bins

        metadata = {"original_length": 128, "left_pad": left_pad}

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        bin_mapping = info["bin_mapping"]
        assert bin_mapping["design_bins_count"] == 4
        assert bin_mapping["bin_size"] == 32
        assert bin_mapping["total_bins"] == 8

        # Check that bins are reasonably positioned (not at edges)
        bin_start = bin_mapping["design_bin_start"]
        bin_end = bin_mapping["design_bin_end"]
        # Should be within the output range
        assert 0 <= bin_start < bin_end <= 8
        # Should occupy a reasonable portion near center
        assert bin_start > 0  # Not too close to start
        assert bin_end < 8  # Not too close to end


class TestMetadata:
    """Test metadata handling."""

    def test_metadata_preserved(self, mock_borzoi_from_hparams):
        """Test that original metadata is preserved in output."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        seq = torch.randn(1, 256, NUM_BASES)
        metadata = {
            "original_length": 64,
            "left_pad": 96,
            "right_pad": 96,
            "region": "chr1:1000-1256",
            "strand": "+",
        }

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        # Original metadata should be preserved
        assert info["metadata"] == metadata
        assert info["metadata"]["region"] == "chr1:1000-1256"
        assert info["metadata"]["strand"] == "+"

    def test_metadata_with_custom_fields(self, mock_borzoi_from_hparams):
        """Test that custom metadata fields are preserved."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        seq = torch.randn(1, 256, NUM_BASES)
        metadata = {
            "original_length": 64,
            "left_pad": 96,
            "custom_field": "custom_value",
            "another_field": 42,
        }

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        assert info["metadata"]["custom_field"] == "custom_value"
        assert info["metadata"]["another_field"] == 42


class TestForwardOnehot:
    """Test forward_onehot method for differentiable generation."""

    def test_forward_onehot_single_species(self, mock_borzoi_from_hparams):
        """Test forward_onehot for single-species model."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        seq = torch.randn(2, 256, 4, requires_grad=True)
        output = wrapper.forward_onehot(seq)

        assert output.shape == (2, 8, 4)
        assert output.requires_grad  # Should preserve gradient

    def test_forward_onehot_multi_species(self, mock_borzoi_multi_species):
        """Test forward_onehot for multi-species model."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 4, "mouse": 4},
            input_length=512,
            bin_size=32,
            output_bins=8,
        )

        seq = torch.randn(2, 512, 4, requires_grad=True)
        output = wrapper.forward_onehot(seq, species="human")

        assert output.shape == (2, 8, 4)
        assert output.requires_grad

    def test_forward_onehot_multi_species_no_species_arg(self, mock_borzoi_multi_species):
        """Test that forward_onehot raises error when species not specified for multi-species."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 4, "mouse": 4},
            input_length=512,
            bin_size=32,
            output_bins=8,
        )

        seq = torch.randn(2, 512, NUM_BASES)

        with pytest.raises(ValueError, match="Multi-species model requires 'species' argument"):
            wrapper.forward_onehot(seq)

    def test_forward_onehot_invalid_species(self, mock_borzoi_multi_species):
        """Test error when specifying invalid species."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 4, "mouse": 4},
            input_length=512,
            bin_size=32,
            output_bins=8,
        )

        seq = torch.randn(2, 512, NUM_BASES)

        with pytest.raises(ValueError, match="Species .* not in model outputs"):
            wrapper.forward_onehot(seq, species="dog")


class TestTargetNames:
    """Test target_names property."""

    def test_target_names_single_species(self, mock_borzoi_from_hparams):
        """Test target_names for single-species model."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        target_names = ["track1", "track2", "track3"]
        wrapper.target_names = target_names

        assert wrapper.target_names == target_names
        assert isinstance(wrapper.target_names, list)

    def test_target_names_multi_species(self, mock_borzoi_multi_species):
        """Test target_names for multi-species model."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 4, "mouse": 4},
            input_length=512,
            bin_size=32,
            output_bins=8,
        )

        target_names = {
            "human": ["h_track1", "h_track2"],
            "mouse": ["m_track1", "m_track2"],
        }
        wrapper.target_names = target_names

        assert wrapper.target_names == target_names
        assert isinstance(wrapper.target_names, dict)
        assert "human" in wrapper.target_names
        assert "mouse" in wrapper.target_names


class TestInheritance:
    """Test that BorzoiWrapper properly inherits from BaseModel."""

    def test_inherits_from_base_model(self, mock_borzoi_from_hparams):
        """Test that BorzoiWrapper inherits from BaseModel."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        assert isinstance(wrapper, BaseModel)

    def test_required_properties_exist(self, mock_borzoi_from_hparams):
        """Test that all required BaseModel properties are implemented."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        # All these properties should exist and be accessible
        assert hasattr(wrapper, "input_length")
        assert hasattr(wrapper, "bin_size")
        assert hasattr(wrapper, "output_bins")
        assert hasattr(wrapper, "target_names")
        assert hasattr(wrapper, "receptive_field")

        # Test they return valid values
        assert wrapper.input_length == 256
        assert wrapper.bin_size == 32
        assert wrapper.output_bins == 8
        assert wrapper.receptive_field == 256


class TestCreateBorzoi:
    """Test the create_borzoi factory function."""

    def test_create_borzoi_single_species(self, mock_borzoi_from_hparams):
        """Test creating single-species Borzoi model."""
        from regrex.models.borzoi import create_borzoi

        target_names = ["track1", "track2", "track3"]
        wrapper = create_borzoi(
            target_names=target_names,
            input_length=512,
            bin_size=32,
            output_bins=8,
        )

        assert isinstance(wrapper, BorzoiWrapper)
        assert wrapper.target_names == target_names
        assert wrapper.output_heads == {"head": 3}

    def test_create_borzoi_multi_species(self, mock_borzoi_multi_species):
        """Test creating multi-species Borzoi model."""
        from regrex.models.borzoi import create_borzoi

        target_names = {
            "human": ["h1", "h2", "h3"],
            "mouse": ["m1", "m2", "m3", "m4"],
        }
        wrapper = create_borzoi(
            target_names=target_names,
            species_list=["human", "mouse"],
            input_length=512,
            bin_size=32,
            output_bins=8,
        )

        assert isinstance(wrapper, BorzoiWrapper)
        assert wrapper.target_names == target_names
        assert wrapper.output_heads == {"human": 3, "mouse": 4}

    def test_create_borzoi_infers_species_list(self, mock_borzoi_multi_species):
        """Test that create_borzoi infers species_list from target_names dict."""
        from regrex.models.borzoi import create_borzoi

        target_names = {
            "human": ["h1", "h2"],
            "mouse": ["m1", "m2"],
        }
        wrapper = create_borzoi(
            target_names=target_names,
            input_length=512,
            bin_size=32,
            output_bins=8,
        )

        assert wrapper.output_heads == {"human": 2, "mouse": 2}


class TestModelDimParameter:
    """Test the dim parameter that controls transformer feature dimension."""

    def test_dim_defaults_to_1536(self, mock_borzoi_from_hparams):
        """Test that dim defaults to 1536 when not specified."""
        _wrapper = BorzoiWrapper(
            output_heads={"head": 4},
            input_length=512,
            bin_size=32,
            output_bins=16,
        )

        # Check that Borzoi.from_hparams was called with the default dim=1536
        call_kwargs = mock_borzoi_from_hparams.call_args[1]
        assert call_kwargs["dim"] == 1536, "Should default to 1536 feature dimension"

    def test_dim_explicit_value(self, mock_borzoi_from_hparams):
        """Test that dim can be set explicitly."""
        _wrapper = BorzoiWrapper(
            output_heads={"head": 4},
            dim=2048,  # Explicit feature dimension
            input_length=512,
            bin_size=32,
            output_bins=16,
        )

        # Check that Borzoi.from_hparams was called with the explicit dim
        call_kwargs = mock_borzoi_from_hparams.call_args[1]
        assert call_kwargs["dim"] == 2048, "Should use explicit dim value"

    def test_dim_parameter_passed_to_borzoi(self, mock_borzoi_from_hparams):
        """Test that an explicit dim value is forwarded to borzoi-pytorch."""
        _wrapper = BorzoiWrapper(
            output_heads={"head": 4},
            dim=2048,
            input_length=512,
            bin_size=32,
            output_bins=16,
        )

        # Verify the explicit dim is passed through to Borzoi.from_hparams
        call_kwargs = mock_borzoi_from_hparams.call_args[1]
        assert call_kwargs["dim"] == 2048, "Explicit dim should be forwarded to borzoi-pytorch"
        # bins_to_return is separate from dim
        assert call_kwargs["bins_to_return"] == 16, "bins_to_return should match output_bins"

    def test_backward_compatibility_small_dim(self, mock_borzoi_from_hparams):
        """Test backward compatibility when dim matches expected feature dimension."""
        _wrapper = BorzoiWrapper(
            output_heads={"head": 4},
            dim=1536,  # Old configs might have this
            input_length=196608,
            bin_size=128,
            output_bins=1536,
        )

        # Should still default to 1536 for feature dimension
        call_kwargs = mock_borzoi_from_hparams.call_args[1]
        assert call_kwargs["dim"] == 1536

    def test_bins_to_return_uses_output_bins(self, mock_borzoi_from_hparams):
        """Test that bins_to_return is set from output_bins, not dim."""
        _wrapper = BorzoiWrapper(
            output_heads={"head": 4},
            dim=16384,
            input_length=512,
            bin_size=32,
            output_bins=16,
        )

        call_kwargs = mock_borzoi_from_hparams.call_args[1]
        assert call_kwargs["bins_to_return"] == 16, "bins_to_return should match output_bins"


class TestFlashAttention:
    """use_flash_attention builds flashzoi attention, and fails without flash-attn."""

    def test_disabled_by_default(self, mock_borzoi_from_hparams):
        """flashed kwarg should not be passed when use_flash_attention is False."""
        BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)

        call_kwargs = mock_borzoi_from_hparams.call_args[1]
        assert "flashed" not in call_kwargs

    def test_raises_when_flash_attn_is_not_installed(self, mock_borzoi_from_hparams):
        """Requesting flashzoi without flash-attn fails instead of building standard Borzoi."""
        with patch.dict(sys.modules, {"flash_attn": None}):  # `import flash_attn` raises ImportError
            with pytest.raises(ImportError, match="use_flash_attention=True needs flash-attn"):
                BorzoiWrapper(
                    output_heads={"human": 4},
                    input_length=512,
                    bin_size=32,
                    output_bins=8,
                    use_flash_attention=True,
                )
        mock_borzoi_from_hparams.assert_not_called()

    def test_raises_when_flash_attn_import_breaks(self, mock_borzoi_from_hparams):
        """A flash-attn build that fails to load (e.g. ABI mismatch, OSError) also fails loudly."""
        real_import = __import__

        def broken_import(name, *args, **kwargs):
            if name == "flash_attn":
                raise OSError("undefined symbol: _ZN3c10")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=broken_import):
            with pytest.raises(ImportError, match="undefined symbol"):
                BorzoiWrapper(
                    output_heads={"human": 4},
                    input_length=512,
                    bin_size=32,
                    output_bins=8,
                    use_flash_attention=True,
                )
        mock_borzoi_from_hparams.assert_not_called()

    def test_enables_flashed_when_available(self, mock_borzoi_from_hparams):
        """Should forward flashed=True to Borzoi.from_hparams when flash-attn is installed."""
        with patch.dict(sys.modules, {"flash_attn": Mock()}):
            BorzoiWrapper(
                output_heads={"human": 4},
                input_length=512,
                bin_size=32,
                output_bins=8,
                use_flash_attention=True,
            )

        call_kwargs = mock_borzoi_from_hparams.call_args[1]
        assert call_kwargs["flashed"] is True


class TestPredictOnDesign:
    """Test inherited BaseModel.predict_on_design for BorzoiWrapper.

    Regression tests for a bug where a declared ``output_bins`` larger than the
    model's actual output caused silent NaN in ``predict_on_design`` (the design
    slice landed outside the true bin range). The guard raises instead.
    """

    def test_short_design_no_nan(self, mock_borzoi_from_hparams):
        """Short design (<< input_length) should not produce NaN."""
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=256, bin_size=32, output_bins=8)
        wrapper.eval()

        # 32bp design in a 256bp model
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 32)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        with torch.no_grad():
            y = wrapper.predict_on_design(x, reduce="mean", species="human")

        assert y.shape == (1, 4)
        assert not torch.isnan(y).any(), "predict_on_design produced NaN for short sequence"

    def test_output_bins_mismatch_raises(self, mock_borzoi_from_hparams):
        """When output_bins property doesn't match actual output, raise ValueError.

        Regression test: a declared ``output_bins`` larger than the model's
        actual output would give wrong bin indices and silent NaN for short design
        sequences, so the guard fails loudly.
        """
        # Mock returns 8 bins, but we claim 16 — simulates the mismatch
        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=512, bin_size=32, output_bins=16)
        wrapper.eval()

        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 32)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        with pytest.raises(ValueError, match="output_bins property"):
            with torch.no_grad():
                wrapper.predict_on_design(x, reduce="mean", species="human")

    def test_design_too_large_for_output_window(self, mock_borzoi_from_hparams):
        """Design longer than the model's output window should raise ValueError."""
        # Mock returns 8 bins → output window is 8 * 32 = 256 bp.
        # A 128bp input_length with 8 output bins → design = 128bp = 4 bins.
        # That fits. But if we force output to 2 bins, a 128bp design = 4 bins > 2.
        mock_borzoi_from_hparams.return_value = _FakeBorzoiTrunk(bins=2)  # only 2 bins

        wrapper = BorzoiWrapper(output_heads={"human": 4}, input_length=128, bin_size=32, output_bins=2)
        wrapper.eval()

        # 96bp → 3 bins at 32bp/bin, but output only has 2 bins
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 96)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        with pytest.raises(ValueError, match="exceeds model output"):
            with torch.no_grad():
                wrapper.predict_on_design(x, reduce="mean", species="human")


class TestGradientCheckpointing:
    """``use_checkpointing`` recomputes Borzoi activations in backward with unchanged outputs and gradients."""

    TINY = {"dim": 32, "depth": 2, "heads": 1, "input_length": 4096, "output_bins": 16}

    @staticmethod
    def _step(wrapper: BorzoiWrapper, tokens: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor], int]:
        """One forward/backward; returns the output, the parameter gradients and the bytes autograd kept."""
        kept = 0

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            nonlocal kept
            kept += tensor.numel() * tensor.element_size()
            return tensor

        wrapper.zero_grad()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            output = wrapper(tokens)
        if isinstance(output, dict):  # pretrained outputs stay species-keyed
            (output,) = output.values()
        output.square().mean().backward()
        grads = {name: param.grad.clone() for name, param in wrapper.named_parameters() if param.grad is not None}
        return output.detach(), grads, kept

    def _pair(self) -> tuple[BorzoiWrapper, BorzoiWrapper]:
        torch.manual_seed(0)
        plain = BorzoiWrapper(output_heads={"human": 3}, use_checkpointing=False, **self.TINY).eval()
        checkpointed = BorzoiWrapper(output_heads={"human": 3}, use_checkpointing=True, **self.TINY).eval()
        checkpointed.load_state_dict(plain.state_dict())
        return plain, checkpointed

    @pytest.mark.slow
    def test_same_outputs_and_gradients_with_less_kept_activation_memory(self) -> None:
        plain, checkpointed = self._pair()
        tokens = torch.randint(0, NUM_BASES, (2, self.TINY["input_length"]))
        out_plain, grads_plain, kept_plain = self._step(plain, tokens)
        out_ckpt, grads_ckpt, kept_ckpt = self._step(checkpointed, tokens)
        torch.testing.assert_close(out_ckpt, out_plain)
        assert grads_ckpt.keys() == grads_plain.keys() and grads_plain
        for name, grad in grads_plain.items():
            torch.testing.assert_close(grads_ckpt[name], grad, msg=name)
        assert kept_ckpt < kept_plain / 2, (kept_ckpt, kept_plain)

    @pytest.mark.slow
    def test_training_mode_updates_batchnorm_statistics_once(self) -> None:
        """In training mode (dropout, BatchNorm batch statistics) a step matches the plain model exactly,
        including the BatchNorm running statistics that the backward-pass recompute must not update again."""
        plain, checkpointed = self._pair()
        plain.train()
        checkpointed.train()
        tokens = torch.randint(0, NUM_BASES, (2, self.TINY["input_length"]))
        torch.manual_seed(1)
        out_plain, grads_plain, _ = self._step(plain, tokens)
        torch.manual_seed(1)
        out_ckpt, grads_ckpt, _ = self._step(checkpointed, tokens)
        torch.testing.assert_close(out_ckpt, out_plain)
        for name, grad in grads_plain.items():
            torch.testing.assert_close(grads_ckpt[name], grad, msg=name)
        buffers_plain = dict(plain.named_buffers())
        stats = [name for name in buffers_plain if "running_" in name or "num_batches_tracked" in name]
        assert stats
        for name, buffer in checkpointed.named_buffers():
            torch.testing.assert_close(buffer, buffers_plain[name], msg=name)
        assert all(m.momentum == 0.1 for m in checkpointed.modules() if isinstance(m, torch.nn.BatchNorm1d))

    @pytest.mark.slow
    def test_disable_gradient_checkpointing_keeps_activations_again(self) -> None:
        plain, checkpointed = self._pair()
        tokens = torch.randint(0, NUM_BASES, (1, self.TINY["input_length"]))
        checkpointed.disable_gradient_checkpointing()
        assert checkpointed.model.use_checkpointing is False
        assert self._step(checkpointed, tokens)[2] == self._step(plain, tokens)[2]

    def test_setting_round_trips_and_is_reported(self) -> None:
        plain, checkpointed = self._pair()
        assert plain.gradient_checkpointing is False and checkpointed.gradient_checkpointing is True
        checkpointed.set_gradient_checkpointing(False)
        assert checkpointed.gradient_checkpointing is False and checkpointed.model.use_checkpointing is False
        checkpointed.set_gradient_checkpointing(True)
        assert checkpointed.gradient_checkpointing is True and checkpointed.model.use_checkpointing is True

    def test_adapter_reports_and_switches_the_backbone_setting(self) -> None:
        """A BorzoiAdapter has no switch of its own; attribution's scope must reach the wrapped Borzoi."""
        from regrex.interpretation.tangermeme.wrappers import gradient_checkpointing_disabled

        _, checkpointed = self._pair()
        adapter = BorzoiAdapter(checkpointed, num_tracks=2, species="human")
        assert adapter.gradient_checkpointing is True

        with gradient_checkpointing_disabled(adapter):
            assert checkpointed.model.use_checkpointing is False
            assert adapter.gradient_checkpointing is False
        assert checkpointed.model.use_checkpointing is True and adapter.gradient_checkpointing is True

    def test_parameter_names_are_unchanged(self) -> None:
        plain, checkpointed = self._pair()
        assert list(checkpointed.state_dict()) == list(plain.state_dict())

    @pytest.mark.slow
    def test_per_target_input_gradients_from_one_forward(self) -> None:
        """Attribution takes one input gradient per track from a single forward (``retain_graph=True``);
        every backward recomputes the checkpointed blocks and must match the plain model."""
        plain, checkpointed = self._pair()
        onehot = torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (2, self.TINY["input_length"])), NUM_BASES)
        per_model = []
        for wrapper in (plain, checkpointed):
            x = onehot.float().requires_grad_()
            output = wrapper.forward_onehot(x)
            tracks = output.shape[-1]
            per_model.append(
                [torch.autograd.grad(output[..., c].sum(), x, retain_graph=c < tracks - 1)[0] for c in range(tracks)]
            )
        for grad_ckpt, grad_plain in zip(per_model[1], per_model[0], strict=True):
            torch.testing.assert_close(grad_ckpt, grad_plain)

    @pytest.mark.slow
    def test_checkpointing_survives_deepcopy_and_pickle(self) -> None:
        import copy
        import pickle

        plain, checkpointed = self._pair()
        tokens = torch.randint(0, NUM_BASES, (1, self.TINY["input_length"]))
        out_plain, grads_plain, kept_plain = self._step(plain, tokens)
        for clone in (copy.deepcopy(checkpointed), pickle.loads(pickle.dumps(checkpointed))):
            out_clone, grads_clone, kept_clone = self._step(clone, tokens)
            torch.testing.assert_close(out_clone, out_plain)
            for name, grad in grads_plain.items():
                torch.testing.assert_close(grads_clone[name], grad, msg=name)
            assert kept_clone < kept_plain / 2, (kept_clone, kept_plain)

    @pytest.mark.slow
    def test_from_pretrained_checkpoints(self, tmp_path) -> None:
        torch.manual_seed(0)
        Borzoi.from_hparams(enable_human_head=True, bins_to_return=16, dim=32, depth=1, heads=1).save_pretrained(
            tmp_path / "a"
        )
        tokens = torch.randint(0, NUM_BASES, (1, self.TINY["input_length"]))
        kept = {}
        for enabled in (False, True):
            wrapper = BorzoiWrapper.from_pretrained(
                str(tmp_path / "a"), input_length=self.TINY["input_length"], output_bins=16, use_checkpointing=enabled
            )
            kept[enabled] = self._step(wrapper, tokens)[2]
        # Less saving than the scratch model: the uncheckpointed 7,611-track head output is a large share.
        assert kept[True] < 0.6 * kept[False], kept

    @pytest.mark.slow
    @pytest.mark.skipif(torch.cuda.device_count() < 2, reason="DataParallel replication needs two CUDA devices")
    def test_data_parallel_replicas_checkpoint_their_own_parameters(self) -> None:
        """Each DataParallel replica must recompute with its own device's parameters."""
        plain, checkpointed = self._pair()
        plain, checkpointed = plain.cuda(0), checkpointed.cuda(0)
        tokens = torch.randint(0, NUM_BASES, (2, self.TINY["input_length"]), device="cuda:0")
        out_plain, grads_plain, _ = self._step(plain, tokens)
        parallel = torch.nn.DataParallel(checkpointed, device_ids=[0, 1])
        parallel.zero_grad()
        out_parallel = parallel(tokens)
        out_parallel.square().mean().backward()
        # Each GPU runs half the batch, so its kernels round differently from the one-GPU
        # reference; a replica bound to the original module fails with a device mismatch instead.
        close = {"rtol": 1e-4, "atol": 1e-4}
        torch.testing.assert_close(out_parallel.detach(), out_plain, **close)
        for name, param in checkpointed.named_parameters():
            if name in grads_plain:
                torch.testing.assert_close(param.grad, grads_plain[name], msg=name, **close)


class TestFreezingStructure:
    """Validate that freezing_structure paths match actual submodule names."""

    @pytest.mark.slow
    @pytest.mark.heavy("downloads the pretrained Borzoi weights from the Hugging Face Hub")
    def test_freezing_structure_names_are_valid(self):
        wrapper = BorzoiWrapper.from_pretrained()
        named = dict(wrapper.named_modules())
        for group, patterns in wrapper.freezing_structure.items():
            for pattern in patterns:
                assert any(name == pattern or name.startswith(pattern + ".") for name in named), (
                    f"freezing_structure group '{group}' pattern '{pattern}' matches no submodule"
                )


class TestRealBorzoiCrop:
    """The actual upstream crop is replaced so odd bin counts come out exact and centred."""

    TINY = {"dim": 32, "depth": 1, "heads": 1}

    def test_upstream_crop_loses_a_bin_for_odd_differences(self) -> None:
        bins = torch.arange(16, dtype=torch.float32).view(1, 16, 1)
        assert TargetLengthCrop(7)(bins).shape[1] == 6
        assert TargetLengthCrop(1)(bins).shape[1] == 0

    def test_wrapper_replaces_the_upstream_crop(self) -> None:
        from regrex.models.output_crop import ExactOutputCrop

        wrapper = BorzoiWrapper(output_heads={"human": 2}, input_length=524288, bin_size=32, output_bins=7, **self.TINY)
        assert isinstance(wrapper.model.crop, ExactOutputCrop)
        assert wrapper.model.crop.target_length == wrapper.output_bins == 7

    @pytest.mark.slow
    def test_real_forward_returns_the_central_declared_bins(self) -> None:
        """A real tiny Borzoi returns exactly 7 of its 256 bins: the central ones, [124, 131).

        8192 bp gives the same odd bin difference as the 524288 bp default at 1/64 of the
        CPU cost; the convolution tower's width does not shrink with the TINY options.

        The bins are checked where the forward pass crops them. The random model's output is
        nearly flat across bins, so comparing it with an uncropped run could not tell the
        central bins from their neighbours.
        """
        torch.manual_seed(0)
        wrapper = BorzoiWrapper(
            output_heads={"human": 2}, input_length=8192, bin_size=32, output_bins=7, **self.TINY
        ).eval()
        x = torch.randint(0, NUM_BASES, (1, 8192))
        seen: dict[str, torch.Tensor] = {}
        hook = wrapper.model.crop.register_forward_hook(
            lambda _module, args, output: seen.update(bins=args[0], kept=output)
        )
        with torch.no_grad():
            cropped = wrapper(x)
        hook.remove()
        assert cropped.shape == (1, 7, 2)
        assert seen["bins"].shape == (1, 256, self.TINY["dim"])
        start = (256 - 7) // 2
        central = seen["bins"][:, start : start + 7]
        assert not torch.equal(central, seen["bins"][:, start + 1 : start + 8])  # a one-bin shift is visible
        torch.testing.assert_close(seen["kept"], central, rtol=0, atol=0)

    def test_from_pretrained_declares_the_actual_crop(self, tmp_path) -> None:
        """``output_bins`` follows the crop the loaded artifact applies, and that crop becomes exact."""
        from borzoi_pytorch import Borzoi

        from regrex.models.output_crop import ExactOutputCrop

        Borzoi.from_hparams(bins_to_return=6144, **self.TINY).save_pretrained(tmp_path / "a")  # human_head.*
        wrapper = BorzoiWrapper.from_pretrained(str(tmp_path / "a"), output_bins=16384)
        assert wrapper.output_bins == 6144
        assert isinstance(wrapper.model.crop, ExactOutputCrop) and wrapper.model.crop.target_length == 6144


class TestUpstreamHeads:
    """RegRex keeps named heads under ``model._heads`` on top of upstream ``borzoi_pytorch.Borzoi``."""

    TINY = {"dim": 32, "depth": 1, "heads": 1}

    def test_scratch_model_has_only_named_heads(self) -> None:
        wrapper = BorzoiWrapper(output_heads={"human": 3, "mouse": 2}, input_length=8192, output_bins=7, **self.TINY)
        assert not hasattr(wrapper.model, "human_head") and not hasattr(wrapper.model, "mouse_head")
        head_keys = sorted(key for key in wrapper.state_dict() if "head" in key)
        assert head_keys == [f"model._heads.{s}.{p}" for s in ("human", "mouse") for p in ("bias", "weight")]
        assert wrapper.model._heads["human"].out_channels == 3
        assert wrapper.model._heads["mouse"].out_channels == 2

    @pytest.mark.slow
    @pytest.mark.parametrize("enabled", [("human",), ("mouse",), ("human", "mouse")])
    def test_upstream_artifact_heads_load_and_match_upstream_forward(self, tmp_path, enabled) -> None:
        """An artifact saved by upstream Borzoi (``human_head.*`` / ``mouse_head.*``) loads with its
        own head tensors, and each species' output equals upstream ``Borzoi.forward`` exactly."""
        torch.manual_seed(0)
        upstream = Borzoi.from_hparams(
            enable_human_head="human" in enabled, enable_mouse_head="mouse" in enabled, bins_to_return=16, **self.TINY
        ).eval()
        upstream.save_pretrained(tmp_path / "a")
        wrapper = BorzoiWrapper.from_pretrained(str(tmp_path / "a"), input_length=8192, output_bins=16).eval()
        assert list(wrapper.output_heads) == list(enabled) and not wrapper.is_single_head
        for species in enabled:
            saved = upstream.state_dict()[f"{species}_head.weight"]
            torch.testing.assert_close(wrapper.model._heads[species].weight, saved, rtol=0, atol=0)
        x = torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 8192)), NUM_BASES).float()
        with torch.no_grad():
            got = wrapper(x)
            for species in enabled:
                expected = upstream(x.transpose(1, 2), is_human=species == "human").transpose(1, 2)
                torch.testing.assert_close(got[species], expected, rtol=0, atol=0)
                torch.testing.assert_close(wrapper.forward_onehot(x, species=species), expected, rtol=0, atol=0)


def test_pretrained_model_config_uses_the_published_geometry():
    """`model=borzoi_pretrained` feeds the 524,288 bp window the published weights were trained on."""
    config = OmegaConf.load(Path(__file__).parents[2] / "conf" / "model" / "borzoi_pretrained.yaml")
    published = (BORZOI_DEFAULT_INPUT_LENGTH, BORZOI_DEFAULT_BIN_SIZE, BORZOI_DEFAULT_OUTPUT_BINS)
    assert (config.input_length, config.bin_size, config.output_bins) == published
