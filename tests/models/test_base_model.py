"""
Tests for BaseModel.predict_on_design() and forward_onehot().

Uses a minimal concrete subclass to test the abstract interface.
"""

import pytest
import torch

from regrex.models.base import BaseModel, CutPoint
from regrex.utils.sequence_encoding import NUM_BASES


class SimpleScalarModel(BaseModel):
    """
    Minimal model: takes integer-encoded (B, L), returns (B, 1, num_tracks).

    Always returns ones — sufficient for testing shape contracts.
    """

    def __init__(self, seq_len: int = 256, num_tracks: int = 3):
        super().__init__()
        self._seq_len = seq_len
        self._target_names = [f"track_{i}" for i in range(num_tracks)]
        # Dummy parameter so model has parameters
        self._dummy = torch.nn.Linear(1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        return torch.ones(B, 1, len(self._target_names), device=x.device)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        B = x.shape[0]
        return torch.ones(B, 1, len(self._target_names), device=x.device)

    @property
    def target_names(self) -> list[str]:
        return self._target_names

    @property
    def input_length(self) -> int:
        return self._seq_len

    @property
    def bin_size(self) -> int:
        return 1

    @property
    def output_bins(self) -> int:
        return 1


class SimpleBinnedModel(BaseModel):
    """
    Minimal binned model: takes integer-encoded (B, L), returns (B, output_bins, num_tracks).

    Returns constant values per bin for shape testing.
    """

    def __init__(
        self,
        seq_len: int = 1024,
        num_tracks: int = 4,
        bin_size: int = 128,
        output_bins: int = 8,
    ):
        super().__init__()
        self._seq_len = seq_len
        self._target_names = [f"track_{i}" for i in range(num_tracks)]
        self._bin_size = bin_size
        self._output_bins = output_bins
        self._dummy = torch.nn.Linear(1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        # Return incrementing values per bin so we can verify extraction
        bins = torch.arange(self._output_bins, device=x.device, dtype=torch.float32)
        out = bins.unsqueeze(0).unsqueeze(-1).expand(B, -1, len(self._target_names))
        return out.clone()

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        B = x.shape[0]
        bins = torch.arange(self._output_bins, device=x.device, dtype=torch.float32)
        out = bins.unsqueeze(0).unsqueeze(-1).expand(B, -1, len(self._target_names))
        return out.clone()

    @property
    def target_names(self) -> list[str]:
        return self._target_names

    @property
    def input_length(self) -> int:
        return self._seq_len

    @property
    def bin_size(self) -> int:
        return self._bin_size

    @property
    def output_bins(self) -> int:
        return self._output_bins


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPredictOnDesignScalar:
    """Test predict_on_design for scalar (output_bins=1) models."""

    def test_output_shape_with_reduce(self):
        """Scalar model with reduce='mean' -> (B, num_tracks)."""
        model = SimpleScalarModel(seq_len=256, num_tracks=3)
        model.eval()

        # Design sequence shorter than input_length
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (2, 128)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )  # (B, NUM_BASES, 128)

        y = model.predict_on_design(x, reduce="mean")
        assert y.shape == (2, 3)

    def test_output_shape_no_reduce(self):
        """Scalar model with reduce=None -> (B, 1, num_tracks)."""
        model = SimpleScalarModel(seq_len=256, num_tracks=3)
        model.eval()

        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 128)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        y = model.predict_on_design(x, reduce=None)
        assert y.shape == (1, 1, 3)

    def test_target_tracks_subset(self):
        """Selecting specific tracks reduces the last dimension."""
        model = SimpleScalarModel(seq_len=256, num_tracks=5)
        model.eval()

        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 128)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        y = model.predict_on_design(x, target_tracks=[0, 2], reduce="mean")
        assert y.shape == (1, 2)

    def test_design_length_equals_input_length(self):
        """When design_length == input_length, no padding needed."""
        model = SimpleScalarModel(seq_len=256, num_tracks=2)
        model.eval()

        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 256)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        y = model.predict_on_design(x, reduce="mean")
        assert y.shape == (1, 2)


class TestPredictOnDesignBinned:
    """Test predict_on_design for binned (output_bins > 1) models."""

    def test_output_shape_with_reduce(self):
        """Binned model with reduce='mean' -> (B, n_tracks)."""
        model = SimpleBinnedModel(seq_len=1024, num_tracks=4, bin_size=128, output_bins=8)
        model.eval()

        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (2, 256)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )  # design_length=256

        y = model.predict_on_design(x, reduce="mean")
        assert y.shape == (2, 4)

    def test_output_shape_no_reduce(self):
        """Binned model with reduce=None -> (B, design_bins, n_tracks)."""
        model = SimpleBinnedModel(seq_len=1024, num_tracks=4, bin_size=128, output_bins=8)
        model.eval()

        # 256 bp / 128 bin_size = 2 design bins
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 256)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        y = model.predict_on_design(x, reduce=None)
        assert y.shape == (1, 2, 4)  # 2 design bins

    def test_reduce_modes(self):
        """All reduce modes produce correct shapes."""
        model = SimpleBinnedModel(seq_len=1024, num_tracks=4, bin_size=128, output_bins=8)
        model.eval()

        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 256)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        for mode in ["mean", "sum", "max"]:
            y = model.predict_on_design(x, reduce=mode)
            assert y.shape == (1, 4), f"Failed for reduce={mode}"

    def test_invalid_reduce_raises(self):
        """Invalid reduce mode raises ValueError."""
        model = SimpleBinnedModel()
        model.eval()

        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 256)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        with pytest.raises(ValueError, match="Unknown reduce mode"):
            model.predict_on_design(x, reduce="median")

    def test_bin_extraction_is_centered(self):
        """Extracted bins come from the center of the output."""
        model = SimpleBinnedModel(seq_len=1024, num_tracks=1, bin_size=128, output_bins=8)
        model.eval()

        # 256 bp / 128 = 2 design bins, total 8 bins -> center bins are [3, 4]
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 256)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        y = model.predict_on_design(x, reduce=None)
        # SimpleBinnedModel returns bin index as value: center_bin=4, start=3, end=5
        # So values should be [3.0, 4.0]
        assert y.shape == (1, 2, 1)
        assert y[0, 0, 0].item() == 3.0
        assert y[0, 1, 0].item() == 4.0

    def test_design_too_large_raises(self):
        """Design sequence longer than input_length raises ValueError."""
        model = SimpleBinnedModel(seq_len=1024, num_tracks=2, bin_size=128, output_bins=8)
        model.eval()

        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 2048)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        with pytest.raises(ValueError, match="exceeds target length"):
            model.predict_on_design(x)

    def test_non_bin_aligned_design_length(self):
        """Design length not a multiple of bin_size is padded to the next multiple."""
        model = SimpleBinnedModel(seq_len=1024, num_tracks=4, bin_size=128, output_bins=8)
        model.eval()

        # 300 bp is NOT a multiple of 128; adjusted_design_length should be 384 (3 bins)
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (2, 300)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )  # (B, NUM_BASES, 300)

        y = model.predict_on_design(x, reduce="mean")
        assert y.shape == (2, 4)

        y_no_reduce = model.predict_on_design(x, reduce=None)
        # 384 / 128 = 3 design bins
        assert y_no_reduce.shape == (2, 3, 4)
        torch.testing.assert_close(y_no_reduce[0, :, 0], torch.tensor([2.0, 3.0, 4.0]))

    def test_non_bin_aligned_input_has_correct_length(self):
        """Verify forward_onehot receives a tensor of exactly input_length."""

        class LengthCheckingModel(SimpleBinnedModel):
            """Model that asserts its input has the expected sequence length."""

            def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
                assert x.shape[1] == self.input_length, f"Expected input length {self.input_length}, got {x.shape[1]}"
                return super().forward_onehot(x, species=species)

        model = LengthCheckingModel(seq_len=1024, num_tracks=2, bin_size=128, output_bins=8)
        model.eval()

        # 500 bp -> adjusted to 512 (4 * 128)
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 500)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )
        # This would fail before the fix because the padded tensor would be
        # 1024 - 512 + 500 = 1012 instead of 1024
        y = model.predict_on_design(x, reduce="mean")
        assert y.shape == (1, 2)


class TestForwardOnehot:
    """Test the abstract forward_onehot interface."""

    def test_accepts_channels_last_onehot(self):
        """forward_onehot accepts (B, L, NUM_BASES) one-hot and returns correct shape."""
        model = SimpleScalarModel(seq_len=256, num_tracks=2)
        model.eval()

        x_padded = torch.nn.functional.one_hot(
            torch.randint(0, NUM_BASES, (1, 256)), num_classes=NUM_BASES
        ).float()  # (1, 256, NUM_BASES)

        out = model.forward_onehot(x_padded)
        assert out.shape == (1, 1, 2)


class TestModelSpec:
    """Test the .spec property and ModelSpec dataclass."""

    def test_spec_returns_model_spec(self):
        from regrex.models.base import ModelSpec

        model = SimpleScalarModel(seq_len=256, num_tracks=3)
        spec = model.spec
        assert isinstance(spec, ModelSpec)
        assert spec.input_length == 256
        assert spec.bin_size == 1

    def test_spec_binned_model(self):
        from regrex.models.base import ModelSpec

        model = SimpleBinnedModel(seq_len=1024, bin_size=128, output_bins=8)
        spec = model.spec
        assert isinstance(spec, ModelSpec)
        assert spec.input_length == 1024
        assert spec.bin_size == 128

    def test_spec_is_frozen(self):
        from dataclasses import FrozenInstanceError

        from regrex.models.base import ModelSpec

        spec = ModelSpec(input_length=100, bin_size=1)
        with pytest.raises(FrozenInstanceError):
            spec.input_length = 200

    def test_spec_equality(self):
        from regrex.models.base import ModelSpec

        s1 = ModelSpec(input_length=100, bin_size=1)
        s2 = ModelSpec(input_length=100, bin_size=1)
        s3 = ModelSpec(input_length=200, bin_size=1)
        assert s1 == s2
        assert s1 != s3


class FlooredBinnedModel(SimpleBinnedModel):
    """Binned model advertising an architectural floor above its window."""

    @property
    def min_input_length(self) -> int:
        return 2048


def _design(batch: int, length: int) -> torch.Tensor:
    """(B, 4, length) channels-first one-hot design."""
    return torch.nn.functional.one_hot(torch.randint(0, 4, (batch, length)), num_classes=4).float().permute(0, 2, 1)


class TestPredictOnDesignFill:
    """Fill-strategy configuration in predict_on_design."""

    def test_backward_compatible_padding_mode(self):
        model = SimpleBinnedModel(seq_len=1024, bin_size=128, output_bins=8)
        model.eval()
        y = model.predict_on_design(_design(1, 256), reduce="mean", padding_mode="N")
        assert y.shape == (1, 4)

    def test_fill_and_padding_mode_conflict_raises(self):
        from regrex.utils.fill_strategies import FillConfig

        model = SimpleBinnedModel(seq_len=1024, bin_size=128, output_bins=8)
        with pytest.raises(ValueError, match="either `padding_mode` or `fill`"):
            model.predict_on_design(_design(1, 256), padding_mode="N", fill=FillConfig(strategy="random"))

    def test_min_input_length_floor_raises(self):
        model = FlooredBinnedModel(seq_len=1024, bin_size=128, output_bins=8)
        model.eval()
        with pytest.raises(ValueError, match="below the architectural minimum context"):
            model.predict_on_design(_design(1, 256), reduce="mean")

    def test_default_min_input_length_is_bin_size(self):
        model = SimpleBinnedModel(seq_len=1024, bin_size=128, output_bins=8)
        assert model.min_input_length == 128

    def test_return_content_mask(self):
        model = SimpleBinnedModel(seq_len=1024, bin_size=128, output_bins=8)
        model.eval()
        y, mask = model.predict_on_design(_design(2, 256), reduce="mean", return_content_mask=True)
        assert y.shape == (2, 4)
        assert mask.shape == (2, 1024)
        assert int(mask[0].sum()) == 256

    def test_include_fill_changes_pooled_output(self):
        from regrex.utils.fill_strategies import FillConfig

        model = SimpleBinnedModel(seq_len=1024, bin_size=128, output_bins=8)
        model.eval()
        x = _design(1, 256)
        excl = model.predict_on_design(x, reduce="sum", fill=FillConfig(include_fill_in_signal=False))
        incl = model.predict_on_design(x, reduce="sum", fill=FillConfig(include_fill_in_signal=True))
        # bins carry increasing values (0..7): centre pair sums to 3+4=7, all bins to 28.
        torch.testing.assert_close(excl, torch.full((1, 4), 7.0))
        torch.testing.assert_close(incl, torch.full((1, 4), 28.0))

    def test_include_fill_shape_binned(self):
        from regrex.utils.fill_strategies import FillConfig

        model = SimpleBinnedModel(seq_len=1024, bin_size=128, output_bins=8)
        model.eval()
        y = model.predict_on_design(_design(1, 256), reduce=None, fill=FillConfig(include_fill_in_signal=True))
        assert y.shape == (1, 8, 4)  # all output bins

    def test_scalar_explicit_exclude_fill_raises(self):
        from regrex.utils.fill_strategies import FillConfig

        model = SimpleScalarModel(seq_len=256, num_tracks=3)
        model.eval()
        with pytest.raises(ValueError, match="not achievable for a scalar"):
            model.predict_on_design(_design(1, 128), fill=FillConfig(include_fill_in_signal=False))

    def test_scalar_default_and_include_ok(self):
        from regrex.utils.fill_strategies import FillConfig

        model = SimpleScalarModel(seq_len=256, num_tracks=3)
        model.eval()
        assert model.predict_on_design(_design(1, 128)).shape == (1, 3)
        assert model.predict_on_design(_design(1, 128), fill=FillConfig(include_fill_in_signal=True)).shape == (1, 3)

    def test_left_placement_extraction(self):
        from regrex.utils.fill_strategies import FillConfig

        model = SimpleBinnedModel(seq_len=1024, bin_size=128, output_bins=8)
        model.eval()
        # Full-coverage output: left placement -> design occupies bins [0, 2).
        y = model.predict_on_design(_design(1, 256), reduce="sum", fill=FillConfig(placement="left"))
        torch.testing.assert_close(y, torch.full((1, 4), 0.0 + 1.0))

    def test_noncenter_placement_requires_full_coverage(self):
        from regrex.utils.fill_strategies import FillConfig

        # output covers 4*128=512 != input 1024 (cropped): left placement must raise.
        model = SimpleBinnedModel(seq_len=1024, bin_size=128, output_bins=4)
        model.eval()
        with pytest.raises(ValueError, match="requires the model output to span the full input"):
            model.predict_on_design(_design(1, 256), fill=FillConfig(placement="left"))


class TestCutPoint:
    def test_freezing_is_an_immutable_copy(self):
        paths = ["model.encoder"]
        groups = {"encoder": paths}
        cut = CutPoint(bin_size=128, channels=8, freezing=groups)

        paths.append("model.tower")
        groups["backbone"] = ("model",)

        assert dict(cut.freezing) == {"encoder": ("model.encoder",)}
        with pytest.raises(TypeError):
            cut.freezing["encoder"] = ("model",)  # type: ignore[index]

    def test_declared_cut_points_are_read_only(self):
        from regrex.models.alphagenome import AlphaGenomeWrapper

        with pytest.raises(TypeError):
            AlphaGenomeWrapper.cut_points["decoder"] = CutPoint(bin_size=1, channels=1)  # type: ignore[index]


class TestPredictOnDesignExtractionGeometry:
    """Design extraction translates the recorded insert position through the model's bin-grid crop."""

    def test_extracts_the_bins_the_insert_actually_occupies(self) -> None:
        # 256 bp centred in 2048 bp sits at bp [896, 1152) = input bins [7, 9); a 7-bin output keeps
        # input bins [4, 11), so the insert is output bins [3, 5), not the re-centred [2, 4).
        model = SimpleBinnedModel(seq_len=2048, num_tracks=1, bin_size=128, output_bins=7)
        design = torch.nn.functional.one_hot(torch.randint(0, 4, (1, 256)), 4).float().permute(0, 2, 1)
        out = model.predict_on_design(design, reduce=None)
        assert out[0, :, 0].tolist() == [3.0, 4.0]

    def test_agrees_with_the_sequence_mapping_helper(self) -> None:
        from regrex.utils.fill_strategies import compute_placement_geometry
        from regrex.utils.sequence_utils import compute_output_bin_mapping

        for design_length, output_bins in [(256, 7), (256, 8), (128, 1), (640, 15)]:
            geometry = compute_placement_geometry(design_length, 2048, 128, "center")
            mapping = compute_output_bin_mapping(
                {"left_pad": geometry.left_pad, "original_length": design_length}, 128, output_bins, 2048
            )
            assert geometry.output_bin_slice(output_bins, "center") == (
                mapping["design_bin_start"],
                mapping["design_bin_end"],
            )
