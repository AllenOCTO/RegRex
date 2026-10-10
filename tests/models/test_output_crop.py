"""The shared exact output crop keeps the declared bins, on every tensor layout the wrappers use."""

import pytest
import torch

from regrex.models.output_crop import NO_CROP, ExactOutputCrop


def _labelled(bins: int, channels: int = 2) -> torch.Tensor:
    """``(1, bins, channels)`` tensor whose value at bin ``i`` is ``i``."""
    return torch.arange(bins, dtype=torch.float32).view(1, bins, 1).expand(1, bins, channels).clone()


class TestExactOutputCrop:
    @pytest.mark.parametrize(
        ("bins", "target", "kept"),
        [(16, 7, range(4, 11)), (16, 8, range(4, 12)), (15, 8, range(3, 11)), (16, 1, [7]), (16, 16, range(16))],
    )
    def test_keeps_the_central_bins(self, bins: int, target: int, kept) -> None:
        out = ExactOutputCrop(target)(_labelled(bins))
        assert out.shape == (1, target, 2)
        assert out[0, :, 0].tolist() == list(kept)

    def test_no_crop_sentinel_returns_the_input(self) -> None:
        x = _labelled(16)
        assert ExactOutputCrop(NO_CROP)(x) is x

    def test_target_length_is_mutable_at_runtime(self) -> None:
        """Upstream ``set_target_length`` writes the attribute; the next forward honours it exactly."""
        crop = ExactOutputCrop(8)
        crop.target_length = 4
        assert crop(_labelled(16))[0, :, 0].tolist() == [6, 7, 8, 9]
        crop.target_length = 1
        assert crop(_labelled(16))[0, :, 0].tolist() == [7]

    def test_more_bins_than_available_fails(self) -> None:
        with pytest.raises(ValueError, match="fewer than the requested 17"):
            ExactOutputCrop(17)(_labelled(16))

    @pytest.mark.parametrize("target", [0, -2])
    def test_invalid_target_length_fails(self, target: int) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            ExactOutputCrop(target)

    def test_non_integer_target_length_fails(self) -> None:
        with pytest.raises(TypeError, match="must be an int"):
            ExactOutputCrop(7.0)  # type: ignore[arg-type]

    def test_preserves_gradients_dtype_and_layout(self) -> None:
        x = torch.randn(2, 16, 3, dtype=torch.float64, requires_grad=True)
        out = ExactOutputCrop(7)(x)
        assert out.dtype == torch.float64
        out.sum().backward()
        assert x.grad is not None
        expected = torch.zeros_like(x)
        expected[:, 4:11] = 1
        torch.testing.assert_close(x.grad, expected)

    def test_crops_the_second_to_last_axis_for_extra_leading_dims(self) -> None:
        x = torch.arange(16, dtype=torch.float32).view(1, 1, 16, 1).expand(2, 3, 16, 4).clone()
        out = ExactOutputCrop(7)(x)
        assert out.shape == (2, 3, 7, 4)
        assert out[1, 2, :, 3].tolist() == list(range(4, 11))
