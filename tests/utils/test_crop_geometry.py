"""Position-level tests for the shared centre-crop / centre-pad geometry."""

import numpy as np
import pytest

from regrex.utils.crop_geometry import (
    center_crop_bins_to_bp,
    center_crop_bounds,
    center_pad_offsets,
    centered_window_start,
    clip_window_to_chromosome,
    output_bins_covering_span,
)


class TestCenterCropBounds:
    @pytest.mark.parametrize(
        ("source", "requested", "expected"),
        [
            (16, 7, (4, 11)),  # even -> odd: the extra dropped position is at the end
            (16, 8, (4, 12)),  # even difference: symmetric
            (15, 8, (3, 11)),  # odd -> even
            (15, 7, (4, 11)),  # odd -> odd
            (16, 1, (7, 8)),  # one position from an even count
            (15, 1, (7, 8)),  # one position from an odd count
            (16, 16, (0, 16)),  # equal lengths
            (1, 1, (0, 1)),
        ],
    )
    def test_selected_positions(self, source: int, requested: int, expected: tuple[int, int]) -> None:
        start, end = center_crop_bounds(source, requested)
        assert (start, end) == expected
        labels = np.arange(source)
        assert labels[start:end].tolist() == list(range(expected[0], expected[1]))

    @pytest.mark.parametrize("requested", [0, -1])
    def test_rejects_non_positive_requests(self, requested: int) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            center_crop_bounds(16, requested)

    def test_never_pads(self) -> None:
        with pytest.raises(ValueError, match="exceeds the source"):
            center_crop_bounds(7, 16)


class TestCenterPadOffsets:
    @pytest.mark.parametrize(
        ("content", "target", "expected"),
        [(7, 16, (4, 5)), (8, 16, (4, 4)), (1, 16, (7, 8)), (16, 16, (0, 0)), (0, 3, (1, 2))],
    )
    def test_extra_fill_goes_right(self, content: int, target: int, expected: tuple[int, int]) -> None:
        assert center_pad_offsets(content, target) == expected

    @pytest.mark.parametrize(("content", "target"), [(7, 16), (8, 16), (1, 16), (1, 15), (3, 4)])
    def test_pad_is_the_inverse_of_crop(self, content: int, target: int) -> None:
        left, right = center_pad_offsets(content, target)
        assert (left, target - right) == center_crop_bounds(target, content)

    def test_never_truncates(self) -> None:
        with pytest.raises(ValueError, match="exceeds the target"):
            center_pad_offsets(16, 7)

    def test_rejects_negative_content(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            center_pad_offsets(-1, 7)


class TestCenteredWindowStart:
    def test_crop_direction_matches_crop_bounds(self) -> None:
        assert centered_window_start(100, 16, 7) == 100 + 4

    def test_pad_direction_matches_pad_offsets(self) -> None:
        assert centered_window_start(100, 7, 16) == 100 - 4

    def test_equal_lengths_keep_the_anchor(self) -> None:
        assert centered_window_start(100, 16, 16) == 100

    def test_may_be_negative(self) -> None:
        assert centered_window_start(0, 20, 100) == -40

    def test_rejects_invalid_lengths(self) -> None:
        with pytest.raises(ValueError, match="window_length"):
            centered_window_start(0, 16, 0)
        with pytest.raises(ValueError, match="anchor_length"):
            centered_window_start(0, -1, 16)


class TestBinGrid:
    def test_crop_is_computed_on_the_bin_grid(self) -> None:
        # 16 bins -> 7 keeps bins [4, 11) = bp [512, 1408); a bp-centred crop would start at 576.
        assert center_crop_bins_to_bp(2048, 128, 7) == (512, 1408)

    def test_even_difference_matches_bp_centering(self) -> None:
        assert center_crop_bins_to_bp(196608, 128, 896) == (40960, 155648)

    def test_rejects_an_input_that_does_not_cover_whole_bins(self) -> None:
        # Models pad or drop a partial trailing bin in model-specific ways; no shared grid applies.
        with pytest.raises(ValueError, match="not a multiple of bin_size"):
            center_crop_bins_to_bp(2049, 128, 7)

    def test_rejects_more_bins_than_the_input_holds(self) -> None:
        with pytest.raises(ValueError, match="exceeds the source"):
            center_crop_bins_to_bp(2048, 128, 17)

    def test_rejects_invalid_bin_size(self) -> None:
        with pytest.raises(ValueError, match="bin_size"):
            center_crop_bins_to_bp(2048, 0, 7)

    def test_span_translates_through_the_crop(self) -> None:
        # A 256 bp insert at bp [896, 1152) sits in input bins [7, 9); output keeps [4, 11) -> [3, 5).
        assert output_bins_covering_span(896, 1152, 128, 2048, 7) == (3, 5)

    def test_partial_bins_round_outwards(self) -> None:
        assert output_bins_covering_span(900, 1100, 128, 2048, 16) == (7, 9)

    def test_span_outside_the_output_is_reported_unclipped(self) -> None:
        assert output_bins_covering_span(0, 128, 128, 2048, 7) == (-4, -3)
        assert output_bins_covering_span(1920, 2048, 128, 2048, 7) == (11, 12)

    def test_rejects_span_outside_the_input(self) -> None:
        with pytest.raises(ValueError, match="inside the input window"):
            output_bins_covering_span(96, 160, 32, 128, 8)


class TestClipWindowToChromosome:
    def test_inside_is_unchanged(self) -> None:
        assert clip_window_to_chromosome(10, 20, 100) == (10, 20, 0, 0)

    def test_left_overhang_becomes_left_pad(self) -> None:
        assert clip_window_to_chromosome(-40, 60, 100) == (0, 60, 40, 0)

    def test_right_overhang_becomes_right_pad(self) -> None:
        assert clip_window_to_chromosome(50, 150, 100) == (50, 100, 0, 50)

    def test_short_chromosome_pads_both_sides(self) -> None:
        start, end, left, right = clip_window_to_chromosome(-10, 110, 100)
        assert (start, end, left, right) == (0, 100, 10, 10)
        assert end - start + left + right == 120

    def test_rejects_windows_outside_the_chromosome(self) -> None:
        with pytest.raises(ValueError, match="entirely outside"):
            clip_window_to_chromosome(200, 300, 100)
        with pytest.raises(ValueError, match="non-empty"):
            clip_window_to_chromosome(5, 5, 100)
