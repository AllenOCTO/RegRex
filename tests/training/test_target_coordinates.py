"""Coordinate validation must be independent of tensor shape and bin count."""

import pytest
import torch

from regrex.training.batch_utils import prepare_targets


def prepare(coordinates, *, stored_bins=7, output_bins=7, width=128, geometry="profile", mask=None, content=None):
    target = torch.arange(stored_bins * 2, dtype=torch.float32).reshape(1, stored_bins, 2)
    if content is None:
        content = torch.ones(1, coordinates[0], dtype=torch.bool)
    return prepare_targets(
        target,
        mask,
        content,
        output_bins=output_bins,
        bin_size=width,
        target_coordinates=torch.tensor([coordinates]),
        output_geometry=geometry,
    )


@pytest.mark.parametrize(
    "coordinates,stored_bins,message",
    [
        ([2048, 512, 960, 64], 7, "aggregation width"),
        ([2048, 640, 1280, 128], 5, "must cover"),
        ([2048, 512, 1280, 128], 7, "measured interval"),
        ([2048, -128, 768, 128], 7, "measured interval"),
    ],
)
def test_incompatible_contract_is_rejected(coordinates, stored_bins, message):
    with pytest.raises(ValueError, match=message):
        prepare(coordinates, stored_bins=stored_bins)


def test_target_and_mask_use_same_input_relative_indices():
    target_mask = torch.tensor([[False, True, False, True, True, False, True]])
    target, mask = prepare([2048, 512, 1408, 128], output_bins=4, mask=target_mask)
    # 16 -> 7 starts at bin 4; 16 -> 4 starts at bin 6: select [2, 6), NOT [1, 5).
    torch.testing.assert_close(target, torch.arange(14, dtype=torch.float32).reshape(1, 7, 2)[:, 2:6])
    torch.testing.assert_close(mask[:, :, 0], target_mask[:, 2:6])


def test_fallback_content_mask_uses_prediction_interval():
    content = torch.ones(1, 2048, dtype=torch.bool)
    content[:, 512:640] = False
    _, mask = prepare([2048, 0, 2048, 128], stored_bins=16, content=content)
    torch.testing.assert_close(mask[:, :, 0], torch.tensor([[False, True, True, True, True, True, True]]))


def test_scalar_measurement_is_not_a_one_bp_model_bin():
    content = torch.zeros(1, 2114, dtype=torch.bool)
    content[:, 807] = True  # measured content, but not the input's central base
    _, mask = prepare([2114, 807, 1307, 500], stored_bins=1, output_bins=1, width=1, geometry="scalar", content=content)
    assert mask.all()
    content.zero_()
    content[:, 0] = True  # outside the measured region
    _, mask = prepare([2114, 807, 1307, 500], stored_bins=1, output_bins=1, width=1, geometry="scalar", content=content)
    assert not mask.any()


def test_one_bin_profile_is_not_scalar():
    _, mask = prepare([2048, 896, 1024, 128], stored_bins=1, output_bins=1)
    assert mask.all()
    with pytest.raises(ValueError, match="bin origins"):
        prepare([2048, 960, 1088, 128], stored_bins=1, output_bins=1)
    content = torch.ones(1, 2048, dtype=torch.bool)
    content[:, 896:960] = False
    _, mask = prepare([2048, 896, 1024, 128], stored_bins=1, output_bins=1, content=content)
    assert not mask.any()


def test_scalar_does_not_silently_crop_profile_targets():
    with pytest.raises(ValueError, match="one measured value"):
        prepare([2048, 0, 2048, 128], stored_bins=16, output_bins=1, width=1, geometry="scalar")


def test_unknown_model_geometry_is_not_inferred_from_bins():
    with pytest.raises(ValueError, match="ModelConstraints"):
        prepare([2048, 896, 1024, 128], stored_bins=1, output_bins=1, geometry=None)
