"""
Tests for regrex.data.augmentations
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from regrex.data.augmentations import (
    AUGMENTATION_REGISTRY,
    Augmentation,
    CenterCrop,
    Cropper,
    ReverseComplement,
    StochasticShift,
    build_augmentations,
    register_augmentation,
)


def _dataset(shift_pad=0, input_length=10, species="human"):
    """Minimal stand-in for SingleSpecieDataset — validate() only reads these attrs."""
    return SimpleNamespace(species=species, shift_pad=shift_pad, input_length=input_length)


class TestRegistry:
    def test_registry_contains_builtins(self):
        assert AUGMENTATION_REGISTRY["reverse_complement"] is ReverseComplement
        assert AUGMENTATION_REGISTRY["stochastic_shift"] is StochasticShift
        assert AUGMENTATION_REGISTRY["center_crop"] is CenterCrop

    def test_register_augmentation_adds_to_registry(self):
        class _Dummy(Augmentation):
            name = "dummy_for_test"

            def __call__(self, sample):
                return sample

        register_augmentation(_Dummy)
        try:
            assert AUGMENTATION_REGISTRY["dummy_for_test"] is _Dummy
        finally:
            del AUGMENTATION_REGISTRY["dummy_for_test"]


class TestBuildAugmentations:
    def test_none_returns_empty_list(self):
        assert build_augmentations(None) == []

    def test_bare_name(self):
        result = build_augmentations(["reverse_complement"])
        assert len(result) == 1
        assert isinstance(result[0], ReverseComplement)
        assert result[0].p == 0.5

    def test_name_with_params(self):
        result = build_augmentations([{"stochastic_shift": {"max_shift": 4, "p_no_shift": 0.1}}])
        assert len(result) == 1
        aug = result[0]
        assert isinstance(aug, StochasticShift)
        assert aug.max_shift == 4
        assert aug.p_no_shift == 0.1

    def test_mixed_list_preserves_order(self):
        result = build_augmentations(["stochastic_shift", "reverse_complement"])
        assert [type(a) for a in result] == [StochasticShift, ReverseComplement]

    def test_passthrough_of_prebuilt_instance(self):
        aug = ReverseComplement(p=1.0)
        result = build_augmentations([aug])
        assert result == [aug]

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown augmentation"):
            build_augmentations(["n_mask"])

    def test_mapping_with_multiple_keys_raises(self):
        with pytest.raises(ValueError, match="exactly one key"):
            build_augmentations([{"reverse_complement": {}, "stochastic_shift": {}}])

    def test_omegaconf_listconfig_is_normalized(self):
        spec = OmegaConf.create(["reverse_complement", {"stochastic_shift": {"max_shift": 2}}])
        result = build_augmentations(spec)
        assert len(result) == 2
        # stochastic_shift is a cropper, so it is hoisted ahead of reverse_complement.
        assert isinstance(result[0], StochasticShift)
        assert isinstance(result[1], ReverseComplement)
        assert result[0].max_shift == 2

    def test_cropper_is_moved_to_front(self):
        """A cropper listed after other augmentations is hoisted to run first."""
        result = build_augmentations(["reverse_complement", "stochastic_shift"])
        assert [type(a) for a in result] == [StochasticShift, ReverseComplement]

    def test_more_than_one_cropper_raises(self):
        with pytest.raises(ValueError, match="At most one cropper"):
            build_augmentations(["center_crop", "stochastic_shift"])


class TestReverseComplement:
    def test_invalid_p_raises(self):
        with pytest.raises(ValueError, match=r"must be in \[0, 1\]"):
            ReverseComplement(p=1.5)

    def test_p_one_always_flips(self):
        aug = ReverseComplement(p=1.0)
        seq = torch.tensor([0, 0, 1, 2])
        target = torch.zeros(4, 2)
        target[0] = 1.0
        sample = {"seq": seq.clone(), "target": target.clone(), "reverse_complemented": False}

        out = aug(sample)

        assert out["reverse_complemented"] is True
        torch.testing.assert_close(out["target"], target.flip(0))
        assert not torch.equal(out["seq"], seq)

    def test_p_zero_never_flips(self):
        aug = ReverseComplement(p=0.0)
        seq = torch.tensor([0, 1, 2, 3])
        target = torch.randn(4, 2)
        sample = {"seq": seq.clone(), "target": target.clone(), "reverse_complemented": False}

        out = aug(sample)

        assert out["reverse_complemented"] is False
        torch.testing.assert_close(out["seq"], seq)
        torch.testing.assert_close(out["target"], target)


class TestCenterCrop:
    def test_is_a_cropper(self):
        assert isinstance(CenterCrop(), Cropper)

    def test_validate_caches_shift_pad_and_input_length(self):
        aug = CenterCrop()
        aug.validate(_dataset(shift_pad=5, input_length=10))
        assert aug.shift_pad == 5
        assert aug.input_length == 10

    def test_crops_central_window_indices(self):
        aug = CenterCrop()
        aug.validate(_dataset(shift_pad=5, input_length=10))
        stored = torch.arange(20)  # width = input_length + 2 * shift_pad
        out = aug({"seq": stored.clone()})
        torch.testing.assert_close(out["seq"], stored[5:15])

    def test_crops_central_window_onehot(self):
        """Cropping works on one-hot [L_wide, 4] seqs (dim 0 is the sequence axis)."""
        aug = CenterCrop()
        aug.validate(_dataset(shift_pad=3, input_length=4))
        stored = torch.arange(10 * 4).reshape(10, 4).float()  # width 10 = 4 + 2*3
        out = aug({"seq": stored.clone()})
        assert out["seq"].shape == (4, 4)
        torch.testing.assert_close(out["seq"], stored[3:7])

    def test_shift_pad_zero_is_noop(self):
        aug = CenterCrop()
        aug.validate(_dataset(shift_pad=0, input_length=10))
        stored = torch.arange(10)
        out = aug({"seq": stored.clone()})
        torch.testing.assert_close(out["seq"], stored)

    def test_crop_before_validate_raises(self):
        with pytest.raises(RuntimeError, match="validate must be called"):
            CenterCrop()({"seq": torch.arange(10)})


class TestStochasticShiftValidate:
    def test_negative_max_shift_raises(self):
        aug = StochasticShift(max_shift=-1)
        with pytest.raises(ValueError, match="must be >= 0"):
            aug.validate(_dataset(shift_pad=5))

    @pytest.mark.parametrize("p_no_shift", [-0.1, 1.1])
    def test_p_no_shift_out_of_range_raises(self, p_no_shift):
        aug = StochasticShift(max_shift=3, p_no_shift=p_no_shift)
        with pytest.raises(ValueError, match=r"must be in \[0, 1\]"):
            aug.validate(_dataset(shift_pad=5))

    def test_max_shift_exceeds_shift_pad_raises(self):
        aug = StochasticShift(max_shift=6)
        with pytest.raises(ValueError, match="exceeds stored shift_pad"):
            aug.validate(_dataset(shift_pad=5))

    def test_shift_pad_zero_disables_with_warning(self, caplog):
        aug = StochasticShift(max_shift=3)
        with caplog.at_level("WARNING"):
            aug.validate(_dataset(shift_pad=0, input_length=20))
        assert "disabling shift augmentation" in caplog.text
        assert aug.max_shift == 0

    def test_valid_config_caches_shift_pad_and_input_length(self):
        aug = StochasticShift(max_shift=3)
        aug.validate(_dataset(shift_pad=5, input_length=20))
        assert aug.shift_pad == 5
        assert aug.input_length == 20
        assert aug.max_shift == 3


class TestStochasticShiftCall:
    def test_crops_at_sampled_shift(self):
        aug = StochasticShift(max_shift=5, p_no_shift=0.0)
        aug.validate(_dataset(shift_pad=5, input_length=10))
        stored = torch.arange(20)  # width = input_length + 2 * shift_pad

        torch.manual_seed(0)
        found_nonzero = False
        for _ in range(50):
            out = aug({"seq": stored.clone(), "shift": 0})
            assert out["seq"].shape == (10,)
            start = 5 + out["shift"]
            torch.testing.assert_close(out["seq"], stored[start : start + 10])
            if out["shift"] != 0:
                found_nonzero = True
        assert found_nonzero, "Expected at least one nonzero shift over many draws"

    def test_max_shift_zero_always_shift_zero(self):
        aug = StochasticShift(max_shift=3)
        aug.validate(_dataset(shift_pad=0, input_length=10))  # clamps to max_shift=0
        stored = torch.arange(10)

        for _ in range(10):
            out = aug({"seq": stored.clone(), "shift": 0})
            assert out["shift"] == 0
            torch.testing.assert_close(out["seq"], stored)

    def test_shift_zero_is_favored(self):
        aug = StochasticShift(max_shift=5, p_no_shift=0.5)
        aug.validate(_dataset(shift_pad=5, input_length=10))

        torch.manual_seed(0)
        shifts = [aug._sample_shift() for _ in range(2000)]
        zero_frac = np.mean(np.array(shifts) == 0)
        assert 0.4 < zero_frac < 0.6
