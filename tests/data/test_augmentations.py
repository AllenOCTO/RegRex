"""
Tests for regrex.data.loading.augmentations
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from regrex.data.loading.augmentations import (
    AUGMENTATION_REGISTRY,
    Augmentation,
    CenterCrop,
    Cropper,
    ReverseComplement,
    StochasticShift,
    build_augmentations,
    register_augmentation,
)


class _Group(dict):
    """Dict-like stand-in for a zarr group: supports ``in``/``[]`` plus an ``attrs`` mapping."""

    def __init__(self, attrs=None, **arrays):
        super().__init__(**arrays)
        self.attrs = attrs or {}


def _dataset(
    shift_pad=0,
    input_length=10,
    species="human",
    strand_pair=None,
    num_tracks=3,
    source_strand_pair=None,
):
    """Minimal stand-in for SingleSpecieDataset — validate() only reads these attrs."""
    target_attrs = {} if strand_pair is None else {"track_strand_pair": strand_pair}
    targets = SimpleNamespace(shape=(1, 1, num_tracks), attrs=target_attrs)
    source_attrs = {} if source_strand_pair is None else {"track_strand_pair": source_strand_pair}
    source = SimpleNamespace(shape=(1, 1, num_tracks), attrs=source_attrs)
    specie_group = _Group(attrs={}, target=source)
    return SimpleNamespace(
        species=species,
        shift_pad=shift_pad,
        input_length=input_length,
        targets=targets,
        specie_group=specie_group,
    )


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
    @pytest.mark.parametrize("bin_size", [True, 0, -1, 128.0, "128", {}, [128]])
    def test_invalid_bin_size_metadata_raises(self, bin_size):
        dataset = _dataset(input_length=2048)
        dataset.targets.attrs.update({"bin_size": bin_size, "target_mode": "central_window"})
        with pytest.raises(ValueError, match="positive integer target bin_size"):
            ReverseComplement(p=1).validate(dataset)

    def test_derived_targets_use_source_geometry(self):
        dataset = _dataset(input_length=2048)
        dataset.targets.shape = (1, 7, 3)
        dataset.specie_group["target"].attrs.update({"bin_size": 128, "target_mode": "central_window"})
        with pytest.raises(ValueError, match="asymmetric.*target.*span"):
            ReverseComplement(p=1).validate(dataset)

    def test_bed_region_scalar_target_is_not_a_central_bin(self):
        dataset = _dataset(input_length=2048)
        dataset.targets.attrs.update({"bin_size": None, "target_mode": "bed_region"})
        aug = ReverseComplement(p=1)
        aug.validate(dataset)
        target = torch.tensor([[1.0, 2.0, 3.0]])
        sample = {"seq": torch.zeros(2048, dtype=torch.long), "target": target.clone()}
        torch.testing.assert_close(aug(sample)["target"], target)

    def test_invalid_p_raises(self):
        with pytest.raises(ValueError, match=r"must be in \[0, 1\]"):
            ReverseComplement(p=1.5)

    def test_p_one_always_flips(self):
        aug = ReverseComplement(p=1.0)
        aug.validate(_dataset(num_tracks=2))
        seq = torch.tensor([0, 0, 1, 2])
        target = torch.zeros(4, 2)
        target[0] = 1.0
        sample = {"seq": seq.clone(), "target": target.clone(), "reverse_complemented": False}

        out = aug(sample)

        assert out["reverse_complemented"] is True
        torch.testing.assert_close(out["target"], target.flip(0))
        assert not torch.equal(out["seq"], seq)

    def test_swaps_stranded_target_tracks(self):
        aug = ReverseComplement(p=1.0)
        aug.validate(_dataset(strand_pair=[1, 0, 2]))
        target = torch.arange(12).reshape(4, 3)

        out = aug({"seq": torch.tensor([0, 1, 2, 3]), "target": target})

        torch.testing.assert_close(out["target"], target.flip(0)[:, [1, 0, 2]])

    def test_falls_back_to_source_strand_pair_for_derived_array(self):
        # A published derived array may omit track_strand_pair; because selection guarantees it
        # shares the source track order, the source metadata still applies and swapping must
        # not silently stop.
        aug = ReverseComplement(p=1.0)
        aug.validate(_dataset(strand_pair=None, source_strand_pair=[1, 0, 2]))
        target = torch.arange(12).reshape(4, 3)

        out = aug({"seq": torch.tensor([0, 1, 2, 3]), "target": target})

        torch.testing.assert_close(out["target"], target.flip(0)[:, [1, 0, 2]])

    def test_self_paired_tracks_only_reverse_bins(self):
        aug = ReverseComplement(p=1.0)
        aug.validate(_dataset(strand_pair=[0, 1, 2]))
        target = torch.arange(12).reshape(4, 3)

        out = aug({"seq": torch.tensor([0, 1, 2, 3]), "target": target})

        torch.testing.assert_close(out["target"], target.flip(0))

    @pytest.mark.parametrize("strand_pair", [[0, 1], [0, 1, 3], [1, 2, 0]])
    def test_invalid_strand_pair_metadata_raises(self, strand_pair):
        aug = ReverseComplement()

        with pytest.raises(ValueError, match="track_strand_pair"):
            aug.validate(_dataset(strand_pair=strand_pair))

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


class TestMaskPropagation:
    """content_mask and target_mask must be propagated by all augmentations."""

    def _sample_with_masks(self, seq_len: int = 20, n_bins: int = 8, shift_pad: int = 0) -> dict:
        """Build a sample dict with distinct content_mask and target_mask."""
        seq = torch.arange(seq_len, dtype=torch.int64)
        content_mask = torch.ones(seq_len, dtype=torch.bool)
        content_mask[:2] = False  # 2 left-padded bases
        target_mask = torch.ones(n_bins, dtype=torch.bool)
        target_mask[-1] = False  # 1 right-invalid target bin
        target = torch.rand(n_bins, 3)
        return {
            "seq": seq,
            "content_mask": content_mask,
            "target": target,
            "target_mask": target_mask,
            "shift": 0,
            "reverse_complemented": False,
        }

    def test_center_crop_propagates_content_mask(self):
        """CenterCrop applies the same crop to content_mask as to seq."""
        ds = _dataset(shift_pad=5, input_length=10)
        aug = CenterCrop()
        aug.validate(ds)

        seq_len = 20  # shift_pad=5 on each side + input_length=10
        sample = self._sample_with_masks(seq_len=seq_len)
        original_mask = sample["content_mask"].clone()
        out = aug(sample)

        assert out["seq"].shape == (10,)
        assert "content_mask" in out
        assert out["content_mask"].shape == (10,)
        # The crop window is [5, 15]; content_mask was all-True from index 2 on in the full mask.
        # After cropping [5:15]: original_mask[5:15]
        torch.testing.assert_close(out["content_mask"], original_mask[5:15])

    def test_stochastic_shift_propagates_content_mask(self):
        """StochasticShift applies the same offset crop to content_mask as to seq."""
        ds = _dataset(shift_pad=5, input_length=10)
        aug = StochasticShift(max_shift=5, p_no_shift=0.0)
        aug.validate(ds)

        seq_len = 20
        torch.manual_seed(42)
        for _ in range(10):
            sample = self._sample_with_masks(seq_len=seq_len)
            original_mask = sample["content_mask"].clone()
            original_seq = sample["seq"].clone()
            out = aug(sample)
            shift = out["shift"]
            start = 5 + shift
            torch.testing.assert_close(out["seq"], original_seq[start : start + 10])
            assert "content_mask" in out
            torch.testing.assert_close(out["content_mask"], original_mask[start : start + 10])

    def test_reverse_complement_flips_content_mask(self):
        """ReverseComplement flips content_mask along the sequence axis."""
        aug = ReverseComplement(p=1.0)
        sample = self._sample_with_masks()
        original_mask = sample["content_mask"].clone()
        out = aug(sample)

        assert out["reverse_complemented"]
        assert "content_mask" in out
        torch.testing.assert_close(out["content_mask"], original_mask.flip(0))

    def test_reverse_complement_flips_target_mask(self):
        """ReverseComplement flips target_mask along the bin axis."""
        aug = ReverseComplement(p=1.0)
        sample = self._sample_with_masks()
        original_tmask = sample["target_mask"].clone()
        out = aug(sample)

        assert "target_mask" in out
        torch.testing.assert_close(out["target_mask"], original_tmask.flip(0))

    def test_reverse_complement_no_flip_when_not_applied(self):
        """With p=0, content_mask and target_mask are unchanged."""
        aug = ReverseComplement(p=0.0)
        sample = self._sample_with_masks()
        original_cm = sample["content_mask"].clone()
        original_tm = sample["target_mask"].clone()
        out = aug(sample)

        assert not out["reverse_complemented"]
        torch.testing.assert_close(out["content_mask"], original_cm)
        torch.testing.assert_close(out["target_mask"], original_tm)

    def test_sample_without_masks_is_unchanged(self):
        """Augmentations are backward-compatible with samples that lack masks."""
        ds = _dataset(shift_pad=5, input_length=10)
        aug = CenterCrop()
        aug.validate(ds)
        sample = {"seq": torch.arange(20, dtype=torch.int64), "shift": 0}
        out = aug(sample)
        assert "content_mask" not in out  # no mask was injected
