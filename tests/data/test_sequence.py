"""Tests for the SequenceData class.

Covers:
- Construction from single/multiple DNA strings
- Validation of invalid sequences
- Integer encoding (padding, cropping, mixed-length batches)
- One-hot encoding
- Padding mask and metadata helpers
- Metadata DataFrame integration
- Edge cases (N bases, single-base sequences)
"""

import pandas as pd
import pytest
import torch

from regrex.data.inputs.base import BaseSequenceData
from regrex.data.inputs.sequence_data import SequenceData
from regrex.utils.sequence_encoding import PADDING_INDEX

# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    """Test SequenceData creation from various inputs."""

    def test_single_string(self):
        seq = SequenceData("ACGT", input_length=4)
        assert len(seq) == 1
        assert seq.raw_sequences == ["ACGT"]

    def test_list_of_strings(self):
        seq = SequenceData(["ACGT", "AAAA"], input_length=4)
        assert len(seq) == 2

    def test_with_metadata_df(self):
        df = pd.DataFrame({"col": [1, 2]}, index=["enh1", "enh2"])
        seq = SequenceData(["ACGT", "TTTT"], input_length=4, metadata_df=df)
        assert seq.names == ["enh1", "enh2"]

    def test_metadata_df_length_mismatch_raises(self):
        df = pd.DataFrame({"col": [1, 2]}, index=["a", "b"])
        with pytest.raises(ValueError, match="metadata_df"):
            SequenceData(["ACGT"], input_length=4, metadata_df=df)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="At least one"):
            SequenceData([], input_length=4)

    def test_invalid_sequence_raises(self):
        with pytest.raises(ValueError, match="invalid character"):
            SequenceData("ACGTXYZ", input_length=8)

    def test_zero_input_length_raises(self):
        with pytest.raises(ValueError, match="input_length must be > 0"):
            SequenceData("ACGT", input_length=0)

    def test_negative_input_length_raises(self):
        with pytest.raises(ValueError, match="input_length must be > 0"):
            SequenceData("ACGT", input_length=-1)

    def test_zero_bin_size_raises(self):
        with pytest.raises(ValueError, match="bin_size must be >= 1"):
            SequenceData("ACGT", input_length=4, bin_size=0)

    def test_repr(self):
        seq = SequenceData(["ACGT", "TT"], input_length=8)
        r = repr(seq)
        assert "n=2" in r
        assert "target_length=8" in r


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


class TestIntegerEncoding:
    """Test integer_encoded property."""

    def test_shape_with_target_length(self):
        seq = SequenceData("ACGT", input_length=16)
        assert seq.integer_encoded.shape == (1, 16)

    def test_values_no_padding(self):
        seq = SequenceData("ACGT", input_length=4)
        expected = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
        assert torch.equal(seq.integer_encoded, expected)

    def test_padding_applied(self):
        seq = SequenceData("AC", input_length=6)
        ie = seq.integer_encoded[0]
        # Centre-padded: 2 pads left, 2 pads right
        assert ie[0].item() == PADDING_INDEX
        assert ie[1].item() == PADDING_INDEX
        assert ie[2].item() == 0  # A
        assert ie[3].item() == 1  # C
        assert ie[4].item() == PADDING_INDEX
        assert ie[5].item() == PADDING_INDEX

    def test_cropping_applied(self):
        seq = SequenceData("AACCGGTT", input_length=4)
        ie = seq.integer_encoded
        assert ie.shape == (1, 4)
        # Centre crop of AACCGGTT (len 8, target 4): start=(8-4)//2=2 → CCGG
        assert ie[0, 0].item() == 1  # C
        assert ie[0, 1].item() == 1  # C
        assert ie[0, 2].item() == 2  # G
        assert ie[0, 3].item() == 2  # G

    def test_mixed_lengths_padded_to_max(self):
        """Sequences are centre-padded to the model's input length."""
        seq = SequenceData(["ACGT", "AC"], input_length=4)
        ie = seq.integer_encoded
        assert ie.shape == (2, 4)
        # Second sequence should be centre-padded to length 4
        assert ie[1, 0].item() == PADDING_INDEX
        assert ie[1, 1].item() == 0  # A
        assert ie[1, 2].item() == 1  # C
        assert ie[1, 3].item() == PADDING_INDEX

    def test_n_bases_encoded(self):
        seq = SequenceData("ANGN", input_length=4)
        ie = seq.integer_encoded[0]
        assert ie[1].item() == 4  # N → 4

    def test_dtype(self):
        seq = SequenceData("ACGT", input_length=4)
        assert seq.integer_encoded.dtype == torch.int64


class TestOneHotEncoding:
    """Test one_hot property."""

    def test_shape(self):
        seq = SequenceData("ACGT", input_length=8)
        assert seq.one_hot.shape == (1, 8, 4)

    def test_dtype(self):
        seq = SequenceData("ACGT", input_length=4)
        assert seq.one_hot.dtype == torch.float32

    def test_values_for_known_sequence(self):
        seq = SequenceData("ACGT", input_length=4)
        oh = seq.one_hot[0]
        # A=[1,0,0,0], C=[0,1,0,0], G=[0,0,1,0], T=[0,0,0,1]
        assert torch.equal(oh[0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
        assert torch.equal(oh[1], torch.tensor([0.0, 1.0, 0.0, 0.0]))
        assert torch.equal(oh[2], torch.tensor([0.0, 0.0, 1.0, 0.0]))
        assert torch.equal(oh[3], torch.tensor([0.0, 0.0, 0.0, 1.0]))

    def test_padding_onehot(self):
        """Padding positions should get ONEHOT_PAD = [0.25, 0.25, 0.25, 0.25]."""
        seq = SequenceData("AC", input_length=4)
        oh = seq.one_hot[0]
        # First position is padding
        assert torch.allclose(oh[0], torch.tensor([0.25, 0.25, 0.25, 0.25]))


# ---------------------------------------------------------------------------
# Metadata / helpers
# ---------------------------------------------------------------------------


class TestMetadata:
    """Test padding_mask and metadata() helpers."""

    def test_padding_mask_shape(self):
        seq = SequenceData("AC", input_length=6)
        assert seq.padding_mask.shape == (1, 6)

    def test_padding_mask_values(self):
        seq = SequenceData("AC", input_length=6)
        mask = seq.padding_mask[0]
        # padding at [0,1] and [4,5]
        assert mask[0].item() is True
        assert mask[1].item() is True
        assert mask[2].item() is False  # A
        assert mask[3].item() is False  # C
        assert mask[4].item() is True
        assert mask[5].item() is True

    def test_metadata_contents(self):
        df = pd.DataFrame({"col": [10, 20]}, index=["s1", "s2"])
        seq = SequenceData(["ACGT", "AC"], input_length=8, metadata_df=df)
        meta = seq.metadata()
        assert len(meta) == 2
        assert meta[0]["original_length"] == 4
        assert meta[0]["target_length"] == 8
        assert meta[0]["left_pad"] == 2
        assert meta[0]["right_pad"] == 2
        assert meta[0]["name"] == "s1"
        assert meta[0]["col"] == 10

        assert meta[1]["original_length"] == 2
        assert meta[1]["left_pad"] == 3
        assert meta[1]["right_pad"] == 3

    def test_metadata_no_names(self):
        seq = SequenceData("ACGT", input_length=4)
        meta = seq.metadata()
        assert "name" not in meta[0]


class TestContentMask:
    """Test the content_mask property (polarity 1=content, 0=fill)."""

    def test_shape_and_dtype(self):
        seq = SequenceData(["ACGT", "AC"], input_length=6)
        cm = seq.content_mask
        assert cm.shape == (2, 6)
        assert cm.dtype == torch.bool

    def test_marks_content_for_padded_input(self):
        seq = SequenceData("AC", input_length=6)
        # pad_total=4 -> 2 left, 2 right; content only at [2, 3]
        assert seq.content_mask[0].tolist() == [False, False, True, True, False, False]

    def test_all_content_for_cropped_input(self):
        # len 8 cropped to 4: every retained position is real content
        seq = SequenceData("AACCGGTT", input_length=4)
        assert seq.content_mask[0].tolist() == [True, True, True, True]

    def test_is_inverse_of_padding_mask_for_default_fill(self):
        seq = SequenceData(["ACGT", "AC"], input_length=8)
        torch.testing.assert_close(seq.content_mask, ~seq.padding_mask)

    def test_from_integer_encoded_uses_padding_index(self):
        ie = torch.tensor([[PADDING_INDEX, 0, 1, 2, 3, PADDING_INDEX]], dtype=torch.int64)
        seq = SequenceData.from_integer_encoded(ie, input_length=6)
        assert seq.content_mask[0].tolist() == [False, True, True, True, True, False]

    def test_transforms_align_under_flip_and_roll(self):
        """content_mask must transform identically with the sequence under flip/roll."""
        seq = SequenceData("AC", input_length=6)
        ie = seq.integer_encoded[0]
        cm = seq.content_mask[0]
        # reverse-complement flips the sequence axis; the mask must flip the same axis
        assert cm.flip(0).tolist() == (ie.flip(0) != PADDING_INDEX).tolist()
        # random-shift rolls the sequence axis; the mask must roll the same axis
        assert cm.roll(2, 0).tolist() == (ie.roll(2, 0) != PADDING_INDEX).tolist()


# ---------------------------------------------------------------------------
# Base class relationship
# ---------------------------------------------------------------------------


class TestBaseClass:
    """Test that SequenceData inherits from BaseSequenceData."""

    def test_isinstance(self):
        seq = SequenceData("ACGT", input_length=4)
        assert isinstance(seq, BaseSequenceData)

    def test_base_class_provides_one_hot(self):
        """one_hot is inherited from BaseSequenceData."""
        seq = SequenceData("ACGT", input_length=4)
        assert seq.one_hot.shape == (1, 4, 4)
        assert seq.one_hot.dtype == torch.float32

    def test_base_class_provides_padding_mask(self):
        """padding_mask is inherited from BaseSequenceData."""
        seq = SequenceData("AC", input_length=6)
        assert seq.padding_mask.shape == (1, 6)
        assert seq.padding_mask[0, 0].item() is True
        assert seq.padding_mask[0, 2].item() is False

    def test_base_class_provides_names(self):
        """names is inherited from BaseSequenceData."""
        df = pd.DataFrame({"col": [1]}, index=["enh1"])
        seq = SequenceData(["ACGT"], input_length=4, metadata_df=df)
        assert seq.names == ["enh1"]

    def test_metadata_when_cropped(self):
        seq = SequenceData("AACCGGTT", input_length=4)
        meta = seq.metadata()
        assert meta[0]["left_pad"] == 0
        assert meta[0]["right_pad"] == 0

    def test_original_lengths(self):
        seq = SequenceData(["ACGT", "AC"], input_length=4)
        assert seq.original_lengths == [4, 2]


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


class TestCaching:
    """Verify that repeated access returns the same tensor objects."""

    def test_integer_encoded_cached(self):
        seq = SequenceData("ACGT", input_length=8)
        first = seq.integer_encoded
        second = seq.integer_encoded
        assert first is second

    def test_one_hot_recomputed(self):
        """one_hot is intentionally not cached so that streaming consumers\n        do not pay a hidden CPU memory cost."""
        seq = SequenceData("ACGT", input_length=8)
        first = seq.one_hot
        second = seq.one_hot
        assert first is not second
        torch.testing.assert_close(first, second)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and boundary conditions."""

    def test_single_base(self):
        seq = SequenceData("A", input_length=1)
        assert seq.integer_encoded.shape == (1, 1)
        assert seq.integer_encoded[0, 0].item() == 0

    def test_all_ns(self):
        seq = SequenceData("NNNN", input_length=4)
        assert (seq.integer_encoded == 4).all()

    def test_lowercase_accepted(self):
        seq = SequenceData("acgt", input_length=4)
        expected = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
        assert torch.equal(seq.integer_encoded, expected)

    def test_no_target_length_single_seq(self):
        """Single short sequence is padded to model input length."""
        seq = SequenceData("ACGT", input_length=4)
        assert seq.integer_encoded.shape == (1, 4)


# ---------------------------------------------------------------------------
# target_length resolution
# ---------------------------------------------------------------------------


class TestTargetLengthResolution:
    """Test that target_length tracks the bound model."""

    def test_target_length_matches_model(self):
        seq = SequenceData("ACGT", input_length=16)
        assert seq.target_length == 16

    def test_repr_shows_resolved_length(self):
        seq = SequenceData("ACGT", input_length=4)
        r = repr(seq)
        assert "target_length=4" in r


# ---------------------------------------------------------------------------
# metadata reserved key protection
# ---------------------------------------------------------------------------


class TestMetadataReservedKeys:
    """Test that metadata_df columns cannot override reserved keys."""

    def test_reserved_keys_not_overridden(self):
        df = pd.DataFrame(
            {"original_length": [999], "target_length": [999], "custom_col": [42]},
            index=["s1"],
        )
        seq = SequenceData(["ACGT"], input_length=8, metadata_df=df)
        meta = seq.metadata()[0]
        # Reserved keys should keep their computed values
        assert meta["original_length"] == 4  # not 999
        assert meta["target_length"] == 8  # not 999
        # Non-reserved columns should be included
        assert meta["custom_col"] == 42


# ---------------------------------------------------------------------------
# prepare_onehot
# ---------------------------------------------------------------------------


class TestPrepareOnehot:
    """Test BaseSequenceData.prepare_onehot via SequenceData."""

    @pytest.fixture()
    def model(self):
        from tests.interpretation.conftest import LinearScalarModel

        m = LinearScalarModel(seq_len=16, num_tracks=2)
        m.eval()
        return m

    def test_output_shape_matching_length(self, model):
        seq = SequenceData.from_model(["ACGT" * 4], model=model)  # length 16, matches model
        out = seq.prepare_onehot()
        assert out.shape == (1, 16, 4)

    def test_output_shape_shorter_padded(self, model):
        seq = SequenceData.from_model(["ACGT"], model=model)  # length 4, needs padding to 16
        out = seq.prepare_onehot()
        assert out.shape == (1, 16, 4)

    def test_requires_grad_defaults_false(self, model):
        seq = SequenceData.from_model(["ACGT" * 4], model=model)
        out = seq.prepare_onehot()
        assert not out.requires_grad

    def test_requires_grad_opt_in(self, model):
        seq = SequenceData.from_model(["ACGT" * 4], model=model)
        out = seq.prepare_onehot(requires_grad=True)
        assert out.requires_grad

    def test_dtype_float32(self, model):
        seq = SequenceData.from_model(["ACGT" * 4], model=model)
        out = seq.prepare_onehot()
        assert out.dtype == torch.float32


# ---------------------------------------------------------------------------
# iter_onehot_batches
# ---------------------------------------------------------------------------


class TestIterOnehotBatches:
    """Test BaseSequenceData.iter_onehot_batches via SequenceData."""

    @pytest.fixture()
    def model(self):
        from tests.interpretation.conftest import LinearScalarModel

        m = LinearScalarModel(seq_len=16, num_tracks=2)
        m.eval()
        return m

    def test_yields_full_coverage(self, model):
        seq = SequenceData.from_model(["ACGT" * 4] * 5, model=model)
        seen = []
        for start, end, batch in seq.iter_onehot_batches(batch_size=2):
            assert batch.shape == (end - start, 16, 4)
            assert batch.dtype == torch.float32
            seen.append((start, end))
        assert seen == [(0, 2), (2, 4), (4, 5)]

    def test_pads_shorter_sequences(self, model):
        seq = SequenceData.from_model(["ACGT"] * 3, model=model)  # length 4, needs padding to 16
        for _start, _end, batch in seq.iter_onehot_batches(batch_size=2):
            assert batch.shape[1] == 16

    def test_matches_prepare_onehot(self, model):
        seq = SequenceData.from_model(["ACGT" * 4, "AAAA" * 4, "GGCC" * 4], model=model)
        full = seq.prepare_onehot().detach().cpu()
        chunks = [batch.cpu() for _, _, batch in seq.iter_onehot_batches(batch_size=2)]
        torch.testing.assert_close(torch.cat(chunks, dim=0), full)


# ---------------------------------------------------------------------------
# from_model classmethod
# ---------------------------------------------------------------------------


class TestFromModel:
    """Test the SequenceData.from_model() convenience constructor."""

    def test_from_model_basic(self):
        from tests.data.conftest import make_model

        model = make_model(16)
        seq = SequenceData.from_model("ACGT", model=model)
        assert seq.input_length == 16
        assert seq.bin_size == 1
        assert seq.integer_encoded.shape == (1, 16)

    def test_from_model_with_metadata(self):
        import pandas as pd

        from tests.data.conftest import make_model

        model = make_model(8)
        df = pd.DataFrame({"col": [1]}, index=["s1"])
        seq = SequenceData.from_model(["ACGT"], model=model, metadata_df=df)
        assert seq.names == ["s1"]

    def test_from_integer_encoded_with_model(self):
        from tests.data.conftest import make_model

        model = make_model(4)
        ie = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
        seq = SequenceData.from_integer_encoded_with_model(ie, model=model)
        assert seq.input_length == 4
        assert torch.equal(seq.integer_encoded, ie)


# ---------------------------------------------------------------------------
# bin_size > 1 (Enformer-like geometry)
# ---------------------------------------------------------------------------


class TestNonTrivialBinSize:
    """Verify data containers work correctly with bin_size=128."""

    BIN_SIZE = 128
    INPUT_LENGTH = 128 * 8  # 1024, divisible by bin_size

    @pytest.fixture()
    def model(self):
        from tests.data.conftest import make_model

        return make_model(self.INPUT_LENGTH, bin_size=self.BIN_SIZE)

    def test_prepare_onehot_shape(self, model):
        dna = "ACGT" * (self.INPUT_LENGTH // 4)
        seq = SequenceData.from_model([dna], model=model)
        out = seq.prepare_onehot()
        assert out.shape == (1, self.INPUT_LENGTH, 4)

    def test_prepare_onehot_shorter_sequence(self, model):
        # Shorter sequence padded to input_length at construction
        dna = "ACGT" * 10  # 40 bp << 1024
        seq = SequenceData.from_model([dna], model=model)
        out = seq.prepare_onehot()
        assert out.shape == (1, self.INPUT_LENGTH, 4)

    def test_iter_onehot_batches_shape(self, model):
        dna = "ACGT" * (self.INPUT_LENGTH // 4)
        seq = SequenceData.from_model([dna] * 3, model=model)
        for start, end, batch in seq.iter_onehot_batches(batch_size=2):
            assert batch.shape == (end - start, self.INPUT_LENGTH, 4)
            assert batch.dtype == torch.float32

    def test_iter_matches_prepare(self, model):
        dna = "ACGT" * (self.INPUT_LENGTH // 4)
        seq = SequenceData.from_model([dna, "A" * self.INPUT_LENGTH], model=model)
        full = seq.prepare_onehot().detach().cpu()
        chunks = [b.cpu() for _, _, b in seq.iter_onehot_batches(batch_size=1)]
        torch.testing.assert_close(torch.cat(chunks, dim=0), full)

    def test_assert_compatible_with_catches_bin_size_mismatch(self, model):
        from tests.data.conftest import make_model

        dna = "ACGT" * (self.INPUT_LENGTH // 4)
        seq = SequenceData(dna, input_length=self.INPUT_LENGTH, bin_size=self.BIN_SIZE)
        wrong_model = make_model(self.INPUT_LENGTH, bin_size=1)
        with pytest.raises(ValueError, match="bin_size"):
            seq.assert_compatible_with(wrong_model)

    def test_assert_compatible_with_passes_when_matching(self, model):
        dna = "ACGT" * (self.INPUT_LENGTH // 4)
        seq = SequenceData.from_model([dna], model=model)
        # Should not raise
        seq.assert_compatible_with(model)

    def test_padding_metadata_consistent(self, model):
        short_dna = "ACGT" * 10  # 40 bp
        seq = SequenceData.from_model([short_dna], model=model)
        meta = seq.metadata()[0]

        # Metadata reports padding from center_pad_or_crop
        assert meta["original_length"] == 40
        assert meta["target_length"] == self.INPUT_LENGTH
        assert meta["left_pad"] + meta["right_pad"] == self.INPUT_LENGTH - 40

        # Actual padding in tensor matches metadata
        mask = seq.padding_mask[0]
        actual_pad_count = mask.sum().item()
        assert actual_pad_count == self.INPUT_LENGTH - 40

    def test_bin_size_stored(self, model):
        dna = "ACGT" * (self.INPUT_LENGTH // 4)
        seq = SequenceData.from_model([dna], model=model)
        assert seq.bin_size == self.BIN_SIZE
