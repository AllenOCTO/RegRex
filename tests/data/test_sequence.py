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

from enhancerdesigner.data.base import BaseSequenceData
from enhancerdesigner.data.sequence_data import SequenceData
from enhancerdesigner.utils.sequence_encoding import PADDING_INDEX

# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    """Test SequenceData creation from various inputs."""

    def test_single_string(self):
        seq = SequenceData("ACGT")
        assert len(seq) == 1
        assert seq.raw_sequences == ["ACGT"]

    def test_list_of_strings(self):
        seq = SequenceData(["ACGT", "AAAA"])
        assert len(seq) == 2

    def test_with_metadata_df(self):
        df = pd.DataFrame({"col": [1, 2]}, index=["enh1", "enh2"])
        seq = SequenceData(["ACGT", "TTTT"], metadata_df=df)
        assert seq.names == ["enh1", "enh2"]

    def test_metadata_df_length_mismatch_raises(self):
        df = pd.DataFrame({"col": [1, 2]}, index=["a", "b"])
        with pytest.raises(ValueError, match="metadata_df"):
            SequenceData(["ACGT"], metadata_df=df)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="At least one"):
            SequenceData([])

    def test_invalid_sequence_raises(self):
        with pytest.raises(ValueError, match="invalid character"):
            SequenceData("ACGTXYZ")

    def test_repr(self):
        seq = SequenceData(["ACGT", "TT"], target_length=8)
        r = repr(seq)
        assert "n=2" in r
        assert "target_length=8" in r

    def test_zero_target_length_raises(self):
        with pytest.raises(ValueError, match="positive integer"):
            SequenceData("ACGT", target_length=0)

    def test_negative_target_length_raises(self):
        with pytest.raises(ValueError, match="positive integer"):
            SequenceData("ACGT", target_length=-5)


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


class TestIntegerEncoding:
    """Test integer_encoded property."""

    def test_shape_with_target_length(self):
        seq = SequenceData("ACGT", target_length=16)
        assert seq.integer_encoded.shape == (1, 16)

    def test_values_no_padding(self):
        seq = SequenceData("ACGT", target_length=4)
        expected = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
        assert torch.equal(seq.integer_encoded, expected)

    def test_padding_applied(self):
        seq = SequenceData("AC", target_length=6)
        ie = seq.integer_encoded[0]
        # Centre-padded: 2 pads left, 2 pads right
        assert ie[0].item() == PADDING_INDEX
        assert ie[1].item() == PADDING_INDEX
        assert ie[2].item() == 0  # A
        assert ie[3].item() == 1  # C
        assert ie[4].item() == PADDING_INDEX
        assert ie[5].item() == PADDING_INDEX

    def test_cropping_applied(self):
        seq = SequenceData("AACCGGTT", target_length=4)
        ie = seq.integer_encoded
        assert ie.shape == (1, 4)
        # Centre crop of AACCGGTT (len 8, target 4): start=(8-4)//2=2 → CCGG
        assert ie[0, 0].item() == 1  # C
        assert ie[0, 1].item() == 1  # C
        assert ie[0, 2].item() == 2  # G
        assert ie[0, 3].item() == 2  # G

    def test_mixed_lengths_padded_to_max(self):
        """Without target_length, sequences are padded to the longest."""
        seq = SequenceData(["ACGT", "AC"])
        ie = seq.integer_encoded
        assert ie.shape == (2, 4)
        # Second sequence should be centre-padded to length 4
        assert ie[1, 0].item() == PADDING_INDEX
        assert ie[1, 1].item() == 0  # A
        assert ie[1, 2].item() == 1  # C
        assert ie[1, 3].item() == PADDING_INDEX

    def test_n_bases_encoded(self):
        seq = SequenceData("ANGN", target_length=4)
        ie = seq.integer_encoded[0]
        assert ie[1].item() == 4  # N → 4

    def test_dtype(self):
        seq = SequenceData("ACGT", target_length=4)
        assert seq.integer_encoded.dtype == torch.int64


class TestOneHotEncoding:
    """Test one_hot property."""

    def test_shape(self):
        seq = SequenceData("ACGT", target_length=8)
        assert seq.one_hot.shape == (1, 8, 4)

    def test_dtype(self):
        seq = SequenceData("ACGT", target_length=4)
        assert seq.one_hot.dtype == torch.float32

    def test_values_for_known_sequence(self):
        seq = SequenceData("ACGT", target_length=4)
        oh = seq.one_hot[0]
        # A=[1,0,0,0], C=[0,1,0,0], G=[0,0,1,0], T=[0,0,0,1]
        assert torch.equal(oh[0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
        assert torch.equal(oh[1], torch.tensor([0.0, 1.0, 0.0, 0.0]))
        assert torch.equal(oh[2], torch.tensor([0.0, 0.0, 1.0, 0.0]))
        assert torch.equal(oh[3], torch.tensor([0.0, 0.0, 0.0, 1.0]))

    def test_padding_onehot(self):
        """Padding positions should get ONEHOT_PAD = [0.25, 0.25, 0.25, 0.25]."""
        seq = SequenceData("AC", target_length=4)
        oh = seq.one_hot[0]
        # First position is padding
        assert torch.allclose(oh[0], torch.tensor([0.25, 0.25, 0.25, 0.25]))


# ---------------------------------------------------------------------------
# Metadata / helpers
# ---------------------------------------------------------------------------


class TestMetadata:
    """Test padding_mask and metadata() helpers."""

    def test_padding_mask_shape(self):
        seq = SequenceData("AC", target_length=6)
        assert seq.padding_mask.shape == (1, 6)

    def test_padding_mask_values(self):
        seq = SequenceData("AC", target_length=6)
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
        seq = SequenceData(["ACGT", "AC"], target_length=8, metadata_df=df)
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
        seq = SequenceData("ACGT", target_length=4)
        meta = seq.metadata()
        assert "name" not in meta[0]


# ---------------------------------------------------------------------------
# Base class relationship
# ---------------------------------------------------------------------------


class TestBaseClass:
    """Test that SequenceData inherits from BaseSequenceData."""

    def test_isinstance(self):
        seq = SequenceData("ACGT", target_length=4)
        assert isinstance(seq, BaseSequenceData)

    def test_base_class_provides_one_hot(self):
        """one_hot is inherited from BaseSequenceData."""
        seq = SequenceData("ACGT", target_length=4)
        assert seq.one_hot.shape == (1, 4, 4)
        assert seq.one_hot.dtype == torch.float32

    def test_base_class_provides_padding_mask(self):
        """padding_mask is inherited from BaseSequenceData."""
        seq = SequenceData("AC", target_length=6)
        assert seq.padding_mask.shape == (1, 6)
        assert seq.padding_mask[0, 0].item() is True
        assert seq.padding_mask[0, 2].item() is False

    def test_base_class_provides_names(self):
        """names is inherited from BaseSequenceData."""
        df = pd.DataFrame({"col": [1]}, index=["enh1"])
        seq = SequenceData(["ACGT"], metadata_df=df)
        assert seq.names == ["enh1"]

    def test_metadata_when_cropped(self):
        seq = SequenceData("AACCGGTT", target_length=4)
        meta = seq.metadata()
        assert meta[0]["left_pad"] == 0
        assert meta[0]["right_pad"] == 0

    def test_original_lengths(self):
        seq = SequenceData(["ACGT", "AC"])
        assert seq.original_lengths == [4, 2]


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


class TestCaching:
    """Verify that repeated access returns the same tensor objects."""

    def test_integer_encoded_cached(self):
        seq = SequenceData("ACGT", target_length=8)
        first = seq.integer_encoded
        second = seq.integer_encoded
        assert first is second

    def test_one_hot_cached(self):
        seq = SequenceData("ACGT", target_length=8)
        first = seq.one_hot
        second = seq.one_hot
        assert first is second


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and boundary conditions."""

    def test_single_base(self):
        seq = SequenceData("A", target_length=1)
        assert seq.integer_encoded.shape == (1, 1)
        assert seq.integer_encoded[0, 0].item() == 0

    def test_all_ns(self):
        seq = SequenceData("NNNN", target_length=4)
        assert (seq.integer_encoded == 4).all()

    def test_lowercase_accepted(self):
        seq = SequenceData("acgt", target_length=4)
        expected = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
        assert torch.equal(seq.integer_encoded, expected)

    def test_no_target_length_single_seq(self):
        """Without target_length and a single seq, L = len(seq)."""
        seq = SequenceData("ACGT")
        assert seq.integer_encoded.shape == (1, 4)


# ---------------------------------------------------------------------------
# target_length resolution
# ---------------------------------------------------------------------------


class TestTargetLengthResolution:
    """Test that target_length resolves correctly."""

    def test_explicit_target_length_returned(self):
        seq = SequenceData("ACGT", target_length=16)
        assert seq.target_length == 16

    def test_none_before_encoding(self):
        seq = SequenceData("ACGT")
        assert seq.target_length is None

    def test_resolved_after_encoding(self):
        seq = SequenceData(["ACGT", "AC"])
        assert seq.target_length is None
        _ = seq.integer_encoded  # trigger lazy build
        assert seq.target_length == 4  # max of [4, 2]

    def test_repr_shows_resolved_length(self):
        seq = SequenceData("ACGT")
        _ = seq.integer_encoded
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
        seq = SequenceData(["ACGT"], target_length=8, metadata_df=df)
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
        seq = SequenceData(["ACGT" * 4])  # length 16, matches model
        out = seq.prepare_onehot(model)
        assert out.shape == (1, 16, 4)

    def test_output_shape_shorter_padded(self, model):
        seq = SequenceData(["ACGT"])  # length 4, needs padding to 16
        out = seq.prepare_onehot(model)
        assert out.shape == (1, 16, 4)

    def test_requires_grad(self, model):
        seq = SequenceData(["ACGT" * 4])
        out = seq.prepare_onehot(model)
        assert out.requires_grad

    def test_dtype_float32(self, model):
        seq = SequenceData(["ACGT" * 4])
        out = seq.prepare_onehot(model)
        assert out.dtype == torch.float32

    def test_raises_if_too_long(self, model):
        seq = SequenceData(["ACGT" * 8])  # length 32 > model input 16
        with pytest.raises(ValueError, match="exceeds model input length"):
            seq.prepare_onehot(model)
