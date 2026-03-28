"""Tests for the Sequence data class.

Covers:
- Construction from single/multiple DNA strings
- Validation of invalid sequences
- Integer encoding (padding, cropping, mixed-length batches)
- One-hot encoding
- Padding mask and metadata helpers
- Model-aware target length resolution
- Edge cases (N bases, single-base sequences)
"""

import pytest
import torch

from enhancerdesigner.data.sequence import Sequence, _center_pad_or_crop
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.sequence_encoding import PADDING_INDEX

# ---------------------------------------------------------------------------
# Minimal model stub (same pattern as tests/models/test_base_model.py)
# ---------------------------------------------------------------------------


class _StubModel(BaseModel):
    """Minimal BaseModel for testing Sequence's model-awareness."""

    def __init__(self, input_length: int = 32, bin_size: int = 1):
        super().__init__()
        self._input_length = input_length
        self._bin_size = bin_size
        self._dummy = torch.nn.Linear(1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ones(x.shape[0], 1, 1, device=x.device)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        return torch.ones(x.shape[0], 1, 1, device=x.device)

    @property
    def target_names(self) -> list[str]:
        return ["track_0"]

    @property
    def input_length(self) -> int:
        return self._input_length

    @property
    def bin_size(self) -> int:
        return self._bin_size

    @property
    def output_bins(self) -> int:
        return 1


# ---------------------------------------------------------------------------
# _center_pad_or_crop helper
# ---------------------------------------------------------------------------


class TestCenterPadOrCrop:
    """Unit tests for the padding/cropping helper."""

    def test_no_change_when_equal(self):
        import numpy as np

        arr = np.array([0, 1, 2, 3], dtype=np.int8)
        result = _center_pad_or_crop(arr, 4)
        assert list(result) == [0, 1, 2, 3]

    def test_center_pad(self):
        import numpy as np

        arr = np.array([0, 1], dtype=np.int8)
        result = _center_pad_or_crop(arr, 6)
        assert len(result) == 6
        # Padding positions should be PADDING_INDEX
        assert result[0] == PADDING_INDEX
        assert result[1] == PADDING_INDEX
        assert result[2] == 0
        assert result[3] == 1
        assert result[4] == PADDING_INDEX
        assert result[5] == PADDING_INDEX

    def test_center_crop(self):
        import numpy as np

        arr = np.array([0, 1, 2, 3, 4, 5], dtype=np.int8)
        result = _center_pad_or_crop(arr, 2)
        assert len(result) == 2
        # Centre 2 of [0,1,2,3,4,5] → start=(6-2)//2=2 → [2,3]
        assert list(result) == [2, 3]


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    """Test Sequence creation from various inputs."""

    def test_single_string(self):
        seq = Sequence("ACGT")
        assert len(seq) == 1
        assert seq.raw_sequences == ["ACGT"]

    def test_list_of_strings(self):
        seq = Sequence(["ACGT", "AAAA"])
        assert len(seq) == 2

    def test_with_names(self):
        seq = Sequence(["ACGT", "TTTT"], names=["enh1", "enh2"])
        assert seq.names == ["enh1", "enh2"]

    def test_names_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="Length of names"):
            Sequence(["ACGT"], names=["a", "b"])

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="At least one"):
            Sequence([])

    def test_invalid_sequence_raises(self):
        with pytest.raises(ValueError, match="Invalid DNA"):
            Sequence("ACGTXYZ")

    def test_repr(self):
        seq = Sequence(["ACGT", "TT"], target_length=8)
        r = repr(seq)
        assert "n=2" in r
        assert "target_length=8" in r


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


class TestIntegerEncoding:
    """Test integer_encoded property."""

    def test_shape_with_target_length(self):
        seq = Sequence("ACGT", target_length=16)
        assert seq.integer_encoded.shape == (1, 16)

    def test_values_no_padding(self):
        seq = Sequence("ACGT", target_length=4)
        expected = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
        assert torch.equal(seq.integer_encoded, expected)

    def test_padding_applied(self):
        seq = Sequence("AC", target_length=6)
        ie = seq.integer_encoded[0]
        # Centre-padded: 2 pads left, 2 pads right
        assert ie[0].item() == PADDING_INDEX
        assert ie[1].item() == PADDING_INDEX
        assert ie[2].item() == 0  # A
        assert ie[3].item() == 1  # C
        assert ie[4].item() == PADDING_INDEX
        assert ie[5].item() == PADDING_INDEX

    def test_cropping_applied(self):
        seq = Sequence("AACCGGTT", target_length=4)
        ie = seq.integer_encoded
        assert ie.shape == (1, 4)
        # Centre crop of AACCGGTT (len 8, target 4): start=(8-4)//2=2 → CCGG
        assert ie[0, 0].item() == 1  # C
        assert ie[0, 1].item() == 1  # C
        assert ie[0, 2].item() == 2  # G
        assert ie[0, 3].item() == 2  # G

    def test_mixed_lengths_padded_to_max(self):
        """Without target_length, sequences are padded to the longest."""
        seq = Sequence(["ACGT", "AC"])
        ie = seq.integer_encoded
        assert ie.shape == (2, 4)
        # Second sequence should be centre-padded to length 4
        assert ie[1, 0].item() == PADDING_INDEX
        assert ie[1, 1].item() == 0  # A
        assert ie[1, 2].item() == 1  # C
        assert ie[1, 3].item() == PADDING_INDEX

    def test_n_bases_encoded(self):
        seq = Sequence("ANGN", target_length=4)
        ie = seq.integer_encoded[0]
        assert ie[1].item() == 4  # N → 4

    def test_dtype(self):
        seq = Sequence("ACGT", target_length=4)
        assert seq.integer_encoded.dtype == torch.int64


class TestOneHotEncoding:
    """Test one_hot property."""

    def test_shape(self):
        seq = Sequence("ACGT", target_length=8)
        assert seq.one_hot.shape == (1, 8, 4)

    def test_dtype(self):
        seq = Sequence("ACGT", target_length=4)
        assert seq.one_hot.dtype == torch.float32

    def test_values_for_known_sequence(self):
        seq = Sequence("ACGT", target_length=4)
        oh = seq.one_hot[0]
        # A=[1,0,0,0], C=[0,1,0,0], G=[0,0,1,0], T=[0,0,0,1]
        assert torch.equal(oh[0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
        assert torch.equal(oh[1], torch.tensor([0.0, 1.0, 0.0, 0.0]))
        assert torch.equal(oh[2], torch.tensor([0.0, 0.0, 1.0, 0.0]))
        assert torch.equal(oh[3], torch.tensor([0.0, 0.0, 0.0, 1.0]))

    def test_padding_onehot(self):
        """Padding positions should get ONEHOT_PAD = [0.25, 0.25, 0.25, 0.25]."""
        seq = Sequence("AC", target_length=4)
        oh = seq.one_hot[0]
        # First position is padding
        assert torch.allclose(oh[0], torch.tensor([0.25, 0.25, 0.25, 0.25]))


# ---------------------------------------------------------------------------
# Model-aware construction
# ---------------------------------------------------------------------------


class TestModelAware:
    """Test model-aware target length resolution."""

    def test_model_sets_target_length(self):
        model = _StubModel(input_length=64)
        seq = Sequence("ACGT", model=model)
        assert seq.target_length == 64
        assert seq.integer_encoded.shape == (1, 64)

    def test_model_overrides_explicit_length(self):
        model = _StubModel(input_length=64)
        seq = Sequence("ACGT", model=model, target_length=128)
        # model.input_length should win
        assert seq.target_length == 64

    def test_model_reference_stored(self):
        model = _StubModel(input_length=32)
        seq = Sequence("ACGT", model=model)
        assert seq.model is model


# ---------------------------------------------------------------------------
# Metadata / helpers
# ---------------------------------------------------------------------------


class TestMetadata:
    """Test padding_mask and metadata() helpers."""

    def test_padding_mask_shape(self):
        seq = Sequence("AC", target_length=6)
        assert seq.padding_mask.shape == (1, 6)

    def test_padding_mask_values(self):
        seq = Sequence("AC", target_length=6)
        mask = seq.padding_mask[0]
        # padding at [0,1] and [4,5]
        assert mask[0].item() is True
        assert mask[1].item() is True
        assert mask[2].item() is False  # A
        assert mask[3].item() is False  # C
        assert mask[4].item() is True
        assert mask[5].item() is True

    def test_metadata_contents(self):
        seq = Sequence(["ACGT", "AC"], target_length=8, names=["s1", "s2"])
        meta = seq.metadata()
        assert len(meta) == 2
        assert meta[0]["original_length"] == 4
        assert meta[0]["target_length"] == 8
        assert meta[0]["left_pad"] == 2
        assert meta[0]["right_pad"] == 2
        assert meta[0]["name"] == "s1"

        assert meta[1]["original_length"] == 2
        assert meta[1]["left_pad"] == 3
        assert meta[1]["right_pad"] == 3

    def test_metadata_no_names(self):
        seq = Sequence("ACGT", target_length=4)
        meta = seq.metadata()
        assert "name" not in meta[0]

    def test_metadata_when_cropped(self):
        seq = Sequence("AACCGGTT", target_length=4)
        meta = seq.metadata()
        assert meta[0]["left_pad"] == 0
        assert meta[0]["right_pad"] == 0

    def test_original_lengths(self):
        seq = Sequence(["ACGT", "AC"])
        assert seq.original_lengths == [4, 2]


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


class TestCaching:
    """Verify that repeated access returns the same tensor objects."""

    def test_integer_encoded_cached(self):
        seq = Sequence("ACGT", target_length=8)
        first = seq.integer_encoded
        second = seq.integer_encoded
        assert first is second

    def test_one_hot_cached(self):
        seq = Sequence("ACGT", target_length=8)
        first = seq.one_hot
        second = seq.one_hot
        assert first is second


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and boundary conditions."""

    def test_single_base(self):
        seq = Sequence("A", target_length=1)
        assert seq.integer_encoded.shape == (1, 1)
        assert seq.integer_encoded[0, 0].item() == 0

    def test_all_ns(self):
        seq = Sequence("NNNN", target_length=4)
        assert (seq.integer_encoded == 4).all()

    def test_lowercase_accepted(self):
        seq = Sequence("acgt", target_length=4)
        expected = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
        assert torch.equal(seq.integer_encoded, expected)

    def test_no_target_length_single_seq(self):
        """Without target_length and a single seq, L = len(seq)."""
        seq = Sequence("ACGT")
        assert seq.integer_encoded.shape == (1, 4)
