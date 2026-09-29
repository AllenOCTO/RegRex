"""
Tests for sequence encoding constants and functions.

Covers the single-source-of-truth constants (ONEHOT_N, ONEHOT_PAD, etc.)
and the canonical torch encoding function ``indices_to_onehot``.
"""

import numpy as np
import pytest
import torch

from regrex.utils.sequence_encoding import (
    N_INDEX,
    NUC_TO_IDX,
    NUM_BASES,
    ONEHOT_N,
    ONEHOT_PAD,
    PADDING_INDEX,
    indices_to_onehot,
    one_hot_to_indices,
    seq_to_indices,
    to_one_hot,
)

# ---------------------------------------------------------------------------
# Constants sanity
# ---------------------------------------------------------------------------


class TestConstants:
    """Ensure encoding constants are internally consistent."""

    def test_onehot_n_length(self):
        assert len(ONEHOT_N) == NUM_BASES

    def test_onehot_pad_length(self):
        assert len(ONEHOT_PAD) == NUM_BASES

    def test_onehot_pad_sums_to_one(self):
        assert pytest.approx(sum(ONEHOT_PAD)) == 1.0

    def test_n_index_above_bases(self):
        assert N_INDEX == NUM_BASES  # N is the next index after ACGT

    def test_padding_index_negative(self):
        assert PADDING_INDEX < 0


# ---------------------------------------------------------------------------
# indices_to_onehot (torch)
# ---------------------------------------------------------------------------


class TestIndicesToOnehot:
    """Test the canonical PyTorch integer-to-one-hot function."""

    def test_standard_bases(self):
        """A=0,C=1,G=2,T=3 produce correct one-hot rows."""
        t = torch.arange(NUM_BASES)
        oh = indices_to_onehot(t)
        expected = torch.eye(NUM_BASES)
        torch.testing.assert_close(oh, expected)

    def test_n_encoding(self):
        """N (index 4) maps to ONEHOT_N constant."""
        t = torch.tensor([N_INDEX])
        oh = indices_to_onehot(t)
        expected = torch.tensor([ONEHOT_N])
        torch.testing.assert_close(oh, expected)

    def test_padding_encoding(self):
        """Padding (index -1) maps to ONEHOT_PAD constant."""
        t = torch.tensor([PADDING_INDEX])
        oh = indices_to_onehot(t)
        expected = torch.tensor([ONEHOT_PAD])
        torch.testing.assert_close(oh, expected)

    def test_mixed_input(self):
        """Combined A, N, padding in one tensor."""
        t = torch.tensor([NUC_TO_IDX["A"], N_INDEX, PADDING_INDEX])
        oh = indices_to_onehot(t)

        # A
        torch.testing.assert_close(oh[0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
        # N
        torch.testing.assert_close(oh[1], torch.tensor(ONEHOT_N))
        # Padding
        torch.testing.assert_close(oh[2], torch.tensor(ONEHOT_PAD))

    def test_output_shape_1d(self):
        """1-D input produces (L, NUM_BASES) output."""
        t = torch.randint(0, NUM_BASES, (128,))
        oh = indices_to_onehot(t)
        assert oh.shape == (128, NUM_BASES)

    def test_output_shape_2d(self):
        """2-D input (B, L) produces (B, L, NUM_BASES) output."""
        t = torch.randint(0, NUM_BASES, (3, 64))
        oh = indices_to_onehot(t)
        assert oh.shape == (3, 64, NUM_BASES)

    def test_standard_bases_sum_to_one(self):
        """Each standard-base row sums to 1."""
        t = torch.randint(0, NUM_BASES, (100,))
        oh = indices_to_onehot(t)
        torch.testing.assert_close(oh.sum(dim=-1), torch.ones(100))

    def test_dtype_is_float(self):
        """Output is float regardless of input dtype."""
        t = torch.tensor([0, 1], dtype=torch.long)
        oh = indices_to_onehot(t)
        assert oh.dtype == torch.float32

    def test_device_preserved(self):
        """Output is on the same device as input."""
        t = torch.tensor([0, 1])
        oh = indices_to_onehot(t)
        assert oh.device == t.device


# ---------------------------------------------------------------------------
# Consistency: numpy to_one_hot vs torch indices_to_onehot
# ---------------------------------------------------------------------------


class TestNumpyTorchConsistency:
    """Ensure numpy ``to_one_hot`` and torch ``indices_to_onehot`` agree."""

    def test_standard_bases_match(self):
        idx = np.array([0, 1, 2, 3], dtype=np.int8)
        np_oh = to_one_hot(idx)
        torch_oh = indices_to_onehot(torch.tensor(idx, dtype=torch.long)).numpy()
        np.testing.assert_array_almost_equal(np_oh, torch_oh)

    def test_n_matches(self):
        idx = np.array([N_INDEX], dtype=np.int8)
        np_oh = to_one_hot(idx)
        torch_oh = indices_to_onehot(torch.tensor(idx, dtype=torch.long)).numpy()
        np.testing.assert_array_almost_equal(np_oh, torch_oh)

    def test_padding_matches(self):
        idx = np.array([PADDING_INDEX], dtype=np.int8)
        np_oh = to_one_hot(idx)
        torch_oh = indices_to_onehot(torch.tensor(idx, dtype=torch.long)).numpy()
        np.testing.assert_array_almost_equal(np_oh, torch_oh)

    def test_full_sequence_matches(self):
        """A realistic mixed sequence gives identical results in both paths."""
        seq = "ACGTN."
        idx = seq_to_indices(seq)
        np_oh = to_one_hot(idx)
        torch_oh = indices_to_onehot(torch.tensor(idx, dtype=torch.long)).numpy()
        np.testing.assert_array_almost_equal(np_oh, torch_oh)


# ---------------------------------------------------------------------------
# one_hot_to_indices
# ---------------------------------------------------------------------------


class TestOneHotToIndices:
    """Inverse conversion preserves canonical N/padding and keeps argmax for other rows."""

    def test_numpy_round_trips_canonical_encoding(self):
        idx = seq_to_indices("ACGTN.")
        np.testing.assert_array_equal(one_hot_to_indices(to_one_hot(idx)), idx)

    def test_torch_round_trips_canonical_encoding(self):
        idx = torch.tensor([[0, 4, -1, 3], [-1, -1, 2, 4]])
        result = one_hot_to_indices(indices_to_onehot(idx))
        torch.testing.assert_close(torch.from_numpy(result), idx)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    def test_float_dtypes_keep_n_and_padding(self, dtype):
        one_hot = np.array([ONEHOT_N, ONEHOT_PAD, [0, 0, 1, 0]], dtype=dtype)
        np.testing.assert_array_equal(one_hot_to_indices(one_hot), [N_INDEX, PADDING_INDEX, 2])

    def test_integer_one_hot_all_zero_is_n_not_padding(self):
        one_hot = np.array([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(one_hot_to_indices(one_hot), [N_INDEX, 1])

    def test_non_canonical_rows_use_argmax(self):
        probabilities = np.array([[0.1, 0.2, 0.6, 0.1], [0.25, 0.25, 0.5, 0.0], [0.3, 0.3, 0.2, 0.2]])
        np.testing.assert_array_equal(one_hot_to_indices(probabilities), [2, 2, 0])
        result = one_hot_to_indices(torch.tensor(probabilities, requires_grad=True))
        np.testing.assert_array_equal(result, [2, 2, 0])


# ---------------------------------------------------------------------------
# reverse_complement
# ---------------------------------------------------------------------------


class TestReverseComplement:
    """Tests for the reverse_complement utility."""

    def test_index_encoded_standard_bases(self):
        """AACG (0012) → rev GCAA (2100) → complement CGTT (1233)."""
        from regrex.utils.sequence_encoding import reverse_complement

        seq = torch.tensor([0, 0, 1, 2])  # AACG
        rc = reverse_complement(seq)
        assert rc.tolist() == [1, 2, 3, 3]  # CGTT

    def test_index_encoded_preserves_special(self):
        """N and padding must not be complemented."""
        from regrex.utils.sequence_encoding import reverse_complement

        seq = torch.tensor([NUC_TO_IDX["A"], N_INDEX, PADDING_INDEX, NUC_TO_IDX["T"]])
        rc = reverse_complement(seq)
        # reversed: T, pad, N, A → complement: A, pad, N, T
        assert rc.tolist() == [NUC_TO_IDX["A"], PADDING_INDEX, N_INDEX, NUC_TO_IDX["T"]]

    def test_onehot_single(self):
        """One-hot (L, NUM_BASES): ACG → reverse GCA → complement CGT."""
        from regrex.utils.sequence_encoding import reverse_complement

        # A=[1,0,0,0] C=[0,1,0,0] G=[0,0,1,0]
        seq = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=torch.float)
        rc = reverse_complement(seq)
        # Expected: C=[0,1,0,0] G=[0,0,1,0] T=[0,0,0,1]
        expected = torch.tensor([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.float)
        torch.testing.assert_close(rc, expected)

    def test_index_encoded_batch(self):
        """Batched index-encoded (B, L) reverse complement with L != 4."""
        from regrex.utils.sequence_encoding import reverse_complement

        # Use L=5 to avoid shape ambiguity with one-hot (L, NUM_BASES)
        seq = torch.tensor([[0, 1, 2, 3, 0], [3, 2, 1, 0, 1]])
        rc = reverse_complement(seq)
        assert rc.shape == (2, 5)
        # Row 0: ACGTA → rev ATGCA → comp TACGT = [3,0,1,2,3]
        assert rc[0].tolist() == [3, 0, 1, 2, 3]
        # Row 1: TGCAC → rev CACGT → comp GTGCA = [2,3,2,1,0]
        assert rc[1].tolist() == [2, 3, 2, 1, 0]

    def test_index_encoded_batch_l4(self):
        """Batched index-encoded (B, L) with L=4 is not misclassified as one-hot."""
        from regrex.utils.sequence_encoding import reverse_complement

        # AACT → rev TCAA → comp AGTT = [0,2,3,3]
        seq = torch.tensor([[0, 0, 1, 3]])
        rc = reverse_complement(seq)
        assert rc.shape == (1, 4)
        assert rc[0].tolist() == [0, 2, 3, 3]

    def test_onehot_batch(self):
        """Batched one-hot (B, L, NUM_BASES) reverse complement."""
        from regrex.utils.sequence_encoding import reverse_complement

        seq = torch.eye(NUM_BASES).unsqueeze(0).expand(2, -1, -1).clone()  # (2, NUM_BASES, NUM_BASES) = ACGT
        rc = reverse_complement(seq)
        assert rc.shape == (2, NUM_BASES, NUM_BASES)
        # ACGT → rev TGCA → comp ACGT
        torch.testing.assert_close(rc, seq)

    def test_unsupported_shape_raises(self):
        """4-D tensor should raise ValueError."""
        from regrex.utils.sequence_encoding import reverse_complement

        with pytest.raises(ValueError, match="Unsupported shape"):
            reverse_complement(torch.randn(2, 3, 4, 5))
