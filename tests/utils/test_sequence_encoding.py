"""
Tests for sequence encoding constants and functions.

Covers the single-source-of-truth constants (ONEHOT_N, ONEHOT_PAD, etc.)
and the canonical torch encoding function ``indices_to_onehot``.
"""

import numpy as np
import pytest
import torch

from enhancerdesigner.utils.sequence_encoding import (
    N_INDEX,
    NUM_BASES,
    ONEHOT_N,
    ONEHOT_PAD,
    PADDING_INDEX,
    indices_to_onehot,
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
        t = torch.tensor([0, 1, 2, 3])
        oh = indices_to_onehot(t)
        expected = torch.eye(4)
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
        t = torch.tensor([0, N_INDEX, PADDING_INDEX])
        oh = indices_to_onehot(t)

        # A
        torch.testing.assert_close(oh[0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
        # N
        torch.testing.assert_close(oh[1], torch.tensor(ONEHOT_N))
        # Padding
        torch.testing.assert_close(oh[2], torch.tensor(ONEHOT_PAD))

    def test_output_shape_1d(self):
        """1-D input produces (L, 4) output."""
        t = torch.randint(0, 4, (128,))
        oh = indices_to_onehot(t)
        assert oh.shape == (128, 4)

    def test_output_shape_2d(self):
        """2-D input (B, L) produces (B, L, 4) output."""
        t = torch.randint(0, 4, (3, 64))
        oh = indices_to_onehot(t)
        assert oh.shape == (3, 64, 4)

    def test_standard_bases_sum_to_one(self):
        """Each standard-base row sums to 1."""
        t = torch.randint(0, 4, (100,))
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
