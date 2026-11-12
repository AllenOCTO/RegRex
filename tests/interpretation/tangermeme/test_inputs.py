"""Tests for the shared tangermeme input validator."""

import pytest
import torch

from regrex.interpretation.tangermeme.inputs import require_scorable_onehot
from regrex.utils.sequence_encoding import N_INDEX, NUM_BASES, ONEHOT_N, ONEHOT_PAD, indices_to_onehot


def _clean(batch: int = 3, length: int = 16) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return indices_to_onehot(torch.randint(0, NUM_BASES, (batch, length), generator=generator)).permute(0, 2, 1)


def test_bases_and_n_are_accepted_and_decoded():
    X = _clean()
    X[0, :, 3] = torch.tensor(ONEHOT_N)
    integer = require_scorable_onehot(X, caller="test")
    assert integer.shape == (3, 16)
    assert integer[0, 3] == N_INDEX
    torch.testing.assert_close(indices_to_onehot(integer), X.transpose(1, 2))


def test_wrong_shape_is_rejected():
    with pytest.raises(ValueError, match=r"\(B, 4, L\)"):
        require_scorable_onehot(torch.zeros(2, 16, 4), caller="test")


def test_message_counts_each_kind_and_names_sequences():
    X = _clean()
    X[0, :, 3] = torch.tensor(ONEHOT_N)  # allowed, must not be counted
    X[2, :, 0] = torch.tensor(ONEHOT_PAD)
    X[2, :, 1] = torch.tensor(ONEHOT_PAD)
    X[1, :, 5] = torch.tensor([0.5, 0.5, 0.0, 0.0])

    with pytest.raises(ValueError) as excinfo:
        require_scorable_onehot(X, caller="deep_lift_shap")
    msg = str(excinfo.value)

    assert msg.startswith("deep_lift_shap cannot score 3 of 48 positions")
    assert "2 padding position(s) in sequence(s) 2" in msg
    assert "1 non-one-hot rows position(s) in sequence(s) 1" in msg
    assert "N position" not in msg
    # The caller's options, each actionable.
    assert "Crop each sequence" in msg
    assert "flanking genome" in msg
    assert "content_mask" in msg
    assert "saliency_map, integrated_gradients and in_silico_mutagenesis" in msg
    assert "backend=gradient" in msg


def test_long_sequence_lists_are_truncated():
    X = _clean(batch=8)
    X[:, :, 0] = torch.tensor(ONEHOT_PAD).unsqueeze(0).expand(X.shape[0], -1)
    with pytest.raises(ValueError, match=r"sequence\(s\) 0, 1, 2, 3, 4, \.\.\. \(8 sequences\)"):
        require_scorable_onehot(X, caller="test")
