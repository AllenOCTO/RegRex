"""Tests for the shared tangermeme input decoding and placeholder handling."""

import pytest
import torch

from regrex.interpretation.tangermeme.inputs import (
    PLACEHOLDER_INDEX,
    decode_onehot_input,
    restore_canonical_rows,
    with_placeholder_bases,
)
from regrex.utils.sequence_encoding import N_INDEX, NUM_BASES, ONEHOT_N, ONEHOT_PAD, PADDING_INDEX, indices_to_onehot


def _clean(batch: int = 3, length: int = 16) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return indices_to_onehot(torch.randint(0, NUM_BASES, (batch, length), generator=generator)).permute(0, 2, 1)


def _codes_with_n_and_padding(batch: int = 2, length: int = 16) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    integer = torch.randint(0, NUM_BASES, (batch, length), generator=generator)
    integer[0, 3] = N_INDEX
    integer[1, :4] = PADDING_INDEX
    integer[1, -2:] = PADDING_INDEX
    return integer


class TestDecode:
    def test_bases_n_and_padding_are_decoded(self):
        X = _clean()
        X[0, :, 3] = torch.tensor(ONEHOT_N)
        X[2, :, 0] = torch.tensor(ONEHOT_PAD)
        integer = decode_onehot_input(X, caller="test")
        assert integer.shape == (3, 16)
        assert integer[0, 3] == N_INDEX
        assert integer[2, 0] == PADDING_INDEX
        torch.testing.assert_close(indices_to_onehot(integer), X.transpose(1, 2))

    def test_wrong_shape_is_rejected(self):
        with pytest.raises(ValueError, match=r"\(B, 4, L\)"):
            decode_onehot_input(torch.zeros(2, 16, 4), caller="test")

    def test_non_canonical_rows_are_counted_and_named(self):
        X = _clean()
        X[0, :, 3] = torch.tensor(ONEHOT_N)  # allowed, must not be counted
        X[2, :, 0] = torch.tensor(ONEHOT_PAD)  # allowed, must not be counted
        X[1, :, 5] = torch.tensor([0.5, 0.5, 0.0, 0.0])

        with pytest.raises(ValueError) as excinfo:
            decode_onehot_input(X, caller="deep_lift_shap")
        msg = str(excinfo.value)

        assert msg.startswith("deep_lift_shap cannot score 1 of 48 positions")
        assert "1 row(s) in sequence(s) 1" in msg
        assert "neither a canonical base, N nor padding" in msg

    def test_long_sequence_lists_are_truncated(self):
        X = _clean(batch=8)
        X[:, :, 0] = torch.tensor([0.5, 0.5, 0.0, 0.0]).unsqueeze(0).expand(X.shape[0], -1)
        with pytest.raises(ValueError, match=r"sequence\(s\) 0, 1, 2, 3, 4, \.\.\. \(8 sequences\)"):
            decode_onehot_input(X, caller="test")


class TestPlaceholders:
    """N and padding travel to tangermeme as one base and come back as their canonical rows."""

    def test_placeholder_rows_are_one_base_and_restored(self):
        integer = _codes_with_n_and_padding()
        fixed = (integer == N_INDEX) | (integer == PADDING_INDEX)
        canonical = indices_to_onehot(integer)  # (B, L, 4)

        placeholder = with_placeholder_bases(canonical, fixed)

        torch.testing.assert_close(placeholder.sum(dim=-1), torch.ones(integer.shape))
        assert torch.all(placeholder[fixed].argmax(dim=-1) == PLACEHOLDER_INDEX)
        torch.testing.assert_close(placeholder[~fixed], canonical[~fixed])

        # tangermeme casts auxiliary inputs to the model dtype; codes come back as floats.
        restored = restore_canonical_rows(placeholder.permute(0, 2, 1), integer.to(torch.float32))
        torch.testing.assert_close(restored, canonical.permute(0, 2, 1))

    def test_one_mask_serves_a_stack_of_references(self):
        integer = _codes_with_n_and_padding()[1]  # (L,)
        fixed = integer == PADDING_INDEX
        references = indices_to_onehot(integer.unsqueeze(0).expand(5, -1))  # (R, L, 4)

        placeholder = with_placeholder_bases(references, fixed)

        assert placeholder.shape == references.shape
        assert torch.all(placeholder[:, fixed].argmax(dim=-1) == PLACEHOLDER_INDEX)
        torch.testing.assert_close(placeholder[:, ~fixed], references[:, ~fixed])

    def test_misaligned_mask_is_rejected(self):
        with pytest.raises(ValueError, match="do not align"):
            with_placeholder_bases(torch.zeros(2, 16, NUM_BASES), torch.zeros(3, 16, dtype=torch.bool))

    def test_restore_keeps_gradient_only_on_bases(self):
        integer = _codes_with_n_and_padding()
        fixed = (integer == N_INDEX) | (integer == PADDING_INDEX)
        x = with_placeholder_bases(indices_to_onehot(integer), fixed).permute(0, 2, 1).requires_grad_()

        restore_canonical_rows(x, integer.to(torch.float32)).sum().backward()

        assert x.grad is not None
        grad = x.grad.permute(0, 2, 1)  # (B, L, 4)
        assert torch.all(grad[fixed] == 0), "fixed positions must receive no gradient"
        assert torch.all(grad[~fixed] == 1), "base positions must keep their gradient"

    def test_restore_without_fixed_positions_returns_input(self):
        X = _clean()
        integer = decode_onehot_input(X, caller="test")
        assert restore_canonical_rows(X, integer.to(torch.float32)) is X

    def test_restore_rejects_wrong_code_shape(self):
        with pytest.raises(ValueError, match=r"\(B, L\)"):
            restore_canonical_rows(torch.zeros(2, NUM_BASES, 16), torch.zeros(2, 15))
