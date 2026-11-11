"""Regression tests for Tangermeme marginalization on real BaseModels (RegRex #343).

The adapter must reach the model through ``forward_onehot``, keep N and padding as
encoded, and hand the content mask to models that consume one.
"""

import torch

from regrex.interpretation import marginalize, run_marginalization_analysis
from regrex.models.forward import forward_onehot_with_content_mask
from regrex.utils.sequence_encoding import N_INDEX

from .conftest import assert_rows_keep_their_own_sequence

MOTIF = "GATAA"


def test_marginalize_runs_on_dilated_cnn(small_cnn, acgt_onehot):
    y_before, y_after = marginalize(small_cnn, acgt_onehot, MOTIF, device="cpu", batch_size=2)

    with torch.no_grad():
        expected = small_cnn.forward_onehot(acgt_onehot.transpose(1, 2))
    torch.testing.assert_close(y_before, expected)
    assert y_after.shape == y_before.shape
    assert not torch.allclose(y_before, y_after), "substituting the motif must change a nonlinear model's output"


def test_marginalize_forwards_content_mask(recording_cnn, padded_sequence):
    X = padded_sequence.one_hot.permute(0, 2, 1).contiguous()
    content_mask = padded_sequence.content_mask

    marginalize(recording_cnn, X, MOTIF, device="cpu", content_mask=content_mask)

    assert recording_cnn.seen_masks, "model was never called through forward_onehot"
    for seen in recording_cnn.seen_masks:
        assert seen is not None, "content_mask was dropped on the way to the model"
        assert torch.equal(seen, content_mask.expand(seen.shape[0], -1))


def test_marginalize_forwards_each_rows_content_mask(recording_cnn, padded_pair):
    X = padded_pair.one_hot.permute(0, 2, 1).contiguous()
    content_mask = padded_pair.content_mask
    assert not torch.equal(content_mask[0], content_mask[1])

    marginalize(recording_cnn, X, MOTIF, device="cpu", batch_size=2, content_mask=content_mask)

    assert recording_cnn.seen_inputs, "model was never called through forward_onehot"
    for x, mask in zip(recording_cnn.seen_inputs, recording_cnn.seen_masks, strict=True):
        assert mask is not None, "content_mask was dropped on the way to the model"
        owner = assert_rows_keep_their_own_sequence(x, padded_pair, require_all=False)
        assert torch.equal(mask, content_mask[owner]), "a row travelled with another sequence's mask"
    assert_rows_keep_their_own_sequence(torch.cat(recording_cnn.seen_inputs), padded_pair)


def test_analysis_explains_the_masked_prediction_on_the_real_sequence(small_cnn, padded_sequence):
    """``predictions_before`` is the model's prediction on the sequence as encoded, with its mask."""
    one_hot = padded_sequence.one_hot
    content_mask = padded_sequence.content_mask
    is_n = padded_sequence.integer_encoded == N_INDEX
    assert (~content_mask).any() and is_n.any()

    with torch.no_grad():
        expected = forward_onehot_with_content_mask(small_cnn, one_hot, content_mask=content_mask)
        # Sensitivity check: the historical A-for-unknown, unmasked prediction must differ,
        # otherwise this test could not detect the substitution.
        a_filled = one_hot.clone()
        unknown = (~content_mask) | is_n
        a_filled[unknown] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        assert not torch.allclose(small_cnn.forward_onehot(a_filled), expected)

    results = run_marginalization_analysis(
        model=small_cnn, seq_data=padded_sequence, motifs=[MOTIF], device="cpu", batch_size=2
    )

    torch.testing.assert_close(results[MOTIF]["predictions_before"], expected)
