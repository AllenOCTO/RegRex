"""Regression tests for Tangermeme marginalization on real BaseModels (RegRex #343).

The adapter must reach the model through ``forward_onehot``, keep N and padding as
encoded, and hand the content mask to models that consume one, row by row. The substitution is project-owned (tangermeme's rejects N), so its placement
and bounds are pinned here too.
"""

import pytest
import torch

from regrex.data.inputs.sequence_data import SequenceData
from regrex.interpretation import marginalize, run_marginalization_analysis
from regrex.utils.sequence_encoding import (
    N_INDEX,
    NUM_BASES,
    ONEHOT_N,
    ONEHOT_PAD,
    PADDING_INDEX,
    indices_to_seq,
    seq_to_indices,
)

from .conftest import SEQ_LEN, owner_of_rows

MOTIF = "GATAA"


def test_marginalize_runs_on_dilated_cnn(small_cnn, acgt_onehot):
    y_before, y_after = marginalize(small_cnn, acgt_onehot, MOTIF, device="cpu", batch_size=2)

    with torch.no_grad():
        expected = small_cnn.forward_onehot(acgt_onehot.transpose(1, 2))
    torch.testing.assert_close(y_before, expected)
    assert y_after.shape == y_before.shape
    assert not torch.allclose(y_before, y_after), "substituting the motif must change a nonlinear model's output"


def test_marginalize_accepts_padding_and_keeps_it_as_encoded(recording_cnn, padded_sequence):
    X = padded_sequence.one_hot.permute(0, 2, 1).contiguous()
    is_pad = padded_sequence.integer_encoded[0] == PADDING_INDEX
    assert is_pad.any()

    y_before, y_after = marginalize(recording_cnn, X, MOTIF, device="cpu")

    seen = torch.cat(recording_cnn.seen_inputs)  # (rows, L, 4)
    torch.testing.assert_close(
        seen[:, is_pad],
        torch.tensor(ONEHOT_PAD).expand(seen.shape[0], int(is_pad.sum()), NUM_BASES),
        msg="padding was rewritten before reaching the model",
    )
    with torch.no_grad():
        expected = recording_cnn.forward_onehot(padded_sequence.one_hot)
    torch.testing.assert_close(y_before, expected)
    assert not torch.allclose(y_before, y_after)


def test_marginalize_keeps_n_as_encoded(recording_cnn, n_sequence):
    X = n_sequence.one_hot.permute(0, 2, 1).contiguous()
    is_n = n_sequence.integer_encoded[0] == N_INDEX

    y_before, y_after = marginalize(recording_cnn, X, MOTIF, device="cpu")

    with torch.no_grad():
        expected = recording_cnn.forward_onehot(n_sequence.one_hot)
    torch.testing.assert_close(y_before, expected)
    seen = torch.cat(recording_cnn.seen_inputs)
    torch.testing.assert_close(seen[:, is_n], torch.tensor(ONEHOT_N).expand(seen.shape[0], int(is_n.sum()), NUM_BASES))
    assert not torch.allclose(y_before, y_after)


def test_substitution_is_centred_and_wildcards_keep_the_sequence(recording_cnn, acgt_onehot):
    """``start=None`` centres the motif as tangermeme does; N columns leave the sequence alone."""
    motif = "GANAA"
    marginalize(recording_cnn, acgt_onehot, motif, device="cpu", batch_size=2)

    before, after = recording_cnn.seen_inputs  # (B, L, 4) each, channels-last
    start = SEQ_LEN // 2 - len(motif) // 2
    window = after[:, start : start + len(motif)].argmax(dim=-1)  # (B, K)
    expected = torch.as_tensor(seq_to_indices(motif).astype("int64")).expand(2, -1).clone()
    expected[:, 2] = before[:, start + 2].argmax(dim=-1)  # the N column keeps the original base
    assert torch.equal(window, expected)
    untouched = torch.ones(SEQ_LEN, dtype=torch.bool)
    untouched[start : start + len(motif)] = False
    torch.testing.assert_close(after[:, untouched], before[:, untouched])


def test_tensor_motif_with_wildcard_column_substitutes_like_the_string(recording_cnn, acgt_onehot):
    """A one-hot tensor motif is accepted when every column is one base or all zero."""
    from regrex.utils.sequence_encoding import indices_to_onehot

    motif = "GANAA"
    tensor_motif = indices_to_onehot(torch.as_tensor(seq_to_indices(motif).astype("int64"))).T  # (4, K), N all-zero
    _, after_string = marginalize(recording_cnn, acgt_onehot, motif, device="cpu")
    _, after_tensor = marginalize(recording_cnn, acgt_onehot, tensor_motif, device="cpu")
    torch.testing.assert_close(after_tensor, after_string)


@pytest.mark.parametrize(
    "column",
    [[0.25, 0.25, 0.25, 0.25], [0.5, 0.5, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0]],
    ids=["padding", "soft", "multi-hot", "scaled"],
)
def test_tensor_motif_columns_must_be_a_base_or_wildcard(recording_cnn, acgt_onehot, column):
    motif = torch.zeros(NUM_BASES, 5)
    motif[0, :] = 1.0  # AAAAA
    motif[:, 2] = torch.tensor(column)

    with pytest.raises(ValueError, match=r"neither a single base nor an all-zero wildcard .*\[\[0, 2\]\]"):
        marginalize(recording_cnn, acgt_onehot, motif, device="cpu")
    assert not recording_cnn.seen_inputs, "the model was called on a refused motif"


@pytest.mark.parametrize("start", [-1, SEQ_LEN - len(MOTIF) + 1])
def test_substitution_outside_the_sequence_is_rejected(recording_cnn, acgt_onehot, start):
    with pytest.raises(ValueError, match="outside"):
        marginalize(recording_cnn, acgt_onehot, MOTIF, start=start, device="cpu")
    assert not recording_cnn.seen_inputs


def test_marginalize_forwards_content_mask(recording_cnn, masked_sequence):
    marginalize(recording_cnn, masked_sequence.X, MOTIF, device="cpu", content_mask=masked_sequence.content_mask)

    assert recording_cnn.seen_masks, "model was never called through forward_onehot"
    for seen in recording_cnn.seen_masks:
        assert seen is not None, "content_mask was dropped on the way to the model"
        assert torch.equal(seen, masked_sequence.content_mask.expand(seen.shape[0], -1))


def test_marginalize_forwards_each_rows_content_mask(recording_cnn, masked_pair):
    content_mask = masked_pair.content_mask
    assert not torch.equal(content_mask[0], content_mask[1])

    marginalize(recording_cnn, masked_pair.X, MOTIF, device="cpu", batch_size=2, content_mask=content_mask)

    assert recording_cnn.seen_inputs, "model was never called through forward_onehot"
    for x, mask in zip(recording_cnn.seen_inputs, recording_cnn.seen_masks, strict=True):
        assert mask is not None, "content_mask was dropped on the way to the model"
        owner = owner_of_rows(x, masked_pair)
        assert torch.equal(mask, content_mask[owner]), "a row travelled with another sequence's mask"
    owners = owner_of_rows(torch.cat(recording_cnn.seen_inputs), masked_pair)
    assert set(owners.tolist()) == {0, 1}, "some sequence was never evaluated"


def test_analysis_accepts_padded_sequences_and_forwards_their_mask(recording_cnn, padded_sequence):
    results = run_marginalization_analysis(
        model=recording_cnn, seq_data=padded_sequence, motifs=[MOTIF], device="cpu", batch_size=2
    )

    assert recording_cnn.seen_masks, "model was never called through forward_onehot"
    for mask in recording_cnn.seen_masks:
        assert mask is not None and torch.equal(mask, padded_sequence.content_mask.expand(mask.shape[0], -1))
    with torch.no_grad():
        expected = recording_cnn.forward_onehot(padded_sequence.one_hot, content_mask=padded_sequence.content_mask)
    torch.testing.assert_close(results[MOTIF]["predictions_before"], expected)


def test_analysis_keeps_n_in_predictions_before(small_cnn, n_sequence):
    results = run_marginalization_analysis(model=small_cnn, seq_data=n_sequence, motifs=[MOTIF], device="cpu")
    with torch.no_grad():
        expected = small_cnn.forward_onehot(n_sequence.one_hot, content_mask=n_sequence.content_mask)
    torch.testing.assert_close(results[MOTIF]["predictions_before"], expected)


def _full_length_seq_data(n: int, seed: int) -> SequenceData:
    generator = torch.Generator().manual_seed(seed)
    sequences = [indices_to_seq(torch.randint(0, NUM_BASES, (SEQ_LEN,), generator=generator).numpy()) for _ in range(n)]
    return SequenceData(sequences, input_length=SEQ_LEN)


def test_analysis_centres_the_motif_like_marginalize(small_cnn):
    """The main test and a fraction of 0.5 both place the motif where ``marginalize(start=None)`` does."""
    seq_data = _full_length_seq_data(2, seed=7)
    X = seq_data.one_hot.permute(0, 2, 1).contiguous()
    positions = {"enabled": True, "motif_index": 0, "positions": [{"name": "mid", "fraction": 0.5}]}

    results = run_marginalization_analysis(
        model=small_cnn, seq_data=seq_data, motifs=[MOTIF], device="cpu", position_testing=positions
    )
    _, centred = marginalize(small_cnn, X, MOTIF, start=None, device="cpu", content_mask=seq_data.content_mask)

    torch.testing.assert_close(results[MOTIF]["predictions_after"], centred)
    mid = results[MOTIF]["position_effects"]["mid"]
    assert mid["position"] == mid["requested_position"] == SEQ_LEN // 2
    assert mid["start"] == SEQ_LEN // 2 - len(MOTIF) // 2
    torch.testing.assert_close(torch.tensor(mid["mean_effect"]), torch.tensor(results[MOTIF]["mean_effect"]))


def test_analysis_keeps_edge_positions_inside_the_sequence(small_cnn):
    seq_data = _full_length_seq_data(1, seed=8)
    positions = {
        "enabled": True,
        "motif_index": 0,
        "positions": [{"name": "left_end", "fraction": 0.0}, {"name": "right_end", "fraction": 1.0}],
    }

    effects = run_marginalization_analysis(
        model=small_cnn, seq_data=seq_data, motifs=[MOTIF], device="cpu", position_testing=positions
    )[MOTIF]["position_effects"]

    assert effects["left_end"]["start"] == 0
    assert effects["right_end"]["start"] == SEQ_LEN - len(MOTIF)
    # The reported position is where the motif's centre actually landed, not where it was asked for.
    assert effects["left_end"]["position"] == len(MOTIF) // 2
    assert effects["left_end"]["requested_position"] == 0
    assert effects["right_end"]["position"] == SEQ_LEN - len(MOTIF) + len(MOTIF) // 2
    assert effects["right_end"]["requested_position"] == SEQ_LEN
    assert effects["left_end"]["mean_effect"] != effects["right_end"]["mean_effect"]


def test_analysis_forwards_content_mask(recording_cnn):
    """Full-length sequences have an all-True mask; it must still reach the model as a mask."""
    seq_data = _full_length_seq_data(2, seed=5)

    results = run_marginalization_analysis(model=recording_cnn, seq_data=seq_data, motifs=[MOTIF], device="cpu")

    assert recording_cnn.seen_masks and all(m is not None and m.all() for m in recording_cnn.seen_masks)
    with torch.no_grad():
        expected = recording_cnn.forward_onehot(seq_data.one_hot, content_mask=seq_data.content_mask)
    torch.testing.assert_close(results[MOTIF]["predictions_before"], expected)
