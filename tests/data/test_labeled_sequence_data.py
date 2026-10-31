"""Tests for LabeledSequenceData."""

import pytest
import torch

from regrex.data.inputs.labeled_sequence_data import LabeledSequenceData
from regrex.data.inputs.sequence_data import SequenceData
from regrex.utils.sequence_encoding import N_INDEX, NUC_TO_IDX, PADDING_INDEX

A, C, G, T = (NUC_TO_IDX[b] for b in "ACGT")


def _make(sequences, labels, class_names, input_length=8, **kw):
    return LabeledSequenceData(
        sequences=sequences, labels=labels, class_names=class_names, input_length=input_length, **kw
    )


def test_is_sequence_data_subclass():
    data = _make(["ACGT"], [0], ["x"])
    assert isinstance(data, SequenceData)


def test_encode_pads_with_n_centered():
    data = _make(["ACGT"], [0], ["x"], input_length=8)
    assert data.integer_encoded[0].tolist() == [N_INDEX, N_INDEX, A, C, G, T, N_INDEX, N_INDEX]


def test_encode_crops_centered():
    data = _make(["AACGTT"], [0], ["x"], input_length=2)
    assert data.integer_encoded[0].tolist() == [C, G]  # center 2 of AACGTT -> CG


def test_pad_value_override_uses_padding_index():
    data = _make(["ACGT"], [0], ["x"], input_length=6, pad_value=PADDING_INDEX)
    assert data.integer_encoded[0].tolist() == [PADDING_INDEX, A, C, G, T, PADDING_INDEX]


def test_rejects_invalid_characters():
    for bad in ("ACG.T", "ACGTX", "ACRYT"):
        with pytest.raises(ValueError, match="Invalid DNA sequence"):
            _make([bad], [0], ["x"])


def test_one_hot_targets_shape_and_values():
    data = _make(["ACGT", "TTTT"], [0, 2], ["a", "b", "c"], input_length=6)
    targets = data.one_hot_targets()
    assert targets.shape == (2, 1, 3)
    torch.testing.assert_close(targets[0], torch.tensor([[1.0, 0.0, 0.0]]))
    torch.testing.assert_close(targets[1], torch.tensor([[0.0, 0.0, 1.0]]))


def test_celltype_names_and_num_classes():
    data = _make(["ACGT"], [1], ["a", "b", "c"])
    assert data.celltype_names == ["a", "b", "c"]
    assert data.num_classes == 3


def test_original_lengths_uses_raw_not_pad():
    """N padding must not inflate original_lengths (regression: N != PADDING_INDEX)."""
    data = _make(["ACGT", "AACGTT"], [0, 0], ["x"], input_length=8)
    assert data.original_lengths == [4, 6]


def test_padding_mask_marks_padded_positions():
    data = _make(["ACGT"], [0], ["x"], input_length=8)
    # pad_total=4 -> left=2, right=2
    assert data.padding_mask[0].tolist() == [True, True, False, False, False, False, True, True]


def test_padding_mask_no_padding_when_cropped():
    data = _make(["AACGTT"], [0], ["x"], input_length=2)
    assert data.padding_mask[0].tolist() == [False, False]


def test_content_mask_correct_with_n_fill():
    """content_mask must mark N-padding as fill AND real N bases as content.

    With N padding, ``integer_encoded != PADDING_INDEX`` is all-True and cannot tell an N
    pad from a real N base; the geometry-derived content_mask distinguishes them.
    """
    data = _make(["ANGT"], [0], ["x"], input_length=8)  # contains a real N at index 1
    # pad_total=4 -> 2 left, 2 right; content only at the 4 middle positions
    assert data.content_mask[0].tolist() == [False, False, True, True, True, True, False, False]
    # the fill-value heuristic (== N_INDEX) would misclassify the real N base and the pads
    assert (data.integer_encoded[0] != N_INDEX).tolist() != data.content_mask[0].tolist()


def test_content_mask_is_inverse_of_padding_mask():
    data = _make(["ACGT", "AACGTT"], [0, 0], ["x"], input_length=8)
    torch.testing.assert_close(data.content_mask, ~data.padding_mask)


def test_getitem_preserves_labels_and_type():
    data = _make(["ACGT", "TTTT", "GGGG"], [0, 2, 1], ["a", "b", "c"], input_length=6)
    sub = data[1]
    assert isinstance(sub, LabeledSequenceData)
    assert sub.labels.tolist() == [2]
    assert sub.class_names == ["a", "b", "c"]
    assert len(sub) == 1


def test_getitem_slice():
    data = _make(["ACGT", "TTTT", "GGGG"], [0, 2, 1], ["a", "b", "c"], input_length=6)
    sub = data[0:2]
    assert isinstance(sub, LabeledSequenceData)
    assert sub.labels.tolist() == [0, 2]


def test_label_length_mismatch_raises():
    with pytest.raises(ValueError, match="length mismatch"):
        _make(["ACGT", "TTTT"], [0], ["a"])


def test_label_out_of_range_raises():
    with pytest.raises(ValueError, match=r"labels must be in"):
        _make(["ACGT"], [3], ["a", "b"])


def test_iter_onehot_batches_reuse():
    """LabeledSequenceData is consumable as a BaseSequenceData (eval reuse path)."""
    data = _make(["ACGT", "TTTT"], [0, 1], ["a", "b"], input_length=6)
    batches = list(data.iter_onehot_batches(batch_size=2))
    assert len(batches) == 1
    _start, _end, onehot = batches[0]
    assert onehot.shape == (2, 6, 4)
