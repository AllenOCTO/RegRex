"""SequenceData -> SequenceProvider adapter for generation inputs."""

import logging

import pytest
import torch

from regrex.data.inputs.sequence_data import SequenceData
from regrex.data.inputs.sequences import SequenceDataProvider
from regrex.utils.sequence_encoding import one_hot_to_seq_torch

SEQ_A = "ACGTACGTACGTACGT"
SEQ_B = "TTTTGGGGCCCCAAAA"


def _provider(sequences, input_length=16, **kwargs):
    return SequenceDataProvider(SequenceData(sequences, input_length=input_length), **kwargs)


def test_serves_channels_first_one_hot():
    """Containers are (N, L, 4); generation consumes (N, 4, L)."""
    provider = _provider([SEQ_A])
    served = provider.get_sequences(1)

    assert served.shape == (1, 4, len(SEQ_A))
    assert served.dtype == torch.float32
    assert one_hot_to_seq_torch(served[0], channels_first=True) == SEQ_A


def test_selected_index_is_the_sequence_served():
    provider = _provider([SEQ_A, SEQ_B], index=1)

    assert one_hot_to_seq_torch(provider.get_sequences(1)[0], channels_first=True) == SEQ_B


def test_batch_repeats_the_same_sequence():
    provider = _provider([SEQ_A])
    served = provider.get_sequences(3)

    assert served.shape == (3, 4, len(SEQ_A))
    assert torch.equal(served[0], served[2])


def test_multi_sequence_container_requires_an_explicit_index():
    """Silently designing from row 0 would hide what the run was built from."""
    seq_data = SequenceData([SEQ_A, SEQ_B], input_length=16)

    with pytest.raises(ValueError, match="generation designs from one"):
        SequenceDataProvider(seq_data)


def test_index_out_of_range_fails():
    seq_data = SequenceData([SEQ_A], input_length=16)

    with pytest.raises(ValueError, match="out of range"):
        SequenceDataProvider(seq_data, index=3)


def test_negative_index_resolves_from_the_end():
    provider = _provider([SEQ_A, SEQ_B], index=-1)

    assert provider.index == 1
    assert one_hot_to_seq_torch(provider.get_sequences(1)[0], channels_first=True) == SEQ_B


def test_padded_input_warns_and_stays_uniform(caplog):
    """Uniform padding has method-specific edit protection, which the warning explains."""
    seq_data = SequenceData(["ACGTACGT"], input_length=16)

    with caplog.at_level(logging.WARNING, logger="regrex.data.inputs.sequences"):
        provider = SequenceDataProvider(seq_data)
    assert "padded at 8 of 16 positions" in caplog.text
    assert "GrAdaBeam keeps fill positions fixed" in caplog.text
    assert "Ledidi can edit fill" in caplog.text
    assert "design_window (Python API)" in caplog.text
    assert "generator.method_params.input_mask (CLI)" in caplog.text

    served = provider.get_sequences(1)
    padded = seq_data.padding_mask[0]
    assert torch.allclose(served[0, :, padded], torch.full((4, int(padded.sum())), 0.25))
    assert torch.equal(served[0, :, ~padded].sum(dim=0), torch.ones(int((~padded).sum())))


def test_metadata_identifies_the_container_and_row():
    provider = _provider([SEQ_A, SEQ_B], index=1)
    metadata = provider.get_metadata()

    assert metadata["source"] == "sequence_data"
    assert metadata["container"] == "SequenceData"
    assert metadata["index"] == 1
    assert metadata["n_sequences"] == 2
    assert metadata["sequence_length"] == 16


@pytest.mark.parametrize("index,expected", [(0, 0), (1, 1), (-1, 1), (-2, 0)])
def test_public_generation_and_provider_normalize_selection_identically(index, expected):
    from regrex.experiments._generation import _resolve_index

    data = SequenceData([SEQ_A, SEQ_B], input_length=16)
    provider = SequenceDataProvider(data, index=index)
    assert provider.index == _resolve_index(data, index) == expected
    torch.testing.assert_close(provider.get_content_mask(), data.content_mask[expected : expected + 1])


@pytest.mark.parametrize("index", [2, -3, 0.5, True])
def test_public_generation_and_provider_reject_invalid_selection_before_execution(index):
    from regrex.experiments._generation import _resolve_index

    data = SequenceData([SEQ_A, SEQ_B], input_length=16)
    with pytest.raises(ValueError, match="index"):
        SequenceDataProvider(data, index=index)
    with pytest.raises(ValueError, match="sequence_index"):
        _resolve_index(data, index)
