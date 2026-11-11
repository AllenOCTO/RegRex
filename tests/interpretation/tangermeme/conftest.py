"""Shared fixtures for the Tangermeme adapter regression tests.

The adapters are exercised with real :class:`~regrex.models.base.BaseModel`
implementations (a small DilatedCNN and the interpretation conftest models), never
with toy modules whose ``forward`` happens to accept Tangermeme's ``(B, 4, L)`` layout.
"""

import pytest
import torch

from regrex.data.inputs.sequence_data import SequenceData
from regrex.models.dilated_cnn import DilatedCNN
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_onehot, indices_to_seq
from tests.interpretation.conftest import ConvScalarModel

SEQ_LEN = 64
NUM_TRACKS = 2
CONTENT_LEN = 40  # shorter sequence that is centre-padded to SEQ_LEN
N_POSITION = 10  # offset of an interior N within the CONTENT_LEN content
PAIR_CONTENT_LENS = (40, 52)  # two sequences whose fill patterns differ
PAIR_N_POSITIONS = (10, 30)  # interior N offset within each sequence's content


class RecordingDilatedCNN(DilatedCNN):
    """DilatedCNN that records every one-hot batch and the ``content_mask`` handed with it.

    ``seen_inputs[i]`` and ``seen_masks[i]`` come from the same forward call, so a test can
    check that each evaluated row travelled with the mask of the sequence it came from.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.seen_inputs: list[torch.Tensor] = []
        self.seen_masks: list[torch.Tensor | None] = []

    def forward_onehot(self, x, species=None, content_mask=None):  # type: ignore[override]
        self.seen_inputs.append(x.detach().cpu().clone())
        self.seen_masks.append(None if content_mask is None else content_mask.detach().cpu().clone())
        return super().forward_onehot(x, species=species, content_mask=content_mask)


class RecordingConvModel(ConvScalarModel):
    """ConvScalarModel that records every channels-last one-hot batch it evaluates.

    ``ConvScalarModel.forward`` also accepts channels-first float input, so the model is
    reached on both the current and the fixed adapter; the recorded rows show what the
    model was actually explained on.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.seen_inputs: list[torch.Tensor] = []

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_inputs.append(x.detach().cpu().clone())
        return super()._forward_impl(x)


def _dilated_cnn_kwargs() -> dict:
    return {
        "input_length": SEQ_LEN,
        "num_classes": NUM_TRACKS,
        "target_names": [f"track_{i}" for i in range(NUM_TRACKS)],
        "output_bins": 1,
        "first_conv_filters": 4,
        "first_conv_filter_size": 3,
        "first_conv_pool": None,
        "first_conv_activation": {"_target_": "torch.nn.GELU"},
        "first_conv_normalization": None,
        "first_conv_dropout": None,
        "n_dil_layers": 1,
        "num_filters": 4,
        "filter_size": 3,
        "activation": {"_target_": "torch.nn.ReLU"},
        "normalization": None,
        "dropout": None,
        "output_activation": None,
        "dense_bias": True,
    }


@pytest.fixture()
def small_cnn() -> DilatedCNN:
    """A small real DilatedCNN: integer ``forward``, one-hot ``forward_onehot``, content-mask GAP."""
    torch.manual_seed(0)
    return DilatedCNN(**_dilated_cnn_kwargs()).eval()


@pytest.fixture()
def recording_cnn() -> RecordingDilatedCNN:
    torch.manual_seed(0)
    return RecordingDilatedCNN(**_dilated_cnn_kwargs()).eval()


@pytest.fixture()
def recording_conv_model() -> RecordingConvModel:
    torch.manual_seed(0)
    return RecordingConvModel(seq_len=SEQ_LEN, num_tracks=3).eval()


@pytest.fixture()
def acgt_onehot() -> torch.Tensor:
    """Two A/C/G/T-only sequences in Tangermeme's channels-first layout ``(B, 4, SEQ_LEN)``."""
    generator = torch.Generator().manual_seed(1)
    indices = torch.randint(0, NUM_BASES, (2, SEQ_LEN), generator=generator)
    return indices_to_onehot(indices).permute(0, 2, 1).contiguous()


@pytest.fixture()
def padded_sequence() -> SequenceData:
    """One sequence with an interior N, centre-padded with the canonical padding value.

    The content mask marks the pad as fill; the N is content. Any adapter that rewrites
    either as a concrete base changes what the model sees.
    """
    generator = torch.Generator().manual_seed(2)
    sequence = indices_to_seq(torch.randint(0, NUM_BASES, (CONTENT_LEN,), generator=generator).numpy())
    sequence = sequence[:N_POSITION] + "N" + sequence[N_POSITION + 1 :]
    return SequenceData([sequence], input_length=SEQ_LEN)


@pytest.fixture()
def padded_pair() -> SequenceData:
    """Two centre-padded sequences with different content lengths and N offsets.

    Their content masks differ, so a row from one sequence cannot be served by the other's
    mask or fill pattern. Tangermeme batches example-reference pairs across examples, which
    is what these two sequences let a test catch.
    """
    generator = torch.Generator().manual_seed(4)
    sequences = []
    for content_len, n_position in zip(PAIR_CONTENT_LENS, PAIR_N_POSITIONS, strict=True):
        sequence = indices_to_seq(torch.randint(0, NUM_BASES, (content_len,), generator=generator).numpy())
        sequences.append(sequence[:n_position] + "N" + sequence[n_position + 1 :])
    return SequenceData(sequences, input_length=SEQ_LEN)


def assert_rows_keep_their_own_sequence(
    seen: torch.Tensor, seq_data: SequenceData, *, require_all: bool = True
) -> torch.Tensor:
    """Match each evaluated one-hot row ``(L, 4)`` to a sequence by its fill pattern.

    Every row must carry exactly one sequence's padding rows as ``ONEHOT_PAD`` and that
    sequence's N positions as ``ONEHOT_N``. With ``require_all`` every sequence must be
    matched by at least one row; pass False for a single batch, which may hold only some
    sequences. Returns the matched sequence index per row ``(rows,)``.
    """
    from regrex.utils.sequence_encoding import N_INDEX, ONEHOT_N, ONEHOT_PAD

    fills = ~seq_data.content_mask  # (B, L)
    is_n = seq_data.integer_encoded == N_INDEX  # (B, L)
    pad_rows = (seen == torch.tensor(ONEHOT_PAD)).all(dim=-1)  # (rows, L)
    n_rows = (seen == torch.tensor(ONEHOT_N)).all(dim=-1)  # (rows, L)

    matches = (pad_rows.unsqueeze(1) == fills.unsqueeze(0)).all(dim=-1)  # (rows, B)
    assert torch.all(matches.sum(dim=1) == 1), "a row's padding pattern matches no sequence or several"
    owner = matches.int().argmax(dim=1)
    if require_all:
        assert set(owner.tolist()) == set(range(fills.shape[0])), "some sequence was never evaluated"
    assert torch.equal(n_rows & ~pad_rows, is_n[owner]), "a row's N positions do not match its sequence"
    return owner
