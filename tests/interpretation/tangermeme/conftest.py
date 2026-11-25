"""Shared fixtures for the Tangermeme adapter regression tests.

The adapters are exercised with real :class:`~regrex.models.base.BaseModel`
implementations (a small DilatedCNN and the interpretation conftest models), never
with toy modules whose ``forward`` happens to accept Tangermeme's ``(B, 4, L)`` layout.
"""

from dataclasses import dataclass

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
FLANK = 12  # positions at each end a content mask marks as fill in ``masked_sequence``
PAIR_FLANKS = ((12, 12), (6, 6))  # (left, right) fill widths of the two ``masked_pair`` sequences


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


def _dilated_cnn_kwargs(**overrides) -> dict:
    kwargs = {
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
    kwargs.update(overrides)
    return kwargs


@pytest.fixture()
def small_cnn() -> DilatedCNN:
    """A small real DilatedCNN: integer ``forward``, one-hot ``forward_onehot``, content-mask GAP."""
    torch.manual_seed(0)
    return DilatedCNN(**_dilated_cnn_kwargs()).eval()


@pytest.fixture()
def pooled_cnn() -> DilatedCNN:
    """A small real DilatedCNN with a MaxPool1d after the first convolution.

    MaxPool1d is one of the modules tangermeme hooks for its DeepLIFT rescale rule, so this
    is the model that shows whether a content mask can travel through a pooled model.
    """
    torch.manual_seed(0)
    return DilatedCNN(
        **_dilated_cnn_kwargs(first_conv_pool={"_target_": "torch.nn.MaxPool1d", "kernel_size": 2})
    ).eval()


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
def n_sequence() -> SequenceData:
    """One full-length A/C/G/T sequence with an interior N: accepted, held fixed, scored zero."""
    generator = torch.Generator().manual_seed(6)
    sequence = indices_to_seq(torch.randint(0, NUM_BASES, (SEQ_LEN,), generator=generator).numpy())
    sequence = sequence[:N_POSITION] + "N" + sequence[N_POSITION + 1 :]
    return SequenceData([sequence], input_length=SEQ_LEN)


@pytest.fixture()
def padded_sequence() -> SequenceData:
    """One sequence with an interior N, centre-padded with the canonical padding value.

    The padding is what the adapters must refuse; the N is allowed.
    """
    generator = torch.Generator().manual_seed(2)
    sequence = indices_to_seq(torch.randint(0, NUM_BASES, (CONTENT_LEN,), generator=generator).numpy())
    sequence = sequence[:N_POSITION] + "N" + sequence[N_POSITION + 1 :]
    return SequenceData([sequence], input_length=SEQ_LEN)


@dataclass(frozen=True)
class MaskedBatch:
    """A/C/G/T-only sequences whose content masks mark real-base flanks as fill.

    This is the legitimate masked case for Tangermeme: every position is a concrete base,
    so Tangermeme accepts it, while the mask tells mask-aware models which positions are
    biology. ``indices`` is ``(B, L)``, ``X`` is channels-first ``(B, 4, L)``, ``content_mask``
    is ``(B, L)``.
    """

    indices: torch.Tensor
    X: torch.Tensor
    content_mask: torch.Tensor


def _masked_batch(indices: torch.Tensor, flanks: tuple[tuple[int, int], ...]) -> MaskedBatch:
    content_mask = torch.ones_like(indices, dtype=torch.bool)
    for row, (left, right) in enumerate(flanks):
        content_mask[row, :left] = False
        content_mask[row, indices.shape[1] - right :] = False
    return MaskedBatch(indices, indices_to_onehot(indices).permute(0, 2, 1).contiguous(), content_mask)


@pytest.fixture()
def masked_sequence() -> MaskedBatch:
    generator = torch.Generator().manual_seed(3)
    indices = torch.randint(0, NUM_BASES, (1, SEQ_LEN), generator=generator)
    return _masked_batch(indices, ((FLANK, FLANK),))


@pytest.fixture()
def masked_pair() -> MaskedBatch:
    """Two sequences that differ at every position, with different fill widths.

    Tangermeme batches example-reference pairs across examples; two sequences with
    different masks let a test catch a mask that was broadcast instead of routed per row.
    """
    generator = torch.Generator().manual_seed(4)
    first = torch.randint(0, NUM_BASES, (1, SEQ_LEN), generator=generator)
    indices = torch.cat([first, (first + 1) % NUM_BASES])
    return _masked_batch(indices, PAIR_FLANKS)


def owner_of_rows(seen: torch.Tensor, batch: MaskedBatch) -> torch.Tensor:
    """Match evaluated one-hot rows ``(rows, L, 4)`` to a sequence by their fill bases.

    Fill positions are never shuffled or substituted, so a row's bases there identify the
    sequence it came from. Every row must match exactly one sequence; returns ``(rows,)``.
    """
    bases = seen.argmax(dim=-1)  # (rows, L)
    matches = torch.stack(
        [
            (bases[:, ~mask] == idx[~mask]).all(dim=1)
            for idx, mask in zip(batch.indices, batch.content_mask, strict=True)
        ],
        dim=1,
    )  # (rows, B)
    assert torch.all(matches.sum(dim=1) == 1), "a row's fill bases match no sequence or several"
    return matches.int().argmax(dim=1)
