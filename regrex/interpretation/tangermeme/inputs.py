"""Input decoding shared by the tangermeme adapters.

tangermeme scores one-hot DNA with exactly one base per position. RegRex sequences may
also hold N (the all-zero row ``ONEHOT_N``) and padding (the uniform row ``ONEHOT_PAD``),
which attribution holds fixed and scores zero. The adapters decode the canonical rows here,
hand tangermeme a placeholder base at every fixed position so its validation passes, and
restore the canonical rows inside :class:`~regrex.interpretation.tangermeme.wrappers.TangermemeWrapper`
before the model sees them. The model is therefore evaluated on exactly the input it was
given, and fill is identified by the caller's ``content_mask``, never by nucleotide value.
"""

import torch

from regrex.interpretation.utils import concrete_base_mask
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_onehot, one_hot_to_indices

logger = setup_logger(__name__)

_MAX_LISTED = 5

#: Base written where a sequence holds N or padding before tangermeme sees it. The wrapper
#: restores the canonical row from the sequence codes, so the model never sees this base.
PLACEHOLDER_INDEX = 0


def _sequence_list(positions: torch.Tensor) -> str:
    """Format the indices of sequences with any flagged position, truncated for readability."""
    indices = positions.any(dim=1).nonzero().squeeze(1).tolist()
    shown = ", ".join(str(i) for i in indices[:_MAX_LISTED])
    more = f", ... ({len(indices)} sequences)" if len(indices) > _MAX_LISTED else ""
    return f"sequence(s) {shown}{more}"


def decode_onehot_input(X: torch.Tensor, *, caller: str) -> torch.Tensor:
    """Return the ``(B, L)`` integer codes of a channels-first one-hot batch.

    A/C/G/T, N (:data:`~regrex.utils.sequence_encoding.N_INDEX`) and padding
    (:data:`~regrex.utils.sequence_encoding.PADDING_INDEX`) are all accepted.

    Parameters
    ----------
    X
        One-hot sequences in tangermeme's channels-first layout ``(B, 4, L)``.
    caller
        Name of the public function reporting the error.

    Raises
    ------
    ValueError
        If ``X`` is not ``(B, 4, L)``, or any row is neither a canonical base, N nor padding
        (for example a soft or multi-hot row). The message counts the rows and names the
        sequences affected.
    """
    if X.dim() != 3 or X.size(1) != NUM_BASES:
        msg = f"{caller}: X must be one-hot in channels-first layout (B, {NUM_BASES}, L); got {tuple(X.shape)}"
        logger.error(msg)
        raise ValueError(msg)

    channels_last = X.detach().cpu().transpose(1, 2)  # (B, L, 4)
    integer = torch.from_numpy(one_hot_to_indices(channels_last)).to(torch.long)  # (B, L)
    # Rows the decoder had to resolve by argmax: neither a canonical base, N nor padding.
    other = ~(indices_to_onehot(integer) == channels_last.to(torch.float32)).all(dim=-1)
    if not other.any():
        return integer

    msg = (
        f"{caller} cannot score {int(other.sum())} of {integer.numel()} positions: "
        f"{int(other.sum())} row(s) in {_sequence_list(other)} are neither a canonical base, N nor padding. "
        "Encode sequences with regrex.utils.sequence_encoding so every row is A/C/G/T, N or padding."
    )
    logger.error(msg)
    raise ValueError(msg)


def with_placeholder_bases(onehot: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
    """Copy of channels-last one-hot ``(..., L, 4)`` with ``fixed`` ``(..., L)`` rows set to the placeholder base.

    ``fixed`` broadcasts against the leading dimensions, so one ``(L,)`` mask serves a
    ``(R, L, 4)`` stack of references.
    """
    if onehot.shape[-1] != NUM_BASES or fixed.shape != onehot.shape[-fixed.dim() - 1 : -1]:
        msg = f"one-hot {tuple(onehot.shape)} and fixed-position mask {tuple(fixed.shape)} do not align"
        logger.error(msg)
        raise ValueError(msg)
    placeholder = indices_to_onehot(torch.tensor(PLACEHOLDER_INDEX)).to(onehot.dtype)  # (4,)
    return torch.where(fixed.unsqueeze(-1).to(onehot.device), placeholder.to(onehot.device), onehot)


def restore_canonical_rows(x: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """Write the canonical N and padding rows back into channels-first ``x`` ``(B, 4, L)``.

    ``codes`` ``(B, L)`` are the sequence's integer codes as handed through tangermeme,
    which casts auxiliary inputs to the model dtype; they are rounded back to integers.
    Positions holding a base keep ``x`` and its gradient; fixed positions take the
    canonical row and receive no gradient, matching the zero score the adapters assign.
    """
    if codes.shape != (x.size(0), x.size(2)):
        msg = f"sequence codes must be (B, L) = {(x.size(0), x.size(2))}; got {tuple(codes.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    integer = codes.detach().round().to(torch.long)
    fixed = ~concrete_base_mask(integer)  # (B, L): N or padding
    if not fixed.any():
        return x
    canonical = indices_to_onehot(integer).to(device=x.device, dtype=x.dtype).transpose(1, 2)  # (B, 4, L)
    return torch.where(fixed.unsqueeze(1).to(x.device), canonical, x)
