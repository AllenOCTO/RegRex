"""Input validation shared by the tangermeme adapters.

tangermeme scores DNA as one-hot with at most one base per position: A/C/G/T, or N as an
all-zero column, which is also the canonical RegRex ``ONEHOT_N``. The canonical padding
row (``ONEHOT_PAD``, uniform 0.25) has no tangermeme representation and would have to be
rewritten to an invented base, so the adapters refuse it and tell the caller how to proceed.
"""

import torch

from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUM_BASES, PADDING_INDEX, indices_to_onehot, one_hot_to_indices

logger = setup_logger(__name__)

_MAX_LISTED = 5

OPTIONS_FOR_PADDED_INPUT = """\
tangermeme requires every position to be a base (A/C/G/T) or N. Options:
  1. Crop each sequence to its content before encoding, if the model accepts that length
     (see model.input_length).
  2. Extend short sequences with their real flanking genome instead of padding, so every
     position holds a real base.
  3. Replace padding with concrete bases yourself and pass content_mask so mask-aware
     models still treat fill as fill; fill positions are then held fixed and score zero,
     but the choice of base is yours to justify.
  4. Use the native methods, which hold padding fixed and score it zero:
     regrex.interpretation.saliency_map, integrated_gradients and in_silico_mutagenesis
     (inference: method=contributions with backend=gradient)."""


def _sequence_list(positions: torch.Tensor) -> str:
    """Format the indices of sequences with any flagged position, truncated for readability."""
    indices = positions.any(dim=1).nonzero().squeeze(1).tolist()
    shown = ", ".join(str(i) for i in indices[:_MAX_LISTED])
    more = f", ... ({len(indices)} sequences)" if len(indices) > _MAX_LISTED else ""
    return f"sequence(s) {shown}{more}"


def require_scorable_onehot(X: torch.Tensor, *, caller: str) -> torch.Tensor:
    """Return the ``(B, L)`` integer encoding of ``X``, or raise if tangermeme cannot score it.

    N is accepted and decoded to :data:`~regrex.utils.sequence_encoding.N_INDEX`.

    Parameters
    ----------
    X
        One-hot sequences in tangermeme's channels-first layout ``(B, 4, L)``.
    caller
        Name of the public function reporting the error.

    Raises
    ------
    ValueError
        If ``X`` is not ``(B, 4, L)``, or any position is padding or a row that is neither
        a canonical base nor N. The message counts each kind, names the sequences affected
        and lists the caller's options.
    """
    if X.dim() != 3 or X.size(1) != NUM_BASES:
        msg = f"{caller}: X must be one-hot in channels-first layout (B, {NUM_BASES}, L); got {tuple(X.shape)}"
        logger.error(msg)
        raise ValueError(msg)

    channels_last = X.detach().cpu().transpose(1, 2)  # (B, L, 4)
    integer = torch.from_numpy(one_hot_to_indices(channels_last)).to(torch.long)  # (B, L)
    is_pad = integer == PADDING_INDEX
    # Rows the decoder had to resolve by argmax: neither a canonical base, N nor padding.
    other = ~(indices_to_onehot(integer) == channels_last.to(torch.float32)).all(dim=-1)
    if not is_pad.any() and not other.any():
        return integer

    problems = []
    for name, flagged in (("padding", is_pad), ("non-one-hot rows", other)):
        if flagged.any():
            problems.append(f"{int(flagged.sum())} {name} position(s) in {_sequence_list(flagged)}")
    n_bad = int((is_pad | other).sum())
    msg = f"{caller} cannot score {n_bad} of {integer.numel()} positions: {'; '.join(problems)}.\n{OPTIONS_FOR_PADDED_INPUT}"
    logger.error(msg)
    raise ValueError(msg)
