"""
Motif marginalization for testing motif effects on model predictions.

Wraps tangermeme's batched prediction for use with RegRex models.
"""

import numpy as np
import torch
from omegaconf import DictConfig
from tangermeme.predict import predict as _tangermeme_predict

from regrex.interpretation.utils import eval_mode
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_onehot, seq_to_indices

from .inputs import decode_onehot_input
from .wrappers import CONTENT_MASK, TangermemeWrapper, unwrap_model

logger = setup_logger(__name__)

_MOTIF_BASES = frozenset("ACGTN")
_MAX_LISTED = 5


def _motif_to_onehot(motif: str | torch.Tensor, seq_len: int) -> torch.Tensor:
    """One-hot a motif as ``(M, 4, K)`` with ``M`` 1 or ``B``; N columns are all-zero wildcards."""
    if isinstance(motif, str):
        invalid_chars = set(motif.upper()) - _MOTIF_BASES
        if invalid_chars:
            msg = f"Motif '{motif}' contains ambiguous bases {invalid_chars}; only A/C/G/T/N are accepted."
            logger.error(msg)
            raise ValueError(msg)
        indices = torch.from_numpy(seq_to_indices(motif.upper()).astype(np.int64))  # (K,)
        onehot = indices_to_onehot(indices).T.unsqueeze(0)  # (1, 4, K)
    else:
        onehot = motif.detach().to(torch.float32)
        if onehot.dim() == 2:
            onehot = onehot.unsqueeze(0)
        if onehot.dim() != 3 or onehot.size(1) != NUM_BASES:
            msg = f"One-hot motif must be (4, K) or (M, 4, K); got {tuple(motif.shape)}"
            logger.error(msg)
            raise ValueError(msg)
        # Every column must be one base or an all-zero wildcard: the substituted window is
        # evaluated as is, so a padding, soft or multi-hot column would reach the model unchecked.
        columns = onehot.transpose(1, 2)  # (M, K, 4)
        is_base = (columns == 1.0).sum(dim=-1).eq(1) & (columns == 0.0).sum(dim=-1).eq(NUM_BASES - 1)
        is_wildcard = (columns == 0.0).all(dim=-1)
        invalid = ~(is_base | is_wildcard)
        if invalid.any():
            where = invalid.nonzero()[:_MAX_LISTED].tolist()
            msg = (
                f"One-hot motif has {int(invalid.sum())} column(s) that are neither a single base nor an "
                f"all-zero wildcard (motif, column): {where}. Padding, soft and multi-hot columns are not accepted."
            )
            logger.error(msg)
            raise ValueError(msg)
    if onehot.size(-1) > seq_len:
        msg = f"Motif length {onehot.size(-1)} exceeds sequence length {seq_len}"
        logger.error(msg)
        raise ValueError(msg)
    return onehot


def _substitute(X: torch.Tensor, motif: torch.Tensor, start: int) -> torch.Tensor:
    """Write the motif's concrete columns into ``X[:, :, start:start+K]``; wildcard columns keep the sequence."""
    n_sequences = X.size(0)
    motif_len = motif.size(-1)
    if motif.size(0) not in (1, n_sequences):
        msg = f"Motif batch {motif.size(0)} must be 1 or match the {n_sequences} sequences"
        logger.error(msg)
        raise ValueError(msg)
    motif = motif.to(device=X.device, dtype=X.dtype).expand(n_sequences, -1, -1)  # (B, 4, K)
    keep = (motif.sum(dim=1) == 0).unsqueeze(1)  # (B, 1, K) wildcard columns
    X_perturb = X.clone()
    window = X_perturb[:, :, start : start + motif_len]
    X_perturb[:, :, start : start + motif_len] = torch.where(keep, window, motif)
    return X_perturb


def marginalize(
    model: torch.nn.Module,
    X: torch.Tensor,
    motif: str | torch.Tensor,
    start: int | None = None,
    batch_size: int = 32,
    device: str = "cuda",
    species: str = "human",
    content_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Marginalize over a motif by substituting it into sequences.

    Predicts each sequence as given and again after writing the motif into it at one
    position; the difference is the motif's marginal effect in that background. Every
    position of ``X`` must be a base, N or padding in the canonical encoding; N and padding
    reach the model as encoded. tangermeme's own ``substitute`` rejects N, so the
    substitution is done here and only the batched prediction is tangermeme's.

    Args:
        model: A :class:`~regrex.models.base.BaseModel`, reached through its ``forward_onehot``
            path. Plain modules that accept ``(B, 4, L)`` also work but cannot take a content mask.
        X: One-hot sequences in tangermeme's channels-first layout ``(B, 4, L)`` in the
            canonical encoding: A/C/G/T, N or padding.
        motif: A string over A/C/G/T/N, or a one-hot tensor ``(4, K)`` or ``(M, 4, K)`` with
            ``M`` 1 or ``B`` whose columns are each one base or all zero. N, and an all-zero
            column, leaves the sequence unchanged there.
        start: Start position of the substitution; ``None`` centres the motif.
        batch_size: Batch size for processing
        device: Device to use ('cuda' or 'cpu')
        species: Species output to use for multi-species models (default: 'human')
        content_mask: Optional boolean ``(B, L)`` mask, True for biological content. Handed
            to a BaseModel that declares ``consumes_content_mask`` with every prediction.
            Other models cannot take it; it is then ignored with a warning.

    Returns:
        Tuple of (y_before, y_after), each the model output ``(B, output_bins, C)`` for the
        selected species, on the CPU:
            y_before: Predictions on original sequences
            y_after: Predictions after motif substitution

    Raises:
        ValueError: If ``X`` has the wrong shape or a row that is neither a canonical base,
            N nor padding, the motif has bases other than A/C/G/T/N, a tensor motif has a column
            that is neither one base nor all zero, the motif is longer than the sequence, or
            ``start`` places it outside the sequence.

    Examples:
        >>> from regrex.interpretation import marginalize
        >>>
        >>> # Test GATA motif effect
        >>> y_before, y_after = marginalize(model, X, "GATAA")
        >>>
        >>> # Compute effect size
        >>> effect = (y_after - y_before).mean(dim=0)  # Average across batch
        >>>
        >>> # Test motif at specific position
        >>> y_before, y_after = marginalize(model, X, "GATAA", start=1000)
    """
    integer = decode_onehot_input(X, caller="marginalize")  # (B, L)
    n_sequences, seq_len = integer.shape
    if content_mask is not None and content_mask.shape != (n_sequences, seq_len):
        msg = f"content_mask must be (B, L) = {(n_sequences, seq_len)}; got {tuple(content_mask.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    base_model = unwrap_model(model)
    if content_mask is not None and not isinstance(base_model, BaseModel):
        logger.warning("%s is not a BaseModel; content_mask cannot be forwarded to it.", type(model).__name__)
        content_mask = None

    motif_onehot = _motif_to_onehot(motif, seq_len)
    motif_len = motif_onehot.size(-1)
    if start is None:
        start = seq_len // 2 - motif_len // 2
    if not 0 <= start <= seq_len - motif_len:
        msg = f"start={start} places a {motif_len} bp motif outside a {seq_len} bp sequence"
        logger.error(msg)
        raise ValueError(msg)

    if content_mask is not None:
        fill = ~content_mask.bool()[:, start : start + motif_len]
        if fill.any():
            logger.warning(
                "Motif window %d-%d overlaps fill in %d sequence(s).",
                start,
                start + motif_len,
                int(fill.any(dim=1).sum()),
            )

    # The wrapper reaches the one-hot path and selects the species head; tangermeme's
    # predict() moves it, and so the model, to the device. A plain module receives
    # tangermeme's own layout; a user's wrapper keeps its config minus construction-time
    # disabling of checkpointing: no gradients are taken, so that setting is left alone.
    wrapper_config = (
        DictConfig({**model.config, "disable_checkpointing": False})
        if isinstance(model, TangermemeWrapper)
        else DictConfig({"transpose_input": False, "disable_checkpointing": False})
    )
    extra_inputs = () if content_mask is None else (CONTENT_MASK,)
    wrapped_model = TangermemeWrapper(model, wrapper_config, species=species, extra_inputs=extra_inputs)
    extra_args = None if content_mask is None else (content_mask.detach().bool(),)

    X_perturb = _substitute(X, motif_onehot, start)

    logger.info(
        f"Marginalizing motif: {motif if isinstance(motif, str) else 'custom'}, position: {start}, device={device}"
    )
    # Evaluated for the two passes only; every module's mode is put back afterwards.
    with eval_mode(wrapped_model):
        y_before = _tangermeme_predict(wrapped_model, X, args=extra_args, batch_size=batch_size, device=device)
        y_after = _tangermeme_predict(wrapped_model, X_perturb, args=extra_args, batch_size=batch_size, device=device)

    logger.info(f"Marginalization complete. Predictions shape: {tuple(y_before.shape)}")
    return y_before, y_after
