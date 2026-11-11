"""
Motif marginalization for testing motif effects on model predictions.

Wraps tangermeme's marginalization methods for use with RegRex models.
"""

import torch
from omegaconf import DictConfig
from tangermeme.marginalize import marginalize as _tangermeme_marginalize

from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

from .wrappers import CONTENT_MASK, TangermemeWrapper

logger = setup_logger(__name__)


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

    This function tests the effect of a motif by substituting it into background
    sequences at all possible positions and measuring the change in predictions.

    Args:
        model: A :class:`~regrex.models.base.BaseModel`, reached through its ``forward_onehot``
            path. Plain modules that accept ``(B, 4, L)`` also work.
        X: Input sequences, shape (B, 4, L)
        motif: Either a string (e.g., "CTCAGTGATG") or one-hot encoded motif.
            String motifs typically use A/C/G/T; "N" is allowed and treated as a wildcard.
            Other non-ACGTN characters are passed through but will be treated as wildcards by tangermeme.
        start: Start position for substitution (None = substitute at center)
        batch_size: Batch size for processing
        device: Device to use ('cuda' or 'cpu')
        species: Species output to use for multi-species models (default: 'human')
        content_mask: Optional boolean ``(B, L)`` mask, True for biological content. Handed
            to a BaseModel that declares ``consumes_content_mask`` with every prediction.
            Other models cannot take it; it is then ignored with a warning.

    Returns:
        Tuple of (y_before, y_after), each the model output ``(B, output_bins, C)`` for the
        selected species:
            y_before: Predictions on original sequences
            y_after: Predictions after motif substitution

    Raises:
        ValueError: If motif string contains ambiguous bases other than N (e.g. R, Y, W, S).
            N is allowed and treated as a wildcard (all-zeros in one-hot encoding).

    Examples:
        >>> from regrex.interpretation import marginalize
        >>>
        >>> # Test GATA motif effect
        >>> y_before, y_after = marginalize(model, X, "GATAA")
        >>>
        >>> # Compute effect size
        >>> effect = (y_after - y_before).mean(dim=0)  # Average across batch
        >>>
        >>> # Find positions with strongest effect
        >>> max_effect_pos = effect.abs().argmax()
        >>>
        >>> # Test motif at specific position
        >>> y_before, y_after = marginalize(model, X, "GATAA", start=1000)
    """
    # Validate motif if it's a string.
    # N is allowed — tangermeme encodes it as all-zeros (wildcard/ignored position).
    # Other ambiguous IUPAC characters (R, Y, W, S, etc.) are rejected because their
    # encoding is undefined here and passing them silently produces incorrect results.
    if isinstance(motif, str):
        invalid_chars = set(motif.upper()) - {"A", "C", "G", "T", "N"}
        if invalid_chars:
            logger.error("Motif '%s' contains ambiguous bases %s; only A/C/G/T/N are accepted.", motif, invalid_chars)
            raise ValueError(f"Motif '{motif}' contains ambiguous bases {invalid_chars}; only A/C/G/T/N are accepted.")

    # The wrapper reaches the one-hot path and selects the species head; tangermeme's
    # predict() moves it, and so the model, to the device. A plain module receives
    # tangermeme's own layout; a user's wrapper keeps its config. No gradients are taken,
    # so the model's checkpointing setting is left alone.
    if content_mask is not None and content_mask.shape != X.shape[::2]:
        msg = f"content_mask must be (B, L) = {tuple(X.shape[::2])}; got {tuple(content_mask.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    base_model = model.model if isinstance(model, TangermemeWrapper) else model
    if content_mask is not None and not isinstance(base_model, BaseModel):
        logger.warning("%s is not a BaseModel; content_mask cannot be forwarded to it.", type(model).__name__)
        content_mask = None
    wrapper_config = (
        None
        if isinstance(model, TangermemeWrapper)
        else DictConfig({"transpose_input": False, "disable_checkpointing": False})
    )
    extra_inputs = () if content_mask is None else (CONTENT_MASK,)
    wrapped_model = TangermemeWrapper(model, wrapper_config, species=species, extra_inputs=extra_inputs).eval()

    # Move input to device
    X = X.to(device)

    logger.info(
        f"Marginalizing motif: {motif if isinstance(motif, str) else 'custom'}, "
        f"position: {start or 'center'}, device={device}"
    )

    # Call tangermeme's marginalize
    # Note: tangermeme.marginalize only accepts 'start' parameter, not 'end'
    y_before, y_after = _tangermeme_marginalize(
        model=wrapped_model,
        X=X,
        motif=motif,
        start=start,
        batch_size=batch_size,
        device=device,
        args=None if content_mask is None else (content_mask.detach().bool(),),
    )

    logger.info(f"Marginalization complete. Predictions shape: {y_before.shape} -> {y_after.shape}")

    return y_before, y_after
