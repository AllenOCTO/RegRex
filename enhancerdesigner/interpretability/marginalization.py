"""
Motif marginalization for testing motif effects on model predictions.

Wraps tangermeme's marginalization methods for use with enhancer-designer models.
"""

from typing import Optional, Tuple, Union

import torch
from tangermeme.marginalize import marginalize as _tangermeme_marginalize

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def marginalize(
    model,
    X: torch.Tensor,
    motif: Union[str, torch.Tensor],
    start: Optional[int] = None,
    batch_size: int = 32,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Marginalize over a motif by substituting it into sequences.
    
    This function tests the effect of a motif by substituting it into background
    sequences at all possible positions and measuring the change in predictions.
    
    Args:
        model: PyTorch model (can be Lightning module)
        X: Input sequences, shape (batch, 4, length)
        motif: Either a string (e.g., "CTCAGTGATG") or one-hot encoded motif
        start: Start position for substitution (None = substitute at center)
        batch_size: Batch size for processing
        device: Device to use ('cuda' or 'cpu')
        
    Returns:
        Tuple of (y_before, y_after):
            y_before: Predictions on original sequences
            y_after: Predictions after motif substitution
            Both have shape (batch, n_positions, ...) where n_positions is the
            number of positions tested
            
    Examples:
        >>> from enhancerdesigner.interpretability import marginalize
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
    # Move model to device and set to eval mode
    model = model.to(device)
    model.eval()
    
    # Move input to device
    X = X.to(device)
    
    logger.info(
        f"Marginalizing motif: {motif if isinstance(motif, str) else 'custom'}, "
        f"position: {start or 'center'}, device={device}"
    )
    
    # Call tangermeme's marginalize
    # Note: tangermeme.marginalize only accepts 'start' parameter, not 'end'
    y_before, y_after = _tangermeme_marginalize(
        model=model,
        X=X,
        motif=motif,
        start=start,
        batch_size=batch_size,
        device=device,
    )
    
    logger.info(
        f"Marginalization complete. "
        f"Predictions shape: {y_before.shape} -> {y_after.shape}"
    )
    
    return y_before, y_after
