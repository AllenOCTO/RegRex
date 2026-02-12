"""
Attribution methods for model interpretability.

Wraps tangermeme's attribution methods for use with enhancer-designer models.
"""

from typing import Optional

import torch
from tangermeme.deep_lift_shap import deep_lift_shap as _tangermeme_deep_lift_shap

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def deep_lift_shap(
    model,
    X: torch.Tensor,
    target: Optional[int] = None,
    n_shuffles: int = 20,
    batch_size: int = 32,
    random_state: Optional[int] = None,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Compute DeepLIFT/SHAP attributions using tangermeme.
    
    This function computes importance scores for each nucleotide by comparing
    model predictions to dinucleotide-shuffled background sequences.
    
    Args:
        model: PyTorch model (can be Lightning module - forward pass will be used)
        X: Input sequences, shape (batch, 4, length)
        target: For multi-output models, index of output to compute attributions for.
               If None, uses entire output.
        n_shuffles: Number of dinucleotide shuffles for background
        batch_size: Batch size for processing
        random_state: Random seed for reproducibility
        device: Device to use ('cuda' or 'cpu')
        
    Returns:
        Attribution scores, shape (batch, 4, length)
        Positive values indicate nucleotides that increase the prediction.
        
    Examples:
        >>> from enhancerdesigner.interpretability import deep_lift_shap
        >>> 
        >>> # Load model
        >>> model = EnformerLightningModule.load_from_checkpoint('model.ckpt')
        >>> 
        >>> # Compute attributions for specific output
        >>> attr = deep_lift_shap(model, X, target=0, random_state=42)
        >>> 
        >>> # Find most important positions
        >>> importance = attr.abs().sum(dim=1)  # Sum across nucleotides
        >>> top_positions = importance.argmax(dim=1)
    """
    # Move model to device and set to eval mode
    model = model.to(device)
    model.eval()
    
    # Move input to device
    X = X.to(device)
    
    # Clear cache before attribution to maximize available memory
    if device == "cuda":
        torch.cuda.empty_cache()
        mem_allocated = torch.cuda.memory_allocated() / 1e9
        mem_reserved = torch.cuda.memory_reserved() / 1e9
        logger.info(f"Pre-attribution GPU memory: {mem_allocated:.2f} GB allocated, {mem_reserved:.2f} GB reserved")
    
    logger.info(
        f"Computing DeepLIFT/SHAP attributions: "
        f"n_shuffles={n_shuffles}, target={target}, device={device}"
    )
    
    # Call tangermeme's deep_lift_shap
    attributions = _tangermeme_deep_lift_shap(
        model=model,
        X=X,
        args=None,
        target=target,
        hypothetical=False,
        n_shuffles=n_shuffles,
        batch_size=batch_size,
        random_state=random_state,
        device=device,
    )
    
    logger.info(f"Computed attributions with shape: {attributions.shape}")
    
    return attributions
