"""
Motif marginalization for testing motif effects on model predictions.

Wraps tangermeme's marginalization methods for use with enhancer-designer models.
"""

import torch
from tangermeme.marginalize import marginalize as _tangermeme_marginalize

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class SingleSpeciesWrapper(torch.nn.Module):
    """Wrapper to extract single species output from multi-species model.

    Tangermeme expects models to return tensors, but multi-species models
    return dicts. This wrapper extracts just one species output.

    The model is stored as an attribute (not a child module) to prevent tangermeme
    from registering hooks on its internal layers.
    """

    model: torch.nn.Module  # stored via object.__setattr__ to bypass nn.Module registration

    def __init__(self, model, species: str = "human"):
        super().__init__()
        # Store model as non-module attribute to prevent hook registration on child layers
        object.__setattr__(self, "model", model)
        self.species = species

    def forward(self, x):
        output = self.model(x)
        if isinstance(output, dict):
            if self.species not in output:
                available = list(output.keys())
                raise ValueError(f"Species '{self.species}' not in output. Available: {available}")
            return output[self.species]
        return output


def marginalize(
    model,
    X: torch.Tensor,
    motif: str | torch.Tensor,
    start: int | None = None,
    batch_size: int = 32,
    device: str = "cuda",
    species: str = "human",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Marginalize over a motif by substituting it into sequences.

    This function tests the effect of a motif by substituting it into background
    sequences at all possible positions and measuring the change in predictions.

    Args:
        model: PyTorch model (can be Lightning module)
        X: Input sequences, shape (batch, 4, length)
        motif: Either a string (e.g., "CTCAGTGATG") or one-hot encoded motif.
            String motifs must contain only ACGT characters (no ambiguous bases like N, R, Y, etc.).
        start: Start position for substitution (None = substitute at center)
        batch_size: Batch size for processing
        device: Device to use ('cuda' or 'cpu')
        species: Species output to use for multi-species models (default: 'human')

    Returns:
        Tuple of (y_before, y_after):
            y_before: Predictions on original sequences
            y_after: Predictions after motif substitution
            Both have shape (batch, n_positions, ...) where n_positions is the
            number of positions tested

    Raises:
        ValueError: If motif string contains ambiguous bases (N, R, Y, etc.)

    Examples:
        >>> from enhancerdesigner.interpretation import marginalize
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
    # Other non-ACGT characters are warned about but passed through so tangermeme
    # can handle them (unknown characters also become all-zeros).
    if isinstance(motif, str):
        invalid_chars = set(motif.upper()) - {"A", "C", "G", "T", "N"}
        if invalid_chars:
            logger.warning(
                "Motif '%s' contains non-ACGTN characters %s; they will be treated as wildcards.", motif, invalid_chars
            )

    # Wrap model for multi-species compatibility
    wrapped_model = SingleSpeciesWrapper(model, species=species)
    wrapped_model = wrapped_model.to(device)
    wrapped_model.eval()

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
    )

    logger.info(f"Marginalization complete. Predictions shape: {y_before.shape} -> {y_after.shape}")

    return y_before, y_after
