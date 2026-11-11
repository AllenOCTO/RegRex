"""
Attribution methods for model interpretability.

Wraps tangermeme's attribution methods for use with RegRex models.
"""

import torch
from omegaconf import DictConfig
from tangermeme.deep_lift_shap import deep_lift_shap as _tangermeme_deep_lift_shap

from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUM_BASES

from .wrappers import CONTENT_MASK, TangermemeWrapper

logger = setup_logger(__name__)


def deep_lift_shap(
    model: torch.nn.Module,
    X: torch.Tensor,
    target: int | None = None,
    n_shuffles: int = 20,
    batch_size: int = 32,
    random_state: int | None = None,
    device: str = "cuda",
    species: str = "human",
    content_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute DeepLIFT/SHAP attributions using tangermeme.

    This function computes importance scores for each nucleotide by comparing
    model predictions to dinucleotide-shuffled background sequences.

    Args:
        model: A :class:`~regrex.models.base.BaseModel`, reached through its differentiable
            ``forward_onehot`` path. Plain modules that accept ``(B, 4, L)`` also work but
            cannot validate ``target``.
        X: Input sequences, shape (B, 4, L)
        target: Track index to explain. ``None`` explains the sum over all tracks of the
            selected species.
        n_shuffles: Number of dinucleotide shuffles for background
        batch_size: Number of sequence-reference pairs per forward pass
        random_state: Random seed for reproducibility
        device: Device to use ('cuda' or 'cpu')
        species: For multi-species models, which species to compute attributions for
        content_mask: Optional boolean ``(B, L)`` mask, True for biological content. Handed
            to a BaseModel that declares ``consumes_content_mask`` with every evaluated row,
            input or reference. Other models cannot take it; it is then ignored with a warning.

    Returns:
        Attribution scores, shape (B, 4, L)
        Positive values indicate nucleotides that increase the prediction.

    Examples:
        >>> from regrex.interpretation import deep_lift_shap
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
    if X.dim() != 3 or X.size(1) != NUM_BASES:
        msg = f"X must be one-hot in channels-first layout (B, {NUM_BASES}, L); got {tuple(X.shape)}"
        logger.error(msg)
        raise ValueError(msg)

    if content_mask is not None and content_mask.shape != X.shape[::2]:
        msg = f"content_mask must be (B, L) = {tuple(X.shape[::2])}; got {tuple(content_mask.shape)}"
        logger.error(msg)
        raise ValueError(msg)

    base_model = model.model if isinstance(model, TangermemeWrapper) else model
    if isinstance(base_model, BaseModel):
        base_model.track_names_for_species(species)  # validates the species
        if target is not None:
            base_model.validate_track_indices([target], species)
    elif content_mask is not None:
        logger.warning("%s is not a BaseModel; content_mask cannot be forwarded to it.", type(model).__name__)
        content_mask = None

    # Move input to device
    X = X.to(device)

    # tangermeme requires strictly binary one-hot (0s and 1s) with no unknown characters.
    # Our encoding uses [0.25, 0.25, 0.25, 0.25] for padding and [0, 0, 0, 0] for N.
    # Binarize: positions where a channel == 1.0 keep it; everything else becomes 'A' ([1,0,0,0]).
    # Using 'A' for unknown positions keeps dinucleotide_shuffle happy; their attributions
    # will be near zero regardless since they carry no real sequence information.
    X_bin = (X >= 1.0).float()
    unknown = X_bin.sum(dim=1, keepdim=True) == 0  # (B, 1, L) — padding / N positions
    X_bin[:, 0:1, :] = torch.clamp(X_bin[:, 0:1, :] + unknown.float(), max=1.0)
    X = X_bin

    # Clear cache before attribution to maximize available memory
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
        mem_allocated = torch.cuda.memory_allocated() / 1e9
        mem_reserved = torch.cuda.memory_reserved() / 1e9
        logger.info(f"Pre-attribution GPU memory: {mem_allocated:.2f} GB allocated, {mem_reserved:.2f} GB reserved")

    logger.info(
        f"Computing DeepLIFT/SHAP attributions: n_shuffles={n_shuffles}, target={target}, species={species}, device={device}"
    )

    # Tangermeme's convergence check needs (B, n_targets); the wrapper sums bins, and sums
    # tracks too when no single target is requested so Tangermeme indexes one column.
    # A plain module receives tangermeme's own layout; a user's wrapper keeps its config.
    wrapper_config = None if isinstance(model, TangermemeWrapper) else DictConfig({"transpose_input": False})
    extra_inputs = () if content_mask is None else (CONTENT_MASK,)
    wrapped_model = TangermemeWrapper(
        model, wrapper_config, species=species, sum_bins=True, sum_tracks=target is None, extra_inputs=extra_inputs
    )

    attributions = _tangermeme_deep_lift_shap(
        model=wrapped_model,
        X=X,
        args=None if content_mask is None else (content_mask.detach().bool(),),
        target=0 if target is None else target,
        hypothetical=False,
        n_shuffles=n_shuffles,
        batch_size=batch_size,
        random_state=random_state,
        device=device,
        verbose=True,
    )

    logger.info(f"Computed attributions with shape: {attributions.shape}")

    return attributions
