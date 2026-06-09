"""
Attribution methods for model interpretability.

Wraps tangermeme's attribution methods for use with enhancer-designer models.
"""

import torch
from tangermeme.deep_lift_shap import deep_lift_shap as _tangermeme_deep_lift_shap
from tqdm import tqdm

from enhancerdesigner.utils.logger import setup_logger


class _BinAggregatedModel(torch.nn.Module):
    """Wraps a model that returns (batch, n_bins, n_tracks) so tangermeme sees
    (batch, n_tracks), which is what it requires for the convergence delta check.
    Bins are summed, matching the typical interpretation goal of explaining total
    predicted signal across the locus for a given track.

    The model is stored as an attribute (not a child module) to prevent tangermeme
    from registering hooks on its internal layers, which would see multi-species
    dict outputs.
    """

    _model: torch.nn.Module  # stored via object.__setattr__ to bypass nn.Module registration

    def __init__(self, model, species: str = "human"):
        super().__init__()
        # Store model as non-module attribute to prevent hook registration on child layers
        object.__setattr__(self, "_model", model)
        self.species = species

    def forward(self, x):
        out = self._model(x)
        if isinstance(out, dict):
            if self.species not in out:
                available = list(out.keys())
                raise ValueError(f"Species '{self.species}' not in output. Available: {available}")
            out = out[self.species]
        if out.dim() == 3:  # (batch, n_bins, n_tracks) → (batch, n_tracks)
            out = out.sum(dim=1)
        return out


logger = setup_logger(__name__)


def deep_lift_shap(
    model,
    X: torch.Tensor,
    target: int | None = None,
    n_shuffles: int = 20,
    batch_size: int = 32,
    random_state: int | None = None,
    device: str = "cuda",
    species: str = "human",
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
        species: For multi-species models, which species to compute attributions for

    Returns:
        Attribution scores, shape (batch, 4, length)
        Positive values indicate nucleotides that increase the prediction.

    Examples:
        >>> from enhancerdesigner.interpretation import deep_lift_shap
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

    # Wrap the model so it returns (batch, n_tracks) instead of (batch, n_bins, n_tracks).
    # tangermeme's convergence delta check does model(X_)[:, target] expecting (batch, n_targets),
    # but Enformer returns (batch, n_bins, n_targets). The wrapper sums over bins first.
    wrapped_model = _BinAggregatedModel(model, species=species)

    # Process sequences one-by-one so tqdm can show per-sequence progress.
    # Each sequence takes meaningful wall time due to n_shuffles references.
    results = []
    for i in tqdm(range(X.shape[0]), desc="DeepLIFT/SHAP", unit="seq"):
        attr_i = _tangermeme_deep_lift_shap(
            model=wrapped_model,
            X=X[i : i + 1],
            args=None,
            target=target,
            hypothetical=False,
            n_shuffles=n_shuffles,
            batch_size=batch_size,
            random_state=random_state,
            device=device,
        )
        results.append(attr_i)

    attributions = torch.cat(results, dim=0)

    logger.info(f"Computed attributions with shape: {attributions.shape}")

    return attributions
