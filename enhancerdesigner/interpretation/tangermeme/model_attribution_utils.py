"""
Shared model wrapper utilities for tangermeme-based attribution methods.

These wrappers adapt enhancer-designer models (which return (B, n_bins, n_tracks)
or multi-species dicts) to the simpler tensor interface expected by tangermeme.
"""

import torch

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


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

    def __init__(self, model: torch.nn.Module, species: str = "human"):
        super().__init__()
        # Store model as non-module attribute to prevent hook registration on child layers
        object.__setattr__(self, "_model", model)
        self.species = species

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self._model(x)
        if isinstance(out, dict):
            if self.species not in out:
                available = list(out.keys())
                raise ValueError(f"Species '{self.species}' not in output. Available: {available}")
            out = out[self.species]
        if out.dim() == 3:  # (batch, n_bins, n_tracks) → (batch, n_tracks)
            out = out.sum(dim=1)
        return out


class SingleSpeciesWrapper(torch.nn.Module):
    """Wrapper to extract single species output from multi-species model.

    Tangermeme expects models to return tensors, but multi-species models
    return dicts. This wrapper extracts just one species output.

    The model is stored as an attribute (not a child module) to prevent tangermeme
    from registering hooks on its internal layers.
    """

    model: torch.nn.Module  # stored via object.__setattr__ to bypass nn.Module registration

    def __init__(self, model: torch.nn.Module, species: str = "human"):
        super().__init__()
        # Store model as non-module attribute to prevent hook registration on child layers
        object.__setattr__(self, "model", model)
        self.species = species

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.model(x)
        if isinstance(output, dict):
            if self.species not in output:
                available = list(output.keys())
                logger.error("Species %r not in output. Available: %s", self.species, available)
                raise ValueError(f"Species '{self.species}' not in output. Available: {available}")
            return output[self.species]
        return output
