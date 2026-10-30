"""
Gradient-based interpretation methods.

These methods work with any model implementing BaseModel and compute
attributions using gradients.
"""

from .attribution import (
    center_ism,
    contribution_scores,
    in_silico_mutagenesis,
    integrated_gradients,
    integrated_gradients_with_residual,
    observed_scores,
    saliency_map,
)

__all__ = [
    "saliency_map",
    "integrated_gradients",
    "in_silico_mutagenesis",
    "contribution_scores",
    "integrated_gradients_with_residual",
    "center_ism",
    "observed_scores",
]
