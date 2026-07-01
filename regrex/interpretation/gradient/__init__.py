"""
Gradient-based interpretation methods.

These methods work with any model implementing BaseModel and compute
attributions using gradients.
"""

from .attribution import (
    contribution_scores,
    in_silico_mutagenesis,
    integrated_gradients,
    saliency_map,
)

__all__ = [
    "saliency_map",
    "integrated_gradients",
    "in_silico_mutagenesis",
    "contribution_scores",
]
