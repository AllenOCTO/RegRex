"""
Interpretation module for sequence-to-function models.

Provides attribution/contribution score methods (gradient-based and
perturbation-based) and layer embedding extraction for any model
implementing :class:`~enhancerdesigner.models.base.BaseModel`.
"""

from enhancerdesigner.interpretation._attribution import (
    contribution_scores,
    in_silico_mutagenesis,
    integrated_gradients,
    saliency_map,
)
from enhancerdesigner.interpretation._embeddings import (
    extract_layer_embeddings,
    list_layers,
)

__all__ = [
    "contribution_scores",
    "saliency_map",
    "integrated_gradients",
    "in_silico_mutagenesis",
    "extract_layer_embeddings",
    "list_layers",
]
