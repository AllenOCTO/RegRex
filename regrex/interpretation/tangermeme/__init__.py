"""
Tangermeme-based interpretation methods.

Higher-level interpretability tools built on the tangermeme library,
optimized for Enformer and similar models.
"""

from .attribution import deep_lift_shap
from .marginalization import marginalize
from .seqlets import analyze_seqlets
from .wrappers import TangermemeWrapper, load_model_for_tangermeme

__all__ = [
    "deep_lift_shap",
    "marginalize",
    "analyze_seqlets",
    "TangermemeWrapper",
    "load_model_for_tangermeme",
]
