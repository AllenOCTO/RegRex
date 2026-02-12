"""
Interpretability module for enhancer-designer using tangermeme.

This module provides simple wrappers around tangermeme's interpretability
methods, making them easy to use with enhancer-designer models.
"""

from .attribution import deep_lift_shap
from .marginalization import marginalize
from .wrappers import EnformerWrapper, load_model_from_checkpoint

__all__ = [
    "deep_lift_shap",
    "marginalize",
    "EnformerWrapper",
    "load_model_from_checkpoint",
]
