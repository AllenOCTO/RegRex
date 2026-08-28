"""
RegRex: decoding the regex of regulatory DNA.

A modular deep learning toolkit for regulatory genomics. It provides tools to
train and evaluate sequence-to-function models, interpret their predictions
(attribution, in silico mutagenesis, motif analysis), design synthetic
cell-type-specific enhancers, and predict the effects of non-coding variants.
"""

__version__ = "0.4.2"  # x-release-please-version

# Import main submodules to make them accessible
from . import evaluation, experiments, generating, hub, models, training, utils

__all__ = ["evaluation", "experiments", "generating", "hub", "models", "training", "utils"]
