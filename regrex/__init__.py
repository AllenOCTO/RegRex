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

__all__ = [
    "BenchmarkExperiment",
    "DatasetBuilder",
    "GenerationExperiment",
    "InterpretationExperiment",
    "RegRexModel",
    "TrainingExperiment",
    "VariantEffectExperiment",
    "evaluation",
    "experiments",
    "generating",
    "hub",
    "load",
    "models",
    "training",
    "utils",
]

_LAZY_ATTRS = {
    "BenchmarkExperiment": ("regrex.experiments.benchmark", "BenchmarkExperiment"),
    "DatasetBuilder": ("regrex.data.dataset_builder", "DatasetBuilder"),
    "GenerationExperiment": ("regrex.experiments.generation", "GenerationExperiment"),
    "InterpretationExperiment": (
        "regrex.experiments.interpretation",
        "InterpretationExperiment",
    ),
    "RegRexModel": ("regrex.model_facade", "RegRexModel"),
    "TrainingExperiment": ("regrex.experiments.training", "TrainingExperiment"),
    "VariantEffectExperiment": (
        "regrex.experiments.variant_effects",
        "VariantEffectExperiment",
    ),
    "load": ("regrex.model_facade", "load"),
}


def __getattr__(name: str) -> object:
    """Resolve facade symbols lazily so ``import regrex`` stays lightweight."""
    if name in _LAZY_ATTRS:
        import importlib

        module_name, attr_name = _LAZY_ATTRS[name]
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
