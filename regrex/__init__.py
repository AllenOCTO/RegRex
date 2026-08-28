"""
RegRex: decoding the regex of regulatory DNA.

A modular deep learning toolkit for regulatory genomics. It provides tools to
train and evaluate sequence-to-function models, interpret their predictions
(attribution, in silico mutagenesis, motif analysis), design synthetic
cell-type-specific enhancers, and predict the effects of non-coding variants.
"""

import importlib.util

__version__ = "0.4.2"  # x-release-please-version

# Import main submodules to make them accessible
from . import evaluation, experiments, generating, hub, models, training, utils

__all__ = [
    "InterpretationExperiment",
    "RegRexModel",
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
    "InterpretationExperiment": (
        "regrex.experiments.interpretation",
        "InterpretationExperiment",
    ),
    "RegRexModel": ("regrex.model_facade", "RegRexModel"),
    "VariantEffectExperiment": (
        "regrex.experiments.variant_effects",
        "VariantEffectExperiment",
    ),
    "load": ("regrex.model_facade", "load"),
}

_OPTIONAL_LAZY_ATTRS = {
    "BenchmarkExperiment": ("regrex.experiments.benchmark", "BenchmarkExperiment"),
    "DataPreparationJob": ("regrex.data.preparation_job", "DataPreparationJob"),
    "GenerationExperiment": ("regrex.experiments.generation", "GenerationExperiment"),
    "TrainingExperiment": ("regrex.experiments.training", "TrainingExperiment"),
}
_LAZY_ATTRS.update(
    {name: target for name, target in _OPTIONAL_LAZY_ATTRS.items() if importlib.util.find_spec(target[0]) is not None}
)


def __getattr__(name: str) -> object:
    """Resolve facade symbols lazily so ``import regrex`` stays lightweight."""
    if name in _LAZY_ATTRS:
        import importlib

        module_name, attr_name = _LAZY_ATTRS[name]
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name == module_name:
                raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
            raise
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
