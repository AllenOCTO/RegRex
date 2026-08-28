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
    "RegRexModel",
    "evaluation",
    "experiments",
    "generating",
    "hub",
    "load",
    "models",
    "training",
    "utils",
]


# ``RegRexModel``/``load`` are the interactive single-model facade
# (``regrex.model_facade``). They are exposed lazily via module ``__getattr__``
# so ``import regrex`` does not pay for them (and their ``regrex.models.model_zoo``
# dependency chain) unless actually used.
def __getattr__(name: str):  # noqa: ANN202 - PEP 562 module getattr
    if name in {"RegRexModel", "load"}:
        from regrex.model_facade import RegRexModel, load

        globals()["RegRexModel"] = RegRexModel
        globals()["load"] = load
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
