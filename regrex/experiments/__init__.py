"""Typed experiment recipes and the operations that bind them to a Model and Data.

``TrainingTask`` declares a supervised training recipe from a ``task/`` preset or
inline pieces; ``InferenceTask`` declares an inference recipe from a ``method/``
preset that declares inference capability. Both hold task-specific options and
requirements without building components. ``Training`` binds a Model, Data and a
training recipe into one run on the CLI's training configuration: it composes,
previews, exports and runs it as a single stage. ``Generation`` binds a Model and a
sequence container into one Ledidi design run, composes and validates it, and runs
it on the CLI's generation core.
"""

from ._generation import Generation
from ._recipes import InferenceTask, TrainingTask
from ._training import Training

__all__ = ["Generation", "InferenceTask", "Training", "TrainingTask"]
