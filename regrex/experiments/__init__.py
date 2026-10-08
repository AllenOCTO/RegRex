"""Typed experiment recipes.

``TrainingTask`` declares a supervised training recipe from a ``task/`` preset or
inline pieces; ``InferenceTask`` declares an inference recipe from a ``method/``
preset that declares inference capability. Both hold task-specific options and
requirements without building components. The operations that bind recipes to a
Model and Data are not part of this namespace yet.
"""

from ._recipes import InferenceTask, TrainingTask

__all__ = ["InferenceTask", "TrainingTask"]
