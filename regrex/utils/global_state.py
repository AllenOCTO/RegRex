"""Restore process-wide random and numeric state that training changes as a side effect."""

import os
import random
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch

# Set by lightning.seed_everything.
_SEED_VARIABLES = ("PL_GLOBAL_SEED", "PL_SEED_WORKERS")


@contextmanager
def preserved_global_state(*, include_cuda: bool = True) -> Iterator[None]:
    """Restore Python, NumPy and Torch random state, Lightning seed variables and matmul precision.

    Torch CUDA generators are restored for devices already initialized on entry. Importing
    Lightning reseeds Python's generator, so enter this before importing training modules.
    CPU-only callers may set include_cuda=False if they never seed or draw from CUDA.
    """
    environment = {name: os.environ.get(name) for name in _SEED_VARIABLES}
    python_state, numpy_state = random.getstate(), np.random.get_state()
    precision = torch.get_float32_matmul_precision()
    cuda = list(range(torch.cuda.device_count())) if include_cuda and torch.cuda.is_initialized() else []
    try:
        with torch.random.fork_rng(devices=cuda):
            yield
    finally:
        for name, value in environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_float32_matmul_precision(precision)
