"""Restore process-wide random and numeric state that training changes as a side effect."""

import os
import random
from collections.abc import Iterator, Sequence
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


@contextmanager
def preserved_module_state(modules: Sequence[torch.nn.Module]) -> Iterator[None]:
    """Restore the training mode, gradient flags and device of borrowed modules.

    Design freezes its oracle: every module goes to ``eval`` and every parameter
    to ``requires_grad=False``, and the generator moves it to the device it chose.
    When the caller owns that module — as the Python API's ``model=`` does —
    leaving it frozen silently breaks any later training on it, and leaving it on
    another device breaks the next call that passes it a tensor of their own, with
    nothing in either failure pointing back at the design that caused it.

    Restoration runs on failure as well, since a run that raised has no more claim
    on the caller's model than one that finished.
    """
    snapshots = [
        (
            module,
            [(submodule, submodule.training) for submodule in module.modules()],
            [(parameter, parameter.requires_grad) for parameter in module.parameters()],
            _module_device(module),
        )
        for module in modules
    ]
    try:
        yield
    finally:
        for module, training_modes, gradient_flags, device in snapshots:
            if device is not None and _module_device(module) != device:
                module.to(device)
            for submodule, was_training in training_modes:
                submodule.train(was_training)
            for parameter, required_grad in gradient_flags:
                parameter.requires_grad_(required_grad)


def _module_device(module: torch.nn.Module) -> torch.device | None:
    """The device a module's parameters are on, or ``None`` when it has none."""
    devices = {tensor.device for tensor in (*module.parameters(), *module.buffers())}
    if len(devices) > 1:
        from regrex.utils.logger import setup_logger

        message = "Generation does not support borrowed models on heterogeneous devices. Place all parameters and buffers on one device first."
        setup_logger(__name__).error(message)
        raise ValueError(message)
    return next(iter(devices), None)
