"""NumPy-only categorical target encoding."""

from __future__ import annotations

from typing import NoReturn

import numpy as np
import numpy.typing as npt

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

__all__ = ["one_hot_targets"]


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


def one_hot_targets(labels: npt.ArrayLike, num_classes: int) -> npt.NDArray[np.float32]:
    """One-hot class targets ``(N, 1, C)`` as ``float32`` from class indices ``(N,)``.

    The singleton bin axis lines up with a scalar model's ``(B, 1, C)`` output in the
    cross-entropy path; it is the stored and in-memory categorical target layout.

    Raises:
        ValueError: ``labels`` is not 1-D or holds an index outside ``[0, num_classes)``.
    """
    indices = np.asarray(labels, dtype=np.int64)
    if indices.ndim != 1:
        _fail(ValueError, f"labels must be 1-D class indices; got shape {indices.shape}.")
    if indices.size and (indices.min() < 0 or indices.max() >= num_classes):
        _fail(ValueError, f"labels must be in [0, {num_classes}); got range [{indices.min()}, {indices.max()}].")
    targets = np.zeros((indices.size, 1, num_classes), dtype=np.float32)
    targets[np.arange(indices.size), 0, indices] = 1.0
    return targets
