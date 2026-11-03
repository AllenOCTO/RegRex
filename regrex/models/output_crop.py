"""Exact centre crop of a binned model output, shared by the Enformer and Borzoi wrappers."""

from __future__ import annotations

import torch
from torch import nn

from regrex.utils.crop_geometry import center_crop_bounds
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

NO_CROP = -1
"""``target_length`` value meaning "return the input unchanged" (the upstream crop interface)."""


class ExactOutputCrop(nn.Module):
    """Keep exactly ``target_length`` central bins of a ``(B, bins, C)`` tensor.

    Drop-in replacement for the upstream ``TargetLengthCrop`` of enformer-pytorch and
    borzoi-pytorch, which trim both ends equally and so return one bin fewer than requested
    whenever ``bins - target_length`` is odd (and nothing at all for one bin from an even
    count). The kept bins are :func:`~regrex.utils.crop_geometry.center_crop_bounds`: the
    same bins upstream keeps for an even difference, and for an odd difference the extra bin
    comes off the end.

    ``target_length`` is a plain mutable attribute because upstream code writes it at runtime
    (``Enformer.set_target_length`` via the fine-tuning adapters, ``Borzoi.predict`` reads it);
    :data:`NO_CROP` (``-1``) returns the input unchanged, as upstream does. The crop is a pure
    slice, so gradients, dtype and device pass through.
    """

    def __init__(self, target_length: int) -> None:
        super().__init__()
        self.target_length = _checked_target_length(target_length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Crop the bin axis (``-2``) of ``x`` to ``target_length`` bins."""
        target_length = _checked_target_length(self.target_length)
        if target_length == NO_CROP:
            return x
        bins = x.shape[-2]
        if bins < target_length:
            msg = (
                f"The model produces {bins} bins before the crop, fewer than the requested {target_length}: "
                "reduce output_bins (or the adapter target length) to at most input_length // bin_size."
            )
            logger.error(msg)
            raise ValueError(msg)
        start, end = center_crop_bounds(bins, target_length)
        return x.narrow(-2, start, end - start)

    def extra_repr(self) -> str:
        return f"target_length={self.target_length}"


def _checked_target_length(target_length: object) -> int:
    if isinstance(target_length, bool) or not isinstance(target_length, int):
        msg = f"target_length must be an int, got {target_length!r}."
        logger.error(msg)
        raise TypeError(msg)
    if target_length < 1 and target_length != NO_CROP:
        msg = f"target_length must be at least 1 (or {NO_CROP} for no crop), got {target_length}."
        logger.error(msg)
        raise ValueError(msg)
    return target_length
