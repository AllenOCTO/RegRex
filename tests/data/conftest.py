"""Shared fixtures for data-class tests."""

import torch
import torch.nn as nn

from enhancerdesigner.models.base import BaseModel


class _StubModel(BaseModel):
    """Minimal :class:`BaseModel` used to size data containers in tests.

    Only ``input_length`` and ``bin_size`` matter for the data-class
    tests; the forward pass and parameter (used by ``next(model.parameters())``
    for device discovery) are kept trivially small.
    """

    def __init__(self, input_length: int, bin_size: int = 1):
        super().__init__()
        self._input_length = input_length
        self._bin_size = bin_size
        # Single parameter so ``next(model.parameters())`` works.
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - unused
        return x

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:  # pragma: no cover
        return x

    @property
    def target_names(self) -> list[str]:
        return ["track_0"]

    @property
    def input_length(self) -> int:
        return self._input_length

    @property
    def bin_size(self) -> int:
        return self._bin_size

    @property
    def output_bins(self) -> int:
        return 1


def make_model(input_length: int, bin_size: int = 1) -> _StubModel:
    """Return a stub :class:`BaseModel` with the requested ``input_length``."""
    return _StubModel(input_length=input_length, bin_size=bin_size)
