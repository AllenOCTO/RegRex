"""Shared fixtures for interpretation tests."""

import torch
import torch.nn as nn

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.sequence_encoding import indices_to_onehot


class LinearScalarModel(BaseModel):
    """Minimal model with a real linear layer so gradients are non-trivial.

    Input: integer-encoded (B, L) → one-hot (B, L, 4) → flatten → linear → (B, 1, num_tracks).
    """

    def __init__(self, seq_len: int = 64, num_tracks: int = 3):
        super().__init__()
        self._seq_len = seq_len
        self._target_names = [f"track_{i}" for i in range(num_tracks)]
        self.linear = nn.Linear(seq_len * 4, num_tracks, bias=False)
        # Initialise with known weights for deterministic tests
        nn.init.ones_(self.linear.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        onehot = indices_to_onehot(x)  # (B, L, 4)
        return self._forward_impl(onehot)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        return self._forward_impl(x)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        flat = x.reshape(B, -1)  # (B, L*4)
        out = self.linear(flat)  # (B, num_tracks)
        return out.unsqueeze(1)  # (B, 1, num_tracks)

    @property
    def target_names(self) -> list[str]:
        return self._target_names

    @property
    def input_length(self) -> int:
        return self._seq_len

    @property
    def bin_size(self) -> int:
        return 1

    @property
    def output_bins(self) -> int:
        return 1


class ConvScalarModel(BaseModel):
    """Small conv model with hookable layers for embedding extraction tests.

    Architecture: Conv1d → ReLU → AdaptiveAvgPool → Linear → (B, 1, num_tracks).
    Named modules: ``conv``, ``activation``, ``pool``, ``head``.
    """

    def __init__(self, seq_len: int = 64, num_tracks: int = 3, n_filters: int = 8):
        super().__init__()
        self._seq_len = seq_len
        self._target_names = [f"track_{i}" for i in range(num_tracks)]
        self.conv = nn.Conv1d(4, n_filters, kernel_size=3, padding=1)
        self.activation = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(n_filters, num_tracks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        onehot = indices_to_onehot(x)
        return self._forward_impl(onehot)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        return self._forward_impl(x)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, 4) channels-last → (B, 4, L) channels-first for Conv1d
        h = x.transpose(1, 2)
        h = self.conv(h)
        h = self.activation(h)
        h = self.pool(h).squeeze(-1)  # (B, n_filters)
        out = self.head(h)  # (B, num_tracks)
        return out.unsqueeze(1)  # (B, 1, num_tracks)

    @property
    def target_names(self) -> list[str]:
        return self._target_names

    @property
    def input_length(self) -> int:
        return self._seq_len

    @property
    def bin_size(self) -> int:
        return 1

    @property
    def output_bins(self) -> int:
        return 1
