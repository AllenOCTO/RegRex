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
        # Support both integer-encoded (B, L) and one-hot (B, L, 4) or (B, 4, L) inputs
        if x.dtype == torch.int64 or x.dtype == torch.int32:
            # Integer-encoded input
            onehot = indices_to_onehot(x)
        elif x.ndim == 3 and x.shape[-1] == 4:
            # One-hot channels-last (B, L, 4)
            onehot = x
        elif x.ndim == 3 and x.shape[1] == 4:
            # One-hot channels-first (B, 4, L) - transpose to channels-last
            onehot = x.transpose(1, 2)
        else:
            raise ValueError(f"Unexpected input shape: {x.shape} with dtype {x.dtype}")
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
        # Support both integer-encoded (B, L) and one-hot (B, L, 4) or (B, 4, L) inputs
        if x.dtype == torch.int64 or x.dtype == torch.int32:
            # Integer-encoded input
            onehot = indices_to_onehot(x)
        elif x.ndim == 3 and x.shape[-1] == 4:
            # One-hot channels-last (B, L, 4)
            onehot = x
        elif x.ndim == 3 and x.shape[1] == 4:
            # One-hot channels-first (B, 4, L) - transpose to channels-last
            onehot = x.transpose(1, 2)
        else:
            raise ValueError(f"Unexpected input shape: {x.shape} with dtype {x.dtype}")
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


class TupleOutputModule(nn.Module):
    """Module that returns (tensor, tensor) — like a transformer block."""

    def __init__(self, n_filters: int):
        super().__init__()
        self.linear = nn.Linear(n_filters, n_filters)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.linear(x), torch.zeros_like(x)


class TupleLayerModel(BaseModel):
    """Model with a layer that returns a tuple output.

    Used to test hook tuple-unwrapping logic.
    Named modules: ``tuple_block``, ``tuple_block.linear``, ``head``.
    """

    def __init__(self, seq_len: int = 64, num_tracks: int = 3, n_filters: int = 8):
        super().__init__()
        self._seq_len = seq_len
        self._target_names = [f"track_{i}" for i in range(num_tracks)]
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(4, n_filters, kernel_size=1)
        self.tuple_block = TupleOutputModule(n_filters)
        self.head = nn.Linear(n_filters, num_tracks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_onehot(indices_to_onehot(x))

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        h = x.transpose(1, 2)  # (B, 4, L)
        h = self.conv(h)  # (B, n_filters, L)
        h = self.pool(h).squeeze(-1)  # (B, n_filters)
        h, _extra = self.tuple_block(h)  # returns tuple
        out = self.head(h)
        return out.unsqueeze(1)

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


class ReusedModuleModel(BaseModel):
    """Model that calls the same module twice in one forward pass.

    Used to test hook behaviour on reused modules.
    Named modules: ``shared_linear``, ``head``.
    """

    def __init__(self, seq_len: int = 64, num_tracks: int = 3, n_filters: int = 8):
        super().__init__()
        self._seq_len = seq_len
        self._target_names = [f"track_{i}" for i in range(num_tracks)]
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(4, n_filters, kernel_size=1)
        self.shared_linear = nn.Linear(n_filters, n_filters)
        self.head = nn.Linear(n_filters, num_tracks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_onehot(indices_to_onehot(x))

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        h = x.transpose(1, 2)
        h = self.conv(h)
        h = self.pool(h).squeeze(-1)
        h = self.shared_linear(h)  # first call
        h = self.shared_linear(h)  # second call — same module reused
        out = self.head(h)
        return out.unsqueeze(1)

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


class MultiSpeciesModel(BaseModel):
    """Model with multiple species heads and different track counts.

    Used to test multi-species target_idx validation.
    """

    def __init__(self, seq_len: int = 64):
        super().__init__()
        self._seq_len = seq_len
        self._target_names = {
            "human": [f"h_track_{i}" for i in range(5)],
            "mouse": [f"m_track_{i}" for i in range(3)],
        }
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(4, 8, kernel_size=1)
        self.head_human = nn.Linear(8, 5)
        self.head_mouse = nn.Linear(8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_onehot(indices_to_onehot(x), species="human")

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        h = x.transpose(1, 2)
        h = self.conv(h)
        h = self.pool(h).squeeze(-1)
        if species == "human":
            out = self.head_human(h)
        elif species == "mouse":
            out = self.head_mouse(h)
        else:
            raise ValueError(f"Unknown species: {species}")
        return out.unsqueeze(1)

    @property
    def target_names(self) -> dict[str, list[str]]:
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

    @property
    def num_tracks(self) -> dict[str, int]:
        return {k: len(v) for k, v in self._target_names.items()}
