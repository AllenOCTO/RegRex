"""
Base model interface for all sequence-to-function models.

All models in enhancerdesigner must implement this protocol to ensure
compatibility with training, inference, generation, and finetuning pipelines.
"""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseModel(ABC, nn.Module):
    """
    Abstract base class for sequence-to-function models.

    All models must expose:
    - forward(x) -> predictions
    - target_names: list of output track names
    - input_length: expected input sequence length in bp
    - bin_size: base pairs per output bin (1 for scalar/GAP models)
    - output_bins: number of output bins (1 for scalar/GAP models)

    Input convention:
        Integer-encoded sequences of shape (B, L), values in {0,1,2,3}
        for A,C,G,T. Value -1 indicates padding.
        Models convert to one-hot internally: shape (B, 4, L).

    Output convention:
        Predictions of shape (B, output_bins, num_tracks).
        For scalar models (e.g., GAP pooling), output_bins=1.
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x
            Integer-encoded sequence tensor of shape (B, L).

        Returns
        -------
        Predictions of shape (B, output_bins, num_tracks).
        """
        ...

    @property
    @abstractmethod
    def target_names(self) -> list[str] | dict[str, list[str]]:
        """Names of output tracks.

        Returns a flat list for single-species models or a
        ``{species: [names]}`` dict for multi-species models.
        """
        ...

    @property
    @abstractmethod
    def input_length(self) -> int:
        """Expected input sequence length in base pairs."""
        ...

    @property
    @abstractmethod
    def bin_size(self) -> int:
        """Base pairs per output bin. 1 for scalar/GAP models."""
        ...

    @property
    @abstractmethod
    def output_bins(self) -> int:
        """Number of output bins. 1 for scalar/GAP models."""
        ...

    @property
    def num_tracks(self) -> int | dict[str, int]:
        """Number of output tracks.

        Returns an int for single-species models or a
        ``{species: count}`` dict for multi-species models.
        """
        names = self.target_names
        if isinstance(names, dict):
            return {sp: len(v) for sp, v in names.items()}
        return len(names)

    @property
    def output_length_bp(self) -> int:
        """Output region length in base pairs."""
        return self.output_bins * self.bin_size
