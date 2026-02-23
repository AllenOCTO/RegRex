"""
Base model interface for all sequence-to-function models.

All models in enhancerdesigner must implement this protocol to ensure
compatibility with training, inference, generation, and finetuning pipelines.
"""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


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

    def predict_on_design(
        self,
        x: torch.Tensor,
        padding_mode: str = "random",
        reduce: str | None = "mean",
        target_tracks: list[int] | None = None,
        species: str | None = None,
    ) -> torch.Tensor:
        """
        Run inference on a short design sequence.

        Takes a one-hot encoded sequence shorter than the model's input_length,
        pads it to the required length, runs the forward pass, extracts only the
        output bins corresponding to the design region, and optionally reduces
        across bins and selects specific tracks.

        This is the primary interface for generation (Ledidi oracle) and for
        inference on regions shorter than the model's full input window.

        Parameters
        ----------
        x
            One-hot encoded sequence, channels-first: ``(B, 4, design_length)``.
            This is the format Ledidi works with during optimization.
        padding_mode
            How to pad to ``input_length``: ``'random'``, ``'N'``, or ``'genomic'``.
        reduce
            How to reduce across output bins: ``'mean'``, ``'sum'``, ``'max'``,
            or ``None`` to keep all bins.
        target_tracks
            Indices of tracks to return.  ``None`` returns all tracks.
        species
            For multi-species models (e.g., Enformer with multiple output heads),
            which species head to use.  Ignored by single-species models.

        Returns
        -------
        If ``reduce`` is not None: ``(B, n_tracks)``
        If ``reduce`` is None: ``(B, design_bins, n_tracks)``

        Where ``n_tracks`` is ``len(target_tracks)`` or ``num_tracks`` if None.
        """
        from enhancerdesigner.utils.sequence_utils import calculate_padding, pad_sequence

        design_length = x.shape[2]

        # Calculate padding to reach model input length
        adjusted_design_length, left_pad, right_pad = calculate_padding(
            design_length, self.input_length, self.bin_size, align_to_bins=True
        )

        # Pad: (B, 4, design_length) -> (B, input_length, 4) channels-last
        x_padded = pad_sequence(x, left_pad, right_pad, mode=padding_mode)
        x_padded.requires_grad_(True)

        # Forward pass — subclasses may override _forward_padded for
        # model-specific input conventions (e.g., channels-last, species selection)
        out = self._forward_padded(x_padded, species=species)  # (B, output_bins, num_tracks)

        # Extract bins corresponding to the design region
        design_bins = adjusted_design_length // self.bin_size
        center_bin = self.output_bins // 2
        bin_start = center_bin - (design_bins // 2)
        bin_end = bin_start + design_bins

        # Select target tracks
        if target_tracks is not None:
            y = out[:, bin_start:bin_end, target_tracks]
        else:
            y = out[:, bin_start:bin_end, :]

        # Reduce across bins
        if reduce is None:
            return y
        elif reduce == "mean":
            return y.mean(dim=1)
        elif reduce == "sum":
            return y.sum(dim=1)
        elif reduce == "max":
            return y.max(dim=1).values
        else:
            raise ValueError(f"Unknown reduce mode: {reduce}")

    def _forward_padded(self, x_padded: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Run the model on a padded, channels-last sequence.

        Default implementation converts channels-last ``(B, L, 4)`` to
        integer-encoded ``(B, L)`` (via argmax) and calls ``forward()``.
        Models with different input conventions should override this.

        Parameters
        ----------
        x_padded
            Padded one-hot sequence, channels-last: ``(B, input_length, 4)``.
        species
            For multi-species models, which species head to use.
            Ignored in the default implementation.

        Returns
        -------
        Model predictions: ``(B, output_bins, num_tracks)``.
        """
        # Convert one-hot (B, L, 4) to integer-encoded (B, L)
        x_int = x_padded.argmax(dim=-1)
        return self.forward(x_int)
