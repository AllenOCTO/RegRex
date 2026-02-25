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

    All models must expose two forward paths and a set of properties:

    Forward paths
    -------------
    ``forward(x)``
        Training path. Takes integer-encoded ``(B, L)`` input.
        Non-differentiable w.r.t. input (integers have no gradient).

    ``forward_onehot(x)``
        Design/generation path. Takes channels-last one-hot ``(B, L, 4)``
        input.  **Must** preserve gradient flow so that gradient-based
        design methods (e.g. Ledidi) can optimise through the model.
        This is abstract — every subclass must implement it.

    Properties
    ----------
    - ``target_names``: list of output track names
    - ``input_length``: expected input sequence length in bp
    - ``bin_size``: base pairs per output bin (1 for scalar/GAP models)
    - ``output_bins``: number of output bins (1 for scalar/GAP models)

    Input convention
    ----------------
    Integer-encoded sequences: shape ``(B, L)``, values in ``{0,1,2,3}``
    for A,C,G,T.  ``4`` = N, ``-1`` = padding.
    Models convert to one-hot internally using
    :func:`~enhancerdesigner.utils.sequence_encoding.indices_to_onehot`.

    One-hot sequences: shape ``(B, L, 4)`` channels-last.
    Encoding follows :mod:`~enhancerdesigner.utils.sequence_encoding`
    constants (``ONEHOT_N``, ``ONEHOT_PAD``).

    Output convention
    -----------------
    Predictions of shape ``(B, output_bins, num_tracks)``.
    For scalar models (e.g., GAP pooling), ``output_bins=1``.
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass (training path).

        Parameters
        ----------
        x
            Integer-encoded sequence tensor of shape ``(B, L)``.

        Returns
        -------
        Predictions of shape ``(B, output_bins, num_tracks)``.
        """
        ...

    @abstractmethod
    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Forward pass on one-hot input (design/generation path).

        This is the differentiable path used by gradient-based sequence
        design methods (e.g. Ledidi).  Unlike ``forward()``, this accepts
        a float one-hot tensor so that gradients flow back to the input.

        Every subclass **must** implement this.  There is no default
        implementation — the previous ``_forward_padded`` default used
        ``argmax`` which silently killed gradients.

        Parameters
        ----------
        x
            One-hot encoded sequence, channels-last: ``(B, L, 4)``.
            Encoding must follow :mod:`~enhancerdesigner.utils.sequence_encoding`
            conventions.
        species
            For multi-species models, which species head to use.
            Single-species models should accept and ignore this parameter.

        Returns
        -------
        Model predictions: ``(B, output_bins, num_tracks)``.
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
        pads it to the required length, runs the forward pass via
        :meth:`forward_onehot` (preserving gradient flow), extracts only the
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

        # Forward pass via the differentiable one-hot path
        out = self.forward_onehot(x_padded, species=species)  # (B, output_bins, num_tracks)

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
