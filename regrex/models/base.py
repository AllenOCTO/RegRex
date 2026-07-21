"""
Base model interface for all sequence-to-function models.

All models in regrex must implement this protocol to ensure
compatibility with training, inference, generation, and finetuning pipelines.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.nn as nn

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    """Architecture geometry required by data containers and compatibility checks.

    Parameters
    ----------
    input_length
        Expected input sequence length in base pairs.
    bin_size
        Base pairs per output bin. 1 for scalar/GAP models.
    """

    input_length: int
    bin_size: int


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
    :func:`~regrex.utils.sequence_encoding.indices_to_onehot`.

    One-hot sequences: shape ``(B, L, 4)`` channels-last.
    Encoding follows :mod:`~regrex.utils.sequence_encoding`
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

        Every subclass **must** implement this.

        Parameters
        ----------
        x
            One-hot encoded sequence, channels-last: ``(B, L, 4)``.
            Encoding must follow :mod:`~regrex.utils.sequence_encoding`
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
    def consumes_content_mask(self) -> bool:
        """Whether the forward paths accept and use a sequence ``content_mask``.

        Default ``False``: the model ignores content masks and its ``forward`` /
        ``forward_onehot`` take only the sequence. Length-pooling models (e.g.
        :class:`~regrex.models.dilated_cnn.DilatedCNN`) override this to ``True`` and
        accept an optional ``content_mask`` of shape ``(B, L)`` (``True`` = real
        content) so that padding positions are excluded from global pooling. Batch
        processors pass the resolved mask only to models that consume it.
        """
        return False

    @property
    def output_length_bp(self) -> int:
        """Output region length in base pairs."""
        return self.output_bins * self.bin_size

    @property
    def spec(self) -> ModelSpec:
        """Architecture geometry spec for data container construction."""
        return ModelSpec(input_length=self.input_length, bin_size=self.bin_size)

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Named groups of modules for selective freezing during finetuning.

        Returns a dict mapping group names to lists of module path patterns.
        Patterns can be exact attribute paths (e.g., "conv_tower.blocks")
        or regex patterns matching module names.

        This is optional; models without freezing_structure defined will
        require explicit freezing_structure to be passed to freezing utilities.

        Example for a CNN model::

            {
                "backbone": ["conv_tower"],
                "conv_blocks": ["conv_tower.conv_blocks"],
                "head": ["final_conv", "classifier"],
            }

        Example for Enformer::

            {
                "backbone": ["model"],
                "conv_tower": ["model.conv_tower"],
                "transformer": ["model.transformer"],
                "head": ["model._heads"],
            }

        Returns:
            Dict mapping group names to module path patterns.
            Default implementation returns empty dict (no groups defined).
        """
        return {}

    def list_layers(self) -> list[str]:
        """Return the names of all submodules that can be hooked.

        Returns
        -------
        Sorted list of fully-qualified module names (e.g.
        ``"model.transformer"``).
        """
        return sorted(name for name, _ in self.named_modules() if name)

    def disable_gradient_checkpointing(self) -> None:
        """Disable gradient checkpointing for interpretability tools (e.g., DeepLIFT/SHAP).

        Gradient checkpointing is incompatible with attribution methods that require
        multiple backward passes through the same activations.

        The default implementation is a no-op. Override in subclasses that enable
        gradient checkpointing (e.g., ``EnformerWrapper``, ``BorzoiWrapper``).
        """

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
        from regrex.utils.sequence_utils import calculate_padding, pad_sequence

        design_length = x.shape[2]

        # Calculate padding to reach model input length
        adjusted_design_length, left_pad, right_pad = calculate_padding(
            design_length, self.input_length, self.bin_size, align_to_bins=True
        )

        # When design_length is not a multiple of bin_size, calculate_padding
        bin_gap = adjusted_design_length - design_length
        if bin_gap > 0:
            msg = (
                f"Design length {design_length} is not a multiple of bin size {self.bin_size}. "
                f"Padding to {adjusted_design_length} with an inner gap of {bin_gap} bp."
            )
            logger.warning(msg)
            from regrex.utils.sequence_encoding import NUM_BASES, ONEHOT_N

            inner_left = bin_gap // 2
            inner_right = bin_gap - inner_left
            device = x.device
            batch_size = x.shape[0]

            if padding_mode == "random":
                msg = (
                    "Padding mode 'random': filling inner gap with random bases. "
                    "Set padding_mode='N' or 'genomic' to pad with Ns instead."
                )
                logger.warning(msg)
                lpad = (
                    torch.nn.functional.one_hot(
                        torch.randint(0, NUM_BASES, (batch_size, inner_left), device=device),
                        num_classes=NUM_BASES,
                    )
                    .float()
                    .permute(0, 2, 1)
                )  # (B, 4, inner_left)
                rpad = (
                    torch.nn.functional.one_hot(
                        torch.randint(0, NUM_BASES, (batch_size, inner_right), device=device),
                        num_classes=NUM_BASES,
                    )
                    .float()
                    .permute(0, 2, 1)
                )  # (B, 4, inner_right)
            else:
                msg = (
                    f"Padding mode '{padding_mode}': filling inner gap with Ns. "
                    "Set padding_mode='random' to fill with random bases instead."
                )
                logger.warning(msg)
                n_vec = torch.tensor(ONEHOT_N, dtype=torch.float32, device=device)
                # channels-first: (B, 4, pad_len)
                lpad = n_vec.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, inner_left).clone()
                rpad = n_vec.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, inner_right).clone()

            x = torch.cat([lpad, x, rpad], dim=2)

        # Transpose to channels-last for pad_sequence and forward_onehot
        x = x.permute(0, 2, 1)  # (B, 4, L) -> (B, L, 4)
        x_padded = pad_sequence(x, left_pad, right_pad, mode=padding_mode)
        x_padded.requires_grad_(True)

        # Forward pass via the differentiable one-hot path
        out = self.forward_onehot(x_padded, species=species)  # (B, output_bins, num_tracks)

        # Validate that the actual output matches the declared output_bins.
        actual_output_bins = out.shape[1]
        if actual_output_bins != self.output_bins:
            msg = (
                f"Model returned {actual_output_bins} output bins but output_bins property "
                f"reports {self.output_bins}. This mismatch will produce incorrect bin "
                f"extraction. Fix the model's output_bins configuration."
            )
            logger.error(msg)
            raise ValueError(msg)

        # Extract bins corresponding to the design region.
        # Scalar/GAP models (output_bins=1) already pool the full input into
        # a single bin — no spatial extraction needed, return everything.
        if self.output_bins == 1:
            bin_start = 0
            bin_end = 1
        else:
            design_bins = adjusted_design_length // self.bin_size
            center_bin = self.output_bins // 2
            bin_start = center_bin - (design_bins // 2)
            bin_end = bin_start + design_bins

            if bin_start < 0 or bin_end > self.output_bins:
                msg = (
                    f"Design region ({design_bins} bins, {adjusted_design_length} bp) exceeds "
                    f"model output ({self.output_bins} bins, "
                    f"{self.output_bins * self.bin_size} bp). "
                    f"bin_start={bin_start}, bin_end={bin_end}. "
                    f"The design sequence is too long for this model's output window."
                )
                logger.error(msg)
                raise ValueError(msg)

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
