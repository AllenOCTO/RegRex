"""
Base model interface for all sequence-to-function models.

All models in regrex must implement this protocol to ensure
compatibility with training, inference, generation, and finetuning pipelines.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.data.target_view import TargetView
    from regrex.utils.fill_strategies import FillConfig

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
    Predictions of shape ``(B, output_bins, C)``.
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
        Predictions of shape ``(B, output_bins, C)``.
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
        Model predictions: ``(B, output_bins, C)``.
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
    def trained_target_views(self) -> "dict[str, TargetView] | None":
        """Per-species target views this model was trained on, when recorded.

        This is the single carrier of trained-view identity after a model is loaded:
        checkpoint loaders populate it via :meth:`set_trained_target_views` when the
        checkpoint records the metadata, and it stays ``None`` for legacy checkpoints and
        for externally published weights whose training targets are unknown. ``None``
        means *unknown*, never *compatible*: compatibility checks downgrade to warnings.
        """
        return getattr(self, "_trained_target_views", None)

    def set_trained_target_views(self, views: "dict[str, TargetView] | None") -> None:
        """Record the per-species target views this model was trained on.

        Args:
            views: Resolved views keyed by species, or ``None`` to mark them unknown.
        """
        # Plain attribute, not a buffer/parameter: views are metadata, not model state.
        object.__setattr__(self, "_trained_target_views", dict(views) if views else None)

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
    def min_input_length(self) -> int:
        """Architectural minimum context in base pairs.

        The smallest input window the architecture can process. Used by
        :meth:`predict_on_design` to fail loudly when a model is configured with a
        window below its floor. The default (one output bin) imposes no floor beyond
        producing at least one bin; models with a hard architectural minimum (e.g.
        AlphaGenome's pair-bias grid) override this.
        """
        return self.bin_size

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
        fill: "FillConfig | None" = None,
        return_content_mask: bool = False,
        fill_template: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Run inference on a short design sequence with a configurable fill strategy.

        Takes a one-hot encoded sequence shorter than the model's ``input_length``,
        fills the flanks out to the required length using a selectable, reproducible
        strategy (see :mod:`regrex.utils.fill_strategies`), runs the forward pass via
        :meth:`forward_onehot` (preserving gradient flow through the insert), extracts
        the output bins for the design region, and optionally reduces across bins and
        selects specific tracks.

        This is the primary interface for generation (Ledidi oracle) and for inference
        on regions shorter than the model's full input window.

        Parameters
        ----------
        x
            One-hot encoded sequence, channels-first: ``(B, 4, design_length)``.
            This is the format Ledidi works with during optimization.
        padding_mode
            Shorthand fill-strategy name (``'random'``, ``'N'``, ``'genomic'``, ...).
            Ignored when ``fill`` is provided; passing both a non-default
            ``padding_mode`` and ``fill`` raises.
        reduce
            How to reduce across output bins: ``'mean'``, ``'sum'``, ``'max'``, or
            ``None`` to keep all bins.
        target_tracks
            Indices of tracks to return.  ``None`` returns all tracks.
        species
            For multi-species models, which species head to use.  Ignored by
            single-species models.
        fill
            :class:`~regrex.utils.fill_strategies.FillConfig` selecting the fill
            strategy, insert placement, seed, per-strategy kwargs, and
            ``include_fill_in_signal``.  ``None`` builds ``FillConfig(strategy=padding_mode)``
            for backward compatibility.
        return_content_mask
            If ``True``, also return the bp-resolution ``content_mask`` ``(B, input_length)``
            (``True`` = insert, ``False`` = fill).
        fill_template
            Optional fixed context ``(1|B, input_length, 4)`` materialized by a
            generation oracle. The current insert replaces its insert positions.

        Returns
        -------
        The prediction tensor (``(B, n_tracks)`` if ``reduce`` is set, else
        ``(B, design_bins, n_tracks)``), or ``(prediction, content_mask)`` when
        ``return_content_mask=True``.

        Notes
        -----
        ``include_fill_in_signal`` (on ``fill``) controls whether the extracted output
        includes fill positions:

        - binned models (``output_bins > 1``): ``None``/``False`` extract the insert
          bins only (historical behaviour); ``True`` returns all output bins.
        - scalar/GAP models (``output_bins == 1``): the single bin already pools the
          whole window, so fill cannot be separated — ``None``/``True`` return it, and
          explicit ``False`` raises (excluding fill requires masked pooling, out of scope).

        Non-``center`` placement is only defined when the output spans the full input
        (``output_bins * bin_size == input_length``) for binned models; otherwise it raises.
        """
        from regrex.utils.fill_strategies import (
            FillConfig,
            compute_placement_geometry,
            fill_design_to_length,
        )

        # Resolve fill configuration (backward compatible with padding_mode).
        if fill is None:
            fill = FillConfig(strategy=padding_mode)
        elif padding_mode != "random":
            msg = (
                f"Pass either `padding_mode` or `fill`, not both: got padding_mode={padding_mode!r} "
                f"together with an explicit fill config. Set the strategy on `fill` instead."
            )
            logger.error(msg)
            raise ValueError(msg)

        # Architectural minimum-context floor — fail loudly with expected vs actual.
        if self.input_length < self.min_input_length:
            msg = (
                f"{self.__class__.__name__} window input_length={self.input_length} bp is below the "
                f"architectural minimum context min_input_length={self.min_input_length} bp. "
                f"Configure a larger input_length."
            )
            logger.error(msg)
            raise ValueError(msg)

        design = x.permute(0, 2, 1)  # (B, 4, design_length) -> (B, design_length, 4)
        design_length = design.shape[1]
        geometry = compute_placement_geometry(design_length, self.input_length, self.bin_size, fill.placement)

        x_padded, content_mask = fill_design_to_length(
            design, self.input_length, self.bin_size, fill, fill_template=fill_template
        )
        x_padded.requires_grad_(True)

        # Forward pass via the differentiable one-hot path
        out = self.forward_onehot(x_padded, species=species)  # (B, output_bins, C)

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

        include_fill = fill.include_fill_in_signal
        if self.output_bins == 1:
            # Scalar/GAP: the single bin pools the whole window; fill cannot be separated.
            if include_fill is False:
                msg = (
                    "include_fill_in_signal=False is not achievable for a scalar/GAP model "
                    f"(output_bins=1): its single bin pools the entire {self.input_length} bp window "
                    "including fill. Excluding fill requires masked pooling (separate PR). Use "
                    "include_fill_in_signal=True/None or a binned model."
                )
                logger.error(msg)
                raise ValueError(msg)
            bin_start, bin_end = 0, 1
        elif include_fill is True:
            bin_start, bin_end = 0, self.output_bins
        else:
            design_bins = geometry.design_bins
            bin_start, bin_end = geometry.output_bin_slice(self.output_bins, fill.placement)

            if bin_start < 0 or bin_end > self.output_bins:
                msg = (
                    f"Design region ({design_bins} bins, {geometry.adjusted_design_length} bp) exceeds "
                    f"model output ({self.output_bins} bins, {self.output_bins * self.bin_size} bp). "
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
            pass
        elif reduce == "mean":
            y = y.mean(dim=1)
        elif reduce == "sum":
            y = y.sum(dim=1)
        elif reduce == "max":
            y = y.max(dim=1).values
        else:
            raise ValueError(f"Unknown reduce mode: {reduce}")

        if return_content_mask:
            return y, content_mask
        return y
