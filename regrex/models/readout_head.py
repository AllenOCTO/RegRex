"""Model-agnostic scalar readout head.

Collapses a per-bin representation ``(B, input_bins, in_channels)`` to one scalar per
track per construct — the readout for MPRA activity and classifier finetuning. The
shared head builder (:mod:`regrex.models.head_builder`) attaches it at a backbone cut
point and passes no ``bin_mask``; see :class:`~regrex.models.pooling.PoolingStrategy` for
how cut-point heads handle padding.

Lives under :mod:`regrex.models` next to :mod:`regrex.models.pooling`, whose
:func:`~regrex.models.pooling.masked_mean` it reuses so masked positions never
contribute to the pooled representation.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import hydra.utils
import torch
from torch import nn

from regrex.models.base import BaseModel, CutPoint, ModelConstraints
from regrex.models.pooling import PoolingStrategy
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

_ACTIVATIONS: dict[str, type[nn.Module]] = {"relu": nn.ReLU, "gelu": nn.GELU}


def _build_head(in_dim: int, hidden_sizes: list[int], dropout: float, activation: str, num_tracks: int) -> nn.Module:
    """Build the MLP head: ``[Linear -> Dropout -> act]* -> Linear(num_tracks)``.

    Empty ``hidden_sizes`` yields a single linear layer. Ported from the AlphaGenome
    MPRA finetuning head (PR #282).

    Args:
        in_dim: Width of the pooled/flattened feature vector.
        hidden_sizes: Hidden-layer widths; empty means a single linear layer.
        dropout: Dropout probability applied after each hidden layer.
        activation: Hidden-layer activation, one of ``"relu"`` / ``"gelu"``.
        num_tracks: Output width (``C``).

    Returns:
        An :class:`nn.Module` mapping ``(B, in_dim) -> (B, num_tracks)``.
    """
    if activation not in _ACTIVATIONS:
        msg = f"activation must be one of {list(_ACTIVATIONS)}, got {activation!r}."
        logger.error(msg)
        raise ValueError(msg)
    if not hidden_sizes:
        return nn.Linear(in_dim, num_tracks)  # single linear layer
    layers: list[nn.Module] = []
    prev = in_dim
    for hidden in hidden_sizes:
        layers += [nn.Linear(prev, hidden), nn.Dropout(dropout), _ACTIVATIONS[activation]()]
        prev = hidden
    layers.append(nn.Linear(prev, num_tracks))
    return nn.Sequential(*layers)


@dataclass(frozen=True)
class PooledReadoutConstraints(ModelConstraints):
    """Readout rules at a cut point: the pooling must accept the cut point's bin count.

    ``violations`` adds the pooling's :meth:`~regrex.models.pooling.PoolingStrategy.check_bins`
    result for ``cut.input_bins(input_length)`` to the generic rules. The pooling is given
    as its class and constructor parameters, so nothing is built to check it.
    """

    pooling: type[PoolingStrategy] | None = None
    pooling_params: Mapping[str, Any] = field(default_factory=dict)
    cut: CutPoint | None = None

    def violations(self, *, input_length: int, bin_size: int, output_bins: int | None) -> list[str]:
        problems = super().violations(input_length=input_length, bin_size=bin_size, output_bins=output_bins)
        if self.pooling is not None and self.cut is not None and input_length >= 1:
            try:
                self.pooling.check_params(**self.pooling_params)
                self.pooling.check_bins(self.cut.input_bins(input_length), **self.pooling_params)
            except ValueError as error:
                problems.append(str(error))
        return problems


class ScalarReadoutHead(nn.Module):
    """Collapse a per-bin representation to one scalar per track per construct.

    Shape contract (B=batch, input_bins=input bin/position axis, in_channels=input
    channels, C=num_tracks):

    - Input ``x``: ``(B, input_bins, in_channels)``, channels-last, matching the repo's
      ``(B, output_bins, C)`` output convention. A channels-first producer
      ``(B, in_channels, input_bins)`` must be transposed by the caller.
    - Optional ``bin_mask``: ``(B, input_bins)`` bool, ``True`` = real content. ``None``
      means every position counts (unmasked), identical to no masking. The head accepts
      an already reduced mask; backbone-specific callers are responsible for mapping a
      bp-resolution ``content_mask`` to encoder positions.
    - Output: ``(B, 1, C)`` — one bin, ``C = num_tracks``. Reuses the
      classification/regression loss + metric contracts on ``(B, 1, C)`` targets.

    Pooling is a pluggable :class:`~regrex.models.pooling.PoolingStrategy` object
    (:class:`~regrex.models.pooling.MeanPool`,
    :class:`~regrex.models.pooling.FlattenPool`,
    :class:`~regrex.models.pooling.CenterCropPool`,
    :class:`~regrex.models.pooling.AdaptiveAvgPoolFlatten`, …). It maps
    ``(B, input_bins, in_channels)`` -> ``(B, feature_dim)`` and reports ``feature_dim`` so
    the MLP head is sized before any forward. New pooling behaviours plug in by adding a
    strategy, not by editing this head.

    Fully differentiable: no host-synchronising ops, so it is safe in ``forward`` /
    ``forward_onehot`` and training paths.

    Args:
        in_channels: Input channel count (backbone per-bin embedding width).
        num_tracks: Output track count ``C``.
        pooling: A :class:`~regrex.models.pooling.PoolingStrategy` that collapses the bin
            axis (e.g. ``MeanPool()``, ``FlattenPool(n_bins=2)``, ``AdaptiveAvgPoolFlatten(4)``).
        hidden_sizes: MLP hidden-layer widths; empty/``None`` means a single linear layer.
        dropout: Dropout probability after each hidden layer.
        activation: Hidden-layer activation, ``"relu"`` or ``"gelu"``.

    As a finetuning head it attaches at any backbone cut point (``attach`` in the head
    config); the builder fills ``in_channels`` from the cut point and ``num_tracks`` from
    the data.
    """

    @classmethod
    def accepted_backbones(cls) -> tuple[type[BaseModel], ...] | None:
        """``None``: any backbone that declares the requested cut point."""
        return None

    @classmethod
    def constraints_for(cls, head_params: Mapping[str, Any], cut: CutPoint | None) -> ModelConstraints:
        """Scalar output whose pooling must accept the cut point's bin count.

        Args:
            head_params: Head parameters from the config; ``pooling`` is a ``_target_``
                mapping (or ``None``) and is not instantiated.
            cut: The cut point the head attaches at.
        """
        pooling = head_params.get("pooling")
        if not isinstance(pooling, Mapping):
            return PooledReadoutConstraints("scalar", cut=cut)
        target = pooling.get("_target_")
        if not isinstance(target, str):
            msg = (
                "ScalarReadoutHead pooling has no '_target_' naming its class "
                "(e.g. _target_: regrex.models.pooling.FlattenPool)."
            )
            logger.error(msg)
            raise ValueError(msg)
        pooling_cls = hydra.utils.get_class(target)
        if not issubclass(pooling_cls, PoolingStrategy):
            msg = f"ScalarReadoutHead pooling {pooling['_target_']} is not a PoolingStrategy."
            logger.error(msg)
            raise ValueError(msg)
        params = {key: value for key, value in pooling.items() if not key.startswith("_")}
        return PooledReadoutConstraints("scalar", pooling=pooling_cls, pooling_params=params, cut=cut)

    def __init__(
        self,
        in_channels: int,
        num_tracks: int,
        pooling: PoolingStrategy,
        hidden_sizes: list[int] | None = None,
        dropout: float = 0.0,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if not isinstance(pooling, PoolingStrategy):
            msg = f"pooling must be a PoolingStrategy, got {type(pooling).__name__}."
            logger.error(msg)
            raise ValueError(msg)

        self.in_channels = in_channels
        self.num_tracks = num_tracks
        self.pooling = pooling
        self.head = _build_head(pooling.feature_dim(in_channels), hidden_sizes or [], dropout, activation, num_tracks)

    def forward(self, x: torch.Tensor, bin_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Collapse ``(B, input_bins, in_channels)`` to ``(B, 1, C)``.

        Args:
            x: Representation ``(B, input_bins, in_channels)``, channels-last.
            bin_mask: Optional ``(B, input_bins)`` bool mask, ``True`` = real content;
                ``None`` counts every position.

        Returns:
            Predictions of shape ``(B, 1, num_tracks)``.
        """
        if x.dim() != 3:
            msg = f"x must be rank 3 (B, input_bins, in_channels), got shape {tuple(x.shape)}."
            logger.error(msg)
            raise ValueError(msg)
        batch, length, channels = x.shape
        if channels != self.in_channels:
            msg = f"x channel dim {channels} != in_channels {self.in_channels}."
            logger.error(msg)
            raise ValueError(msg)
        if bin_mask is not None and bin_mask.shape != (batch, length):
            msg = f"bin_mask shape {tuple(bin_mask.shape)} must be (B, input_bins) = {(batch, length)}."
            logger.error(msg)
            raise ValueError(msg)

        features = self.pooling(x, bin_mask)  # (B, feature_dim)
        out = self.head(features)  # (B, C)
        assert out.shape == (batch, self.num_tracks), (batch, self.num_tracks, out.shape)
        return out.unsqueeze(1)  # (B, 1, C)
