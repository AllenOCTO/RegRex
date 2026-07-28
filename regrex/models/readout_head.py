"""Model-agnostic scalar readout head.

Collapses a per-bin representation ``(B, input_bins, in_channels)`` to one scalar per
track per construct — the readout for MPRA activity and classifier finetuning. It is
built and tested in isolation here; attaching it to an extracted backbone (and the
bp/encoder-resolution mask reduction that feeds ``bin_mask``) is deferred to the model
surgery work (issue #260).

Lives under :mod:`regrex.models` next to :mod:`regrex.models.pooling`, whose
:func:`~regrex.models.pooling.masked_mean` it reuses so masked positions never
contribute to the pooled representation.
"""

import torch
from torch import nn

from regrex.models.pooling import masked_mean
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

_ACTIVATIONS: dict[str, type[nn.Module]] = {"relu": nn.ReLU, "gelu": nn.GELU}
_POOLING_MODES = ("mean", "flatten")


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


class ScalarReadoutHead(nn.Module):
    """Collapse a per-bin representation to one scalar per track per construct.

    Shape contract (B=batch, input_bins=input bin/position axis, in_channels=input
    channels, C=num_tracks):

    - Input ``x``: ``(B, input_bins, in_channels)``, channels-last, matching the repo's
      ``(B, output_bins, C)`` output convention. A channels-first producer
      ``(B, in_channels, input_bins)`` must be transposed by the caller (issue #260).
    - Optional ``bin_mask``: ``(B, input_bins)`` bool, ``True`` = real content. ``None``
      means every position counts (unmasked), identical to no masking. The head does not
      derive the mask from a bp-resolution ``content_mask`` — that reduction depends on
      the backbone downsampling factor and belongs to the #260 wiring.
    - Output: ``(B, 1, C)`` — one bin, ``C = num_tracks``. Reuses the
      classification/regression loss + metric contracts on ``(B, 1, C)`` targets.

    Pooling modes:

    - ``"mean"``: masked mean over the bin axis via
      :func:`~regrex.models.pooling.masked_mean`, yielding ``(B, in_channels)``. No
      hardcoded bin count — works for any ``input_bins``.
    - ``"flatten"``: position-preserving. Zeroes fill bins via the mask, center-crops or
      pads ``input_bins`` to ``n_bins``, and reshapes to ``(B, n_bins * in_channels)``.
      Requires ``n_bins``.

    Flatten assumes a fixed ``input_bins`` across train and inference: the center-crop
    offset is ``(input_bins - n_bins) // 2``, so if ``input_bins`` varies the same
    absolute bin lands in a different flattened slot and the MLP's position-specific
    weights misalign, silently degrading predictions. Keep ``input_bins`` constant for a
    flatten head (use ``"mean"`` for a variable bin count). When ``input_bins > n_bins``
    the crop discards edge bins and logs a warning, since off-center content is then
    dropped and this usually signals an ``n_bins`` misconfiguration.

    ``"attention"`` pooling is a planned future mode; the ``pooling`` seam is where it
    would be added.

    Fully differentiable: no host-synchronising ops, so it is safe in ``forward`` /
    ``forward_onehot`` and training paths.

    Args:
        in_channels: Input channel count (backbone per-bin embedding width).
        num_tracks: Output track count ``C``.
        pooling: ``"mean"`` or ``"flatten"``.
        n_bins: Fixed bin count for ``"flatten"`` (crop/pad target); required for
            ``"flatten"``, ignored for ``"mean"``.
        hidden_sizes: MLP hidden-layer widths; empty/``None`` means a single linear layer.
        dropout: Dropout probability after each hidden layer.
        activation: Hidden-layer activation, ``"relu"`` or ``"gelu"``.
    """

    def __init__(
        self,
        in_channels: int,
        num_tracks: int,
        pooling: str = "mean",
        n_bins: int | None = None,
        hidden_sizes: list[int] | None = None,
        dropout: float = 0.0,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if pooling not in _POOLING_MODES:
            msg = f"pooling must be one of {list(_POOLING_MODES)}, got {pooling!r}."
            logger.error(msg)
            raise ValueError(msg)
        if pooling == "flatten" and (n_bins is None or n_bins < 1):
            msg = f"pooling='flatten' requires a positive n_bins, got {n_bins!r}."
            logger.error(msg)
            raise ValueError(msg)

        self.in_channels = in_channels
        self.num_tracks = num_tracks
        self.pooling = pooling
        self.n_bins = n_bins
        self._crop_warned = False  # flatten crop warning fires once per instance

        feature_dim = in_channels if pooling == "mean" else in_channels * n_bins
        self.head = _build_head(feature_dim, hidden_sizes or [], dropout, activation, num_tracks)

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

        if self.pooling == "mean":
            features = self._pool_mean(x, bin_mask, batch)  # (B, in_channels)
        else:
            features = self._pool_flatten(x, bin_mask, batch, channels)  # (B, n_bins * in_channels)

        out = self.head(features)  # (B, C)
        assert out.shape == (batch, self.num_tracks), (batch, self.num_tracks, out.shape)
        return out.unsqueeze(1)  # (B, 1, C)

    def _pool_mean(self, x: torch.Tensor, bin_mask: torch.Tensor | None, batch: int) -> torch.Tensor:
        """Mean over the bin axis; ``None`` mask counts every position. Returns ``(B, in_channels)``.

        The unmasked path is a plain ``x.mean(dim=1)`` (identical to a masked mean with an
        all-ones mask, but without the extra allocation/multiply); a real mask goes through
        :func:`~regrex.models.pooling.masked_mean` so fill positions are excluded.
        """
        if bin_mask is None:
            pooled = x.mean(dim=1)  # unmasked: every position counts
        else:
            # (B, input_bins) -> (B, input_bins, 1) so masked_mean broadcasts across channels.
            pooled = masked_mean(x, bin_mask.unsqueeze(-1), dim=1)  # (B, in_channels)
        assert pooled.shape == (batch, self.in_channels), (batch, self.in_channels, pooled.shape)
        return pooled

    def _pool_flatten(self, x: torch.Tensor, bin_mask: torch.Tensor | None, batch: int, channels: int) -> torch.Tensor:
        """Zero fill bins, center-crop/pad ``input_bins`` to ``n_bins``, flatten. Returns ``(B, n_bins * in_channels)``.

        Zeroing before the reshape (rather than dropping positions) keeps the flattened
        layout aligned across samples so masked positions contribute nothing.
        """
        n_bins = self.n_bins
        assert n_bins is not None  # guaranteed by __init__ for flatten mode
        if bin_mask is not None:
            x = x * bin_mask.unsqueeze(-1).to(device=x.device, dtype=x.dtype)  # zero fill bins before reshape
        length = x.size(1)
        if length > n_bins:
            if not self._crop_warned:  # warn once per instance to avoid flooding logs each forward
                logger.warning(
                    "flatten pooling center-crops input_bins=%d to n_bins=%d, discarding %d edge bin(s); "
                    "off-center content is lost. This usually signals an n_bins misconfiguration.",
                    length,
                    n_bins,
                    length - n_bins,
                )
                self._crop_warned = True
            start = (length - n_bins) // 2
            x = x[:, start : start + n_bins, :]
        elif length < n_bins:
            left = (n_bins - length) // 2
            right = n_bins - length - left
            x = nn.functional.pad(x, (0, 0, left, right))  # pad the bin axis (dim=1)
        flat = x.reshape(batch, n_bins * channels)
        assert flat.shape == (batch, n_bins * self.in_channels), (batch, n_bins, self.in_channels, flat.shape)
        return flat
