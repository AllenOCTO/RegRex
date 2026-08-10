"""Differentiable pooling primitives shared by models and readout heads.

Lives under :mod:`regrex.models` (not ``utils``) so that model architectures and the
planned scalar readout head can import it without pulling data/model packages into a
cycle; it depends only on :mod:`torch` and the project logger.
"""

import torch
from torch import nn

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    """Mean of ``x`` over ``dim`` counting only positions where ``mask`` is truthy.

    Computes ``sum(x * mask) / clamp(sum(mask), min=1)`` reduced over ``dim``. Fully
    differentiable w.r.t. ``x`` (and ``mask`` when it is a float tensor requiring grad):
    it uses no host-synchronising ops (no ``.item()`` / ``.cpu()`` / ``.numpy()``), so it
    is safe inside ``forward`` / ``forward_onehot`` and training paths.

    Shape contract: ``mask`` must broadcast to ``x``'s shape. A per-position content mask
    of shape ``(B, L)`` reducing features ``(B, C, L)`` over ``dim=-1`` must first be
    unsqueezed to ``(B, 1, L)`` by the caller so it broadcasts across channels. ``mask`` is
    moved to ``x``'s device and cast to ``x.dtype`` for the multiply, so a boolean content
    mask (``True`` = keep), including one on a different device, works directly.

    Empty-mask behaviour: if every position selected by ``dim`` is masked out, the
    denominator is clamped to 1 and the slice returns ``0`` rather than ``NaN``. A real
    sample always has content, so this only guards degenerate all-fill inputs.

    Args:
        x: Values to average; any shape.
        mask: Broadcasts to ``x``; truthy positions are averaged.
        dim: Dimension to reduce.
        keepdim: If ``True``, keep the reduced dimension as size 1.

    Returns:
        Masked mean with ``dim`` reduced (kept as size 1 when ``keepdim``).
    """
    if not -x.dim() <= dim < x.dim():
        msg = f"dim {dim} out of range for tensor of rank {x.dim()}"
        logger.error(msg)
        raise ValueError(msg)
    mask = mask.to(device=x.device, dtype=x.dtype)
    try:
        mask = torch.broadcast_to(mask, x.shape)
    except RuntimeError as error:
        msg = f"mask shape {tuple(mask.shape)} cannot broadcast to x shape {tuple(x.shape)}"
        logger.error(msg)
        raise ValueError(msg) from error
    numerator = (x * mask).sum(dim=dim, keepdim=keepdim)
    denominator = mask.sum(dim=dim, keepdim=keepdim).clamp(min=1)
    return numerator / denominator


def _apply_bin_mask(x: torch.Tensor, bin_mask: torch.Tensor | None) -> torch.Tensor:
    """Zero out fill bins so they contribute nothing to a subsequent reshape/pool.

    ``x`` is ``(B, input_bins, in_channels)``; ``bin_mask`` is ``(B, input_bins)`` bool
    (``True`` = content). ``None`` leaves ``x`` unchanged.
    """
    if bin_mask is None:
        return x
    return x * bin_mask.unsqueeze(-1).to(device=x.device, dtype=x.dtype)


class PoolingStrategy(nn.Module):
    """Collapse a per-bin representation ``(B, input_bins, in_channels)`` to a fixed
    ``(B, feature_dim)`` vector for :class:`~regrex.models.readout_head.ScalarReadoutHead`.

    Subclasses implement :meth:`feature_dim` — so the readout head can size its MLP before
    any forward — and :meth:`forward`. ``forward`` receives channels-last ``x`` and an
    optional ``bin_mask`` ``(B, input_bins)`` bool (``True`` = real content; ``None`` = all
    content). All strategies are fully differentiable (no host-synchronising ops), so they
    are safe in ``forward`` / ``forward_onehot`` and training paths.

    ``bin_mask`` is a forward-looking hook: the AlphaGenome scalar adapter does **not** yet
    supply one (it always calls the head with ``bin_mask=None``), so today every strategy
    sees the full bin axis as content. Wiring a base-pair content mask down to encoder-bin
    resolution is tracked in issue #260; until then the mask-aware branches are exercised
    only by unit tests that pass a ``bin_mask`` directly.
    """

    def feature_dim(self, in_channels: int) -> int:
        """Return the pooled feature width for a given input channel count."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor, bin_mask: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError


class MeanPool(PoolingStrategy):
    """Masked global mean over the bin axis -> ``(B, in_channels)``.

    Bin-count-agnostic: works for any ``input_bins`` and is the safe choice when the bin
    count varies between samples.
    """

    def feature_dim(self, in_channels: int) -> int:
        return in_channels

    def forward(self, x: torch.Tensor, bin_mask: torch.Tensor | None = None) -> torch.Tensor:
        if bin_mask is None:
            return x.mean(dim=1)  # unmasked: every position counts
        return masked_mean(x, bin_mask.unsqueeze(-1), dim=1)


class FlattenPool(PoolingStrategy):
    """Flatten a fixed ``n_bins`` bin axis -> ``(B, n_bins * in_channels)``.

    Position-preserving and **fixed-length**: ``input_bins`` must equal ``n_bins`` exactly.
    Each output feature is tied to a specific bin position, so a mismatched or varying bin
    count would silently misalign the MLP's position-specific weights — instead of
    cropping or padding, :meth:`forward` raises. Use :class:`CenterCropPool` when you
    deliberately want to keep the central ``n_bins`` of a longer input.

    A ``bin_mask`` is not supported (zeroing individual bins is incoherent with fixed
    position-specific weights); passing one raises. See :class:`PoolingStrategy` on the
    unwired ``bin_mask`` hook (#260).
    """

    def __init__(self, n_bins: int) -> None:
        super().__init__()
        if n_bins < 1:
            msg = f"FlattenPool requires n_bins >= 1, got {n_bins}."
            logger.error(msg)
            raise ValueError(msg)
        self.n_bins = n_bins

    def feature_dim(self, in_channels: int) -> int:
        return in_channels * self.n_bins

    def forward(self, x: torch.Tensor, bin_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, length, channels = x.shape
        if length != self.n_bins:
            msg = (
                f"FlattenPool is fixed-length: input_bins ({length}) must equal n_bins "
                f"({self.n_bins}). Use CenterCropPool to crop a longer input, or fix n_bins."
            )
            logger.error(msg)
            raise ValueError(msg)
        if bin_mask is not None:
            msg = "FlattenPool does not support bin_mask (fixed position-specific weights); pass bin_mask=None."
            logger.error(msg)
            raise ValueError(msg)
        return x.reshape(batch, self.n_bins * channels)


class CenterCropPool(PoolingStrategy):
    """Strict center-crop the bin axis to ``n_bins`` and flatten -> ``(B, n_bins * in_channels)``.

    Unlike :class:`FlattenPool` it never pads: ``input_bins`` must be ``>= n_bins`` (raises
    otherwise). Use when you want to keep exactly the central ``n_bins`` and treat a short
    input as a configuration error rather than silently padding.
    """

    def __init__(self, n_bins: int) -> None:
        super().__init__()
        if n_bins < 1:
            msg = f"CenterCropPool requires n_bins >= 1, got {n_bins}."
            logger.error(msg)
            raise ValueError(msg)
        self.n_bins = n_bins

    def feature_dim(self, in_channels: int) -> int:
        return in_channels * self.n_bins

    def forward(self, x: torch.Tensor, bin_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, length, channels = x.shape
        if length < self.n_bins:
            msg = f"CenterCropPool requires input_bins ({length}) >= n_bins ({self.n_bins})."
            logger.error(msg)
            raise ValueError(msg)
        x = _apply_bin_mask(x, bin_mask)
        start = (length - self.n_bins) // 2
        x = x[:, start : start + self.n_bins, :]
        return x.reshape(batch, self.n_bins * channels)


class AdaptiveAvgPoolFlatten(PoolingStrategy):
    """Adaptive-average-pool the bin axis to a fixed ``output_bins``, then flatten ->
    ``(B, output_bins * in_channels)``.

    Resamples any ``input_bins`` to ``output_bins`` (no crop/pad edge loss), so it tolerates
    a varying bin count while still keeping some positional resolution, and flattens the
    result (hence the ``Flatten`` suffix — it is not a mean).

    Pooling spans the **full** bin axis, so it is only correct when every bin is content.
    A ``bin_mask`` is **not supported** and raises: with padding, adaptive pooling over the
    full axis would shift the pooling windows and denominator (e.g. valid ``[1, 3]`` padded
    to four bins pools to ``1.0`` for ``output_bins=1``, not the valid-span ``2.0``), so
    silently accepting a mask would return biased values. Per-sample *valid-span* pooling
    (resampling only each sample's content bins) is deferred until the ``bin_mask`` hook is
    wired end-to-end (#260); until then the current MPRA path passes ``bin_mask=None``.
    """

    def __init__(self, output_bins: int) -> None:
        super().__init__()
        if output_bins < 1:
            msg = f"AdaptiveAvgPoolFlatten requires output_bins >= 1, got {output_bins}."
            logger.error(msg)
            raise ValueError(msg)
        self.output_bins = output_bins

    def feature_dim(self, in_channels: int) -> int:
        return in_channels * self.output_bins

    def forward(self, x: torch.Tensor, bin_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, _length, channels = x.shape
        if bin_mask is not None:
            msg = (
                "AdaptiveAvgPoolFlatten does not support bin_mask: it pools over the full bin "
                "axis, so a mask would bias the result (valid-span pooling is deferred, #260). "
                "Pass bin_mask=None."
            )
            logger.error(msg)
            raise ValueError(msg)
        # (B, T, C) -> (B, C, T) -> adaptive pool -> (B, C, output_bins) -> (B, output_bins, C)
        pooled = nn.functional.adaptive_avg_pool1d(x.transpose(1, 2), self.output_bins).transpose(1, 2)
        return pooled.reshape(batch, self.output_bins * channels)
