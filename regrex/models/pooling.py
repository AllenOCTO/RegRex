"""Differentiable pooling primitives shared by models and readout heads.

Lives under :mod:`regrex.models` (not ``utils``) so that model architectures and
:class:`~regrex.models.readout_head.ScalarReadoutHead` can import it without pulling data/model packages into a
cycle; it depends only on :mod:`torch` and the project logger.
"""

from typing import Any, ClassVar

import torch
from torch import nn

from regrex.utils.crop_geometry import center_crop_bounds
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
    moved to ``x``'s device, so a boolean content mask (``True`` = keep), including one
    on a different device, works directly. FP16/BF16 values and masks are promoted to
    FP32 for multiplication, sums, counts and division; the result is cast back to the
    feature dtype. This avoids overflowing an intermediate sum when the mean is finite.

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
    reduced_precision = x.dtype in (torch.float16, torch.bfloat16)
    accumulation_dtype = torch.float32 if reduced_precision else x.dtype
    mask = mask.to(device=x.device, dtype=accumulation_dtype)
    try:
        mask = torch.broadcast_to(mask, x.shape)
    except RuntimeError as error:
        msg = f"mask shape {tuple(mask.shape)} cannot broadcast to x shape {tuple(x.shape)}"
        logger.error(msg)
        raise ValueError(msg) from error
    numerator = (x.to(accumulation_dtype) * mask).sum(dim=dim, keepdim=keepdim)
    denominator = mask.sum(dim=dim, keepdim=keepdim).clamp(min=1)
    result = numerator / denominator
    return result.to(x.dtype) if reduced_precision else result


def _apply_bin_mask(x: torch.Tensor, bin_mask: torch.Tensor | None) -> torch.Tensor:
    """Zero out fill bins so they contribute nothing to a subsequent reshape/pool.

    ``x`` is ``(B, input_bins, in_channels)``; ``bin_mask`` is ``(B, input_bins)`` bool
    (``True`` = content). ``None`` leaves ``x`` unchanged.
    """
    if bin_mask is None:
        return x
    return x * bin_mask.unsqueeze(-1).to(device=x.device, dtype=x.dtype)


def _require_positive(owner: type, name: str, value: int | None) -> None:
    if value is None or value < 1:
        msg = f"{owner.__name__} requires {name} >= 1, got {value}."
        logger.error(msg)
        raise ValueError(msg)


class PoolingStrategy(nn.Module):
    """Collapse a per-bin representation ``(B, input_bins, in_channels)`` to a fixed
    ``(B, feature_dim)`` vector for :class:`~regrex.models.readout_head.ScalarReadoutHead`.

    Subclasses implement :meth:`feature_dim` — so the readout head can size its MLP before
    any forward — and :meth:`forward`. ``forward`` receives channels-last ``x`` and an
    optional ``bin_mask`` ``(B, input_bins)`` bool (``True`` = real content; ``None`` = all
    content). All strategies are differentiable with respect to ``x`` and safe in
    ``forward`` / ``forward_onehot`` and training paths.

    A head attached at a backbone cut point extracts biological spans before encoding
    for :class:`AdaptiveAvgPoolFlatten`; its cut-point outputs need no ``bin_mask``.
    Other strategies pool the full frame.

    ``auto_params`` names the constructor parameters that a head config may write as
    ``auto``; the head builder fills them with the cut point's bin count before
    instantiation, so the strategy never sees the string. :meth:`check_bins` is the one
    bin-count rule. It reads constructor parameters, so the head builder can check a
    config before anything is built; :meth:`check_input_bins` applies it in :meth:`forward`.
    """

    auto_params: ClassVar[tuple[str, ...]] = ()

    def feature_dim(self, in_channels: int) -> int:
        """Return the pooled feature width for a given input channel count."""
        raise NotImplementedError

    @classmethod
    def check_params(cls, **params: Any) -> None:
        """Raise ``ValueError`` if ``params`` are invalid constructor parameters.

        Shared by the constructor and config-level checks. The default accepts any.
        """

    @classmethod
    def check_bins(cls, input_bins: int, **params: Any) -> None:  # noqa: ARG003
        """Raise ``ValueError`` if a strategy built with ``params`` cannot pool ``input_bins`` bins.

        ``params`` are the constructor parameters. The default accepts any bin count.
        """

    def check_input_bins(self, input_bins: int) -> None:
        """Raise ``ValueError`` if this strategy cannot pool ``input_bins`` bins (see :meth:`check_bins`)."""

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
    position-specific weights); passing one raises. See :class:`PoolingStrategy` on when a
    ``bin_mask`` is needed.
    """

    auto_params = ("n_bins",)

    @classmethod
    def check_params(cls, **params: Any) -> None:
        _require_positive(cls, "n_bins", params.get("n_bins"))

    def __init__(self, n_bins: int) -> None:
        super().__init__()
        self.check_params(n_bins=n_bins)
        self.n_bins = n_bins

    def feature_dim(self, in_channels: int) -> int:
        return in_channels * self.n_bins

    @classmethod
    def check_bins(cls, input_bins: int, **params: Any) -> None:
        n_bins = params["n_bins"]
        if input_bins != n_bins:
            msg = (
                f"FlattenPool is fixed-length: input_bins ({input_bins}) must equal n_bins "
                f"({n_bins}). Use CenterCropPool to crop a longer input, or fix n_bins."
            )
            logger.error(msg)
            raise ValueError(msg)

    def check_input_bins(self, input_bins: int) -> None:
        self.check_bins(input_bins, n_bins=self.n_bins)

    def forward(self, x: torch.Tensor, bin_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, length, channels = x.shape
        self.check_input_bins(length)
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

    @classmethod
    def check_params(cls, **params: Any) -> None:
        _require_positive(cls, "n_bins", params.get("n_bins"))

    def __init__(self, n_bins: int) -> None:
        super().__init__()
        self.check_params(n_bins=n_bins)
        self.n_bins = n_bins

    def feature_dim(self, in_channels: int) -> int:
        return in_channels * self.n_bins

    @classmethod
    def check_bins(cls, input_bins: int, **params: Any) -> None:
        n_bins = params["n_bins"]
        if input_bins < n_bins:
            msg = f"CenterCropPool requires input_bins ({input_bins}) >= n_bins ({n_bins})."
            logger.error(msg)
            raise ValueError(msg)

    def check_input_bins(self, input_bins: int) -> None:
        self.check_bins(input_bins, n_bins=self.n_bins)

    def forward(self, x: torch.Tensor, bin_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, length, channels = x.shape
        self.check_input_bins(length)
        x = _apply_bin_mask(x, bin_mask)
        start, end = center_crop_bounds(length, self.n_bins)
        x = x.narrow(1, start, end - start)
        return x.reshape(batch, self.n_bins * channels)


class AdaptiveAvgPoolFlatten(PoolingStrategy):
    """Adaptive-average-pool the bin axis to a fixed ``output_bins``, then flatten ->
    ``(B, output_bins * in_channels)``.

    Resamples any ``input_bins`` to ``output_bins`` (no crop/pad edge loss), so it tolerates
    a varying bin count while still keeping some positional resolution, and flattens the
    result (hence the ``Flatten`` suffix — it is not a mean).

    With a ``bin_mask``, each row must contain one non-empty contiguous valid span
    (``True`` = content). Each sample is pooled over that span only, then the fixed-width
    results are stacked. Padding of otherwise identical bin representations cannot change
    the pooled result, but this cannot undo alignment or boundary effects from an encoder
    that has already processed padded sequences. Partial edge bins retained by the caller
    are part of the span. ``None`` preserves the original behavior and pools every input bin.
    """

    @classmethod
    def check_params(cls, **params: Any) -> None:
        _require_positive(cls, "output_bins", params.get("output_bins"))

    def __init__(self, output_bins: int) -> None:
        super().__init__()
        self.check_params(output_bins=output_bins)
        self.output_bins = output_bins

    def feature_dim(self, in_channels: int) -> int:
        return in_channels * self.output_bins

    def forward(self, x: torch.Tensor, bin_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, _length, channels = x.shape
        if bin_mask is None:
            pooled = nn.functional.adaptive_avg_pool1d(x.transpose(1, 2), self.output_bins).transpose(1, 2)
            return pooled.reshape(batch, self.output_bins * channels)

        if bin_mask.shape != (batch, _length):
            msg = f"bin_mask shape {tuple(bin_mask.shape)} must be (B, input_bins) = {(batch, _length)}."
            logger.error(msg)
            raise ValueError(msg)
        if bin_mask.dtype != torch.bool:
            msg = f"bin_mask must have dtype bool, got {bin_mask.dtype}."
            logger.error(msg)
            raise ValueError(msg)
        bin_mask = bin_mask.to(device=x.device)
        has_content = bin_mask.any(dim=1)
        # A True after a False that followed content identifies a disjoint span.
        seen_content = bin_mask.cumsum(dim=1) > 0
        seen_gap_after_content = ((~bin_mask) & seen_content).cumsum(dim=1) > 0
        disjoint = (bin_mask & seen_gap_after_content).any(dim=1)
        if not bool(has_content.all()):
            msg = "bin_mask must contain a non-empty valid span for every sample."
            logger.error(msg)
            raise ValueError(msg)
        if bool(disjoint.any()):
            msg = "bin_mask must contain one contiguous valid span per sample."
            logger.error(msg)
            raise ValueError(msg)

        pooled_rows = []
        for sample, sample_mask in zip(x, bin_mask, strict=True):
            valid = sample[sample_mask].transpose(0, 1).unsqueeze(0)  # (1, C, valid_bins)
            row = nn.functional.adaptive_avg_pool1d(valid, self.output_bins).transpose(1, 2)
            pooled_rows.append(row)
        pooled = torch.cat(pooled_rows, dim=0)  # (B, output_bins, C)
        return pooled.reshape(batch, self.output_bins * channels)
