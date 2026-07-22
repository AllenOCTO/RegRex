"""Differentiable pooling primitives shared by models and readout heads.

Lives under :mod:`regrex.models` (not ``utils``) so that model architectures and the
planned scalar readout head can import it without pulling data/model packages into a
cycle; it depends only on :mod:`torch` and the project logger.
"""

import torch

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
