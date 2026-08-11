"""Per-track target-space transforms and their inverses.

Sequence-to-function models are not all trained against raw binned coverage. Borzoi
compresses its targets with a "squashed scale" before writing them to disk, so a Borzoi
head predicts in that compressed space, and its loss expects targets there too. Anything
that builds targets for such a model must apply the same compression; anything that reports
predictions in units a biologist reads must undo it.

This module holds those transforms behind :class:`TargetTransform` (``forward`` maps raw
coverage into model space, ``inverse`` maps back). Only Borzoi's squashed scale is
implemented here. AlphaGenome uses a different parameterization that ``alphagenome-pytorch``
already implements in ``heads.predictions_scaling`` / ``heads.targets_scaling`` -- an adapter
should delegate to those rather than reimplement them.

Borzoi's transform is applied at data-writing time (baskerville
``scripts/hound_data_read.py``), not in the loss, so the published TFRecords -- and the zarrs
:mod:`regrex.data.tfr_to_zarr` derives from them -- already hold squashed targets. Targets we
bin ourselves from bigWigs do not, and must be squashed before they can train or fine-tune a
Borzoi head.

The parameters vary per track and must never be hard-coded: across the 7611 published human
tracks, ``(sum_stat, clip_soft, scale, clip)`` takes at least six distinct combinations, and
``borzoi-pytorch``'s ``undo_squashed_scale`` defaults match only the smallest of them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple, Protocol, runtime_checkable

import numpy as np
import pandas as pd
import torch

from regrex.utils.logger import setup_logger

__all__ = [
    "BorzoiSquashedScale",
    "SoftClipParams",
    "TargetTransform",
]

logger = setup_logger(__name__)

#: Power applied to ``sum_sqrt`` tracks before soft-clipping. Other summary statistics
#: (``sum``, ``mean``) are passed through unchanged, which is a power of exactly 1.
SUM_SQRT_POWER = 0.75
NO_POWER = 1.0

#: ``targets.txt`` column holding the per-track summary statistic, and the value that
#: selects :data:`SUM_SQRT_POWER`.
SUM_STAT_COLUMN = "sum_stat"
SUM_SQRT = "sum_sqrt"

#: Prefix under which :mod:`regrex.data.tfr_to_zarr` stores the per-track parameters on the
#: zarr ``target`` array attrs.
ZARR_ATTR_PREFIX = "track_"

#: Minimum precision for the inverse. Un-squashing amplifies: a value at the stored ceiling
#: maps to ~8e6 for the ``sum_sqrt`` groups, and bfloat16 carries ~3 significant digits, so
#: inverting in a reduced-precision dtype would quantize the result in steps of thousands.
INVERSE_DTYPE = torch.float32


@runtime_checkable
class TargetTransform(Protocol):
    """A reversible map between raw coverage space and a model's target space.

    ``forward`` prepares raw binned coverage for training; ``inverse`` returns predictions
    (or stored targets) to coverage units. Implementations operate on ``(B, output_bins, C)``
    and are not required to be exactly invertible -- see :class:`BorzoiSquashedScale`.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map raw coverage ``(B, output_bins, C)`` into model target space."""
        ...

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Map model-space values ``(B, output_bins, C)`` back to raw coverage."""
        ...


def _require_column(df: pd.DataFrame, column: str, source: str) -> None:
    """Raise if ``column`` is missing, naming what was found instead."""
    if column not in df.columns:
        msg = f"{source} has no '{column}' column; found {sorted(df.columns)}"
        logger.error(msg)
        raise KeyError(msg)


def _power_from_sum_stat(sum_stat: Sequence[str]) -> torch.Tensor:
    """Map per-track ``sum_stat`` labels to the power applied before soft-clipping.

    Only ``sum_sqrt`` tracks take the 0.75 power; ``sum`` and ``mean`` tracks skip it.
    """
    return torch.tensor(
        [SUM_SQRT_POWER if str(s) == SUM_SQRT else NO_POWER for s in sum_stat],
        dtype=torch.float64,
    )


@dataclass(frozen=True)
class SoftClipParams:
    """Per-track Borzoi squashed-scale parameters, aligned to the ``C`` (track) axis.

    ``sum_stat`` is resolved to a numeric ``power`` at construction so the transform itself
    is branch-free tensor math (``x ** 1.0`` is a no-op for ``sum``/``mean`` tracks).

    Attributes:
        clip: Hard-clip ceiling per track, ``(C,)``, applied before ``scale``.
        clip_soft: Soft-clip threshold per track, ``(C,)``.
        scale: Multiplicative scale per track, ``(C,)``, applied last in the forward.
        power: Pre-clip power per track, ``(C,)``; 0.75 for ``sum_sqrt``, else 1.0.
        track_names: Track identifiers in axis order, used by :meth:`select`.
    """

    clip: torch.Tensor
    clip_soft: torch.Tensor
    scale: torch.Tensor
    power: torch.Tensor
    track_names: tuple[str, ...]

    def __post_init__(self) -> None:
        lengths = {
            "clip": self.clip.shape,
            "clip_soft": self.clip_soft.shape,
            "scale": self.scale.shape,
            "power": self.power.shape,
        }
        expected = (len(self.track_names),)
        bad = {name: tuple(shape) for name, shape in lengths.items() if tuple(shape) != expected}
        if bad:
            msg = f"SoftClipParams fields must all be {expected} to match track_names, got {bad}"
            logger.error(msg)
            raise ValueError(msg)
        if len(set(self.track_names)) != len(self.track_names):
            msg = "SoftClipParams.track_names must be unique; select() resolves names positionally"
            logger.error(msg)
            raise ValueError(msg)

    @property
    def num_tracks(self) -> int:
        """Number of tracks ``C`` these parameters describe."""
        return len(self.track_names)

    @classmethod
    def from_targets_df(cls, targets: pd.DataFrame, name_column: str = "identifier") -> SoftClipParams:
        """Build from a ``targets.txt`` table (baskerville format).

        Args:
            targets: Parsed ``targets.txt`` with ``clip``, ``clip_soft``, ``scale``,
                ``sum_stat`` and ``name_column`` columns.
            name_column: Column holding track identifiers.

        Returns:
            Parameters in row order.
        """
        source = "targets table"
        for column in ("clip", "clip_soft", "scale", SUM_STAT_COLUMN, name_column):
            _require_column(targets, column, source)
        return cls(
            clip=torch.tensor(targets["clip"].to_numpy(), dtype=torch.float64),
            clip_soft=torch.tensor(targets["clip_soft"].to_numpy(), dtype=torch.float64),
            scale=torch.tensor(targets["scale"].to_numpy(), dtype=torch.float64),
            power=_power_from_sum_stat(targets[SUM_STAT_COLUMN].tolist()),
            track_names=tuple(targets[name_column].astype(str)),
        )

    @classmethod
    def from_zarr_attrs(cls, attrs: Mapping[str, object]) -> SoftClipParams:
        """Build from the ``target`` array attrs written by :mod:`regrex.data.tfr_to_zarr`.

        Args:
            attrs: Mapping holding ``track_clip``, ``track_clip_soft``, ``track_scale``,
                ``track_sum_stat`` and ``celltype_names``.

        Returns:
            Parameters in stored track order.

        Raises:
            KeyError: If any required attr is absent -- a zarr built without the transform
                parameters cannot be un-squashed, and guessing defaults would silently
                mis-scale most tracks.
        """
        required = [f"{ZARR_ATTR_PREFIX}{col}" for col in ("clip", "clip_soft", "scale", SUM_STAT_COLUMN)]
        missing = [key for key in (*required, "celltype_names") if key not in attrs]
        if missing:
            msg = (
                f"zarr target attrs are missing {missing}; this store was not written with "
                "per-track soft-clip parameters, so the squashed-scale transform cannot be "
                "reproduced from it"
            )
            logger.error(msg)
            raise KeyError(msg)
        as_frame = pd.DataFrame(
            {
                "clip": list(attrs[f"{ZARR_ATTR_PREFIX}clip"]),  # type: ignore[call-overload]
                "clip_soft": list(attrs[f"{ZARR_ATTR_PREFIX}clip_soft"]),  # type: ignore[call-overload]
                "scale": list(attrs[f"{ZARR_ATTR_PREFIX}scale"]),  # type: ignore[call-overload]
                SUM_STAT_COLUMN: list(attrs[f"{ZARR_ATTR_PREFIX}{SUM_STAT_COLUMN}"]),  # type: ignore[call-overload]
                "identifier": list(attrs["celltype_names"]),  # type: ignore[call-overload]
            }
        )
        return cls.from_targets_df(as_frame)

    def select(self, tracks: Sequence[str] | Sequence[int]) -> SoftClipParams:
        """Subset/reorder to ``tracks``, given as names or positional indices.

        Any track subsetting downstream (per-species heads, cell-type unions) must carry the
        parameters along, or the transform applies one assay's ``clip_soft`` to another's.

        Args:
            tracks: Track names or indices, in the desired output order.

        Returns:
            Parameters restricted to ``tracks``, in the given order.
        """
        if len(tracks) == 0:
            msg = "select() requires at least one track"
            logger.error(msg)
            raise ValueError(msg)
        if all(isinstance(t, str) for t in tracks):
            positions = {name: i for i, name in enumerate(self.track_names)}
            unknown = [t for t in tracks if t not in positions]
            if unknown:
                msg = f"unknown track names {unknown[:5]}{'...' if len(unknown) > 5 else ''}"
                logger.error(msg)
                raise KeyError(msg)
            index = torch.tensor([positions[str(t)] for t in tracks], dtype=torch.long)
        elif all(isinstance(t, (int, np.integer)) for t in tracks):
            out_of_range = [int(t) for t in tracks if not 0 <= int(t) < self.num_tracks]
            if out_of_range:
                msg = f"track indices {out_of_range[:5]} out of range for {self.num_tracks} tracks"
                logger.error(msg)
                raise IndexError(msg)
            index = torch.tensor([int(t) for t in tracks], dtype=torch.long)
        else:
            msg = "select() takes either all track names or all track indices, not a mix"
            logger.error(msg)
            raise TypeError(msg)
        return SoftClipParams(
            clip=self.clip[index],
            clip_soft=self.clip_soft[index],
            scale=self.scale[index],
            power=self.power[index],
            track_names=tuple(self.track_names[i] for i in index.tolist()),
        )

    def to(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> SoftClipParams:
        """Return a copy with the parameter tensors moved to ``device``/``dtype``."""
        moved = {
            field: getattr(self, field).to(device=device, dtype=dtype)
            for field in ("clip", "clip_soft", "scale", "power")
        }
        return SoftClipParams(track_names=self.track_names, **moved)


class _BroadcastParams(NamedTuple):
    """Parameter tensors reshaped to ``(1, 1, C)`` for broadcasting over ``(B, output_bins, C)``."""

    clip: torch.Tensor
    clip_soft: torch.Tensor
    scale: torch.Tensor
    power: torch.Tensor


class BorzoiSquashedScale:
    """Borzoi's per-track soft-clip ("squashed scale") target transform and its inverse.

    Forward, per track, on pooled coverage ``v``::

        v = v ** power                                       # power 0.75 for sum_sqrt only
        v = v if v <= clip_soft else clip_soft + sqrt(v - clip_soft)
        v = clip(v, -clip, clip)
        y = scale * v

    Inverse::

        v = y / scale
        v = v if v <= clip_soft else (v - clip_soft) ** 2 + clip_soft
        x = v ** (1 / power)

    The inverse is an exact left-inverse of the forward *except* where the hard clip bound,
    which is lossy by construction: coverage above ``clip`` is indistinguishable in stored
    targets. It is also amplifying -- un-squashing stretches errors along with values, so a
    1% error in model space becomes roughly 3-5% in coverage space near the ceiling. That is
    inherent to the compression, and predictions are deliberately *not* clamped to the target
    ceiling: the ceiling is an artifact of how targets were written, not a bound on the
    signal, and clamping would shrink the boldest predictions in exactly the high-signal
    regions metrics should be honest about.

    Only the ``old_transform`` variant is implemented, matching the published Borzoi data and
    weights (``--transform_old``, ``borzoi-pytorch`` ``undo_squashed_scale(old_transform=True)``).

    Args:
        params: Per-track parameters aligned to the ``C`` axis of the tensors passed in.
        variant: Recipe variant; only ``"old"`` is supported.

    Shape:
        * input/output: ``(B, output_bins, C)``, with ``C == params.num_tracks``.
    """

    def __init__(self, params: SoftClipParams, variant: Literal["old", "new"] = "old") -> None:
        if variant != "old":
            msg = (
                f"variant={variant!r} is not implemented. The published Borzoi data and weights use "
                "the 'old' transform (baskerville --transform_old); the 'new' variant reorders the "
                "scale step and adds +/-1 offsets, so applying it to 'old' data would silently "
                "produce a different target space."
            )
            logger.error(msg)
            raise NotImplementedError(msg)
        self.params = params
        self.variant = variant

    def _broadcast(self, x: torch.Tensor) -> _BroadcastParams:
        """Validate ``x`` against the parameters and return them shaped ``(1, 1, C)``."""
        if x.dim() != 3:
            msg = f"expected 3-D (B, output_bins, C) input, got {tuple(x.shape)}"
            logger.error(msg)
            raise ValueError(msg)
        if x.shape[-1] != self.params.num_tracks:
            msg = (
                f"track axis mismatch: input has C={x.shape[-1]}, parameters describe "
                f"C={self.params.num_tracks}. Subset the parameters with SoftClipParams.select() "
                "so they stay aligned with the tracks actually present."
            )
            logger.error(msg)
            raise ValueError(msg)
        if torch.any(x < 0):
            worst = int(torch.argmin(x.reshape(-1, x.shape[-1]).amin(dim=0)))
            msg = (
                f"negative values are not valid in this target space (minimum {x.min().item():.6g} "
                f"on track '{self.params.track_names[worst]}'). Coverage and softplus predictions "
                "are non-negative; a negative here means the upstream signal is wrong, and the "
                "power step would turn it into NaN."
            )
            logger.error(msg)
            raise ValueError(msg)
        params = self.params.to(device=x.device, dtype=x.dtype)
        return _BroadcastParams(
            clip=params.clip.view(1, 1, -1),
            clip_soft=params.clip_soft.view(1, 1, -1),
            scale=params.scale.view(1, 1, -1),
            power=params.power.view(1, 1, -1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Squash raw pooled coverage into Borzoi's target space.

        Args:
            x: Non-negative pooled coverage ``(B, output_bins, C)``.

        Returns:
            Squashed targets ``(B, output_bins, C)``, same dtype as ``x``.
        """
        p = self._broadcast(x)
        v = x**p.power
        v = torch.where(v > p.clip_soft, p.clip_soft + torch.sqrt(v - p.clip_soft), v)
        v = torch.clamp(v, min=-p.clip, max=p.clip)
        return p.scale * v

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Un-squash Borzoi-space values back to pooled coverage.

        Computed at :data:`INVERSE_DTYPE` precision or better and returned in that dtype:
        the result spans several orders of magnitude more than the input, so a reduced
        precision input dtype would quantize it coarsely.

        Args:
            x: Non-negative squashed values ``(B, output_bins, C)``.

        Returns:
            Pooled coverage ``(B, output_bins, C)``.
        """
        if not x.dtype.is_floating_point or x.dtype.itemsize < INVERSE_DTYPE.itemsize:
            x = x.to(INVERSE_DTYPE)
        p = self._broadcast(x)
        v = x / p.scale
        v = torch.where(v > p.clip_soft, (v - p.clip_soft) ** 2 + p.clip_soft, v)
        return v ** (1.0 / p.power)
