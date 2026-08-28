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
tracks, ``(sum_stat, clip_soft, scale, clip)`` takes 14 distinct combinations, and
``borzoi-pytorch``'s ``undo_squashed_scale`` defaults match only 89 of those tracks.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Sized
from dataclasses import dataclass
from typing import Literal, NamedTuple, cast

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

import regrex
from regrex.data.target_processing import (
    TARGET_PROCESSING_SCHEMA_VERSION,
    TargetPipeline,
    TargetStageRecord,
    TargetTransform,
)
from regrex.utils.logger import setup_logger

__all__ = [
    "COVERAGE_SPACE",
    "PUBLISHED_RECIPE",
    "RECONSTRUCTORS",
    "SMOOTHED_RECIPE",
    "SQUASHED_SCALE_ZARR_ATTRS",
    "SQUASHED_SPACE",
    "SQUASH_RECIPES",
    "TRANSFORM_REGISTRY",
    "BorzoiSquashedScale",
    "SoftClipParams",
    "TargetTransform",
    "build_target_pipeline",
    "build_target_transform",
    "reconstruct_pipeline",
    "reconstruct_transform",
]

logger = setup_logger(__name__)

#: Power applied to ``sum_sqrt`` tracks before soft-clipping; ``sum``/``mean`` use a power of 1.
SUM_SQRT_POWER = 0.75
NO_POWER = 1.0

SUM_STAT_COLUMN = "sum_stat"
SUM_SQRT = "sum_sqrt"

#: Summary statistics baskerville emits, mapped to the power applied before soft-clipping.
SUM_STAT_POWERS = {"mean": NO_POWER, "sum": NO_POWER, SUM_SQRT: SUM_SQRT_POWER}

#: Prefix under which :mod:`regrex.data.tfr_to_zarr` stores the per-track parameters on the
#: zarr ``target`` array attrs.
ZARR_ATTR_PREFIX = "track_"

#: Named target spaces :class:`BorzoiSquashedScale` maps between. The transform consumes raw
#: coverage and produces the squashed-scale values Borzoi's released targets are stored in.
COVERAGE_SPACE = "coverage"
SQUASHED_SPACE = "squashed"

#: Target-array attrs that describe the per-track soft-clip parameters. Their presence is the
#: only record a legacy ``target`` array carries that its values are already squashed, so both
#: :meth:`SoftClipParams.from_zarr_attrs` and the stored-space check read this one definition.
SQUASHED_SCALE_ZARR_ATTRS: tuple[str, ...] = tuple(
    f"{ZARR_ATTR_PREFIX}{col}" for col in ("clip", "clip_soft", "scale", SUM_STAT_COLUMN)
)

type SquashRecipe = Literal["published", "smoothed"]

#: The recipe the released Borzoi data and weights were built with: power, then soft-clip,
#: then hard-clip, then scale. Baskerville calls this ``--transform_old``; ``borzoi-pytorch``
#: calls it ``undo_squashed_scale(old_transform=True)``.
PUBLISHED_RECIPE: SquashRecipe = "published"

#: Baskerville's later revision: scale first, then a ``(v + 1) ** power - 1`` power step and a
#: soft-clip offset by 1. The offsets remove the infinite derivatives the published recipe has
#: at zero and at the soft-clip knee. Not implemented -- no released Borzoi artifact uses it.
SMOOTHED_RECIPE: SquashRecipe = "smoothed"

#: Recipe names accepted by :class:`BorzoiSquashedScale`, mapped to the baskerville flag they
#: correspond to, so this codebase can be cross-referenced against Calico's.
SQUASH_RECIPES = {PUBLISHED_RECIPE: "--transform_old", SMOOTHED_RECIPE: "(baskerville default)"}

#: Minimum precision for both directions. Un-squashing amplifies: a value at the stored ceiling
#: maps to ~8e6 for the ``sum_sqrt`` groups, and bfloat16 carries ~3 significant digits, so
#: transforming in a reduced-precision dtype would quantize the result in steps of thousands.
#: Integer inputs are upcast for the same reason -- and because the parameters themselves
#: (``scale`` of 0.3, ``power`` of 0.75) would truncate to zero in an integer dtype.
COMPUTE_DTYPE = torch.float32


def _require_column(df: pd.DataFrame, column: str, source: str) -> None:
    """Raise if ``column`` is missing, naming what was found instead."""
    if column not in df.columns:
        msg = f"{source} has no '{column}' column; found {sorted(df.columns)}"
        logger.error(msg)
        raise KeyError(msg)


def _power_from_sum_stat(sum_stat: Sequence[str]) -> torch.Tensor:
    """Map per-track ``sum_stat`` labels to the power applied before soft-clipping.

    Only ``sum_sqrt`` tracks take the 0.75 power; ``sum`` and ``mean`` tracks skip it.

    Raises:
        ValueError: On any label outside :data:`SUM_STAT_POWERS`. Defaulting an unknown
            label to "no power" would scale those tracks wrongly but plausibly.
    """
    unknown = sorted({str(s) for s in sum_stat} - set(SUM_STAT_POWERS))
    if unknown:
        msg = f"unknown sum_stat {unknown}; expected one of {sorted(SUM_STAT_POWERS)}"
        logger.error(msg)
        raise ValueError(msg)
    return torch.tensor([SUM_STAT_POWERS[str(s)] for s in sum_stat], dtype=torch.float64)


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
        sum_stat: Summary-statistic label per track, retained so the parameters round-trip
            through zarr attrs and can be checked against how coverage was pooled.
        track_names: Track identifiers in axis order, used by :meth:`select`.
    """

    clip: torch.Tensor
    clip_soft: torch.Tensor
    scale: torch.Tensor
    power: torch.Tensor
    sum_stat: tuple[str, ...]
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
        if len(self.sum_stat) != len(self.track_names):
            msg = f"sum_stat has {len(self.sum_stat)} entries, track_names has {len(self.track_names)}"
            logger.error(msg)
            raise ValueError(msg)
        if len(set(self.track_names)) != len(self.track_names):
            msg = "SoftClipParams.track_names must be unique; select() resolves names positionally"
            logger.error(msg)
            raise ValueError(msg)
        self._validate_values()

    def _validate_values(self) -> None:
        """Reject parameter values that would corrupt targets rather than fail visibly.

        ``scale`` of 0 writes all-zero targets and makes the inverse divide by zero;
        ``clip < clip_soft`` clips away the entire soft-clip branch; non-finite values
        propagate as NaN through every downstream metric.
        """
        for field_name in ("clip", "clip_soft", "scale", "power"):
            values = getattr(self, field_name)
            if not torch.isfinite(values).all():
                bad = [self.track_names[i] for i in torch.nonzero(~torch.isfinite(values)).flatten().tolist()]
                msg = f"{field_name} must be finite; non-finite on tracks {bad[:5]}"
                logger.error(msg)
                raise ValueError(msg)
        for field_name in ("scale", "power"):
            values = getattr(self, field_name)
            if not bool((values > 0).all()):
                bad = [self.track_names[i] for i in torch.nonzero(values <= 0).flatten().tolist()]
                msg = f"{field_name} must be > 0; non-positive on tracks {bad[:5]}"
                logger.error(msg)
                raise ValueError(msg)
        if not bool((self.clip_soft >= 0).all()):
            msg = "clip_soft must be >= 0"
            logger.error(msg)
            raise ValueError(msg)
        if not bool((self.clip >= self.clip_soft).all()):
            bad = [self.track_names[i] for i in torch.nonzero(self.clip < self.clip_soft).flatten().tolist()]
            msg = f"clip must be >= clip_soft; violated on tracks {bad[:5]}"
            logger.error(msg)
            raise ValueError(msg)
        # power and sum_stat are both public; direct construction must not let them disagree
        # (unknown labels raise here too), or the transform and validate_binning diverge.
        expected_power = _power_from_sum_stat(self.sum_stat)
        if not torch.equal(self.power.double(), expected_power):
            bad = [self.track_names[i] for i in torch.nonzero(self.power.double() != expected_power).flatten().tolist()]
            msg = f"power contradicts sum_stat (sum_sqrt -> {SUM_SQRT_POWER}, else {NO_POWER}); tracks {bad[:5]}"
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
            sum_stat=tuple(targets[SUM_STAT_COLUMN].astype(str)),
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
        required = list(SQUASHED_SCALE_ZARR_ATTRS)
        missing = [key for key in (*required, "celltype_names") if key not in attrs]
        if missing:
            msg = (
                f"zarr target attrs are missing {missing}; this store was not written with "
                "per-track soft-clip parameters, so the squashed-scale transform cannot be "
                "reproduced from it"
            )
            logger.error(msg)
            raise KeyError(msg)

        # Length disagreement means the attrs describe a different track set than the store's
        # tracks -- name the culprits rather than letting pandas raise "All arrays must be of
        # the same length", which says nothing about which attr drifted.
        lengths = {key: len(cast("Sized", attrs[key])) for key in (*required, "celltype_names")}
        n_tracks = lengths["celltype_names"]
        mismatched = {key: n for key, n in lengths.items() if n != n_tracks}
        if mismatched:
            msg = (
                f"zarr target attrs describe inconsistent track counts: celltype_names has "
                f"{n_tracks} entries but {mismatched} differ. The store's parameter attrs are out "
                "of sync with its tracks; rebuild it, or pass an explicit transform spec."
            )
            logger.error(msg)
            raise ValueError(msg)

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
            sum_stat=tuple(self.sum_stat[i] for i in index.tolist()),
            track_names=tuple(self.track_names[i] for i in index.tolist()),
        )

    def to(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> SoftClipParams:
        """Return a copy with the parameter tensors moved to ``device``/``dtype``."""
        moved = {
            field: getattr(self, field).to(device=device, dtype=dtype)
            for field in ("clip", "clip_soft", "scale", "power")
        }
        return SoftClipParams(sum_stat=self.sum_stat, track_names=self.track_names, **moved)

    def to_zarr_attrs(self) -> dict[str, list]:
        """Serialize to the ``track_*`` zarr attrs that :meth:`from_zarr_attrs` reads.

        Uses the same keys :mod:`regrex.data.tfr_to_zarr` writes, so a store built from
        bigWigs and one converted from published TFRecords describe their target space
        identically. ``celltype_names`` is written separately by the caller.
        """
        return {
            f"{ZARR_ATTR_PREFIX}clip": self.clip.tolist(),
            f"{ZARR_ATTR_PREFIX}clip_soft": self.clip_soft.tolist(),
            f"{ZARR_ATTR_PREFIX}scale": self.scale.tolist(),
            f"{ZARR_ATTR_PREFIX}{SUM_STAT_COLUMN}": list(self.sum_stat),
        }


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

    Only :data:`PUBLISHED_RECIPE` is implemented; see :data:`SQUASH_RECIPES`.

    Args:
        params: Per-track parameters aligned to the ``C`` axis of the tensors passed in.
        recipe: Which recipe to apply; only ``"published"`` is supported.

    Shape:
        * input/output: ``(B, output_bins, C)``, with ``C == params.num_tracks``.
    """

    def __init__(self, params: SoftClipParams, recipe: SquashRecipe = PUBLISHED_RECIPE) -> None:
        if recipe != PUBLISHED_RECIPE:
            msg = (
                f"recipe={recipe!r} is not implemented. The released Borzoi data and weights use "
                f"{PUBLISHED_RECIPE!r} (baskerville --transform_old); {SMOOTHED_RECIPE!r} applies the "
                "scale before the power and adds +/-1 offsets, so using it on published data would "
                "silently produce a different target space."
            )
            logger.error(msg)
            raise NotImplementedError(msg)
        self.params = params
        self.recipe = recipe
        # Parameters live on CPU in float64; evaluation calls this per batch with CUDA tensors,
        # so cache the broadcast-shaped copies per (device, dtype) instead of re-transferring.
        self._broadcast_cache: dict[tuple[torch.device, torch.dtype], _BroadcastParams] = {}

    @property
    def record(self) -> TargetStageRecord:
        """Serializable identity as a target-processing stage.

        fit_scope is "external": the parameters come from targets.txt, not a data fit.
        inverse_kind is "lossy" because the hard clip discards coverage above the ceiling.
        """
        return TargetStageRecord(
            {
                "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
                "name": "borzoi_squashed_scale",
                "implementation_version": "1",
                "input_space": COVERAGE_SPACE,
                "output_space": SQUASHED_SPACE,
                "inverse_kind": "lossy",
                "application": "per_track",
                "fit_scope": "external",
                "track_names": list(self.params.track_names),
                "generator": "regrex.data.target_transforms:BorzoiSquashedScale",
                "regrex_version": regrex.__version__,
                "parameters": {
                    "recipe": self.recipe,
                    "clip": self.params.clip.tolist(),
                    "clip_soft": self.params.clip_soft.tolist(),
                    "scale": self.params.scale.tolist(),
                    "power": self.params.power.tolist(),
                    # power alone is ambiguous between sum and mean; validate_binning and any
                    # reconstruction of these params need the raw label.
                    "sum_stat": list(self.params.sum_stat),
                },
            }
        )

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
        key = (x.device, x.dtype)
        if key not in self._broadcast_cache:
            params = self.params.to(device=x.device, dtype=x.dtype)
            self._broadcast_cache[key] = _BroadcastParams(
                clip=params.clip.view(1, 1, -1),
                clip_soft=params.clip_soft.view(1, 1, -1),
                scale=params.scale.view(1, 1, -1),
                power=params.power.view(1, 1, -1),
            )
        return self._broadcast_cache[key]

    @staticmethod
    def _to_compute_dtype(x: torch.Tensor) -> torch.Tensor:
        """Upcast to at least :data:`COMPUTE_DTYPE` (see there for why)."""
        if not x.dtype.is_floating_point or x.dtype.itemsize < COMPUTE_DTYPE.itemsize:
            return x.to(COMPUTE_DTYPE)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Squash non-negative pooled coverage ``(B, output_bins, C)`` into Borzoi's target space.

        Integer and reduced-precision inputs are upcast to :data:`COMPUTE_DTYPE`.
        """
        x = self._to_compute_dtype(x)
        p = self._broadcast(x)
        v = x**p.power
        # torch.where evaluates both branches, so feed sqrt a positive value on the
        # discarded branch too: sqrt(<=0) is NaN and its gradient would poison the whole
        # tensor via 0 * NaN even where the soft-clip branch is not taken.
        above = v - p.clip_soft
        safe_above = torch.where(above > 0, above, torch.ones_like(above))
        v = torch.where(above > 0, p.clip_soft + torch.sqrt(safe_above), v)
        v = torch.clamp(v, min=-p.clip, max=p.clip)
        return p.scale * v

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Un-squash Borzoi-space values ``(B, output_bins, C)`` back to pooled coverage.

        Integer and reduced-precision inputs are upcast to :data:`COMPUTE_DTYPE`.
        """
        x = self._to_compute_dtype(x)
        p = self._broadcast(x)
        v = x / p.scale
        v = torch.where(v > p.clip_soft, (v - p.clip_soft) ** 2 + p.clip_soft, v)
        return v ** (1.0 / p.power)

    def zarr_attrs(self) -> dict[str, list]:
        """Per-track parameters to store alongside the squashed targets."""
        return self.params.to_zarr_attrs()

    def validate_binning(self, agg_name: str) -> None:
        """Raise if the coverage aggregation contradicts the tracks' ``sum_stat``.

        ``sum_stat`` records how Borzoi pooled its coverage, so squashing mean-pooled bins
        with ``sum_sqrt`` parameters yields a target space that only looks like Borzoi's.

        Args:
            agg_name: Aggregation used to bin the coverage (``"mean"`` or ``"sum"``).

        Raises:
            ValueError: If any track's ``sum_stat`` implies a different aggregation.
        """
        mismatched = sorted({stat for stat in self.params.sum_stat if SUM_STAT_AGGREGATION.get(stat) != agg_name})
        if mismatched:
            implied = {stat: SUM_STAT_AGGREGATION.get(stat, "?") for stat in mismatched}
            msg = (
                f"aggregation_method={agg_name!r} contradicts sum_stat {mismatched} (implies {implied}). "
                "Borzoi's sum_stat describes how the coverage was pooled, so binning and transform must agree."
            )
            logger.error(msg)
            raise ValueError(msg)


#: Aggregation each ``sum_stat`` implies for the binning that produced the coverage: a config
#: asking for ``sum_sqrt`` over mean-pooled bins would silently squash the wrong signal.
SUM_STAT_AGGREGATION = {"mean": "mean", "sum": "sum", SUM_SQRT: "sum"}

#: Transform names accepted in :func:`build_target_transform` specs.
TRANSFORM_REGISTRY: Mapping[str, Callable[..., TargetTransform]] = {"borzoi_squashed_scale": BorzoiSquashedScale}


def build_target_transform(
    spec: Mapping[str, object] | TargetTransform | None,
    track_names: Sequence[str],
) -> TargetTransform | None:
    """Build a target transform from a YAML-friendly spec.

    Parameters are supplied one of two explicit ways:

    * ``params``: one parameter set applied to every track (homogeneous bigWigs, e.g. all ATAC).
    * ``targets_txt``: a baskerville ``targets.txt`` read per track and reindexed to
      ``track_names`` (heterogeneous sets).

    Example::

        target_transform:
          name: borzoi_squashed_scale
          params: {sum_stat: mean, clip_soft: 32, scale: 2.0, clip: 128}

    Args:
        spec: Mapping with ``name`` plus exactly one of ``params`` / ``targets_txt``; an
            already-built transform (passed through after a track check); or ``None``.
        track_names: Track identifiers in target-axis order, used to order/subset the params.

    Returns:
        The transform, or ``None`` when ``spec`` is ``None``.

    Raises:
        ValueError: On an unknown name, on neither/both of ``params`` and ``targets_txt``, or
            when a prebuilt transform describes different tracks than requested.
        KeyError: If ``targets_txt`` does not cover every entry of ``track_names``.
    """
    if spec is None:
        return None
    if isinstance(spec, TargetTransform):
        # The transform's own track-count check cannot tell a reordering from a match, so an
        # unchecked pass-through would apply one assay's parameters to another's bigWig.
        prebuilt_tracks = spec.record.track_names
        if tuple(prebuilt_tracks) != tuple(track_names):
            msg = (
                "prebuilt transform is parameterized for different tracks than requested: "
                f"{list(prebuilt_tracks)[:5]} vs {list(track_names)[:5]}. Build it with parameters "
                "selected in the requested order (SoftClipParams.select)."
            )
            logger.error(msg)
            raise ValueError(msg)
        return spec

    config = dict(OmegaConf.to_container(spec, resolve=True) if OmegaConf.is_config(spec) else spec)  # type: ignore[arg-type]
    name = str(config.pop("name", ""))
    if name not in TRANSFORM_REGISTRY:
        msg = f"unknown target transform {name!r}; expected one of {sorted(TRANSFORM_REGISTRY)}"
        logger.error(msg)
        raise ValueError(msg)

    params_spec = config.pop("params", None)
    targets_txt = config.pop("targets_txt", None)
    if (params_spec is None) == (targets_txt is None):
        msg = (
            "target transform needs exactly one of 'params' (one set for every track) or "
            f"'targets_txt' (per-track table); got params={params_spec!r}, targets_txt={targets_txt!r}"
        )
        logger.error(msg)
        raise ValueError(msg)

    if params_spec is not None:
        shared = dict(params_spec)
        missing = {"sum_stat", "clip_soft", "scale", "clip"} - set(shared)
        if missing:
            msg = f"target transform params are missing {sorted(missing)}"
            logger.error(msg)
            raise ValueError(msg)
        table = pd.DataFrame([{**shared, "identifier": track} for track in track_names])
    else:
        table = pd.read_csv(str(targets_txt), sep="\t")

    params = SoftClipParams.from_targets_df(table).select(list(track_names))
    return TRANSFORM_REGISTRY[name](params, **config)


def build_target_pipeline(
    specs: Sequence[Mapping[str, object] | TargetTransform] | None,
    track_names: Sequence[str],
) -> TargetPipeline | None:
    """Build an ordered :class:`TargetPipeline` from a sequence of transform specs.

    Each entry is built with :func:`build_target_transform` against ``track_names`` so
    every stage carries parameters selected in the requested track order.

    Args:
        specs: Ordered transform specs (see :func:`build_target_transform`); ``None`` or
            empty yields no pipeline (the no-op case).
        track_names: Track identifiers in target-axis order, shared by every stage.

    Returns:
        The pipeline, or ``None`` when ``specs`` is ``None`` or empty.
    """
    if not specs:
        return None
    transforms: list[TargetTransform] = []
    for spec in specs:
        transform = build_target_transform(spec, track_names)
        if transform is None:
            msg = "build_target_pipeline received a null spec among non-null specs"
            logger.error(msg)
            raise ValueError(msg)
        transforms.append(transform)
    return TargetPipeline(transforms)


def _reconstruct_borzoi_squashed_scale(record: TargetStageRecord) -> BorzoiSquashedScale:
    """Rebuild :class:`BorzoiSquashedScale` from its recorded parameters.

    Borzoi's parameters are external (from ``targets.txt``), so the stage reconstructs
    directly from ``record.parameters`` without a data fit. ``SoftClipParams.__post_init__``
    re-validates the values, so a corrupted record fails loudly here.
    """
    params = record.parameters
    required = {"clip", "clip_soft", "scale", "power", "sum_stat", "recipe"}
    missing = sorted(required - set(params))
    if missing:
        msg = f"borzoi_squashed_scale record is missing parameters {missing}"
        logger.error(msg)
        raise KeyError(msg)
    soft_clip = SoftClipParams(
        clip=torch.tensor(list(cast("Sequence[float]", params["clip"])), dtype=torch.float64),
        clip_soft=torch.tensor(list(cast("Sequence[float]", params["clip_soft"])), dtype=torch.float64),
        scale=torch.tensor(list(cast("Sequence[float]", params["scale"])), dtype=torch.float64),
        power=torch.tensor(list(cast("Sequence[float]", params["power"])), dtype=torch.float64),
        sum_stat=tuple(str(stat) for stat in cast("Sequence[object]", params["sum_stat"])),
        track_names=record.track_names,
    )
    return BorzoiSquashedScale(soft_clip, recipe=cast("SquashRecipe", str(params["recipe"])))


#: Reconstruct a fitted/parameterized transform from its persisted record, keyed by
#: ``(record.name, record.implementation_version)`` so a stored pipeline round-trips
#: without re-reading its source config.
RECONSTRUCTORS: Mapping[tuple[str, str], Callable[[TargetStageRecord], TargetTransform]] = {
    ("borzoi_squashed_scale", "1"): _reconstruct_borzoi_squashed_scale,
}


def reconstruct_transform(
    record: TargetStageRecord,
    *,
    registry: Mapping[tuple[str, str], Callable[[TargetStageRecord], TargetTransform]] | None = None,
) -> TargetTransform:
    """Rebuild a single transform from its persisted record.

    Args:
        record: Serialized stage identity and fitted state.
        registry: Extra reconstructors keyed by ``(name, implementation_version)``, merged
            *over* :data:`RECONSTRUCTORS` rather than replacing it. A mixed pipeline persists
            every stage, including externally parameterized built-ins such as Borzoi's
            soft-clip, so a caller supplying only its data-fitted stage must still be able to
            reconstruct the built-ins alongside it. An entry whose key collides with a shipped
            one intentionally overrides it, which is how a caller substitutes its own
            implementation of a known stage.

    Raises:
        KeyError: If no reconstructor is registered for the record's identity.
    """
    lookup = dict(RECONSTRUCTORS) if registry is None else {**RECONSTRUCTORS, **registry}
    key = (record.name, record.implementation_version)
    if key not in lookup:
        msg = f"no reconstructor registered for {key}; known: {sorted(lookup)}"
        logger.error(msg)
        raise KeyError(msg)
    return lookup[key](record)


def reconstruct_pipeline(
    records: Sequence[TargetStageRecord],
    *,
    registry: Mapping[tuple[str, str], Callable[[TargetStageRecord], TargetTransform]] | None = None,
) -> TargetPipeline:
    """Rebuild an ordered :class:`TargetPipeline` from persisted stage records.

    Args:
        records: Stage records in application order.
        registry: Extra reconstructors merged over the shipped ones; see
            :func:`reconstruct_transform`. A mixed pipeline of built-in and data-fitted stages
            therefore needs only its fitted stages supplied here.

    Returns:
        The reconstructed pipeline. Its fingerprint equals the source pipeline's when
        the records are unchanged, since both derive from the same stage identities.
    """
    if not records:
        msg = "reconstruct_pipeline requires at least one stage record"
        logger.error(msg)
        raise ValueError(msg)
    return TargetPipeline([reconstruct_transform(record, registry=registry) for record in records])
