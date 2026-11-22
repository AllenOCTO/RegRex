"""Epoch-level per-target training metrics without one log call per target per step.

Logging each target's training metric with ``self.log(..., on_step=True, sync_dist=True)``
costs one Lightning log call, and under DDP one all-reduce, per target per step. At
thousands of Borzoi tracks that dominates the step time. :class:`TargetEpochSums` keeps
the same epoch statistic as sufficient state instead: for every per-target metric, the
supervised-row-weighted sum of its per-batch values, the summed supervised rows and the
number of batches that reached it. One all-reduce of the concatenated state at epoch end
replaces the per-step collectives.

The epoch value matches Lightning's ``on_epoch`` mean of ``self.log(value, batch_size=rows)``
under ``sync_dist=True``: ``sum(value * rows) / sum(rows)`` over every batch on every rank.
It is ``NaN`` when batches reached a metric but none had a supervised row (Lightning's
``0 / 0``), and absent when no batch reached it, as an unlogged key would be.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def state_dtype(device: torch.device) -> torch.dtype:
    """Accumulation dtype on *device*: float64, or float32 where float64 is unsupported (Apple MPS)."""
    return torch.float32 if device.type == "mps" else torch.float64


@dataclass(frozen=True)
class _Slot:
    """One per-target metric's place in the flat state: ``C`` sums, then rows, then batches."""

    key: str
    names: tuple[str, ...]
    offset: int

    @property
    def end(self) -> int:
        return self.offset + len(self.names) + 2


class TargetEpochSums:
    """Supervised-row-weighted epoch sums for per-target training metrics.

    Slots are registered once, in an order every rank derives from the same configuration,
    so the epoch-end reduction is one collective of identical shape and layout on every rank,
    whichever species or batches a rank actually saw.

    Args:
        slots: ``(key, target_names)`` pairs in a rank-independent order. ``key`` is the
            per-target log prefix (``train__corr`` or ``train__corr__human``); each target is
            logged as ``<key>__<name>_epoch``.

    Raises:
        ValueError: If a key repeats.
    """

    def __init__(self, slots: Sequence[tuple[str, Sequence[str]]]) -> None:
        self._slots: dict[str, _Slot] = {}
        offset = 0
        for key, names in slots:
            if key in self._slots:
                message = (
                    f"Per-target training metric key {key!r} is registered twice; give the metrics distinct log keys."
                )
                logger.error(message)
                raise ValueError(message)
            slot = _Slot(key, tuple(names), offset)
            self._slots[key] = slot
            offset = slot.end
        self._state = torch.zeros(offset, dtype=state_dtype(torch.device("cpu")))

    def reset(self) -> None:
        """Zero every sum, keeping the registered layout."""
        self._state = torch.zeros_like(self._state)

    def add(self, key: str, value: torch.Tensor, rows: int) -> None:
        """Add one batch's per-target values, weighted by its supervised rows.

        Args:
            key: A registered slot key.
            value: ``(C,)`` per-batch metric values, one per registered target name.
            rows: Supervised rows behind ``value``; a batch with ``0`` counts as reached
                but adds no weight, so its ``value`` must already be finite.

        Raises:
            KeyError: If ``key`` was not registered.
            ValueError: If ``value`` does not have one entry per target.
        """
        slot = self._slots[key]
        value = value.detach().reshape(-1)
        if value.numel() != len(slot.names):
            message = (
                f"Training metric {key!r} returned {value.numel()} values for {len(slot.names)} targets; "
                "a per-target metric must return one value per target."
            )
            logger.error(message)
            raise ValueError(message)
        self._move_to(value.device)
        self._state[slot.offset : slot.end - 2] += value.to(self._state.dtype) * float(rows)
        self._state[slot.end - 2] += rows
        self._state[slot.end - 1] += 1

    def _move_to(self, device: torch.device) -> None:
        if self._state.device != device:
            self._state = self._state.to(device=device, dtype=state_dtype(device))

    def compute(
        self, reduce_sum: Callable[[torch.Tensor], torch.Tensor], device: torch.device | None = None
    ) -> dict[str, torch.Tensor]:
        """Reduce the state once across ranks and return the epoch value of each target.

        Args:
            reduce_sum: Sums a tensor over ranks, such as
                ``lambda t: strategy.reduce(t, reduce_op="sum")``. Every rank must call
                :meth:`compute` with the same registered slots.
            device: Where to hold the state for the reduction (the collective backend's
                device); the accumulation dtype follows it, see :func:`state_dtype`.

        Returns:
            ``{"<key>__<name>_epoch": value}`` in registration and target order, as float32
            scalars. Slots no batch reached on any rank are left out.
        """
        if device is not None:
            self._move_to(device)  # a collective backend needs the state on its device, even if no batch arrived
        state = reduce_sum(self._state.clone()).cpu()
        epoch: dict[str, torch.Tensor] = {}
        for slot in self._slots.values():
            batches = state[slot.end - 1]
            if batches.item() == 0:
                continue
            values = (state[slot.offset : slot.end - 2] / state[slot.end - 2]).to(torch.float32)
            for name, value in zip(slot.names, values, strict=True):
                epoch[f"{slot.key}__{name}_epoch"] = value
        return epoch
