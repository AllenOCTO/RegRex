"""Discrete edit accounting shared by sequence optimization pipelines."""

import math
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from numbers import Integral, Real
from typing import NoReturn

import torch

from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX, NUM_BASES, ONEHOT_N, ONEHOT_PAD

logger = setup_logger(__name__)


@dataclass(frozen=True)
class EditDiagnostics:
    """Cumulative and stage-local edit measurements for candidate sequences."""

    cumulative_counts: torch.Tensor
    cumulative_fractions: torch.Tensor
    stage_counts: torch.Tensor
    stage_fractions: torch.Tensor


@dataclass(frozen=True)
class HardEditBudget:
    """Metadata aligned with candidates retained by a strict nucleotide edit cap.

    ``retained_indices`` records each returned candidate's position in the
    unfiltered optimizer output.
    """

    fraction: float | None
    allowance: int
    candidate_counts: torch.Tensor
    feasible: torch.Tensor
    retained_indices: torch.Tensor
    max_edits: int | None = None


def validate_edit_fraction(value: object, name: str = "edit_fraction") -> float:
    """Return a finite fraction in ``[0, 1]``.

    Raises:
        ValueError: If ``value`` is not a finite real number in ``[0, 1]``.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        msg = f"{name} must be a finite number in [0, 1], got {value!r}"
        logger.error(msg)
        raise ValueError(msg)
    fraction = float(value)
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        msg = f"{name} must be a finite number in [0, 1], got {value!r}"
        logger.error(msg)
        raise ValueError(msg)
    return fraction


def hard_edit_allowance(fraction: float, design_length: int) -> int:
    """Convert a fractional cap to ``floor(fraction * design_length)`` edits."""
    validated = validate_edit_fraction(fraction, "hard_edit_budget_fraction")
    if not isinstance(design_length, int) or isinstance(design_length, bool) or design_length <= 0:
        msg = f"design_length must be a positive integer, got {design_length!r}"
        logger.error(msg)
        raise ValueError(msg)
    return int((Decimal(str(validated)) * design_length).to_integral_value(rounding=ROUND_FLOOR))


def validate_edit_budget(*, max_edits: int | None, max_edit_fraction: float | None) -> None:
    """Validate a requested hard cap before the design length is materialized."""
    if max_edits is not None and max_edit_fraction is not None:
        msg = "Specify max_edits or max_edit_fraction, not both"
        logger.error(msg)
        raise ValueError(msg)
    if max_edits is not None and (isinstance(max_edits, bool) or not isinstance(max_edits, Integral) or max_edits < 0):
        msg = f"max_edits must be a nonnegative integer, got {max_edits!r}"
        logger.error(msg)
        raise ValueError(msg)
    if max_edit_fraction is not None:
        validate_edit_fraction(max_edit_fraction, "max_edit_fraction")


def resolve_edit_allowance(
    design_length: int,
    *,
    max_edits: int | None = None,
    max_edit_fraction: float | None = None,
) -> int | None:
    """Resolve one hard cap against the complete persistent design length."""
    validate_edit_budget(max_edits=max_edits, max_edit_fraction=max_edit_fraction)
    if max_edits is not None:
        return int(max_edits)
    if max_edit_fraction is not None:
        return hard_edit_allowance(max_edit_fraction, design_length)
    return None


class EditAccounting:
    """Measure discrete edits against one persistent original sequence.

    Args:
        edit_reference: Channels-first one-hot original of shape ``(1, 4, L)``.
        content_mask: Authoritative biological-content geometry, shape ``(1, L)``.
    """

    def __init__(self, edit_reference: torch.Tensor, *, content_mask: torch.Tensor | None = None) -> None:
        self._validate_reference(edit_reference)
        self._edit_reference = edit_reference.detach().clone()
        self._explicit_content_mask = content_mask is not None
        if content_mask is None:
            self._valid_position_mask = self._position_mask(self._edit_reference)[0]
        else:
            if content_mask.dtype != torch.bool or content_mask.shape != (1, self.design_length):
                msg = f"content_mask must be boolean with shape (1, {self.design_length})"
                logger.error(msg)
                raise ValueError(msg)
            self._valid_position_mask = content_mask[0].to(edit_reference.device).clone()

    @property
    def design_length(self) -> int:
        """Return the sequence length used to interpret fractional budgets."""
        return self._edit_reference.shape[-1]

    @property
    def valid_position_mask(self) -> torch.Tensor:
        """Return the persistent reference content mask of shape ``(L,)``."""
        return self._valid_position_mask

    def edit_counts(
        self,
        candidates: torch.Tensor,
        *,
        comparison: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Count discrete edits for candidates of shape ``(B, 4, L)``.

        Args:
            candidates: Candidate one-hot or probability tensors.
            comparison: Optional stage initialization of shape ``(1, 4, L)``;
                the persistent original reference is used when omitted.

        Returns:
            Integer edit counts of shape ``(B,)``.
        """
        return self._changed_positions(candidates, comparison=comparison).sum(dim=1)

    def _changed_positions(
        self,
        candidates: torch.Tensor,
        *,
        comparison: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the counted edits of each candidate as a mask of shape ``(B, L)``."""
        comparison = self._edit_reference if comparison is None else comparison
        self._validate_comparison(comparison, "comparison")
        self._validate_candidates(candidates)

        candidate_indices = self.discrete_indices(candidates)
        comparison_indices = self.discrete_indices(comparison).expand(candidates.shape[0], -1)
        changed = candidate_indices != comparison_indices
        return changed & self._valid_position_mask.unsqueeze(0)

    def diagnostics(self, initialization: torch.Tensor, candidates: torch.Tensor) -> EditDiagnostics:
        """Measure cumulative edits and edits made during the current stage."""
        self._validate_comparison(initialization, "initialization")
        cumulative_counts = self.edit_counts(candidates)
        stage_counts = self.edit_counts(candidates, comparison=initialization)
        return EditDiagnostics(
            cumulative_counts=cumulative_counts,
            cumulative_fractions=cumulative_counts / self.design_length,
            stage_counts=stage_counts,
            stage_fractions=stage_counts / self.design_length,
        )

    def project_within_budget(
        self,
        candidates: torch.Tensor,
        allowance: int,
        *,
        priority: torch.Tensor,
        revertible: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Revert each candidate's least preferred edits until *allowance* holds.

        Counted edits against the persistent reference are ranked by *priority*,
        highest first, and the ones that do not fit the allowance are set back to
        the reference base. The reverted difference is detached, so a gradient
        still reaches every position the caller sampled: an optimizer searching
        through this projection keeps the signal that would have proposed the
        reverted edit, and spends its allowance on the edits it prefers.

        Args:
            candidates: Candidate sequences of shape ``(B, 4, L)``.
            allowance: Counted edits each candidate may keep.
            priority: Finite keep-preference per position, shape ``(B, L)``.
                Larger values are kept first; ties resolve by position, lowest
                index first, so one priority always projects to one result.
            revertible: Optional positions this projection may revert, shape
                ``(L,)``. Edits elsewhere still count against the allowance but
                are kept, which is how frozen positions hold their value.

        Returns:
            Candidates of shape ``(B, 4, L)`` keeping at most ``allowance``
            counted edits, less whatever edits outside *revertible* consume.
            Edits that cannot be reverted can therefore leave a candidate above
            the allowance, which :meth:`apply_hard_budget` still refuses.

        Raises:
            ValueError: ``allowance`` is not a nonnegative integer, or *priority*
                or *revertible* does not match the candidates.
        """
        self._validate_candidates(candidates)
        if isinstance(allowance, bool) or not isinstance(allowance, Integral) or allowance < 0:
            msg = f"allowance must be a nonnegative integer, got {allowance!r}"
            logger.error(msg)
            raise ValueError(msg)
        expected = (candidates.shape[0], self.design_length)
        if priority.shape != expected:
            msg = f"priority must have shape {expected}, got {tuple(priority.shape)}"
            logger.error(msg)
            raise ValueError(msg)
        if not bool(torch.isfinite(priority).all()):
            # Non-finite priorities would tie with the sentinel that orders
            # unrevertible positions last, making the retained set arbitrary.
            msg = "priority must be finite at every position"
            logger.error(msg)
            raise ValueError(msg)

        changed = self._changed_positions(candidates)
        if revertible is None:
            allowed = changed
        else:
            if revertible.dtype != torch.bool or revertible.shape != (self.design_length,):
                msg = f"revertible must be boolean with shape ({self.design_length},)"
                logger.error(msg)
                raise ValueError(msg)
            allowed = changed & revertible.to(candidates.device).unsqueeze(0)

        kept_elsewhere = (changed & ~allowed).sum(dim=1)
        room = (int(allowance) - kept_elsewhere).clamp(min=0)
        preference = priority.detach().to(torch.float32)
        sentinel = torch.full_like(preference, torch.finfo(torch.float32).min)
        scores = torch.where(allowed, preference, sentinel)
        order = torch.argsort(scores, dim=1, descending=True, stable=True)
        rank = torch.argsort(order, dim=1, stable=True)
        revert = allowed & (rank >= room.unsqueeze(1))
        if not bool(revert.any()):
            return candidates
        reference = self._edit_reference.expand_as(candidates)
        # Detached so the projection changes the sampled value, not the gradient.
        return candidates + ((reference - candidates) * revert.unsqueeze(1)).detach()

    def apply_hard_budget(
        self,
        candidates: torch.Tensor,
        hard_edit_budget_fraction: float | None,
        *,
        max_edits: int | None = None,
    ) -> tuple[torch.Tensor, HardEditBudget | None]:
        """Retain candidates within a cumulative hard edit cap, preserving order.

        A ``None`` cap leaves candidates unfiltered. Budget decisions always use
        the persistent original reference, never a stage initialization.

        Raises:
            ValueError: If no candidate satisfies the configured cap.
        """
        self._validate_candidates(candidates)
        allowance = resolve_edit_allowance(
            self.design_length, max_edits=max_edits, max_edit_fraction=hard_edit_budget_fraction
        )
        if allowance is None:
            return candidates, None

        fraction = (
            None
            if hard_edit_budget_fraction is None
            else validate_edit_fraction(hard_edit_budget_fraction, "hard_edit_budget_fraction")
        )
        candidate_counts = self.edit_counts(candidates)
        feasible = candidate_counts <= allowance
        retained_indices = feasible.nonzero(as_tuple=False).flatten()
        if retained_indices.numel() == 0:
            best_observed = int(candidate_counts.min().item()) if candidate_counts.numel() else None
            requested = f"max_edits={max_edits}" if max_edits is not None else f"hard_edit_budget_fraction={fraction}"
            msg = (
                f"No generated candidate satisfies {requested}; integer edit allowance={allowance}; "
                f"best observed edit count={best_observed}"
            )
            logger.error(msg)
            raise ValueError(msg)

        budget = HardEditBudget(
            fraction=fraction,
            max_edits=None if max_edits is None else int(max_edits),
            allowance=allowance,
            candidate_counts=candidate_counts.index_select(0, retained_indices),
            feasible=torch.ones_like(retained_indices, dtype=torch.bool),
            retained_indices=retained_indices,
        )
        return candidates.index_select(0, retained_indices), budget

    @staticmethod
    def discrete_indices(sequences: torch.Tensor) -> torch.Tensor:
        """Convert channels-first sequence encodings to discrete base indices.

        ``argmax`` alone maps canonical ``N`` (`[0, 0, 0, 0]`) to A. Preserve
        the encoding contract by assigning those positions :data:`N_INDEX`.
        Padding is separately excluded by the persistent reference mask.
        """
        indices = sequences.argmax(dim=1)
        n_vector = sequences.new_tensor(ONEHOT_N).view(1, NUM_BASES, 1)
        is_n = torch.isclose(sequences, n_vector).all(dim=1)
        return indices.masked_fill(is_n, N_INDEX)

    @staticmethod
    def _position_mask(sequences: torch.Tensor) -> torch.Tensor:
        """Return content positions, treating only canonical uniform padding as fill.

        A canonical ``N`` is represented by ``[0, 0, 0, 0]`` and is therefore
        biological content even though it does not sum to one. Candidate
        distributions from Ledidi do sum to one at every position, so their
        representation cannot be used to infer the reference's padding mask.
        """
        padding = sequences.new_tensor(ONEHOT_PAD).view(1, NUM_BASES, 1)
        is_padding = torch.isclose(sequences, padding).all(dim=1)
        return ~is_padding

    @staticmethod
    def _validate_reference(reference: torch.Tensor) -> None:
        if reference.ndim != 3 or reference.shape[0] != 1 or reference.shape[1] != NUM_BASES:
            msg = f"edit_reference must have shape (1, {NUM_BASES}, L), got {tuple(reference.shape)}"
            logger.error(msg)
            raise ValueError(msg)
        if reference.shape[-1] == 0:
            msg = "edit_reference design length must be positive"
            logger.error(msg)
            raise ValueError(msg)

    def _validate_comparison(self, comparison: torch.Tensor, name: str) -> None:
        if comparison.shape != self._edit_reference.shape:
            msg = (
                f"{name} and edit_reference must have identical shapes, "
                f"got {tuple(comparison.shape)} and {tuple(self._edit_reference.shape)}"
            )
            logger.error(msg)
            raise ValueError(msg)
        if comparison.device != self._edit_reference.device:
            msg = f"{name} and edit_reference must be on the same device"
            logger.error(msg)
            raise ValueError(msg)
        if not self._explicit_content_mask and not torch.equal(
            self._position_mask(comparison)[0], self._valid_position_mask
        ):
            msg = f"{name} and edit_reference must have the same valid-position mask"
            logger.error(msg)
            raise ValueError(msg)

    def _validate_candidates(self, candidates: torch.Tensor) -> None:
        if candidates.ndim != 3 or candidates.shape[1:] != self._edit_reference.shape[1:]:
            msg = f"candidates must have shape (B, {NUM_BASES}, {self.design_length}), got {tuple(candidates.shape)}"
            logger.error(msg)
            raise ValueError(msg)
        if candidates.shape[0] == 0:
            msg = "candidates must contain at least one sequence"
            logger.error(msg)
            raise ValueError(msg)
        if candidates.device != self._edit_reference.device:
            msg = "candidates and edit_reference must be on the same device"
            logger.error(msg)
            raise ValueError(msg)


def frozen_positions(design_window: tuple[int, int], design_length: int) -> list[int]:
    """Return the positions outside *design_window*, which the optimizer must not edit.

    ``design_window`` is inclusive on both ends and names the region that may be
    edited, which is the opposite of the optimizers' ``input_mask``: that freezes
    the positions it lists, so the window is inverted here.

    Raises:
        ValueError: The window is malformed or outside the design.
    """
    if len(design_window) != 2:
        _fail_positions(f"design_window must be (start, end), got {design_window!r}.")
    start, end = (int(value) for value in design_window)
    if start > end:
        _fail_positions(f"design_window start {start} is after end {end}.")
    if start < 0 or end >= design_length:
        _fail_positions(f"design_window {(start, end)} falls outside a design of {design_length} positions.")
    frozen = [position for position in range(design_length) if not start <= position <= end]
    if not frozen:
        logger.info("design_window covers the whole design, so no position is frozen.")
    return frozen


def resolve_input_mask(mask_cfg: object) -> list[int]:
    """Expand an ``input_mask`` config value into a flat sorted list of frozen positions.

    Accepted formats:

    * **Plain list of ints**: returned sorted and deduplicated.
    * **Dict with ``ranges`` key**: each range is ``[start, end]`` (inclusive on
      both ends) and all ranges are expanded and merged.

    Examples (YAML)::

        input_mask: [0, 1, 2, 500, 501]
        input_mask:
          ranges: [[0, 100], [900, 1023]]

    Raises:
        ValueError: On invalid format or range bounds.
    """
    if mask_cfg is None:
        return []

    from omegaconf import DictConfig, ListConfig, OmegaConf

    # Convert omegaconf containers to plain Python so isinstance checks work
    if isinstance(mask_cfg, (DictConfig, ListConfig)):
        mask_cfg = OmegaConf.to_container(mask_cfg, resolve=True)

    if isinstance(mask_cfg, dict):
        ranges = mask_cfg.get("ranges")
        if ranges is None:
            _fail_positions(f"input_mask dict must contain a 'ranges' key, got keys: {list(mask_cfg.keys())}")
        indices: set[int] = set()
        for r in ranges:
            if not isinstance(r, (list, tuple)) or len(r) != 2:
                _fail_positions(f"Each range must be [start, end], got: {r}")
            start, end = int(r[0]), int(r[1])
            if start > end:
                _fail_positions(f"Range start ({start}) must be <= end ({end})")
            indices.update(range(start, end + 1))
        resolved = sorted(indices)
        logger.info(f"Resolved input_mask ranges into {len(resolved)} frozen positions")
        return resolved

    if isinstance(mask_cfg, (list, tuple)):
        resolved = sorted({int(i) for i in mask_cfg})
        logger.info(f"input_mask: {len(resolved)} frozen positions")
        return resolved

    _fail_positions(
        f"input_mask must be null, a list of indices, or a dict with 'ranges'. Got: {type(mask_cfg).__name__}"
    )


def validate_protected_positions(positions: list[int], design_length: int) -> list[int]:
    """Return *positions* once every one of them lies inside a design of *design_length*.

    Raises:
        ValueError: A position is negative or at/after ``design_length``.
    """
    out_of_bounds = [index for index in positions if index < 0 or index >= design_length]
    if out_of_bounds:
        _fail_positions(
            f"input_mask contains out-of-range indices for sequence length {design_length}. "
            f"Out-of-bounds indices: {out_of_bounds}"
        )
    return positions


def window_from_frozen(frozen: object, design_length: int) -> tuple[int, int] | None:
    """Recover the design window a run froze everything outside of.

    ``design_window`` and ``input_mask`` are the same statement from either end, and
    only one of them survives into a CLI job. All-editable masks become ``None``;
    masks with no editable positions or several editable stretches are refused
    because the public constructor cannot represent them as one window.

    Raises:
        ValueError: A recorded position lies outside the design, or the editable
            positions do not form one contiguous window.
    """
    if frozen is None:
        return None
    positions = set(validate_protected_positions(resolve_input_mask(frozen), design_length))
    free = sorted(set(range(design_length)) - positions)
    if len(free) == design_length:
        return None
    if not free or free != list(range(free[0], free[-1] + 1)):
        _fail_positions(
            "Recorded input_mask cannot be represented by one design_window. Replay this job through the CLI."
        )
    return free[0], free[-1]


def _fail_positions(message: str) -> NoReturn:
    logger.error(message)
    raise ValueError(message)
