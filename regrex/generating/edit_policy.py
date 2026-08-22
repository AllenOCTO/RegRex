"""Discrete edit accounting shared by sequence optimization pipelines."""

import math
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from numbers import Real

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
    """Metadata aligned with candidates retained by a strict fractional edit cap.

    ``retained_indices`` records each returned candidate's position in the
    unfiltered optimizer output.
    """

    fraction: float
    allowance: int
    candidate_counts: torch.Tensor
    feasible: torch.Tensor
    retained_indices: torch.Tensor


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


class EditAccounting:
    """Measure discrete edits against one persistent original sequence.

    Args:
        edit_reference: Channels-first one-hot original of shape ``(1, 4, L)``.
    """

    def __init__(self, edit_reference: torch.Tensor) -> None:
        self._validate_reference(edit_reference)
        self._edit_reference = edit_reference.detach().clone()
        self._valid_position_mask = self._position_mask(self._edit_reference)[0]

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
        comparison = self._edit_reference if comparison is None else comparison
        self._validate_comparison(comparison, "comparison")
        self._validate_candidates(candidates)

        candidate_indices = self.discrete_indices(candidates)
        comparison_indices = self.discrete_indices(comparison).expand(candidates.shape[0], -1)
        changed = candidate_indices != comparison_indices
        return (changed & self._valid_position_mask.unsqueeze(0)).sum(dim=1)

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

    def apply_hard_budget(
        self,
        candidates: torch.Tensor,
        hard_edit_budget_fraction: float | None,
    ) -> tuple[torch.Tensor, HardEditBudget | None]:
        """Retain candidates within a cumulative hard edit cap, preserving order.

        A ``None`` cap leaves candidates unfiltered. Budget decisions always use
        the persistent original reference, never a stage initialization.

        Raises:
            ValueError: If no candidate satisfies the configured cap.
        """
        self._validate_candidates(candidates)
        if hard_edit_budget_fraction is None:
            return candidates, None

        fraction = validate_edit_fraction(hard_edit_budget_fraction, "hard_edit_budget_fraction")
        allowance = hard_edit_allowance(fraction, self.design_length)
        candidate_counts = self.edit_counts(candidates)
        feasible = candidate_counts <= allowance
        retained_indices = feasible.nonzero(as_tuple=False).flatten()
        if retained_indices.numel() == 0:
            best_observed = int(candidate_counts.min().item()) if candidate_counts.numel() else None
            msg = (
                "No generated candidate satisfies hard_edit_budget_fraction="
                f"{fraction}; integer edit allowance={allowance}; "
                f"best observed edit count={best_observed}"
            )
            logger.error(msg)
            raise ValueError(msg)

        budget = HardEditBudget(
            fraction=fraction,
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
        if not torch.equal(self._position_mask(comparison)[0], self._valid_position_mask):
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
