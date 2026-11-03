"""Score finished candidates and put them in an order, apart from producing them.

Producing a sequence and judging it are different jobs. The generation objective
cannot leave the generator — it *is* the loss Ledidi optimizes — but everything
that happens to candidates once optimization has stopped belongs here:

* :func:`score_candidates` measures each finished candidate. Only the generator
  holds the prepared objective and the predictions at that moment, so it is the
  generator that calls this; the numbers are evidence of the run and go into its
  record either way.
* :func:`rank_candidates` turns those numbers into an order. That is a decision,
  not a measurement, and it is separable: the same scores support a different
  order whenever the comparison changes.
* :func:`reorder` applies one permutation to everything that is per-candidate,
  in one place. Scattering ``index_select`` calls through the generator is what
  previously lost the draw each candidate came from.

Ordering *across* runs is deliberately absent. Two runs' objective losses are
comparable only if they were scored against the same objective, which nothing
here can check, so a collection hands back a table and the researcher decides.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Protocol

import torch

from regrex.generating.edit_policy import HardEditBudget
from regrex.generating.loss_composition import NormalizedLossComposition
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

#: Keys of the composed-loss breakdown, in the order they are reported.
_CONTRIBUTION_NAMES = (
    "edit_fraction",
    "normalized_output_loss",
    "normalized_input_loss",
    "weighted_output_contribution",
    "weighted_input_contribution",
    "total_loss",
)


class ScorableObjective(Protocol):
    """What :func:`score_candidates` needs of a prepared generation objective.

    Stated as a protocol rather than the concrete class so the split is real: this
    module depends on two calls, not on how the generator prepares them.
    """

    def per_sequence_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor: ...

    def component_per_sequence_losses(
        self, predictions: torch.Tensor, targets: torch.Tensor
    ) -> dict[str, torch.Tensor]: ...


@dataclass(frozen=True)
class CandidateScores:
    """What a run measured about each finished candidate.

    ``objective_losses`` is the generation objective's loss per candidate and
    ``component_losses`` its named parts, so a candidate's score can be read
    back as the sum of what drove it. ``contributions`` is present only when a
    :class:`~regrex.generating.loss_composition.NormalizedLossComposition`
    blended the objective with edit cost, and holds that blend's terms.

    ``ranking_loss`` is the single number an ordering would sort by: the
    objective loss alone, or the composed total when edits are priced in. It is
    stated rather than re-derived so that what was ranked is never in doubt.

    Every tensor has one entry per candidate, in the same order.
    """

    objective_losses: torch.Tensor
    component_losses: Mapping[str, torch.Tensor]
    ranking_loss: torch.Tensor
    contributions: Mapping[str, torch.Tensor] | None = None

    def __len__(self) -> int:
        return int(self.objective_losses.shape[0])


def score_candidates(
    objective_loss: ScorableObjective,
    predictions: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_balance: NormalizedLossComposition | None = None,
    edit_fractions: torch.Tensor | None = None,
) -> CandidateScores:
    """Measure each finished candidate under the objective that produced it.

    Args:
        objective_loss: The prepared generation objective, which answers
            ``per_sequence_loss`` and ``component_per_sequence_losses``.
        predictions: Oracle predictions for the candidates, ``(N, ...)``.
        targets: Ledidi's targets, passed through unchanged; a threshold-free
            objective ignores them.
        loss_balance: Blends the objective with edit cost when given, which then
            decides ``ranking_loss``.
        edit_fractions: Fraction of the design each candidate changed, required
            by *loss_balance* and ignored without it.

    Raises:
        ValueError: *loss_balance* is given without *edit_fractions*.
    """
    objective_losses = objective_loss.per_sequence_loss(predictions, targets)
    component_losses = objective_loss.component_per_sequence_losses(predictions, targets)

    if loss_balance is None:
        return CandidateScores(
            objective_losses=objective_losses,
            component_losses=component_losses,
            ranking_loss=objective_losses,
        )

    if edit_fractions is None:
        message = (
            "loss_balance prices edits into the ranking, so edit_fractions must say what fraction of "
            "the design each candidate changed."
        )
        logger.error(message)
        raise ValueError(message)

    composed = loss_balance.compose(objective_losses, edit_fractions)
    contributions = {
        "edit_fraction": edit_fractions,
        "normalized_output_loss": composed.normalized_output_loss,
        "normalized_input_loss": composed.normalized_input_loss,
        "weighted_output_contribution": composed.weighted_output_contribution,
        "weighted_input_contribution": composed.weighted_input_contribution,
        "total_loss": composed.total_loss,
    }
    return CandidateScores(
        objective_losses=objective_losses,
        component_losses=component_losses,
        ranking_loss=composed.total_loss,
        contributions=contributions,
    )


def rank_candidates(scores: CandidateScores) -> torch.Tensor:
    """Return the permutation that puts the candidates best first.

    The sort is stable, so candidates that score identically keep the order they
    were produced in rather than being shuffled by an arbitrary tie-break.

    The permutation is the return value, not a side effect: it says which draw
    each ranked position came from, and that mapping is the only order that does
    not change when the scoring does.
    """
    return torch.argsort(scores.ranking_loss, stable=True)


def reorder(
    order: torch.Tensor,
    *,
    sequences: torch.Tensor,
    predictions: torch.Tensor,
    scores: CandidateScores,
    budget: HardEditBudget | None = None,
) -> tuple[torch.Tensor, torch.Tensor, CandidateScores, HardEditBudget | None]:
    """Apply one permutation to everything that is per-candidate.

    Every per-candidate array has to move together or a row stops describing its
    own candidate, so they are reordered here rather than wherever each happens
    to be built.

    Returns:
        The reordered sequences, predictions, scores and edit budget.

    Raises:
        ValueError: *order* does not have one entry per candidate.
    """
    expected = int(sequences.shape[0])
    if int(order.shape[0]) != expected:
        message = f"order has {int(order.shape[0])} entries for {expected} candidates."
        logger.error(message)
        raise ValueError(message)

    reordered_scores = CandidateScores(
        objective_losses=_take(scores.objective_losses, order),
        component_losses={name: _take(value, order) for name, value in scores.component_losses.items()},
        ranking_loss=_take(scores.ranking_loss, order),
        contributions=(
            None
            if scores.contributions is None
            else {name: _take(value, order) for name, value in scores.contributions.items()}
        ),
    )
    return (
        _take(sequences, order),
        _take(predictions, order),
        reordered_scores,
        None if budget is None else _reorder_budget(budget, order),
    )


def _reorder_budget(budget: HardEditBudget, order: torch.Tensor) -> HardEditBudget:
    """Keep the budget's per-candidate facts aligned with the candidates.

    ``fraction`` and ``allowance`` describe the run, not a candidate, so they are
    carried over unchanged.
    """
    return replace(
        budget,
        candidate_counts=_take(budget.candidate_counts, order),
        feasible=_take(budget.feasible, order),
        retained_indices=_take(budget.retained_indices, order),
    )


def _take(values: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Select along the candidate axis, moving the index to the tensor's device."""
    return values.index_select(0, order.to(values.device))
