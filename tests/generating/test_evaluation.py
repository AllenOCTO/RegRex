"""Scoring and ordering finished candidates, apart from producing them.

These exercise the step that used to be inlined in ``generate()``, where it could
only be reached by running a whole optimization. The interesting cases — a tie, a
budget that has to travel with its candidates, a mismatched permutation — are now
reachable directly.
"""

import pytest
import torch

from regrex.generating.edit_policy import HardEditBudget
from regrex.generating.evaluation import (
    CandidateScores,
    rank_candidates,
    reorder,
    score_candidates,
)
from regrex.generating.loss_composition import NormalizedLossComposition


class _Objective:
    """Stands in for the prepared generation objective, which only has to answer two calls."""

    def __init__(self, losses, components=None):
        self.losses = torch.tensor(losses)
        self.components = components or {"all_on": torch.tensor(losses)}
        self.seen_targets = None

    def per_sequence_loss(self, predictions, targets):
        self.seen_targets = targets
        return self.losses

    def component_per_sequence_losses(self, predictions, _targets):
        return self.components


def _predictions(n=4):
    return torch.zeros(n, 1)


def _scores(ranking_loss, contributions=None):
    values = torch.tensor(ranking_loss)
    return CandidateScores(
        objective_losses=values,
        component_losses={"all_on": values},
        ranking_loss=values,
        contributions=contributions,
    )


# --------------------------------------------------------------------------- #
# Scoring measures; it does not decide an order
# --------------------------------------------------------------------------- #


def test_objective_loss_is_what_a_plain_run_ranks_by():
    scores = score_candidates(_Objective([0.3, 0.1]), _predictions(2), torch.zeros(2, 1))

    assert scores.ranking_loss.tolist() == pytest.approx([0.3, 0.1])
    assert scores.objective_losses.tolist() == pytest.approx([0.3, 0.1])
    assert scores.contributions is None


def test_component_losses_are_kept_so_a_score_can_be_read_back():
    objective = _Objective([0.3], components={"all_on": torch.tensor([0.2]), "quiet_off": torch.tensor([0.1])})

    scores = score_candidates(objective, _predictions(1), torch.zeros(1, 1))

    assert sorted(scores.component_losses) == ["all_on", "quiet_off"]


def test_ledidi_targets_are_passed_through_untouched():
    """A threshold-free objective ignores them, but scoring must not invent them."""
    objective = _Objective([0.1])
    targets = torch.full((1, 1), 7.0)

    score_candidates(objective, _predictions(1), targets)

    assert torch.equal(objective.seen_targets, targets)


def test_candidate_count_is_the_scores_length():
    assert len(score_candidates(_Objective([0.1, 0.2, 0.3]), _predictions(3), torch.zeros(3, 1))) == 3


# --------------------------------------------------------------------------- #
# Pricing edits in changes what is ranked
# --------------------------------------------------------------------------- #


def test_composing_edits_in_replaces_the_ranking_loss():
    balance = NormalizedLossComposition(output_weight=0.5, edit_budget_fraction=0.5)

    scores = score_candidates(
        _Objective([0.4, 0.4]),
        _predictions(2),
        torch.zeros(2, 1),
        loss_balance=balance,
        edit_fractions=torch.tensor([0.05, 0.45]),
    )

    # Equal objective loss, different edit cost: the composed total separates them.
    assert scores.ranking_loss[0] < scores.ranking_loss[1]
    assert scores.objective_losses.tolist() == pytest.approx([0.4, 0.4])


def test_the_composed_breakdown_is_reported_in_full():
    balance = NormalizedLossComposition(output_weight=0.5, edit_budget_fraction=0.5)

    scores = score_candidates(
        _Objective([0.4]),
        _predictions(1),
        torch.zeros(1, 1),
        loss_balance=balance,
        edit_fractions=torch.tensor([0.1]),
    )

    assert sorted(scores.contributions) == [
        "edit_fraction",
        "normalized_input_loss",
        "normalized_output_loss",
        "total_loss",
        "weighted_input_contribution",
        "weighted_output_contribution",
    ]


def test_pricing_edits_without_saying_how_many_fails():
    balance = NormalizedLossComposition(output_weight=0.5, edit_budget_fraction=0.5)

    with pytest.raises(ValueError, match="edit_fractions"):
        score_candidates(_Objective([0.4]), _predictions(1), torch.zeros(1, 1), loss_balance=balance)


# --------------------------------------------------------------------------- #
# Ranking is a decision, returned rather than applied
# --------------------------------------------------------------------------- #


def test_ranking_puts_the_lowest_loss_first():
    assert rank_candidates(_scores([0.3, 0.1, 0.2])).tolist() == [1, 2, 0]


def test_ranking_returns_the_permutation_not_the_sorted_values():
    """The permutation says which draw each rank came from; sorted values do not."""
    order = rank_candidates(_scores([0.3, 0.1, 0.2]))

    assert sorted(order.tolist()) == [0, 1, 2]


def test_tied_candidates_keep_the_order_they_were_produced_in():
    """An unstable sort would shuffle ties, so the same run could rank differently."""
    assert rank_candidates(_scores([0.5, 0.5, 0.5, 0.5])).tolist() == [0, 1, 2, 3]


def test_a_tie_among_some_candidates_still_sorts_the_rest():
    assert rank_candidates(_scores([0.5, 0.1, 0.5])).tolist() == [1, 0, 2]


# --------------------------------------------------------------------------- #
# Reordering moves every per-candidate array together
# --------------------------------------------------------------------------- #


def _reorderable(n=3):
    sequences = torch.arange(n).reshape(n, 1, 1).float()
    predictions = torch.arange(n).reshape(n, 1).float() * 10
    scores = CandidateScores(
        objective_losses=torch.tensor([0.3, 0.1, 0.2]),
        component_losses={"all_on": torch.tensor([3.0, 1.0, 2.0])},
        ranking_loss=torch.tensor([0.3, 0.1, 0.2]),
        contributions={"edit_fraction": torch.tensor([0.3, 0.1, 0.2])},
    )
    return sequences, predictions, scores


def test_sequences_and_predictions_follow_the_same_order():
    sequences, predictions, scores = _reorderable()

    moved_sequences, moved_predictions, _, _ = reorder(
        rank_candidates(scores), sequences=sequences, predictions=predictions, scores=scores
    )

    assert moved_sequences.reshape(-1).tolist() == [1, 2, 0]
    assert moved_predictions.reshape(-1).tolist() == [10, 20, 0]


def test_every_score_array_moves_with_its_candidate():
    sequences, predictions, scores = _reorderable()

    _, _, moved, _ = reorder(rank_candidates(scores), sequences=sequences, predictions=predictions, scores=scores)

    assert moved.objective_losses.tolist() == pytest.approx([0.1, 0.2, 0.3])
    assert moved.component_losses["all_on"].tolist() == pytest.approx([1.0, 2.0, 3.0])
    assert moved.contributions["edit_fraction"].tolist() == pytest.approx([0.1, 0.2, 0.3])


def test_a_run_without_a_composed_breakdown_reorders_anyway():
    sequences, predictions, _ = _reorderable()
    scores = _scores([0.3, 0.1, 0.2])

    _, _, moved, _ = reorder(rank_candidates(scores), sequences=sequences, predictions=predictions, scores=scores)

    assert moved.contributions is None


def test_the_edit_budgets_per_candidate_facts_follow_their_candidates():
    sequences, predictions, scores = _reorderable()
    budget = HardEditBudget(
        fraction=0.5,
        allowance=32,
        candidate_counts=torch.tensor([30, 10, 20]),
        feasible=torch.tensor([True, True, True]),
        retained_indices=torch.tensor([0, 1, 2]),
    )

    _, _, _, moved = reorder(
        rank_candidates(scores), sequences=sequences, predictions=predictions, scores=scores, budget=budget
    )

    assert moved.candidate_counts.tolist() == [10, 20, 30]
    assert moved.retained_indices.tolist() == [1, 2, 0]


def test_the_budgets_run_wide_facts_are_not_per_candidate_and_do_not_move():
    sequences, predictions, scores = _reorderable()
    budget = HardEditBudget(
        fraction=0.5,
        allowance=32,
        candidate_counts=torch.tensor([30, 10, 20]),
        feasible=torch.tensor([True, True, True]),
        retained_indices=torch.tensor([0, 1, 2]),
    )

    _, _, _, moved = reorder(
        rank_candidates(scores), sequences=sequences, predictions=predictions, scores=scores, budget=budget
    )

    assert (moved.fraction, moved.allowance) == (0.5, 32)


def test_a_run_without_an_edit_budget_reorders_anyway():
    sequences, predictions, scores = _reorderable()

    _, _, _, moved = reorder(rank_candidates(scores), sequences=sequences, predictions=predictions, scores=scores)

    assert moved is None


def test_a_permutation_of_the_wrong_length_is_rejected():
    sequences, predictions, scores = _reorderable()

    with pytest.raises(ValueError, match="2 entries for 3 candidates"):
        reorder(torch.tensor([0, 1]), sequences=sequences, predictions=predictions, scores=scores)
