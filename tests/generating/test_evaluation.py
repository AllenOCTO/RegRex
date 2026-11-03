"""Scoring and ordering finished candidates, apart from producing them.

These exercise the step that used to be inlined in ``generate()``, where it could
only be reached by running a whole optimization. The interesting cases — a tie, a
budget that has to travel with its candidates, a mismatched permutation — are now
reachable directly.
"""

import pytest
import torch

from regrex.generating._composition import resolve_preset
from regrex.generating.edit_policy import HardEditBudget
from regrex.generating.evaluation import (
    CandidateScores,
    predict_designs,
    rank_candidates,
    reorder,
    score_candidates,
)
from regrex.generating.loss_composition import NormalizedLossComposition
from regrex.models.dilated_cnn import create_dilated_cnn
from regrex.utils.global_state import preserved_module_state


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


# ``predict_designs`` runs the caller's oracle. These cover the two halves of that:
# it must predict under inference semantics, and it must not keep the oracle.


def _deterministic_fill():
    """The ``n`` preset: flanks that are the same every draw, so dropout is the only variable."""
    return resolve_preset("fill", "n")


def _dropout_oracle(length=64):
    """A tiny oracle whose output changes between dropout draws, so training mode shows."""
    torch.manual_seed(0)
    return create_dilated_cnn(
        ["cellA"],
        input_length=length,
        output_bins=1,
        first_conv_activation={"_target_": "torch.nn.GELU"},
        first_conv_pool=None,
        filter_size=3,
        activation={"_target_": "torch.nn.ReLU"},
        normalization=None,
        dense_bias=True,
        first_conv_filters=8,
        first_conv_filter_size=5,
        first_conv_normalization=None,
        first_conv_dropout={"_target_": "torch.nn.Dropout", "p": 0.5},
        n_dil_layers=1,
        num_filters=8,
        dropout={"_target_": "torch.nn.Dropout", "p": 0.5},
        output_activation={"_target_": "torch.nn.Softplus"},
    )


def test_a_dropout_oracle_predicts_the_same_design_the_same_way_twice():
    """No-grad alone leaves dropout dropping units, so two predictions disagreed."""
    oracle = _dropout_oracle()
    oracle.train()
    designs = ["ACGT" * 16]

    first = predict_designs(oracle, designs, fill=_deterministic_fill())
    second = predict_designs(oracle, designs, fill=_deterministic_fill())

    assert torch.allclose(first, second, atol=1e-7)


def test_predicting_hands_a_training_mode_oracle_back_in_training_mode():
    oracle = _dropout_oracle()
    oracle.train()

    predict_designs(oracle, ["ACGT" * 16], fill=_deterministic_fill())

    assert oracle.training
    assert all(module.training for module in oracle.modules())


def test_a_failed_prediction_still_hands_the_oracle_back():
    """The failure has to happen inside the model, after its modes were changed.

    Failing validation first leaves the restoration path unexercised: the oracle is
    handed back untouched because nothing had touched it yet.
    """
    oracle = _dropout_oracle()
    oracle.train()
    mixed = next(iter(oracle.children()))
    mixed.eval()  # a mixed state, so restoring "to training" is not enough
    for parameter in oracle.parameters():
        parameter.requires_grad_(True)

    def explode(*_args, **_kwargs):
        raise RuntimeError("the oracle failed mid-batch")

    oracle.predict_on_design = explode

    with pytest.raises(RuntimeError, match="mid-batch"):
        predict_designs(oracle, ["ACGT" * 16], fill=_deterministic_fill())

    assert oracle.training
    assert not mixed.training
    assert all(parameter.requires_grad for parameter in oracle.parameters())


def test_a_borrowed_module_comes_back_on_the_device_it_arrived_on():
    """The generator moves the oracle to the device it picked; the caller keeps theirs.

    Uses the meta device so the restoration path runs the same way on any machine:
    what is being checked is that the device is captured and put back, not CUDA.
    """
    module = torch.nn.Linear(2, 2, device="meta")

    with preserved_module_state([module]):
        module.to_empty(device="cpu")
        assert next(module.parameters()).device.type == "cpu"

    assert next(module.parameters()).device.type == "meta"
