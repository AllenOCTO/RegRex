"""Persistent integer budgets share fractional accounting and content geometry."""

import pytest
import torch

from regrex.generating.edit_policy import EditAccounting
from regrex.utils.sequence_encoding import seq_to_one_hot_torch


def _batch(*sequences: str) -> torch.Tensor:
    return torch.stack([seq_to_one_hot_torch(sequence) for sequence in sequences])


@pytest.mark.parametrize("cap,expected", [(0, [0]), (1, [0, 1, 1]), (4, [0, 1, 1, 2])])
def test_integer_budget_counts_substitutions_against_original(cap: int, expected: list[int]) -> None:
    accounting = EditAccounting(_batch("AAAA"))
    # Changing C to G at position 0 remains one edit; reverting to A is zero.
    candidates = _batch("AAAA", "CAAA", "GAAA", "GCAA")
    retained, budget = accounting.apply_hard_budget(candidates, None, max_edits=cap)
    assert budget is not None
    assert budget.max_edits == cap
    assert budget.fraction is None
    assert budget.allowance == cap
    assert budget.candidate_counts.tolist() == expected
    torch.testing.assert_close(retained, candidates[budget.retained_indices])


@pytest.mark.parametrize("cap", [True, False, -1, 1.5, 1.0, "1"])
def test_invalid_integer_budget_is_rejected(cap: object) -> None:
    with pytest.raises(ValueError, match="max_edits"):
        EditAccounting(_batch("AAAA")).apply_hard_budget(_batch("AAAA"), None, max_edits=cap)


def test_integer_and_fractional_budgets_are_exclusive() -> None:
    with pytest.raises(ValueError, match="both"):
        EditAccounting(_batch("AAAA")).apply_hard_budget(_batch("AAAA"), 0.5, max_edits=1)


def test_integer_budget_uses_authoritative_noncentral_content_mask() -> None:
    mask = torch.tensor([[False, True, True, False]])
    accounting = EditAccounting(_batch("ACGT"), content_mask=mask)
    candidates = _batch("TCGA", "TAGA", "TAAA")
    retained, budget = accounting.apply_hard_budget(candidates, None, max_edits=1)
    assert budget is not None
    assert budget.candidate_counts.tolist() == [0, 1]
    torch.testing.assert_close(retained, candidates[:2])


def test_fraction_uses_full_design_length_with_restricted_content() -> None:
    mask = torch.tensor([[False, True, True, False]])
    accounting = EditAccounting(_batch("ACGT"), content_mask=mask)
    _, budget = accounting.apply_hard_budget(_batch("AAAT"), 0.5)
    assert budget is not None
    assert budget.allowance == 2
    assert budget.candidate_counts.tolist() == [2]


def test_budget_rejects_empty_feasible_set() -> None:
    with pytest.raises(ValueError, match="No generated candidate.*max_edits=0"):
        EditAccounting(_batch("AAAA")).apply_hard_budget(_batch("CAAA"), None, max_edits=0)
