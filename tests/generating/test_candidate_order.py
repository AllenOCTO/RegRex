"""Candidate identity: what the saved numbering means, and how many draws produce it.

Two separate contracts meet in the returned candidates:

- a generation objective scores and sorts them, so the numbering is a *rank*;
- without one they are draws from the fitted distribution, so the numbering is only
  a *sample* index and must not be presented as a ranking.
"""

from pathlib import Path

import pytest
import torch

from regrex.data.inputs.sequences import YamlSequenceProvider
from regrex.generating._ledidi import ledidi_with_callback
from regrex.generating.generator import (
    CANDIDATE_ORDER_RANK,
    CANDIDATE_ORDER_SAMPLE,
    SequenceGenerator,
)
from regrex.generating.objectives import MeanOnStrength, WeightedCompositeObjective
from regrex.utils.generation_output_utils import parse_design_fasta

_LENGTH = 8


class _DistinguishableOracle(torch.nn.Module):
    """Scores a candidate by its G+C count, so distinct candidates get distinct scores."""

    target_names = ["gc"]

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))

    def predict_on_design(self, x, padding_mode="random", reduce="mean", target_tracks=None, species=None, **_):
        gc = x[:, 1:3, :].sum(dim=(1, 2), keepdim=False)
        return (gc * self.scale).reshape(-1, 1)

    def eval(self):
        return self

    def to(self, device):
        return self


class _CountingDesigner:
    """Fake Ledidi designer: records every draw and returns a fixed-size batch."""

    def __init__(self, batch_size: int):
        self.batch_size = batch_size
        self.calls = 0
        self.best_weights_restored = False

    def fit_transform(self, X, y_bar, edit_reference=None, *, content_mask=None):
        self.best_weights_restored = True
        # Shaped like the real optimizer's retained batch, so no test can read a
        # singleton contract out of the fake.
        return torch.zeros(self.batch_size, 4, _LENGTH)

    def __call__(self, X):
        if not self.best_weights_restored:
            raise AssertionError("samples were drawn before the best weights were restored")
        self.calls += 1
        batch = torch.zeros(self.batch_size, 4, _LENGTH)
        batch[:, 0, :] = 1.0
        return batch

    def to(self, device):
        return self


class _GCOracle(torch.nn.Module):
    """Differentiable oracle scoring G+C content, so raising it is a real optimization."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, 1:3, :].sum(dim=(1, 2)).reshape(-1, 1)


class _FlatOracle(torch.nn.Module):
    """Predicts a constant, so no edit can improve the loss and nothing is retained."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.sum() * 0.0).reshape(1, 1).expand(x.shape[0], 1)


def _sequences(*seqs: str) -> YamlSequenceProvider:
    return YamlSequenceProvider(list(seqs))


def _one_hot(seq: str) -> torch.Tensor:
    index = {"A": 0, "C": 1, "G": 2, "T": 3}
    out = torch.zeros(1, 4, len(seq))
    for position, base in enumerate(seq):
        out[0, index[base], position] = 1.0
    return out


# ---------------------------------------------------------------------------
# Draw counts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("n_samples", "batch_size", "expected_calls"),
    [
        (8, 4, 2),  # exact multiple: no extra batch
        (10, 4, 3),  # remainder: one partial batch
        (1, 4, 1),
        (9, 3, 3),  # exact multiple again, larger batch count
    ],
)
def test_draw_count_is_ceiling_division(monkeypatch, n_samples, batch_size, expected_calls):
    designer = _CountingDesigner(batch_size)
    monkeypatch.setattr(
        "regrex.generating._ledidi.LedidiWithCallback",
        lambda *args, **kwargs: designer,
    )

    out = ledidi_with_callback(
        model=torch.nn.Identity(),
        X=torch.zeros(1, 4, _LENGTH),
        y_bar=torch.zeros(1, 1),
        n_samples=n_samples,
        batch_size=batch_size,
        device="cpu",
    )

    assert designer.calls == expected_calls
    assert out.shape[0] == n_samples


def test_samples_come_from_the_restored_best_distribution(monkeypatch):
    designer = _CountingDesigner(2)
    monkeypatch.setattr(
        "regrex.generating._ledidi.LedidiWithCallback",
        lambda *args, **kwargs: designer,
    )

    ledidi_with_callback(
        model=torch.nn.Identity(),
        X=torch.zeros(1, 4, _LENGTH),
        y_bar=torch.zeros(1, 1),
        n_samples=4,
        batch_size=2,
        device="cpu",
    )

    assert designer.best_weights_restored


def test_repeats_multiply_the_candidates(monkeypatch):
    designers = [_CountingDesigner(2) for _ in range(3)]
    made = iter(designers)
    monkeypatch.setattr(
        "regrex.generating._ledidi.LedidiWithCallback",
        lambda *args, **kwargs: next(made),
    )

    out = ledidi_with_callback(
        model=torch.nn.Identity(),
        X=torch.zeros(1, 4, _LENGTH),
        y_bar=torch.zeros(1, 1),
        n_repeats=3,
        n_samples=2,
        batch_size=2,
        device="cpu",
    )

    assert out.shape[0] == 6, "three repeats of two samples"
    assert [d.calls for d in designers] == [1, 1, 1]


def test_without_n_samples_no_fresh_draws_are_taken(monkeypatch):
    designer = _CountingDesigner(4)
    monkeypatch.setattr(
        "regrex.generating._ledidi.LedidiWithCallback",
        lambda *args, **kwargs: designer,
    )

    ledidi_with_callback(
        model=torch.nn.Identity(),
        X=torch.zeros(1, 4, _LENGTH),
        y_bar=torch.zeros(1, 1),
        batch_size=4,
        device="cpu",
    )

    assert designer.calls == 0, "the optimized result must not be replaced by fresh draws"


def test_without_n_samples_the_retained_optimization_batch_is_returned():
    """The real optimizer keeps every sequence in the improving batch, not one winner."""
    torch.manual_seed(0)
    start = _one_hot("A" * _LENGTH)

    out = ledidi_with_callback(
        model=_GCOracle(),
        X=start,
        y_bar=torch.full((1, 1), float(_LENGTH)),  # all G/C, far from the all-A start
        batch_size=4,
        max_iter=20,
        lr=1.0,
        device="cpu",
        verbose=False,
    )

    assert out.shape == (4, 4, _LENGTH), "n_samples=null returns batch_size candidates"
    assert not torch.equal(out[0].cpu(), start[0]), "the batch must come from an improving iteration"


def test_without_improvement_the_input_sequence_is_returned():
    """Nothing beats the starting point, so the one input sequence comes back."""
    torch.manual_seed(0)
    start = _one_hot("A" * _LENGTH)

    out = ledidi_with_callback(
        model=_FlatOracle(),
        X=start,
        y_bar=torch.zeros(1, 1),
        batch_size=4,
        max_iter=20,
        lr=1.0,
        device="cpu",
        verbose=False,
    )

    assert out.shape == (1, 4, _LENGTH)
    assert torch.equal(out.cpu(), start)


@pytest.mark.parametrize("n_samples", [0, -1, 2.5, "4"])
def test_invalid_sample_counts_are_rejected(n_samples):
    with pytest.raises(ValueError, match="n_samples must be a positive integer"):
        ledidi_with_callback(
            model=torch.nn.Identity(),
            X=torch.zeros(1, 4, _LENGTH),
            y_bar=torch.zeros(1, 1),
            n_samples=n_samples,
            device="cpu",
        )


# ---------------------------------------------------------------------------
# Naming and content of the saved candidates
# ---------------------------------------------------------------------------
def _generator(tmp_path: Path, objective) -> SequenceGenerator:
    return SequenceGenerator(
        models=[_DistinguishableOracle()],
        sequence_provider=_sequences("A" * _LENGTH),
        target_configs=[
            {
                "track_targets": {"gc": 4.0},
                "sparsity_mode": "ignore",
                "fuzzy_match": False,
                "species": "human",
                "reduce": "mean",
            }
        ],
        device="cpu",
        method_params={"batch_size": 3},
        output_path=str(tmp_path),
        generation_objective=objective,
    )


def _run_with_candidates(monkeypatch, generator: SequenceGenerator, candidates: list[str]):
    """Run generate() with a fixed, distinguishable candidate batch."""
    stacked = torch.cat([_one_hot(seq) for seq in candidates], dim=0)
    monkeypatch.setattr(
        "regrex.generating._ledidi.ledidi_with_callback",
        lambda *args, **kwargs: [stacked, None],
    )
    return generator.generate()


# Increasing G+C content, so the oracle score strictly increases down the list.
_CANDIDATES = ["AAAAAAAA", "AAAAAAAG", "AAAAAGGG", "AAGGGGGG"]


def test_unranked_candidates_are_named_samples_in_draw_order(monkeypatch, tmp_path):
    results = _run_with_candidates(monkeypatch, _generator(tmp_path, objective=None), _CANDIDATES)

    assert results["candidate_order"] == CANDIDATE_ORDER_SAMPLE
    names = sorted(p.name for p in tmp_path.glob("designed_sequence_*.txt"))
    assert names == [f"designed_sequence_sample{i}.txt" for i in range(1, 5)]
    assert not list(tmp_path.glob("*rank*"))

    # Draw order is preserved: file i holds candidate i.
    for i, expected in enumerate(_CANDIDATES, start=1):
        text = (tmp_path / f"designed_sequence_sample{i}.txt").read_text()
        assert f"Sample {i}/4" in text
        assert "Rank" not in text
        assert expected in text


def test_ranked_candidates_are_sorted_and_named_ranks(monkeypatch, tmp_path):
    objective = WeightedCompositeObjective([MeanOnStrength(weight=1.0)])
    results = _run_with_candidates(monkeypatch, _generator(tmp_path, objective=objective), _CANDIDATES)

    assert results["candidate_order"] == CANDIDATE_ORDER_RANK
    names = sorted(p.name for p in tmp_path.glob("designed_sequence_*.txt"))
    assert names == [f"designed_sequence_rank{i}.txt" for i in range(1, 5)]
    assert not list(tmp_path.glob("*sample*"))

    # The objective rewards higher predictions, so the most GC-rich candidate ranks first.
    ranked = [(tmp_path / f"designed_sequence_rank{i}.txt").read_text() for i in range(1, 5)]
    assert _CANDIDATES[-1] in ranked[0]
    assert _CANDIDATES[0] in ranked[-1]
    losses = results["objective_losses"].tolist()
    assert losses == sorted(losses), "candidates must be saved in ascending objective loss"


@pytest.mark.parametrize("ranked", [False, True])
def test_fasta_records_the_candidate_order_for_readers(monkeypatch, tmp_path, ranked):
    objective = WeightedCompositeObjective([MeanOnStrength(weight=1.0)]) if ranked else None
    _run_with_candidates(monkeypatch, _generator(tmp_path, objective=objective), _CANDIDATES)

    expected = CANDIDATE_ORDER_RANK if ranked else CANDIDATE_ORDER_SAMPLE
    assert f">candidate order: {expected}" in (tmp_path / "sequences.fasta").read_text()

    frame = parse_design_fasta(str(tmp_path / "sequences.fasta"))
    assert set(frame["candidate_order"]) == {expected}
    assert list(frame["design_id"]) == [1, 2, 3, 4]


def test_single_candidate_keeps_the_plain_filename(monkeypatch, tmp_path):
    _run_with_candidates(monkeypatch, _generator(tmp_path, objective=None), _CANDIDATES[:1])

    assert (tmp_path / "designed_sequence.txt").exists()
    assert not list(tmp_path.glob("designed_sequence_*.txt"))
