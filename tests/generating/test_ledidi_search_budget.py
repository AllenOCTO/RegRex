"""A hard edit cap has to constrain Ledidi's search, not just filter its result.

Issue #630: Ledidi optimized without the budget and the finished candidates were
filtered afterwards, so a campaign cell with a 2-10% cap paid for the whole
optimization and then raised because every candidate was over budget. These tests
run the real optimizer and the real sampler - mocking either would describe a
design that never happened - on an oracle whose unconstrained optimum needs far
more edits than the cap allows.
"""

import pytest
import torch
from ledidi import Ledidi

from regrex.data.inputs.sequences import YamlSequenceProvider
from regrex.generating._ledidi import LedidiWithCallback, ledidi_with_callback
from regrex.generating.generator import SequenceGenerator
from regrex.utils.sequence_encoding import NUC_TO_IDX, NUM_BASES, indices_to_onehot

LENGTH = 40
ORIGINAL = "A" * LENGTH
#: More C than any cap here allows, so the oracle's optimum is always out of reach.
TARGET_C = 10.0


class _CytosineOracle(torch.nn.Module):
    """Predicted signal is the sequence's C count: differentiable and unbounded."""

    target_names = ["track"]

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        return sequences[:, 1, :].sum(dim=1, keepdim=True)

    def predict_on_design(self, sequences: torch.Tensor, **_kwargs: object) -> torch.Tensor:
        return self(sequences)


def _one_hot(sequence: str) -> torch.Tensor:
    """Encode without the production helper, so the expected input is independent."""
    encoded = torch.zeros(1, NUM_BASES, len(sequence))
    for position, base in enumerate(sequence):
        if base != "N":
            encoded[0, "ACGT".index(base), position] = 1.0
    return encoded


def _edited_positions(candidate: torch.Tensor, reference: str = ORIGINAL) -> list[int]:
    """Count edits straight off the tensors, independently of EditAccounting."""
    original = _one_hot(reference)[0]
    return [
        position
        for position in range(candidate.shape[-1])
        if not torch.equal(candidate[:, position].cpu(), original[:, position])
    ]


def _design(tmp_path, **overrides):
    settings = {
        "models": [_CytosineOracle()],
        "sequence_provider": YamlSequenceProvider([ORIGINAL]),
        "target_configs": {"tracks": [0], "signals": [TARGET_C]},
        "method_params": {"l": 0, "batch_size": 8, "n_samples": 4, "lr": 0.5, "verbose": False},
        "max_iter": 40,
        "seed": 7,
        "device": "cpu",
        "output_path": str(tmp_path),
    }
    settings.update(overrides)
    torch.manual_seed(7)
    return SequenceGenerator(**settings).generate()


# --------------------------------------------------------------------------- #
# The capped run has to search, and what it returns has to be usable
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def unconstrained(tmp_path_factory):
    """The same design with no cap: how many edits the optimizer takes when free."""
    return _design(tmp_path_factory.mktemp("free"))


def test_the_unconstrained_optimum_is_out_of_reach_of_the_cap(unconstrained):
    """Without this the capped run below would be trivially satisfiable."""
    counts = [len(_edited_positions(candidate)) for candidate in unconstrained["designed_sequences"]]

    assert min(counts) > 2, counts


def test_a_capped_search_returns_feasible_designs_it_actually_improved(tmp_path):
    """Issue #630: this configuration used to raise after the full optimization."""
    results = _design(tmp_path, hard_edit_budget_fraction=0.05)
    candidates = results["designed_sequences"]
    counts = [len(_edited_positions(candidate)) for candidate in candidates]

    assert len(candidates) == 4
    assert all(count <= 2 for count in counts), counts
    assert max(counts) > 0, "a feasible improvement exists, so a design of nothing is a failed search"
    # The oracle counts C, the reference holds none, and every edit it keeps is one.
    original = float(results["original_predictions"].flatten()[0])
    designed = results["designed_predictions"].flatten().tolist()
    assert original == 0.0
    assert all(value > original for value in designed), designed
    assert results["hard_edit_budget"]["allowance"] == 2
    assert results["hard_edit_budget"]["candidate_counts"].tolist() == counts


def test_the_cap_holds_for_more_candidates_than_one_sampled_batch(tmp_path):
    """The post-fit draws are a second sampling path, and the cap binds there too."""
    results = _design(
        tmp_path,
        hard_edit_budget_fraction=0.1,
        method_params={"l": 0, "batch_size": 2, "n_samples": 6, "lr": 0.5, "verbose": False},
    )
    counts = [len(_edited_positions(candidate)) for candidate in results["designed_sequences"]]

    assert len(counts) == 6
    assert all(count <= 4 for count in counts), counts


# --------------------------------------------------------------------------- #
# Every boundary of the cap itself
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("budget", "allowance"),
    [
        ({"max_edits": 0}, 0),
        ({"hard_edit_budget_fraction": 0.02}, 0),  # floor(0.8): a fraction that rounds away
        ({"hard_edit_budget_fraction": 0.05}, 2),
        ({"hard_edit_budget_fraction": 0.1}, 4),
        ({"max_edits": 1}, 1),
        ({"max_edits": 3}, 3),
    ],
)
def test_each_cap_binds_at_its_own_allowance(tmp_path, budget, allowance):
    results = _design(tmp_path, max_iter=10, **budget)
    counts = [len(_edited_positions(candidate)) for candidate in results["designed_sequences"]]

    assert all(count <= allowance for count in counts), counts
    assert results["hard_edit_budget"]["allowance"] == allowance


def test_a_zero_allowance_returns_the_reference_rather_than_a_design(tmp_path):
    """A cap of nothing is not an error, and it must not look like a successful edit."""
    results = _design(tmp_path, max_iter=10, max_edits=0)

    for candidate in results["designed_sequences"]:
        assert _edited_positions(candidate) == []


def test_no_cap_leaves_the_search_unconstrained(tmp_path, unconstrained):
    """The fix must not change a run that asked for no budget."""
    results = _design(tmp_path)

    torch.testing.assert_close(results["designed_sequences"].cpu(), unconstrained["designed_sequences"].cpu())
    assert results["hard_edit_budget"] is None


def test_the_two_cap_arguments_stay_mutually_exclusive(tmp_path):
    with pytest.raises(ValueError, match="max_edits or max_edit_fraction, not both"):
        _design(tmp_path, max_edits=1, hard_edit_budget_fraction=0.1)


def test_the_cap_and_the_design_window_constrain_the_same_search(tmp_path):
    """Frozen positions keep their base; the cap applies to what is left."""
    window = (10, 19)
    results = _design(
        tmp_path,
        max_edits=3,
        method_params={
            "l": 0,
            "batch_size": 8,
            "n_samples": 4,
            "lr": 0.5,
            "verbose": False,
            "input_mask": [position for position in range(LENGTH) if not window[0] <= position <= window[1]],
        },
    )

    for candidate in results["designed_sequences"]:
        edited = _edited_positions(candidate)
        assert len(edited) <= 3, edited
        assert all(window[0] <= position <= window[1] for position in edited), edited


def test_an_initialization_already_over_budget_is_refused_before_optimizing(tmp_path):
    """Its edits are the stage the caller asked to continue, so they cannot be undone."""
    counting_oracle = _CytosineOracle()
    calls: list[int] = []
    counting_oracle.register_forward_hook(lambda *_: calls.append(1))
    initialization = "CCC" + ORIGINAL[3:]

    with pytest.raises(ValueError, match="makes 3 edits against the persistent reference, above the edit allowance 2"):
        _design(
            tmp_path,
            models=[counting_oracle],
            max_edits=2,
            initialization_sequence_provider=YamlSequenceProvider([initialization]),
        )

    # Only the fixed predictions of the reference and the initialization, never a step.
    assert len(calls) <= 2, calls


def test_a_feasible_initialization_is_accepted_and_keeps_its_cumulative_budget(tmp_path):
    results = _design(
        tmp_path,
        max_iter=10,
        max_edits=2,
        initialization_sequence_provider=YamlSequenceProvider(["C" + ORIGINAL[1:]]),
    )

    for candidate in results["designed_sequences"]:
        assert len(_edited_positions(candidate)) <= 2


# --------------------------------------------------------------------------- #
# The designer itself: staged references, reversal, restarts and sampling
# --------------------------------------------------------------------------- #


def _designer(**overrides) -> LedidiWithCallback:
    settings = {
        "input_loss": torch.nn.L1Loss(reduction="sum"),
        "output_loss": torch.nn.MSELoss(),
        "l": 0,
        "batch_size": 4,
        "max_iter": 20,
        "early_stopping_iter": 50,
        "lr": 0.5,
        "return_history": True,
        "verbose": False,
    }
    settings.update(overrides)
    return LedidiWithCallback(_CytosineOracle(), shape=(NUM_BASES, LENGTH), **settings)


@pytest.mark.parametrize("tau", [0.5, 1.0, 2.0])
def test_budget_priorities_follow_the_hard_sampling_distribution(tau: float) -> None:
    """Temperature changes the relaxation, not which sampled edit is preferred."""
    reference = indices_to_onehot(torch.tensor([[NUC_TO_IDX["A"], NUC_TO_IDX["A"]]])).permute(0, 2, 1)
    logits = torch.tensor([[[0.0, 0.0], [1.0, 0.5], [-2.0, 1.0], [2.0, 0.0]]])
    designer = LedidiWithCallback(
        _CytosineOracle(),
        shape=(NUM_BASES, 2),
        edit_allowance=1,
        batch_size=128,
        max_iter=0,
        tau=tau,
        verbose=False,
    )
    designer.fit_transform(reference, torch.tensor([[1.0]]))
    with torch.no_grad():
        designer.weights.copy_(logits - torch.log(reference + designer.eps))

    # Draw the same real upstream samples with and without projection.
    torch.manual_seed(7)
    uncapped = Ledidi.forward(designer, reference)
    torch.manual_seed(7)
    capped = designer(reference)
    both_cytosine = (uncapped.argmax(dim=1) == NUC_TO_IDX["C"]).all(dim=1)
    assert both_cytosine.any(), "the draw must include candidates whose two C edits compete"

    # C-minus-A is 0.153 > 0.102, but scaling logits by tau=0.5 reverses it.
    expected = indices_to_onehot(torch.tensor([[NUC_TO_IDX["C"], NUC_TO_IDX["A"]]])).permute(0, 2, 1)
    torch.testing.assert_close(capped[both_cytosine], expected.expand_as(capped[both_cytosine]))


def test_a_staged_run_spends_its_budget_against_the_persistent_reference() -> None:
    """The stage initialization already holds one of the two edits allowed."""
    torch.manual_seed(7)
    designer = _designer(edit_allowance=2)

    best, _ = designer.fit_transform(
        _one_hot("C" + ORIGINAL[1:]),
        torch.tensor([[TARGET_C]]),
        edit_reference=_one_hot(ORIGINAL),
    )

    for candidate in best:
        assert len(_edited_positions(candidate)) <= 2


def test_a_staged_edit_can_be_reverted_inside_the_budget() -> None:
    """Driving the oracle back to the reference must be able to undo the stage's edit."""
    torch.manual_seed(7)
    designer = _designer(edit_allowance=1, max_iter=40)

    best, _ = designer.fit_transform(
        _one_hot("C" + ORIGINAL[1:]),
        torch.tensor([[0.0]]),  # the reference's own prediction: revert, do not add
        edit_reference=_one_hot(ORIGINAL),
    )

    assert any(_edited_positions(candidate) == [] for candidate in best)


def test_every_restart_is_capped_against_the_same_reference() -> None:
    torch.manual_seed(7)
    candidates = ledidi_with_callback(
        _CytosineOracle(),
        _one_hot(ORIGINAL),
        torch.tensor([[TARGET_C]]),
        edit_allowance=2,
        device="cpu",
        n_repeats=3,
        n_samples=2,
        input_loss=torch.nn.L1Loss(reduction="sum"),
        output_loss=torch.nn.MSELoss(),
        l=0,
        batch_size=4,
        max_iter=20,
        early_stopping_iter=50,
        lr=0.5,
        verbose=False,
    )

    assert candidates.shape[0] == 6
    for candidate in candidates:
        assert len(_edited_positions(candidate)) <= 2


def _capped_draw(**overrides) -> torch.Tensor:
    return ledidi_with_callback(
        _CytosineOracle(),
        _one_hot(ORIGINAL),
        torch.tensor([[TARGET_C]]),
        edit_allowance=2,
        device="cpu",
        n_samples=4,
        input_loss=torch.nn.L1Loss(reduction="sum"),
        output_loss=torch.nn.MSELoss(),
        l=0,
        batch_size=4,
        max_iter=10,
        early_stopping_iter=50,
        lr=0.5,
        verbose=False,
        **overrides,
    )


def test_the_same_seed_designs_the_same_capped_candidates() -> None:
    torch.manual_seed(11)
    first = _capped_draw()
    torch.manual_seed(11)
    second = _capped_draw()

    torch.testing.assert_close(first, second)


def test_a_repeated_call_advances_the_random_stream() -> None:
    """Sampling consumes the global stream, so a second call is a different draw."""
    torch.manual_seed(11)
    first = _capped_draw()
    second = _capped_draw()

    assert not torch.equal(first, second)


@pytest.mark.parametrize(
    "diagnostics",
    [{"callback": lambda *_args, **_kwargs: None}, {"trajectory_interval": 1}],
    ids=["callback", "trajectory"],
)
def test_reporting_does_not_change_what_the_capped_search_samples(diagnostics) -> None:
    torch.manual_seed(11)
    plain = _capped_draw()
    torch.manual_seed(11)
    observed = _capped_draw(**diagnostics)
    if isinstance(observed, list):
        observed = observed[0]

    torch.testing.assert_close(plain, observed)


def test_sampling_before_the_reference_is_bound_is_refused() -> None:
    """The allowance is meaningless until fit_transform names what it counts against."""
    designer = _designer(edit_allowance=1)

    with pytest.raises(RuntimeError, match="fit_transform binds the edit allowance"):
        designer(_one_hot(ORIGINAL))


@pytest.mark.parametrize("allowance", [-1, 1.5, True, "1"])
def test_an_allowance_that_is_not_a_count_is_refused(allowance: object) -> None:
    with pytest.raises(ValueError, match="edit_allowance must be a nonnegative integer or null"):
        _designer(edit_allowance=allowance)
