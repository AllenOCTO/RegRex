"""Actual upstream GrAdaBeam scores, derivatives, cache and real-CNN execution."""

import numpy as np
import pytest
import torch
from gradabeam.ada_utils import ModelWrapper
from gradabeam.gradabeam_optimizer import GradaBeam

from regrex.generating._gradabeam import GrAdaBeamOracle
from regrex.generating.generator import DesignOracle, _PreparedObjectiveLoss
from regrex.generating.objectives import MeanOnStrength, WeightedCompositeObjective
from regrex.models.dilated_cnn import create_dilated_cnn
from regrex.utils.fill_strategies import FillConfig
from regrex.utils.sequence_encoding import IDX_TO_NUC, NUC_TO_IDX, NUM_BASES, seq_to_one_hot_torch


class LinearOracle(torch.nn.Module):
    def __init__(self, weights: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("weights", weights)
        self.rows = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.rows += x.shape[0]
        return (x * self.weights).sum((1, 2)).unsqueeze(1)


class ScalarLoss:
    def per_sequence_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return predictions[:, 0]

    def component_per_sequence_losses(
        self, predictions: torch.Tensor, targets: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        return {"scalar": predictions[:, 0]}


def _analytic(sequence="ACGT", *, protected=(), mask=None, chunk=1):
    weights = torch.arange(NUM_BASES * len(sequence), dtype=torch.float32).reshape(NUM_BASES, len(sequence)) ** 2
    return GrAdaBeamOracle(
        LinearOracle(weights),
        ScalarLoss(),
        torch.zeros(1, 1),
        seq_to_one_hot_torch(sequence).unsqueeze(0),
        content_mask=torch.ones(1, len(sequence), dtype=torch.bool) if mask is None else mask,
        protected_positions=protected,
        score_batch_size=chunk,
    )


@pytest.mark.parametrize("positions", [None, [], [2], [3, 1]])
def test_mutation_derivatives_match_exact_linear_loss_and_absolute_indices(positions) -> None:
    adapter = _analytic()
    actions, deltas = adapter.get_tism("ACGT", positions)
    expected_positions = list(range(4)) if positions is None else positions
    assert [position for position, _ in actions] == [position for position in expected_positions for _ in range(3)]
    baseline = adapter(["ACGT"])[0]
    for (position, base), delta in zip(actions, deltas, strict=True):
        mutant = list("ACGT")
        mutant[position] = base
        assert delta == pytest.approx(adapter(["".join(mutant)])[0] - baseline)
        assert base != "ACGT"[position]


def test_upstream_flips_minimized_scores_and_derivatives_once() -> None:
    adapter = _analytic()
    wrapper = ModelWrapper(adapter, use_cache=True, tism_cost=1.0)
    assert wrapper.get_fitness(["ACGT", "AAAA"]) == [-value for value in adapter(["ACGT", "AAAA"])]
    actions, deltas = adapter.get_tism("ACGT", [3, 1])
    upstream_actions, upstream_deltas = wrapper.get_tism("ACGT", [3, 1])
    assert upstream_actions == actions
    np.testing.assert_array_equal(upstream_deltas, -deltas)


def test_upstream_cache_preserves_duplicates_order_and_run_lifetime() -> None:
    adapter = _analytic(chunk=2)
    wrapper = ModelWrapper(adapter, use_cache=True, tism_cost=1.0)
    first = wrapper.get_fitness(["ACGT", "AAAA", "ACGT"])
    rows = adapter.model.rows
    assert wrapper.get_fitness(["AAAA", "ACGT", "AAAA"]) == [first[1], first[0], first[1]]
    assert adapter.model.rows == rows
    # A new objective/model context gets a new upstream cache.
    second = _analytic()
    second.model.weights.mul_(2)
    other_wrapper = ModelWrapper(second, use_cache=True, tism_cost=1.0)
    assert other_wrapper.get_fitness(["ACGT"]) == [first[0] * 2]


def test_chunking_preserves_per_sequence_scores() -> None:
    sequences = ["ACGT", "AAAA", "TTTT", "ACGT", "CCCC"]
    assert _analytic(chunk=1)(sequences) == _analytic(chunk=3)(sequences)


def test_protected_n_and_noncentral_fill_are_never_editable() -> None:
    mask = torch.tensor([[False, True, True, True, False]])
    adapter = _analytic("ANGTA", protected=[3], mask=mask)
    assert adapter.mutable_positions == [2]
    actions, _ = adapter.get_tism("ANGTA")
    assert actions == [(2, base) for base in IDX_TO_NUC[:NUM_BASES] if base != "G"]
    with pytest.raises(ValueError, match="distinct mutable"):
        adapter.get_tism("ANGTA", [0])
    with pytest.raises(ValueError, match="protected, N or fill"):
        adapter(["CNGTA"])
    torch.testing.assert_close(adapter.encode(["ANATA"])[0, :, [0, 1, 3, 4]], adapter.reference[0, :, [0, 1, 3, 4]])


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.heavy("requires a CUDA GPU"),
                pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
            ],
        ),
    ],
)
def test_encoding_reuses_fixed_metadata_and_preserves_restart_vectors(monkeypatch, device) -> None:
    from regrex.generating.edit_policy import EditAccounting

    reference = seq_to_one_hot_torch("AN.GT").unsqueeze(0).to(device)
    initialization = seq_to_one_hot_torch("AN.CT").unsqueeze(0).to(device)
    weights = torch.arange(NUM_BASES * 5, dtype=torch.float32).reshape(NUM_BASES, 5) ** 2
    adapter = GrAdaBeamOracle(
        LinearOracle(weights.to(device)),
        ScalarLoss(),
        torch.zeros(1, 1, device=device),
        reference,
        initialization=initialization,
        content_mask=torch.tensor([[True, True, False, True, True]]),
        protected_positions=[3],
    )
    conversions = []
    convert = EditAccounting.discrete_indices

    def observe(tensor):
        conversions.append(tensor.shape)
        return convert(tensor)

    monkeypatch.setattr(EditAccounting, "discrete_indices", staticmethod(observe))
    encoded = adapter.encode(["TNACA", "CNACG"])
    expected = torch.stack([seq_to_one_hot_torch("TN.CA"), seq_to_one_hot_torch("CN.CG")]).to(device)
    torch.testing.assert_close(encoded, expected, rtol=0, atol=0)
    assert conversions == []  # fixed reference metadata must not be rebuilt per scoring batch
    actions, derivatives = adapter.get_tism("TNACA", [4, 0])
    for (position, base), derivative in zip(actions, derivatives, strict=True):
        assert derivative == float(
            weights[NUC_TO_IDX[base], position] - weights[NUC_TO_IDX["TNACA"[position]], position]
        )
    for invalid in ("TNAGA", "TNCCA", "TAACA"):
        with pytest.raises(ValueError, match="protected, N or fill"):
            adapter.encode([invalid])
    with pytest.raises(ValueError, match="must produce A, C, G or T"):
        adapter.encode(["NNACA"])
    with pytest.raises(ValueError, match="canonical uppercase"):
        adapter.encode(["tNACA"])


def test_all_protected_gradient_is_empty() -> None:
    adapter = _analytic(protected=[0, 1, 2, 3])
    assert adapter.get_tism("ACGT")[0] == []
    assert adapter.tism_torch("ACGT").shape == (NUM_BASES, 0)


def test_actual_gradabeam_improves_minimized_analytic_objective() -> None:
    adapter = _analytic("TTTT", protected=[0, 3])
    search = GradaBeam(
        adapter,
        adapter.reference_sequence,
        mutations_per_sequence=1,
        beam_size=3,
        n_rollouts_per_root=1,
        exploration_alpha=0.1,
        use_pbt=False,
        max_rollout_len=3,
        rng_seed=7,
        positions_to_mutate=adapter.mutable_positions,
    )
    search.run(3)
    sequences = search.get_samples(3)
    assert min(adapter(sequences)) < adapter([adapter.reference_sequence])[0]
    assert all(sequence[0] == "T" and sequence[-1] == "T" for sequence in sequences)


def test_real_cnn_mutation_derivative_matches_finite_difference() -> None:
    torch.manual_seed(7)
    torch.set_num_threads(1)
    model = create_dilated_cnn(
        ["cellA", "cellB"],
        input_length=16,
        output_bins=1,
        first_conv_filters=4,
        first_conv_filter_size=3,
        first_conv_activation={"_target_": "torch.nn.GELU"},
        first_conv_normalization=None,
        first_conv_dropout=None,
        first_conv_pool=None,
        n_dil_layers=1,
        num_filters=4,
        filter_size=3,
        activation={"_target_": "torch.nn.GELU"},
        normalization=None,
        dropout=None,
        output_activation={"_target_": "torch.nn.Softplus"},
        dense_bias=True,
    )
    oracle = DesignOracle(model, fill=FillConfig(strategy="random", seed=7))
    sequence = "ACGTACGT"
    reference = seq_to_one_hot_torch(sequence).unsqueeze(0)
    with torch.no_grad():
        baseline = oracle(reference)
    objective = _PreparedObjectiveLoss(
        WeightedCompositeObjective([MeanOnStrength(weight=1.0)]), baseline=baseline, on_target_indices=[0]
    )
    adapter = GrAdaBeamOracle(
        oracle, objective, baseline, reference, content_mask=torch.ones(1, len(sequence), dtype=torch.bool)
    )
    actions, deltas = adapter.get_tism(sequence, [6, 1])
    epsilon = 0.001
    for (position, base), delta in zip(actions, deltas, strict=True):
        direction = torch.zeros_like(reference)
        direction[0, NUC_TO_IDX[base], position] = 1
        direction[0, NUC_TO_IDX[sequence[position]], position] = -1
        with torch.no_grad():
            estimate = (
                adapter.inference_on_tensor(reference + epsilon * direction)
                - adapter.inference_on_tensor(reference - epsilon * direction)
            ) / (2 * epsilon)
        assert float(delta) == pytest.approx(float(estimate[0]), abs=1e-4)
    assert all(parameter.grad is None for parameter in model.parameters())
