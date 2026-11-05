"""One public generation pipeline for real Ledidi and GrAdaBeam optimizers."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import wandb

from regrex.api.generation import GenerationResult
from regrex.data.inputs.sequence_data import SequenceData
from regrex.experiments import Generation
from regrex.generating._composition import resolve_objective
from regrex.generating.generator import DesignOracle
from regrex.models.dilated_cnn import create_dilated_cnn
from regrex.utils.fill_strategies import FillConfig
from regrex.utils.sequence_encoding import seq_to_one_hot_torch

_MODEL_CONFIG = {
    "input_length": 32,
    "output_bins": 1,
    "first_conv_filters": 4,
    "first_conv_filter_size": 3,
    "first_conv_activation": {"_target_": "torch.nn.GELU"},
    "first_conv_normalization": None,
    "first_conv_dropout": None,
    "first_conv_pool": None,
    "n_dil_layers": 1,
    "num_filters": 4,
    "filter_size": 3,
    "activation": {"_target_": "torch.nn.GELU"},
    "normalization": None,
    "dropout": None,
    "output_activation": {"_target_": "torch.nn.Softplus"},
    "dense_bias": True,
}


def _tiny_model():
    torch.manual_seed(7)
    return create_dilated_cnn(["cellA", "cellB"], **_MODEL_CONFIG)


@pytest.fixture
def model():
    return _tiny_model()


@pytest.fixture
def checkpoint_model(tmp_path):
    from regrex import Model
    from regrex.models.lightning_module import BaseLightningModule

    torch.manual_seed(7)
    module = BaseLightningModule(
        mode="single-species",
        species="human",
        target_names=["cellA", "cellB"],
        model_config={"_target_": "regrex.models.dilated_cnn.create_dilated_cnn", **_MODEL_CONFIG},
        optimizer_config={"_target_": "torch.optim.Adam", "_partial_": True},
        scheduler_config={},
        loss_fn_config={"_target_": "torch.nn.MSELoss"},
        learning_rate=1e-3,
        train_metrics_config=[],
        val_metrics_config=[],
    )
    path = tmp_path / "oracle.ckpt"
    torch.save({"hyper_parameters": dict(module.hparams), "state_dict": module.state_dict()}, path)
    return Model.from_checkpoint(path)


def _run(model, directory: Path, **overrides):
    parameters = {
        "model": model,
        "sequences": SequenceData(["T" * 16], input_length=16, bin_size=1),
        "on_target": ["cellA"],
        "off_target": "all",
        "objective": "composite_specificity",
        "method": "gradabeam",
        "device": "cpu",
        "max_iter": 3,
        "method_params": {
            "beam_size": 4,
            "max_rollout_len": 3,
            "n_rollouts_per_root": 1,
        },
        "n_candidates": 4,
        "seed": 7,
        "max_edits": 3,
        "design_window": (4, 11),
        "output_dir": directory,
        "record_fill_context": True,
    }
    parameters.update(overrides)
    return Generation(**parameters)


def test_real_gradabeam_public_run_saves_ranked_feasible_designs_and_losses(model, tmp_path):
    objective = resolve_objective("composite_specificity")
    fill = FillConfig(strategy="random", placement="left", seed=7)
    with torch.no_grad():
        baseline = DesignOracle(model, fill=fill)(seq_to_one_hot_torch("T" * 16).unsqueeze(0))
    result = _run(model, tmp_path / "design", objective=objective, fill=fill).run()
    reopened = GenerationResult.open(tmp_path / "design")
    pd.testing.assert_frame_equal(result.candidates, reopened.candidates)
    assert reopened.config["generation"]["method"] == "gradabeam"
    assert reopened.config["generation"]["method_params"]["beam_size"] == 4
    rows = result.candidates
    assert len(rows) > 0
    assert rows["ranking_loss"].is_monotonic_increasing
    assert rows["draw_index"].isna().all()
    assert rows["objective_loss"].min() < objective.per_sequence_loss(baseline).item() - 1e-5
    np.testing.assert_allclose(reopened.predict(model).to_numpy(), result.predictions.to_numpy(), rtol=1e-5, atol=1e-6)
    assert rows["rank"].tolist() == list(range(1, len(rows) + 1))
    assert rows["method"].eq("gradabeam").all()
    assert rows["edit_count"].between(0, 3).all()
    assert rows["edit_count"].max() > 0
    assert rows["edit_allowance"].eq(3).all()
    assert rows["max_edits"].eq(3).all()
    assert rows["edit_reference_id"].nunique() == 1
    assert all(sequence[:4] == "TTTT" and sequence[12:] == "TTTT" for sequence in rows["sequence"])
    history = result.loss_history
    assert history is not None and len(history) == 4
    assert {"input_loss", "output_loss", "total_loss", "mean_edits"} <= set(history.columns)
    assert history["total_loss"].notna().all()


@pytest.mark.parametrize("cap", [0, 1, 16])
def test_zero_binding_and_nonbinding_integer_budgets(model, tmp_path, cap):
    result = _run(model, tmp_path / "design", max_edits=cap).run()
    assert result.candidates["edit_count"].le(cap).all()
    if cap == 0:
        assert result.candidates["sequence"].tolist() == ["T" * 16]
        assert result.candidates["stop_reason"].tolist() == ["zero_budget"]


@pytest.mark.parametrize("live_fill", [False, True], ids=["preset", "live_fill"])
@pytest.mark.parametrize("source", ["job", "record"])
def test_settings_replay_preserves_method_and_integer_budget(checkpoint_model, tmp_path, live_fill, source):
    model = checkpoint_model
    options = {"fill": FillConfig(strategy="random", placement="left", seed=7)} if live_fill else {}
    run = _run(model, tmp_path / "first", **options)
    first = run.run()
    settings = run.to_yaml(tmp_path / "settings.yaml") if source == "job" else tmp_path / "first" / "generation.yaml"
    replay = Generation.from_yaml(
        settings,
        model=model,
        sequences=SequenceData(["T" * 16], input_length=16, bin_size=1),
        output_dir=tmp_path / "second",
    )
    assert replay.preview().method == "gradabeam"
    assert replay.preview().max_edits == 3
    replay.to_yaml(tmp_path / "replayed.yaml")
    second = replay.run()
    columns = ["sequence", "ranking_loss", "edit_count", "edit_allowance"]
    pd.testing.assert_frame_equal(first.candidates[columns], second.candidates[columns])


@pytest.mark.parametrize("fill", [FillConfig(strategy="random", seed=7, resample_each_call=True)])
def test_stochastic_context_is_rejected(model, tmp_path, fill):
    with pytest.raises(ValueError, match="explicit fixed FillConfig"):
        _run(model, tmp_path / "design", fill=fill).run()


def test_all_n_reference_is_unchanged_and_saved_truthfully(model, tmp_path):
    inputs = SequenceData(["N" * 16], input_length=16, bin_size=1)
    result = _run(model, tmp_path / "all-n", sequences=inputs, max_edits=16).run()
    assert result.candidates["sequence"].tolist() == ["N" * 16]
    assert result.candidates["edit_count"].tolist() == [0]
    assert result.candidates["stop_reason"].tolist() == ["no_mutable_positions"]


@pytest.mark.parametrize("sequence", ["A" * 16, "C" * 16])
def test_each_input_row_uses_its_own_persistent_reference(model, tmp_path, sequence):
    inputs = SequenceData(["T" * 16, sequence], input_length=16, bin_size=1)
    result = _run(model, tmp_path / "multiple", sequences=inputs, sequence_index=1, max_edits=1).run()
    for candidate, count in zip(result.candidates["sequence"], result.candidates["edit_count"], strict=True):
        assert sum(a != b for a, b in zip(sequence, candidate, strict=True)) == count <= 1


def test_budget_allows_repeated_substitutions_and_reversion_during_real_search(model, tmp_path, monkeypatch):
    from gradabeam import ada_utils

    # Constant scores keep every forced boundary transition in the actual rollout.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    changes = iter("CGA")
    visited = []

    def choose_transition(sequence, pos_and_chars_to_mutate, random_n_loc, rng, probs, debug):
        base = next(changes)
        index = pos_and_chars_to_mutate.index((4, base))
        assert probs[index] > 0
        mutant = sequence[:4] + base + sequence[5:]
        visited.append(mutant)
        assert sum(before != after for before, after in zip("A" * 16, mutant, strict=True)) <= 1
        return mutant, [index]

    monkeypatch.setattr(ada_utils, "generate_random_mutant_tism", choose_transition)
    result = _run(
        model,
        tmp_path / "reversion",
        sequences=SequenceData(["A" * 16], input_length=16, bin_size=1),
        max_edits=1,
        n_candidates=1,
        device="cpu",
        max_iter=2,
        method_params={
            "beam_size": 1,
            "max_rollout_len": 1,
            "n_rollouts_per_root": 1,
            "use_pbt": False,
        },
    ).run()
    assert [sequence[4] for sequence in visited] == ["C", "G", "A"]
    assert result.candidates["edit_count"].tolist() == [0]
    assert result.candidates["sequence"].tolist() == ["A" * 16]


@pytest.mark.slow
def test_tied_beam_search_replays_across_processes(tmp_path):
    import json
    import os
    import subprocess
    import sys

    code = """
import json
from pathlib import Path
import runpy
import sys
import torch
helpers = runpy.run_path('tests/experiments/test_gradabeam_generation.py')
model = helpers['_tiny_model']()
with torch.no_grad():
    for parameter in model.parameters():
        parameter.zero_()
result = helpers['_run'](model, Path(sys.argv[1])).run()
sys.stdout.write(json.dumps(result.candidates[['sequence', 'ranking_loss', 'edit_count']].to_dict('list')))
"""
    outputs = []
    for hash_seed in ("1", "2"):
        completed = subprocess.run(
            [sys.executable, "-c", code, str(tmp_path / hash_seed)],
            env=dict(os.environ, PYTHONHASHSEED=hash_seed),
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        outputs.append(json.loads(completed.stdout.splitlines()[-1]))
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize(
    "parameters,match",
    [
        ({"gradient_prob_cap": 0}, "greater than zero"),
        ({"eval_batch_size": 2}, "Unknown GrAdaBeam parameters"),
        ({"max_iter": True}, "max_iter"),
        ({"beam_size": 0}, "beam_size"),
    ],
)
def test_unsupported_method_configuration_fails_clearly(model, tmp_path, parameters, match):
    with pytest.raises(ValueError, match=match):
        _run(model, tmp_path / "invalid", device="cpu", method_params=parameters).run()


@pytest.mark.parametrize("method", ["ledidi", "gradabeam"])
def test_padded_reference_keeps_content_mask_through_saved_selection(model, tmp_path, method):
    inputs = SequenceData(["ANTT"], input_length=16, bin_size=1)
    options = {"method": method}
    if method == "ledidi":
        options["device"] = "cpu"
        options["max_iter"] = 3
        options["method_params"] = {"batch_size": 4, "lr": 0.1}
    result = _run(model, tmp_path / "padded", sequences=inputs, max_edits=1, design_window=(8, 9), **options).run()
    selected = result.select(result.candidates["candidate_id"].tolist(), model=model)
    for mask in selected.content_mask:
        expected = torch.zeros(model.input_length, dtype=torch.bool)
        expected[14:18] = True
        torch.testing.assert_close(mask, expected)
    assert all(sequence[:6] == "." * 6 and sequence[10:] == "." * 6 for sequence in result.candidates["sequence"])
    assert all(sequence[7] == "N" for sequence in result.candidates["sequence"])


def test_restart_keeps_original_budget_reference_through_real_search(model, tmp_path, monkeypatch):
    from gradabeam import ada_utils

    from regrex.data.inputs.sequences import SequenceDataProvider
    from regrex.generating.generator import SequenceGenerator

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    original = "A" * 16
    initialization = original[:4] + "C" + original[5:]
    transitions = iter([(4, "A"), (5, "G")])

    def force_transition(sequence, pos_and_chars_to_mutate, random_n_loc, rng, probs, debug):
        if sequence == initialization:
            # Starting at the cap forbids a second changed position.
            drawn = rng.choice(np.arange(len(probs)), size=random_n_loc, replace=False, p=probs)
            assert all(pos_and_chars_to_mutate[index][0] == 4 for index in drawn)
        action = next(transitions)
        index = pos_and_chars_to_mutate.index(action)
        assert probs[index] > 0
        position, base = action
        return sequence[:position] + base + sequence[position + 1 :], [index]

    monkeypatch.setattr(ada_utils, "generate_random_mutant_tism", force_transition)
    generator = SequenceGenerator(
        models=[model],
        sequence_provider=SequenceDataProvider(SequenceData([original], input_length=16, bin_size=1)),
        initialization_sequence_provider=SequenceDataProvider(
            SequenceData([initialization], input_length=16, bin_size=1)
        ),
        target_configs=[{"target_names": ["cellA"], "sparsity_mode": "zero", "fill": FillConfig(seed=7)}],
        generation_objective=resolve_objective("composite_specificity"),
        method="gradabeam",
        seed=7,
        max_edits=1,
        output_path=str(tmp_path / "restart"),
        device="cpu",
        max_iter=1,
        method_params={
            "beam_size": 1,
            "max_rollout_len": 1,
            "n_rollouts_per_root": 1,
            "use_pbt": False,
        },
    )
    results = generator.generate()
    assert results["edit_counts"].tolist() == [1]
    assert results["stage_edit_counts"].tolist() == [2]
    assert results["hard_edit_budget"]["candidate_counts"].tolist() == [1]


@pytest.mark.parametrize("method", ["ledidi", "gradabeam"])
def test_public_run_logs_loss_history_and_components_offline(model, tmp_path, method):
    from regrex.generating._record import COMPONENT_PREFIX

    parameters = {}
    if method == "gradabeam":
        parameters.update(beam_size=2, max_rollout_len=2, n_rollouts_per_root=1)
    with wandb.init(
        project="regrex-generation-tests", mode="offline", dir=tmp_path, settings=wandb.Settings(silent=True)
    ) as run:
        # The optimizer's iteration must never rewind W&B's existing global step.
        wandb.log({"setup": 1}, step=20)
        result = _run(
            model,
            tmp_path / method,
            method=method,
            device="cpu",
            max_iter=2,
            method_params=parameters,
            n_candidates=2,
            max_edits=None,
        ).run()
        final = result.loss_history.iloc[-1]
        assert run.summary["generation__iteration"] == final["iteration"]
        assert run.summary["generation__total_loss"] == pytest.approx(final["total_loss"])
        assert run.summary["generation__component_loss__all_on"] == pytest.approx(final[f"{COMPONENT_PREFIX}all_on"])
        assert run.summary["generation__final_total_loss"] == pytest.approx(final["total_loss"])
        assert run.summary["design/total_edits"] == result.candidates.iloc[0]["edit_count"]
        assert run.summary["design/summary"]["_type"] == "table-file"
        assert run.step > 20


@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize("cap", [None, 1])
def test_real_sampling_pbt_uses_unconditioned_likelihood(model, tmp_path, monkeypatch, flat, cap):
    """Feasibility is an observed event, not evidence of gradient exploitation."""
    from gradabeam import ada_utils
    from gradabeam.gradabeam_optimizer import GradaBeam

    if flat:
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
    roots, draws, updates = [], [], []
    probabilities = GradaBeam.probabilities_over_actions_from_tism
    sample = ada_utils.generate_random_mutant_tism
    mutate = GradaBeam.mutate_nodes_gradabeam

    def observe_probabilities(self, nodes):
        result = probabilities(self, nodes)
        roots.extend(
            (node.seq, node.exploration_alpha, probs.copy()) for node, probs in zip(nodes, result[0], strict=True)
        )
        return result

    def observe_sample(*args, **kwargs):
        result = sample(*args, **kwargs)
        draws.append(result[1])
        return result

    def observe_update(self, nodes, counts, rates):
        children = mutate(self, nodes, counts, rates)
        for node, child in zip(nodes, children, strict=True):
            seq, alpha, mixture = roots[-1]
            assert node.seq == seq  # one root and one rollout step per iteration
            selected = draws[-1]
            # Bayes: P(uniform | action, feasible) = alpha / (M * P(action)).
            # Conditioning cancels because the observed action implies feasibility.
            expected = np.clip(np.mean(alpha / (len(mixture) * mixture[selected])), 0.01, 0.99)
            updates.append((child.exploration_alpha, expected, mixture))
        return children

    monkeypatch.setattr(GradaBeam, "probabilities_over_actions_from_tism", observe_probabilities)
    monkeypatch.setattr(ada_utils, "generate_random_mutant_tism", observe_sample)
    monkeypatch.setattr(GradaBeam, "mutate_nodes_gradabeam", observe_update)
    result = _run(
        model,
        tmp_path,
        max_edits=cap,
        n_candidates=1,
        device="cpu",
        max_iter=3,
        method_params={
            "beam_size": 1,
            "max_rollout_len": 1,
            "n_rollouts_per_root": 1,
            "exploration_alpha": 0.5,
        },
    ).run()
    assert len(updates) == 4
    if cap is not None:
        assert result.candidates["edit_count"].le(cap).all()
    if flat:
        np.testing.assert_allclose([row[0] for row in updates], 0.5, atol=1e-8, rtol=0)
    else:
        assert np.ptp(updates[0][2]) > 1e-5
        np.testing.assert_allclose([row[0] for row in updates], [row[1] for row in updates], atol=1e-8, rtol=0)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_complete_gradabeam_path_batches_history(model, tmp_path, monkeypatch, batch_size):
    from gradabeam.gradabeam_optimizer import GradaBeam

    beams, adapters, batches = [], [], []
    initialize, run = GradaBeam.__init__, GradaBeam.run

    def observe_initialization(self, model_fn, *args, **kwargs):
        initialize(self, model_fn, *args, **kwargs)
        adapters.append(model_fn)
        beams.append([node.seq for node in self.current_nodes])

    def observe_run(self, *args, **kwargs):
        result = run(self, *args, **kwargs)
        beams.append([node.seq for node in self.current_nodes])
        return result

    monkeypatch.setattr(GradaBeam, "__init__", observe_initialization)
    monkeypatch.setattr(GradaBeam, "run", observe_run)
    convolution = next(module for module in model.modules() if isinstance(module, torch.nn.Conv1d))
    hook = convolution.register_forward_pre_hook(lambda _module, inputs: batches.append(inputs[0].shape[0]))
    try:
        result = _run(
            model,
            tmp_path / "chunked",
            n_candidates=5,
            device="cpu",
            max_iter=2,
            method_params={
                "beam_size": 5,
                "batch_size": batch_size,
                "max_rollout_len": 2,
                "n_rollouts_per_root": 1,
            },
        ).run()
    finally:
        hook.remove()
    assert max(batches) <= batch_size, batches
    assert len(beams[0]) == 5  # exercises a smaller last chunk when batch_size=2
    assert result.loss_history["beam_iteration"].tolist() == [0, 1, 2]
    assert result.loss_history["iteration"].tolist() == [1, 2, 3]
    adapter = adapters[0]
    with torch.no_grad():
        for row, beam in zip(result.loss_history.itertuples(), beams, strict=True):
            encoded = adapter.encode(beam)
            predictions = adapter.model(encoded)
            expected = adapter.objective.per_sequence_loss(predictions, adapter.targets).mean().item()
            assert row.output_loss == pytest.approx(expected, abs=2e-7)
            assert row.total_loss == pytest.approx(expected, abs=2e-7)
            assert row.mean_edits == pytest.approx(
                sum(sum(a != b for a, b in zip(seq, "T" * 16, strict=True)) for seq in beam) / len(beam)
            )
            assert row.input_loss == pytest.approx(row.mean_edits / 16)
            components = adapter.objective.component_per_sequence_losses(predictions, adapter.targets)
            for name, values in components.items():
                assert getattr(row, f"comp_{name}") == pytest.approx(values.mean().item(), abs=2e-7)
    full = _run(
        model,
        tmp_path / "full",
        n_candidates=5,
        device="cpu",
        max_iter=2,
        method_params={
            "beam_size": 5,
            "batch_size": 5,
            "max_rollout_len": 2,
            "n_rollouts_per_root": 1,
        },
    ).run()
    assert result.sequences == full.sequences
    pd.testing.assert_frame_equal(
        result.predictions.reset_index(drop=True), full.predictions.reset_index(drop=True), atol=2e-7, rtol=1e-6
    )
    pd.testing.assert_frame_equal(result.loss_history, full.loss_history, atol=2e-7, rtol=1e-6)


@pytest.mark.parametrize("rate", [2.0, 0.00001])
def test_mutation_rate_rejects_unsupported_sampler_domain(model, tmp_path, rate):
    with pytest.raises(ValueError, match="mutations_per_sequence.*1 mutable position"):
        _run(
            model,
            tmp_path,
            design_window=(4, 4),
            n_candidates=1,
            device="cpu",
            max_iter=1,
            method_params={"beam_size": 1, "mutations_per_sequence": rate},
        ).run()


@pytest.mark.parametrize("source", ["protected", "N", "fill"])
@pytest.mark.parametrize(
    "rate,valid",
    [
        (2.0, False),
        (1.0, True),
        (0.0001, True),
        (np.nextafter(0.00005, np.inf), True),
        (np.nextafter(0.00005, 0), False),
        (1.00004, True),
        (1.00006, False),
    ],
)
def test_sampler_domain_uses_effective_mutable_positions(model, tmp_path, source, rate, valid):
    from regrex.utils.sequence_encoding import seq_to_indices

    initial = "N" * 16 if source == "N" else "T" * 16
    encoded = torch.tensor(seq_to_indices(initial[:4] + "A" + initial[5:]), dtype=torch.long).unsqueeze(0)
    mask = torch.ones_like(encoded, dtype=torch.bool)
    if source == "fill":
        mask[:] = False
        mask[0, 4] = True
    sequences = SequenceData.from_integer_encoded(encoded, input_length=16, content_mask=mask)
    design = _run(
        model,
        tmp_path,
        sequences=sequences,
        design_window=(4, 4) if source == "protected" else None,
        n_candidates=1,
        device="cpu",
        max_iter=1,
        method_params={
            "beam_size": 1,
            "max_rollout_len": 1,
            "mutations_per_sequence": rate,
        },
    )
    if not valid:
        with pytest.raises(ValueError, match="mutations_per_sequence.*1 mutable position"):
            design.run()
    else:
        result = design.run()
        assert result.candidates["edit_count"].le(1).all()
        assert result.config["generation"]["method_params"]["mutations_per_sequence"] == rate


@pytest.mark.parametrize("stop", ["zero_budget", "zero_iterations", "no_mutable_positions"])
def test_sampler_domain_is_not_applied_when_no_sampler_is_needed(model, tmp_path, stop):
    result = _run(
        model,
        tmp_path,
        design_window=(4, 4),
        max_edits=0 if stop == "zero_budget" else 1,
        sequences=SequenceData(["N" * 16 if stop == "no_mutable_positions" else "T" * 16], input_length=16, bin_size=1),
        n_candidates=1,
        device="cpu",
        max_iter=0 if stop == "zero_iterations" else 1,
        method_params={
            "beam_size": 1,
            "mutations_per_sequence": 2,
        },
    ).run()
    assert result.candidates["edit_count"].eq(0).all()


def test_constrained_pbt_adapts_rate_to_actions_actually_requested(model, tmp_path, monkeypatch):
    from gradabeam.gradabeam_optimizer import GradaBeam

    mutate = GradaBeam.mutate_nodes_gradabeam
    updates = []

    def observe(self, nodes, counts, rates):
        children = mutate(self, nodes, counts, rates)
        for parent, child in zip(nodes, children, strict=True):
            updates.append((child.mutations_per_sequence, child.edits_since_root - parent.edits_since_root))
            assert sum(base != "T" for base in child.seq) <= 1
        return children

    monkeypatch.setattr(GradaBeam, "mutate_nodes_gradabeam", observe)
    _run(
        model,
        tmp_path,
        max_edits=1,
        n_candidates=1,
        device="cpu",
        max_iter=4,
        method_params={
            "beam_size": 1,
            "max_rollout_len": 2,
            "n_rollouts_per_root": 1,
            "mutations_per_sequence": 8,
        },
    ).run()
    assert updates[0] == (8, 1)  # initialization keeps the configured rate, as upstream does
    assert len(updates) > 1
    assert all(rate == actions for rate, actions in updates[1:])


def test_real_pbt_restart_respects_original_reference_and_reproduces(model, tmp_path, monkeypatch):
    from gradabeam.gradabeam_optimizer import GradaBeam

    from regrex.data.inputs.sequences import SequenceDataProvider
    from regrex.generating.generator import SequenceGenerator

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    original, initialization = "A" * 16, "AAAAC" + "A" * 11
    transitions = []
    mutate = GradaBeam.mutate_nodes_gradabeam

    def observe(self, nodes, counts, rates):
        children = mutate(self, nodes, counts, rates)
        for parent, child in zip(nodes, children, strict=True):
            transitions.append((parent.seq, child.seq, child.exploration_alpha, child.mutations_per_sequence))
            assert sum(a != b for a, b in zip(original, child.seq, strict=True)) <= 1
        return children

    monkeypatch.setattr(GradaBeam, "mutate_nodes_gradabeam", observe)
    runs = []
    for repeat in range(2):
        transitions.clear()
        generator = SequenceGenerator(
            models=[model],
            sequence_provider=SequenceDataProvider(SequenceData([original], input_length=16, bin_size=1)),
            initialization_sequence_provider=SequenceDataProvider(
                SequenceData([initialization], input_length=16, bin_size=1)
            ),
            target_configs=[{"target_names": ["cellA"], "sparsity_mode": "zero", "fill": FillConfig(seed=7)}],
            generation_objective=resolve_objective("composite_specificity"),
            method="gradabeam",
            seed=7,
            max_edits=1,
            output_path=str(tmp_path / str(repeat)),
            device="cpu",
            max_iter=12,
            method_params={
                "beam_size": 1,
                "max_rollout_len": 2,
                "n_rollouts_per_root": 1,
                "exploration_alpha": 0.5,
            },
        )
        generator.generate()
        runs.append(list(transitions))
    assert runs[0] == runs[1]
    assert any(child == original and parent != original for parent, child, _, _ in runs[0])
    assert any(parent != child and parent != original and child != original for parent, child, _, _ in runs[0])
    assert any(parent == original and child[4] == "A" and child != original for parent, child, _, _ in runs[0])


@pytest.mark.parametrize(
    ("budget", "iterations", "freeze_all", "reason"),
    [
        (2, 3, False, "iteration_limit"),
        (1, 3, False, "no_feasible_mutations"),
        (2, 0, False, "zero_iterations"),
        (2, 3, True, "no_mutable_positions"),
        (0, 3, False, "infeasible_protection"),
    ],
)
def test_protected_restart_preserves_initialization_and_cumulative_budget(
    model, tmp_path, monkeypatch, budget, iterations, freeze_all, reason
):
    """A prior A-to-C edit is frozen for this stage but still costs one edit."""
    from gradabeam.gradabeam_optimizer import GradaBeam

    from regrex.data.inputs.sequences import SequenceDataProvider
    from regrex.generating.generator import SequenceGenerator
    from regrex.utils.sequence_encoding import one_hot_to_seq_torch

    original, initialization = "A" * 16, "AAAAC" + "A" * 11
    expanded = []
    mutate = GradaBeam.mutate_nodes_gradabeam

    def observe(self, nodes, counts, rates):
        children = mutate(self, nodes, counts, rates)
        for child in children:
            assert child.seq[4] == "C"
            assert sum(a != b for a, b in zip(original, child.seq, strict=True)) <= budget
            expanded.append(child.seq)
        return children

    monkeypatch.setattr(GradaBeam, "mutate_nodes_gradabeam", observe)
    generator = SequenceGenerator(
        models=[model],
        sequence_provider=SequenceDataProvider(SequenceData([original], input_length=16, bin_size=1)),
        initialization_sequence_provider=SequenceDataProvider(
            SequenceData([initialization], input_length=16, bin_size=1)
        ),
        target_configs=[{"target_names": ["cellA"], "sparsity_mode": "zero", "fill": FillConfig(seed=7)}],
        generation_objective=resolve_objective("composite_specificity"),
        method="gradabeam",
        seed=7,
        max_edits=budget,
        output_path=str(tmp_path / "restart"),
        device="cpu",
        max_iter=iterations,
        method_params={
            "beam_size": 2,
            "batch_size": 1,
            "max_rollout_len": 2,
            "n_rollouts_per_root": 1,
            "input_mask": list(range(16)) if freeze_all else [4],
        },
    )
    if budget == 0:
        with pytest.raises(ValueError, match="protected initialization exceeds.*budget"):
            generator.generate()
        assert not expanded
        return
    result = generator.generate()
    sequences = [one_hot_to_seq_torch(row, channels_first=True) for row in result["designed_sequences"]]
    expected = [sum(a != b for a, b in zip(original, seq, strict=True)) for seq in sequences]
    assert all(seq[4] == "C" for seq in sequences)
    assert result["edit_counts"].tolist() == expected
    assert result["stage_edit_counts"].tolist() == [count - 1 for count in expected]
    assert all(1 <= count <= budget for count in expected)
    assert result["method_stop_reason"] == reason
    if reason == "iteration_limit":
        assert expanded  # real upstream sampling and adaptation executed
    else:
        assert sequences == [initialization]
        assert not expanded


@pytest.mark.parametrize("budget", [None, 2])
def test_rollout_edit_accounting_only_runs_with_a_budget(model, tmp_path, monkeypatch, budget):
    """Unbounded sampling needs no tensor edit counts; final diagnostics remain exact."""
    from gradabeam.gradabeam_optimizer import GradaBeam

    from regrex.generating.edit_policy import EditAccounting

    rollout, edit_counts = GradaBeam.rollout, EditAccounting.edit_counts
    in_rollout = False
    rollout_calls, accounting_calls = [], []

    def observe_rollout(self, *args, **kwargs):
        nonlocal in_rollout
        rollout_calls.append(True)
        in_rollout = True
        try:
            return rollout(self, *args, **kwargs)
        finally:
            in_rollout = False

    def observe_counts(self, candidates, **kwargs):
        if in_rollout:
            accounting_calls.append(candidates.shape[0])
        return edit_counts(self, candidates, **kwargs)

    monkeypatch.setattr(GradaBeam, "rollout", observe_rollout)
    monkeypatch.setattr(EditAccounting, "edit_counts", observe_counts)
    result = _run(
        model,
        tmp_path,
        max_edits=budget,
        n_candidates=2,
        device="cpu",
        max_iter=2,
        method_params={
            "beam_size": 2,
            "max_rollout_len": 2,
            "n_rollouts_per_root": 1,
        },
    ).run()
    assert rollout_calls  # observe real upstream sampling and adaptation
    assert bool(accounting_calls) is (budget is not None)
    expected = [sum(base != "T" for base in seq) for seq in result.sequences]
    assert result.candidates["edit_count"].tolist() == expected
    if budget is not None:
        assert all(count <= budget for count in expected)


def test_unconstrained_gradabeam_matches_pinned_upstream(model, tmp_path, monkeypatch):
    from gradabeam.gradabeam_optimizer import GradaBeam

    from regrex.generating._gradabeam import GrAdaBeamOracle

    initialize, run = GradaBeam.__init__, GradaBeam.run
    adapters, beams = [], []

    def snapshot(search):
        # Unique fitnesses make tie-breaking immaterial to this conformance check.
        assert len({node.fitness for node in search.current_nodes}) == len(search.current_nodes)
        return sorted(
            (node.seq, node.fitness, node.exploration_alpha, node.mutations_per_sequence)
            for node in search.current_nodes
        )

    def observe_initialize(self, model_fn, *args, **kwargs):
        initialize(self, model_fn, *args, **kwargs)
        adapters.append(model_fn)
        beams.append(snapshot(self))

    def observe_run(self, *args, **kwargs):
        result = run(self, *args, **kwargs)
        beams.append(snapshot(self))
        return result

    monkeypatch.setattr(GradaBeam, "__init__", observe_initialize)
    monkeypatch.setattr(GradaBeam, "run", observe_run)
    _run(
        model,
        tmp_path,
        max_edits=None,
        n_candidates=2,
        device="cpu",
        max_iter=3,
        method_params={
            "beam_size": 2,
            "max_rollout_len": 2,
            "n_rollouts_per_root": 1,
            "exploration_alpha": 0.5,
        },
    ).run()
    expected = list(beams)
    observed = adapters[0]
    fresh = GrAdaBeamOracle(
        observed.model,
        observed.objective,
        observed.targets,
        observed.reference,
        content_mask=torch.ones((1, 16), dtype=torch.bool),
        protected_positions=[*range(4), *range(12, 16)],
        score_batch_size=16,
    )
    beams.clear()
    control = GradaBeam(
        fresh,
        "T" * 16,
        mutations_per_sequence=1.0,
        use_pbt=True,
        positions_to_mutate=list(range(4, 12)),
        rng_seed=7,
        eval_batch_size=1,
        beam_size=2,
        max_rollout_len=2,
        n_rollouts_per_root=1,
        exploration_alpha=0.5,
    )
    for _ in range(3):
        control.run(1)
    assert beams == expected


@pytest.mark.parametrize("method", ["ledidi", "gradabeam"])
def test_both_methods_record_full_baselines_and_initialization_role(model, tmp_path, method):
    fill = FillConfig(strategy="random", placement="left", seed=7)
    with torch.no_grad():
        expected = DesignOracle(model, fill=fill)(seq_to_one_hot_torch("T" * 16).unsqueeze(0))
    parameters = {"batch_size": 2}
    if method == "ledidi":
        parameters["verbose"] = False
    else:
        parameters.update(beam_size=2, max_rollout_len=1, n_rollouts_per_root=1)
    result = _run(
        model, tmp_path, method=method, device="cpu", max_iter=2, method_params=parameters, n_candidates=2, fill=fill
    ).run()
    settings = result.config["generation"]
    assert settings["method"] == method
    assert settings["prediction_track_names"] == ["cellA", "cellB"] == list(result.predictions.columns)
    assert settings["input"]["separate_initialization"] is False
    for name in ("original_predictions", "initialization_predictions"):
        torch.testing.assert_close(torch.tensor(settings[name]), expected)
    reopened = GenerationResult.open(result.run_dir)
    assert reopened.config["generation"] == settings


@pytest.mark.parametrize("normalized", [False, True], ids=["canonical", "normalized"])
@pytest.mark.parametrize("case", ["frozen_content", "mutable_content", "restart", "empty_content"])
def test_ledidi_penalties_and_records_use_authoritative_content(model, tmp_path, normalized, case):
    """Real sampled bases define edits independently of the optimizer's accounting."""
    from regrex.data.inputs.sequences import SequenceDataProvider
    from regrex.generating.generator import SequenceGenerator
    from regrex.generating.loss_composition import NormalizedLossComposition
    from regrex.generating.objectives import MeanOnStrength, WeightedCompositeObjective

    encoded = torch.zeros((1, 16), dtype=torch.long)
    mask = torch.zeros_like(encoded, dtype=torch.bool)
    if case != "empty_content":
        mask[:, :8] = True
    data = SequenceData.from_integer_encoded(encoded, content_mask=mask, input_length=16)
    initialization = None
    if case == "restart":
        initial_encoded = encoded.clone()
        initial_encoded[:, 0] = 1  # A persistent biological edit, frozen in the restart.
        initial_encoded[:, 15] = 3  # A changed fill base must not count.
        initialization = SequenceDataProvider(
            SequenceData.from_integer_encoded(initial_encoded, content_mask=mask, input_length=16)
        )
    protected = list(range(4 if case == "mutable_content" else 8)) if mask.any() else []
    generator = SequenceGenerator(
        models=[model],
        sequence_provider=SequenceDataProvider(data),
        initialization_sequence_provider=initialization,
        target_configs=[{"target_names": ["cellA"], "sparsity_mode": "zero", "fill": FillConfig(seed=11)}],
        generation_objective=WeightedCompositeObjective([MeanOnStrength()]),
        loss_balance=NormalizedLossComposition(output_weight=0.5, edit_budget_fraction=0.5) if normalized else None,
        method="ledidi",
        device="cpu",
        max_iter=3,
        seed=7,
        output_path=str(tmp_path),
        method_params={
            "batch_size": 4,
            "eps": 1.0,
            "input_mask": protected,
            "input_loss": torch.nn.L1Loss(reduction="mean" if case == "empty_content" else "sum"),
            "l": 0.0 if normalized else 0.25,
            "trajectory_interval": 1,
            "verbose": False,
        },
    )
    result = generator.generate()
    history = result["optimization_history"]
    expected_means = []
    for row in history["trajectory"]:
        samples = row["sampled_sequence_indices"]
        expected = ((samples != encoded) & mask).sum(dim=1).float()
        assert (samples[:, 8:] != encoded[:, 8:]).any(), "Sampling still explores fill positions"
        if case == "frozen_content" or case == "empty_content":
            assert expected.tolist() == [0, 0, 0, 0]
        elif case == "restart":
            assert expected.tolist() == [1, 1, 1, 1]
        expected_means.append(expected.mean())
        # These must describe the sampled batch, not just the retained final candidate.
        torch.testing.assert_close(row["sampled_edit_count"].float(), expected)
        torch.testing.assert_close(row["sampled_input_loss"], expected)
        assert row["batch_input_loss"] == pytest.approx(float(expected.mean()))
        if normalized:
            torch.testing.assert_close(row["sampled_weighted_input_contribution"], expected / 16)
        else:
            torch.testing.assert_close(row["sampled_total_loss"] - row["sampled_output_loss"], 0.25 * expected)
    torch.testing.assert_close(torch.tensor(history["mean_edits"]), torch.stack(expected_means))
    if case == "mutable_content":
        assert any(value > 0 for value in expected_means), "Biological edits still incur a penalty"
    if case == "restart":
        assert history["initial_input_loss"] == 1
        assert history["initial_edit_fraction"] == 1 / 16
    final_counts = ((result["designed_sequences"].argmax(dim=1) != encoded) & mask).sum(dim=1)
    reopened = GenerationResult.open(tmp_path)
    assert reopened.candidates["edit_count"].tolist() == final_counts.tolist()
    if normalized:
        np.testing.assert_allclose(
            reopened.candidates["balance_weighted_input_contribution"], final_counts.numpy() / 16
        )
    np.testing.assert_allclose(reopened.loss_history["mean_edits"], torch.stack(expected_means).numpy())


@pytest.mark.parametrize("method", ["ledidi", "gradabeam"])
def test_zero_iterations_returns_same_result_with_offline_wandb(model, tmp_path, method):
    """Tracking observes a zero-step result without inventing a loss history."""
    plain = _run(model, tmp_path / "plain", method=method, max_iter=0, method_params={}, max_edits=None).run()
    with wandb.init(
        project="regrex-generation-tests", mode="offline", dir=tmp_path, settings=wandb.Settings(silent=True)
    ) as run:
        # A reused tracking run may contain the preceding design's summary.
        run.summary["generation__final_total_loss"] = 123.0
        tracked = _run(model, tmp_path / "tracked", method=method, max_iter=0, method_params={}, max_edits=None).run()
        pd.testing.assert_frame_equal(tracked.candidates, plain.candidates)
        pd.testing.assert_frame_equal(tracked.predictions, plain.predictions)
        if method == "ledidi":
            assert tracked.loss_history is plain.loss_history is None
            assert run.summary["generation__num_iterations"] == 0
            assert "generation__final_total_loss" not in run.summary.keys()
        else:
            # GrAdaBeam records an initialization row even with zero beam updates.
            pd.testing.assert_frame_equal(tracked.loss_history, plain.loss_history)
            assert len(tracked.loss_history) == 1
            assert run.summary["generation__num_iterations"] == 1
            assert run.summary["generation__final_total_loss"] == pytest.approx(
                tracked.loss_history.iloc[0]["total_loss"]
            )
        assert run.summary["generation__summary"]["_type"] == "table-file"
    reopened = GenerationResult.open(tracked.run_dir)
    pd.testing.assert_frame_equal(reopened.candidates, tracked.candidates)


def test_ledidi_offline_logging_uses_authoritative_edit_counts(model, tmp_path, monkeypatch):
    """Periodic oracle logs and optimizer callbacks share biological edit counts."""
    encoded = torch.zeros((1, 16), dtype=torch.long)
    mask = torch.zeros_like(encoded, dtype=torch.bool)
    mask[:, :8] = True
    data = SequenceData.from_integer_encoded(encoded, content_mask=mask, input_length=16)
    logged = []

    def observe(values, *args, **kwargs):
        if "generation_realtime__mean_edits" in values:
            logged.append(dict(values))
        return original_log(values, *args, **kwargs)

    with wandb.init(
        project="regrex-generation-tests", mode="offline", dir=tmp_path, settings=wandb.Settings(silent=True)
    ):
        original_log = wandb.log
        with monkeypatch.context() as observer:
            observer.setattr(wandb, "log", observe)
            result = _run(
                model,
                tmp_path / "design",
                method="ledidi",
                sequences=data,
                design_window=(8, 15),
                max_edits=None,
                max_iter=10,
                n_candidates=2,
                method_params={"eps": 1.0, "batch_size": 4, "l": 0.25, "early_stopping_iter": 20, "verbose": False},
            ).run()
    assert result.candidates["edit_count"].tolist() == [0, 0]
    periodic = [entry for entry in logged if "generation_realtime__call_count" in entry]
    callbacks = [entry for entry in logged if "generation_realtime__iteration" in entry]
    assert periodic and len(callbacks) == 10, "Observe both real logging paths"
    assert all(entry["generation_realtime__mean_edits"] == 0 for entry in periodic)
    assert all(entry["generation_realtime__mean_edits"] == 0 for entry in callbacks)
