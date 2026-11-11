"""What a Python design run actually produces, and whether it matches the CLI.

The existing record tests run a real design but only assert its bookkeeping — ids,
columns, reopen equality — all of which hold perfectly for a run that changed
nothing. Three defects reached a published PR that way: Ledidi's own ``l=0.1``
penalised every edit so the API designed **zero** edits, ``fill`` diverged from the
shipped preset, and ``fill`` could not be resolved at all.

So these assert outcomes rather than shapes, and pin the Python API against the
configuration the CLI ships. Kept small (64 bp, a one-layer oracle, 20 iterations)
so it stays a test rather than a benchmark.
"""

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from ledidi import Ledidi
from omegaconf import OmegaConf

from regrex.api.generation import GenerationResult
from regrex.data.inputs.sequence_data import SequenceData
from regrex.experiments import Generation
from regrex.generating._settings import SETTINGS_KEY
from regrex.generating.objectives import MeanOnStrength, WeightedCompositeObjective
from regrex.models.dilated_cnn import create_dilated_cnn
from regrex.utils.fill_strategies import FillConfig
from regrex.utils.sequence_encoding import seq_to_one_hot_torch

CONF = Path(__file__).resolve().parents[2] / "conf"
LENGTH = 64
START = "ACGT" * (LENGTH // 4)
WINDOW = (16, 47)
EDITABLE = range(WINDOW[0], WINDOW[1] + 1)
MAX_EDIT_FRACTION = 0.5

_ARCHITECTURE = {
    "first_conv_activation": {"_target_": "torch.nn.GELU"},
    "first_conv_pool": None,
    "filter_size": 3,
    "activation": {"_target_": "torch.nn.ReLU"},
    "normalization": None,
    "dense_bias": True,
}
_TINY = {
    "first_conv_filters": 8,
    "first_conv_filter_size": 5,
    "first_conv_normalization": None,
    "first_conv_dropout": None,
    "n_dil_layers": 1,
    "num_filters": 8,
    "dropout": None,
    "output_activation": {"_target_": "torch.nn.Softplus"},
}


@pytest.fixture(scope="module")
def oracle():
    torch.manual_seed(0)
    return create_dilated_cnn(["cellA", "cellB", "cellC"], input_length=LENGTH, output_bins=1, **_ARCHITECTURE, **_TINY)


@pytest.fixture()
def saved_oracle(tmp_path):
    """The same oracle, persisted — an exported job has to load its weights back."""
    import regrex
    from regrex.models.lightning_module import BaseLightningModule

    torch.manual_seed(0)
    module = BaseLightningModule(
        mode="single-species",
        species="human",
        target_names=["cellA", "cellB", "cellC"],
        model_config={
            "_target_": "regrex.models.dilated_cnn.create_dilated_cnn",
            "input_length": LENGTH,
            "output_bins": 1,
            **_ARCHITECTURE,
            **_TINY,
        },
        optimizer_config={"_target_": "torch.optim.Adam", "_partial_": True},
        scheduler_config={},
        loss_fn_config={"_target_": "torch.nn.MSELoss"},
        learning_rate=1e-3,
        train_metrics_config=[],
        val_metrics_config=[],
    )
    path = tmp_path / "oracle.ckpt"
    torch.save({"hyper_parameters": dict(module.hparams), "state_dict": module.state_dict()}, path)
    return regrex.Model.from_checkpoint(path)


def _generation(oracle, output_dir, **kwargs) -> Generation:
    # Several oracles share one geometry here, so any of them builds the container.
    geometry = oracle[0] if isinstance(oracle, list) else oracle
    geometry = getattr(geometry, "module", geometry)  # a regrex.Model wraps the module
    settings = {
        "model": oracle,
        "sequences": SequenceData.from_model([START], model=geometry),
        "on_target": ["cellA"],
        "objective": "composite_specificity",
        "off_target": "all",
        "design_window": WINDOW,
        "max_edit_fraction": MAX_EDIT_FRACTION,
        "n_candidates": 4,
        "seed": 0,
        "output_dir": output_dir,
        "max_iter": 20,
        "method_params": {
            "early_stopping_iter": 1000,
            "batch_size": 2,
            "lr": 0.5,
            "input_loss": "l1",
            "output_loss": "poisson",
            "verbose": False,
        },
    }
    settings.update(kwargs)
    return Generation(**settings)


@pytest.fixture(scope="module")
def designed(oracle, tmp_path_factory):
    return _generation(oracle, tmp_path_factory.mktemp("run") / "design").run()


def _edited_positions(sequence: str) -> list[int]:
    return [index for index, (before, after) in enumerate(zip(START, sequence, strict=True)) if before != after]


# --------------------------------------------------------------------------- #
# The run has to have designed something
# --------------------------------------------------------------------------- #


def test_the_design_actually_changed_the_sequence(designed):
    """A run that returns the input unchanged is a failed design, not a successful one."""
    assert all(sequence != START for sequence in designed.sequences)


def test_every_candidate_records_the_edits_it_made(designed):
    assert all(count > 0 for count in designed.candidates["edit_count"])


def test_the_recorded_edit_count_is_the_edits_that_are_there(designed):
    for _, row in designed.candidates.iterrows():
        assert row["edit_count"] == len(_edited_positions(row["sequence"]))


def test_the_predictions_moved_off_the_starting_sequence(designed, oracle):
    """Edits that leave the oracle's output untouched would mean nothing was optimized."""
    start = SequenceData.from_model([START], model=oracle)
    device = next(oracle.parameters()).device
    with torch.no_grad():
        original = oracle.predict_on_design(start.one_hot.permute(0, 2, 1).contiguous().to(device))

    assert not torch.allclose(
        torch.tensor(designed.predictions.to_numpy(), dtype=original.dtype),
        original.cpu().reshape(1, -1).expand(len(designed), -1),
    )


# --------------------------------------------------------------------------- #
# ...within the constraints it was given
# --------------------------------------------------------------------------- #


def test_nothing_outside_the_design_window_was_touched(designed):
    """design_window is inverted into Ledidi's input_mask; an off-by-one would show here."""
    for sequence in designed.sequences:
        assert all(position in EDITABLE for position in _edited_positions(sequence))


def test_no_candidate_exceeds_the_edit_budget(designed):
    assert all(count <= LENGTH * MAX_EDIT_FRACTION for count in designed.candidates["edit_count"])


def test_the_design_is_the_length_it_started(designed):
    assert all(len(sequence) == LENGTH for sequence in designed.sequences)


# --------------------------------------------------------------------------- #
# The Python API must not silently inherit a default the CLI overrides
# --------------------------------------------------------------------------- #

# Loaded as the CLI loads it: OmegaConf parses `1e-4` as a float where yaml.safe_load
# leaves it a string, and the comparison has to be against what the CLI really composes.
_DEMO_LEDIDI = OmegaConf.load(CONF / "generator" / "demo" / "ledidi.yaml").method_params

#: Parameters that change how the optimization behaves and that a caller has no
#: reason to set. The API owns the rest under its own names (``n_samples`` is
#: ``n_candidates``, ``input_mask`` is ``design_window``, ``trajectory_interval`` is
#: ``trajectory``, history is always on) or leaves them to the caller as run shaping
#: (``max_iter``, ``lr``, ``batch_size``, ``early_stopping_iter``, ``report_iter``,
#: ``min_improvement``, ``n_repeats``, ``verbose``, ``initial_weights``).
_SCIENTIFIC_DEFAULTS = ("l", "tau", "eps")


def _effective(params, name):
    """What Ledidi will actually use: the composed value, else Ledidi's own default."""
    if name in params:
        return params[name]
    return inspect.signature(Ledidi.__init__).parameters[name].default


@pytest.mark.parametrize("name", _SCIENTIFIC_DEFAULTS)
def test_python_and_the_shipped_config_agree_on(name, oracle, tmp_path):
    """The same design from Python and from the CLI must optimize the same way.

    ``l`` is why this exists: Ledidi defaults it to a per-edit penalty of 0.1, the
    shipped configs set it to 0, and inheriting Ledidi's value made the Python API
    return designs with no edits at all.
    """
    composed = _generation(oracle, tmp_path / "design").preview()["method_params"]

    assert _effective(composed, name) == pytest.approx(_DEMO_LEDIDI[name])


def test_every_scientific_default_the_config_pins_is_covered():
    """Guards the list above: a new pinned parameter must be classified, not ignored."""
    owned_by_the_api = {"n_samples", "input_mask", "return_history", "trajectory_interval", "input_loss", "output_loss"}
    run_shaping = {
        "n_repeats",
        "batch_size",
        "max_iter",
        "early_stopping_iter",
        "min_improvement",
        "lr",
        "report_iter",
        "verbose",
        "initial_weights",
    }

    unclassified = set(_DEMO_LEDIDI) - owned_by_the_api - run_shaping - set(_SCIENTIFIC_DEFAULTS)

    assert not unclassified, f"{sorted(unclassified)} is pinned by the shipped config but unclassified here."


# --------------------------------------------------------------------------- #
# The oracle belongs to the caller
# --------------------------------------------------------------------------- #


def test_a_borrowed_oracle_comes_back_trainable(tmp_path):
    """Review finding T44-R2: design froze the caller's module and left it frozen.

    A Model returned in eval with every parameter detached cannot be trained
    afterwards, and nothing in the error would point back at the design.
    """
    torch.manual_seed(0)
    borrowed = create_dilated_cnn(
        ["cellA", "cellB", "cellC"], input_length=LENGTH, output_bins=1, **_ARCHITECTURE, **_TINY
    )
    borrowed.train()
    trainable_before = sum(1 for parameter in borrowed.parameters() if parameter.requires_grad)

    _generation(borrowed, tmp_path / "design").run()

    assert borrowed.training is True
    assert sum(1 for parameter in borrowed.parameters() if parameter.requires_grad) == trainable_before
    assert trainable_before > 0


def test_a_failed_run_also_gives_the_oracle_back(oracle, tmp_path):
    """A run that raised has no more claim on the caller's model than one that finished."""
    oracle.train()
    design = _generation(oracle, tmp_path / "design", n_candidates=2)
    # Rejected inside the optimizer call, which is past the point where the
    # generator has already put the oracle in eval and detached its parameters.
    design._method_params["n_samples"] = -5

    with pytest.raises(ValueError, match="n_samples"):
        design.run()

    assert oracle.training is True
    assert all(parameter.requires_grad for parameter in oracle.parameters())


# --------------------------------------------------------------------------- #
# Several oracles, each configured against its own tracks
# --------------------------------------------------------------------------- #


def _oracle_with(tracks, seed=1):
    torch.manual_seed(seed)
    return create_dilated_cnn(tracks, input_length=LENGTH, output_bins=1, **_ARCHITECTURE, **_TINY)


def test_two_oracles_each_get_their_own_target_configuration(tmp_path):
    """Review finding T44-R3: the documented model=[a, b] path failed immediately.

    One target config was built for however many oracles there were, so the
    generator rejected the run with 'Number of models (2) must match number of
    target_configs (1)'.
    """
    oracles = [_oracle_with(["cellA", "cellB"]), _oracle_with(["cellA", "cellC"], seed=2)]

    composed = _generation(oracles, tmp_path / "design", on_target=["cellA"]).preview()

    assert len(composed["target_configs"]) == 2


def test_each_oracle_is_asked_only_for_tracks_it_predicts(tmp_path):
    """Repeating one config would request a track the other oracle does not have."""
    oracles = [_oracle_with(["cellA", "cellB"]), _oracle_with(["cellB", "cellC"], seed=2)]

    composed = _generation(oracles, tmp_path / "design", on_target=["cellA", "cellB"]).preview()

    assert composed["target_configs"][0]["target_names"] == ["cellA", "cellB"]
    assert composed["target_configs"][1]["target_names"] == ["cellB"]


def test_two_oracles_actually_design(tmp_path):
    oracles = [_oracle_with(["cellA", "cellB"]), _oracle_with(["cellA", "cellC"], seed=2)]

    designed = _generation(oracles, tmp_path / "design", on_target=["cellA"]).run()

    assert all(sequence != START for sequence in designed.sequences)
    assert all(count > 0 for count in designed.candidates["edit_count"])


def test_a_track_two_oracles_both_predict_keeps_both_columns(tmp_path):
    """Review finding T44-R9: one column per name, so the later oracle won.

    Both models predict ``cellA``, and the table is keyed by track name, so the
    second oracle's number silently replaced the first's — two models disagreeing
    about the design is exactly what a multi-oracle run is for.
    """
    oracles = [_oracle_with(["cellA", "cellB"]), _oracle_with(["cellA", "cellC"], seed=2)]

    designed = _generation(oracles, tmp_path / "design", on_target=["cellA"]).run()

    assert sorted(designed.track_names) == ["model_1/cellA", "model_1/cellB", "model_2/cellA", "model_2/cellC"]
    assert designed.predictions["model_1/cellA"].to_list() != designed.predictions["model_2/cellA"].to_list()


def test_a_run_for_one_track_records_that_track_by_name(tmp_path):
    """Review finding T44-R9: selected tracks reopened as positional labels.

    The writer was handed every track the oracle predicts while the run predicted
    only the one it designed for, so the count disagreed and the column came back
    as ``track0`` — the biological label the whole run was about.
    """
    from regrex.generating.objectives import MeanOnStrength, WeightedCompositeObjective

    oracle = _oracle_with(["cellA", "cellB", "cellC"])

    designed = _generation(
        oracle,
        tmp_path / "design",
        on_target=["cellC"],
        off_target="none",
        objective=WeightedCompositeObjective([MeanOnStrength()]),
    ).run()

    assert designed.track_names == ["cellC"]
    predicted = designed.predict(oracle)
    assert list(predicted.columns) == ["cellC"]
    np.testing.assert_allclose(predicted.values, designed.predictions.values, rtol=1e-5, atol=1e-6)


def test_an_oracle_with_no_on_target_track_is_refused(tmp_path):
    """The engine needs a non-empty target_names per oracle; say so here, not there."""
    oracles = [_oracle_with(["cellA", "cellB"]), _oracle_with(["cellC", "cellD"], seed=2)]

    with pytest.raises(ValueError, match="predicts none of the on-target tracks"):
        _generation(oracles, tmp_path / "design", on_target=["cellA"])


def test_a_track_no_oracle_predicts_is_refused(tmp_path):
    oracles = [_oracle_with(["cellA", "cellB"]), _oracle_with(["cellA", "cellC"], seed=2)]

    with pytest.raises(ValueError, match="does not predict"):
        _generation(oracles, tmp_path / "design", on_target=["cellZ"])


# --------------------------------------------------------------------------- #
# Identity has to follow the design, not just its settings
# --------------------------------------------------------------------------- #


def test_a_different_starting_sequence_is_a_different_run(oracle, tmp_path):
    """Review finding T44-R5: identity ignored the input, so two unrelated designs
    from completely different sequences shared a run_id — and candidate ids."""
    other = "TGCA" * (LENGTH // 4)
    assert other != START

    # Both runs are composed by the same helper, so the starting sequence is the
    # only difference between them: a second run spelled out by hand also differed
    # in its optimizer settings, and would have passed without the sequence counting
    # towards identity at all.
    first = _generation(oracle, tmp_path / "a").run()
    second = _generation(oracle, tmp_path / "b", sequences=SequenceData.from_model([other], model=oracle)).run()

    assert first.run_id != second.run_id


def test_a_different_oracle_is_a_different_run(tmp_path):
    """Same architecture, different weights: the designs are not interchangeable."""
    first = _generation(_oracle_with(["cellA", "cellB", "cellC"], seed=1), tmp_path / "a").run()
    second = _generation(_oracle_with(["cellA", "cellB", "cellC"], seed=2), tmp_path / "b").run()

    assert first.run_id != second.run_id


def test_the_same_oracle_and_input_still_give_the_same_run(tmp_path):
    """Identity must track the science, not become merely unique."""
    first = _generation(_oracle_with(["cellA", "cellB", "cellC"], seed=1), tmp_path / "a").run()
    second = _generation(_oracle_with(["cellA", "cellB", "cellC"], seed=1), tmp_path / "b").run()

    assert first.run_id == second.run_id


def test_the_record_says_what_each_oracle_predicted(oracle, tmp_path):
    recorded = _generation(oracle, tmp_path / "design").run().config[SETTINGS_KEY]["oracles"][0]

    assert recorded["tracks"] == ["cellA", "cellB", "cellC"]
    assert recorded["input_length"] == LENGTH
    assert recorded["weights"]


# --------------------------------------------------------------------------- #
# Re-predicting a design must reproduce the run that made it
# --------------------------------------------------------------------------- #

_SHORT = 32


@pytest.fixture(scope="module")
def short_design(tmp_path_factory):
    """A design shorter than the oracle's window, so the flanks must be filled."""
    torch.manual_seed(0)
    oracle = create_dilated_cnn(
        ["cellA", "cellB", "cellC"], input_length=LENGTH, output_bins=1, **_ARCHITECTURE, **_TINY
    )
    start = SequenceData.from_integer_encoded(
        torch.tensor([[0, 1, 2, 3] * (_SHORT // 4)]), input_length=_SHORT, bin_size=1
    )
    result = Generation(
        model=oracle,
        sequences=start,
        on_target=["cellA"],
        off_target="all",
        objective="composite_specificity",
        fill="n",  # deterministic flanks, so a re-prediction can match exactly
        n_candidates=2,
        seed=0,
        output_dir=tmp_path_factory.mktemp("short") / "design",
        max_iter=10,
        method_params={"batch_size": 2, "input_loss": "l1", "output_loss": "poisson", "verbose": False},
    ).run()
    return result, oracle


def test_a_short_design_re_predicts_to_what_the_run_recorded(short_design):
    """Review finding T44-R7: predict() padded the design to the model's window first.

    That is a different input from the one the run scored, so the numbers drifted
    for the very same sequences. Only equal-length designs were covered before,
    where the padding happens to be a no-op.
    """
    result, oracle = short_design

    pd.testing.assert_frame_equal(result.predict(oracle), result.predictions, atol=1e-6, check_dtype=False)


def test_the_short_designs_stayed_short(short_design):
    result, _ = short_design

    assert all(len(sequence) == _SHORT for sequence in result.sequences)


def _stochastically_filled(output_dir, *, record_fill_context, fill="random"):
    """A short design whose flanks are drawn, optionally writing them down."""
    torch.manual_seed(0)
    oracle = create_dilated_cnn(
        ["cellA", "cellB", "cellC"], input_length=LENGTH, output_bins=1, **_ARCHITECTURE, **_TINY
    )
    start = SequenceData.from_integer_encoded(
        torch.tensor([[0, 1, 2, 3] * (_SHORT // 4)]), input_length=_SHORT, bin_size=1
    )
    design = Generation(
        model=oracle,
        sequences=start,
        on_target=["cellA"],
        off_target="all",
        objective="composite_specificity",
        fill=fill,
        record_fill_context=record_fill_context,
        n_candidates=2,
        seed=0,
        output_dir=output_dir,
        max_iter=10,
        method_params={"batch_size": 2, "input_loss": "l1", "output_loss": "poisson", "verbose": False},
    )
    return design, oracle


def test_a_stochastic_fill_remeasures_without_saved_context(tmp_path):
    """The run drew its flanks once and did not record them, so they are drawn again.

    Still the same strategy and the same design length, so the numbers stay close;
    the point is that 'exactly' needs either a deterministic fill or a recorded one.
    """
    design, oracle = _stochastically_filled(tmp_path / "design", record_fill_context=False)
    result = design.run()

    again = result.predict(oracle)

    assert "fill_context" not in result.artifacts
    assert result.fill_context() is None
    pd.testing.assert_frame_equal(again, result.predictions, atol=5e-3, check_dtype=False)
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(again, result.predictions, atol=1e-7, check_dtype=False)
    assert result.config["generation"]["oracles"][0]["settings"]["fill"]["seed"] == 0


def test_a_recorded_fill_context_replays_a_stochastic_fill_exactly(tmp_path):
    """Recording the drawn flanks turns the re-measurement above into a replay.

    The design goes back into the very window the oracle saw, so the fill being
    stochastic stops mattering: the numbers are the run's own.
    """
    design, oracle = _stochastically_filled(tmp_path / "design", record_fill_context=True)
    result = design.run()

    context = result.fill_context()

    assert result.artifacts["fill_context"].exists()
    assert sorted(context) == ["oracle0"]
    assert context["oracle0"].shape == (1, LENGTH, 4)
    pd.testing.assert_frame_equal(result.predict(oracle), result.predictions, atol=1e-6, check_dtype=False)


def test_recording_a_fill_context_needs_a_fill_that_stays_fixed(tmp_path):
    """Without a fill strategy the oracle refills its window on every call.

    There is no single context to record then, and writing one arbitrary draw
    would claim a replay the record cannot support.
    """
    with pytest.raises(ValueError, match="fill=None.*short design"):
        _stochastically_filled(tmp_path / "design", record_fill_context=True, fill=None)


# A design shorter than the oracle's window only means anything in the context the
# run put it in. These cover reading such a run back: the fill it actually used has
# to survive the record, and the designs have to go back where the run placed them.


def test_a_custom_fill_survives_the_record_and_replays_exactly(tmp_path):
    """Review finding T44-R7: only a preset *name* was kept, so placement was lost."""
    design, oracle = _stochastically_filled(
        tmp_path / "design",
        record_fill_context=True,
        fill=FillConfig(strategy="N", placement="left"),
    )
    oracle.eval()
    result = design.run()

    again = result.predict(oracle)

    assert np.allclose(result.predictions.to_numpy(), again.to_numpy(), atol=1e-6)


def test_the_recorded_fill_keeps_the_placement_it_ran_under(tmp_path):
    design, _ = _stochastically_filled(
        tmp_path / "design",
        record_fill_context=False,
        fill=FillConfig(strategy="N", placement="left"),
    )
    result = design.run()

    assert result._recorded_fill(0).placement == "left"
    assert result._recorded_fill(0).strategy == "N"


def test_a_short_design_becomes_a_container_with_its_own_oracle(tmp_path):
    """Review finding T44-R5: the run's own oracle was refused for its own designs."""
    design, oracle = _stochastically_filled(
        tmp_path / "design",
        record_fill_context=True,
        fill=FillConfig(strategy="N", placement="left"),
    )
    result = design.run()

    container = result.to_sequence_data(model=oracle)

    assert len(container) == len(result)
    assert container.input_length == LENGTH


def test_a_short_design_is_placed_where_the_run_put_it(tmp_path):
    """Left placement means the design starts at base 0, not in the middle."""
    design, oracle = _stochastically_filled(
        tmp_path / "design",
        record_fill_context=True,
        fill=FillConfig(strategy="N", placement="left"),
    )
    result = design.run()

    container = result.to_sequence_data(model=oracle)
    window = container.one_hot[0]

    # The design occupies the first _SHORT bases; the N fill behind it is encoded as
    # unset columns, which is what the oracle was actually shown.
    designed = seq_to_one_hot_torch(result.sequences[0], channels_first=False)
    assert torch.equal(window[:_SHORT], designed)
    assert torch.all(window[_SHORT:].sum(dim=-1) == 0)


def test_the_record_names_the_weights_that_actually_designed(tmp_path):
    """Review finding T44-R5: the fingerprint was taken at construction only.

    A caller keeps their model between composing a run and running it. Whatever
    they do to it in between is what designs, so that is what has to be recorded.
    """
    oracle = _oracle_with(["cellA", "cellB", "cellC"])
    design = _generation(oracle, tmp_path / "design")
    composed = design.preview()[SETTINGS_KEY]["oracles"][0]["weights"]

    with torch.no_grad():
        next(oracle.parameters()).add_(1.0)
    result = design.run()

    executed = result.config[SETTINGS_KEY]["oracles"][0]["weights"]
    assert executed != composed


# --------------------------------------------------------------------------- #
# What the caller keeps, and what a settings file can carry
# --------------------------------------------------------------------------- #


def test_designing_leaves_the_callers_random_streams_alone(oracle, tmp_path):
    """Seeding is process-wide, and a notebook's next cell draws from those streams."""
    import random

    random.seed(1234)
    before = [random.random() for _ in range(3)]
    random.seed(1234)

    _generation(oracle, tmp_path / "design", seed=7).run()

    assert [random.random() for _ in range(3)] == before


def test_editing_a_supplied_tensor_after_composing_does_not_change_the_run(oracle, tmp_path):
    """preview() states what the run will do, so its settings cannot be the caller's object."""
    weights = torch.zeros(1, 4, LENGTH)
    design = _generation(
        oracle, tmp_path / "design", max_iter=2, method_params={"batch_size": 2, "initial_weights": weights}
    )
    composed = design.preview()

    weights.fill_(5.0)

    assert design.preview() == composed


def test_a_live_objective_is_not_exported_as_a_runnable_job(saved_oracle, tmp_path):
    """A job names its objective as a preset; one the caller built has no name to give."""
    objective = WeightedCompositeObjective([MeanOnStrength(weight=1.0)])
    design = _generation(saved_oracle, tmp_path / "design", objective=objective)

    with pytest.raises(ValueError, match="objective was given as a live object"):
        design.to_yaml(tmp_path / "settings.yaml")


def test_a_run_without_an_objective_is_refused_where_it_is_composed(oracle, tmp_path):
    """It used to be accepted, then fail mid-run about an argument this API never takes."""
    with pytest.raises(ValueError, match="objective is required"):
        _generation(oracle, tmp_path / "design", objective=None, off_target="none")


def test_naming_every_competing_track_runs_like_all_across_several_oracles(tmp_path):
    """The scope is one statement about the run, not one per oracle.

    Narrowing it per oracle left one asking to ignore its off-targets while another
    asked to hold them down, which the engine refuses — although naming exactly
    those tracks is what ``off_target="all"`` means.
    """
    oracles = [_oracle_with(["cellA"]), _oracle_with(["cellB", "cellC"])]
    design = _generation(oracles, tmp_path / "design", on_target=["cellA", "cellB"], off_target=["cellC"])

    modes = {config["sparsity_mode"] for config in design.preview()["target_configs"]}

    assert modes == {"zero"}


def test_a_settings_file_carries_a_fill_the_caller_built(saved_oracle, tmp_path):
    """A fill has no preset name, but it is written field by field, so it survives."""
    fill = FillConfig(strategy="N", placement="left")
    design = _generation(saved_oracle, tmp_path / "design", fill=fill)

    replayed = Generation.from_yaml(
        design.to_yaml(tmp_path / "settings.yaml"),
        model=saved_oracle,
        sequences=SequenceData.from_model([START], model=saved_oracle.module),
        output_dir=tmp_path / "replay",
    )

    assert (
        replayed.preview()[SETTINGS_KEY]["oracles"][0]["settings"]["fill"]
        == (design.preview()[SETTINGS_KEY]["oracles"][0]["settings"]["fill"])
    )


def test_two_live_objectives_that_score_differently_are_different_runs(oracle, tmp_path):
    """The objective decides which candidates come back, so it decides the run id.

    Refreshing the oracles before the run re-read the objective from the settings it
    had already written, and described that description: every live objective became
    ``builtins.dict`` and two runs with different losses shared one identity.
    """
    from regrex.generating.objectives import AllOn, MeanOnStrength, WeightedCompositeObjective

    ids = []
    for name, component in (("mean", MeanOnStrength()), ("allon", AllOn())):
        result = Generation(
            model=oracle,
            sequences=SequenceData.from_model([START], model=oracle),
            on_target=["cellA"],
            off_target="all",
            objective=WeightedCompositeObjective([component]),
            n_candidates=2,
            seed=0,
            output_dir=tmp_path / name,
            max_iter=3,
            method_params={"batch_size": 2, "lr": 0.5, "input_loss": "l1", "output_loss": "poisson"},
        ).run()
        ids.append(result.run_id)

    assert ids[0] != ids[1]


# --------------------------------------------------------------------------- #
# A cap stricter than the free optimum, through the public API and its record
# --------------------------------------------------------------------------- #

_STRICT_FRACTION = 0.05  # floor(0.05 * 64) = 3 edits


@pytest.fixture(scope="module")
def strictly_capped(oracle, tmp_path_factory):
    """Issue #630: this used to raise once the optimization had already been paid for."""
    directory = tmp_path_factory.mktemp("capped") / "design"
    return _generation(oracle, directory, max_edit_fraction=_STRICT_FRACTION).run()


def test_a_strict_cap_still_designs_something(strictly_capped, designed):
    allowance = int(LENGTH * _STRICT_FRACTION)
    counts = strictly_capped.candidates["edit_count"]

    assert counts.le(allowance).all(), counts.tolist()
    assert counts.max() > 0, "a run that returns the input unchanged is a failed design"
    # The same configuration without the strict cap wants more edits than it allows.
    assert designed.candidates["edit_count"].max() > allowance


def test_the_strictly_capped_edits_are_the_edits_that_are_there(strictly_capped):
    """The recorded count has to be the design, not the optimizer's intention."""
    for _, row in strictly_capped.candidates.iterrows():
        edited = _edited_positions(row["sequence"])
        assert row["edit_count"] == len(edited)
        assert all(position in EDITABLE for position in edited)
        assert row["edit_allowance"] == int(LENGTH * _STRICT_FRACTION)


def test_a_strictly_capped_run_reopens_and_re_predicts(strictly_capped, oracle):
    reopened = GenerationResult.open(strictly_capped.run_dir)

    pd.testing.assert_frame_equal(reopened.candidates, strictly_capped.candidates)
    np.testing.assert_allclose(
        reopened.predict(oracle).to_numpy(), strictly_capped.predictions.to_numpy(), rtol=1e-5, atol=1e-6
    )
    # The cap belongs to the run, not to the optimizer's parameters.
    assert reopened.config["generation"]["hard_edit_budget_fraction"] == _STRICT_FRACTION
    assert reopened.config["generation"]["method_params"]["l"] == 0
    assert "edit_allowance" not in reopened.config["generation"]["method_params"]


def test_a_strictly_capped_run_replays_to_the_same_designs(saved_oracle, tmp_path):
    """Replay has to reproduce the constrained search, not merely the stored cap."""
    design = _generation(saved_oracle, tmp_path / "design", max_edit_fraction=_STRICT_FRACTION)
    first = design.run()

    replay = Generation.from_yaml(
        first.run_dir / "generation.yaml",
        model=saved_oracle,
        sequences=SequenceData.from_model([START], model=saved_oracle.module),
        output_dir=tmp_path / "replay",
    )
    second = replay.run()

    assert replay.preview()["hard_edit_budget_fraction"] == _STRICT_FRACTION
    columns = ["sequence", "edit_count", "edit_allowance", "objective_loss"]
    pd.testing.assert_frame_equal(first.candidates[columns], second.candidates[columns])
