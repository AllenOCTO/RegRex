"""The generation-method lookup and what each adapter owns.

Adding a method means writing an adapter and naming it in the lookup, so these
check the seam itself: that the lookup is the only place a method is chosen, that
each adapter refuses what its optimizer cannot do, and that the parameters a run
records are read back through the same adapter.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from regrex.generating._method_config import compose_method
from regrex.generating._methods import METHODS, OWNED_METHOD_KEYS, method_adapter

# The parameters the public API sets from its own arguments, spelled out here rather
# than read from the implementation. A key dropped from OWNED_METHOD_KEYS then leaks
# into a replay, and the leak has to fail a test instead of travelling with it.
PUBLIC_ARGUMENT_KEYS = ("n_samples", "input_mask", "trajectory_interval", "return_history")


def test_the_lookup_answers_for_every_configurable_method():
    """Every name a config may select resolves to an adapter that names itself."""
    assert set(METHODS) == {"ledidi", "gradabeam"}
    for name in METHODS:
        assert method_adapter(name).name == name


@pytest.mark.parametrize("name", ["", "LEDIDI", "ledidi2", "simulated_annealing", None, 7])
def test_an_unknown_method_is_refused_by_name(name):
    """One message, from one place, naming what may be chosen instead."""
    with pytest.raises(ValueError, match="Unknown generation method"):
        method_adapter(name)


def test_both_methods_freeze_everything_outside_the_design_window():
    """The window is inclusive, and what each optimizer takes is its complement."""
    for name in METHODS:
        params = method_adapter(name).compose_parameters(
            design_window=(2, 5),
            design_length=8,
            n_candidates=3,
            trajectory=None,
            input_loss=None,
            output_loss=None,
            extra=None,
        )
        assert params["input_mask"] == [0, 1, 6, 7], name
        assert params["n_samples"] == 3, name


@pytest.mark.parametrize(
    "window",
    [(5, 2), (-1, 4), (0, 8), (3,)],
)
def test_a_window_outside_the_design_is_refused_by_both_methods(window):
    """One geometry owner, so neither method accepts a window the other rejects."""
    for name in METHODS:
        with pytest.raises(ValueError):
            method_adapter(name).compose_parameters(
                design_window=window,
                design_length=8,
                n_candidates=None,
                trajectory=None,
                input_loss=None,
                output_loss=None,
                extra=None,
            )


def test_ledidi_takes_its_named_losses_and_keeps_its_history():
    """Ledidi's shipped edit weight is zero and its history is always kept."""
    params = method_adapter("ledidi").compose_parameters(
        design_window=None,
        design_length=8,
        n_candidates=None,
        trajectory=4,
        input_loss="an-input-loss",
        output_loss="an-output-loss",
        extra={"max_iter": 3},
    )
    assert params["l"] == 0
    assert params["return_history"] is True
    assert params["trajectory_interval"] == 4
    assert params["input_loss"] == "an-input-loss"
    assert params["output_loss"] == "an-output-loss"
    assert params["max_iter"] == 3
    assert method_adapter("ledidi").default_input_loss == "l1"


@pytest.mark.parametrize(
    "extra_argument,expected",
    [
        ({"input_loss": "l1"}, "omit input_loss and output_loss"),
        ({"output_loss": "poisson"}, "omit input_loss and output_loss"),
        ({"trajectory": 2}, "per-position trajectory capture is not supported"),
    ],
)
def test_gradabeam_refuses_the_arguments_only_ledidi_takes(extra_argument, expected):
    """GrAdaBeam scores the generation objective and records scalar history only."""
    arguments = {
        "design_window": None,
        "design_length": 8,
        "n_candidates": None,
        "trajectory": None,
        "input_loss": None,
        "output_loss": None,
        "extra": None,
    }
    arguments.update(extra_argument)
    with pytest.raises(ValueError, match=expected):
        method_adapter("gradabeam").compose_parameters(**arguments)  # type: ignore[arg-type]


def test_gradabeam_requires_an_objective_and_no_loss_composition():
    """The restriction lives with the method, not in the shared constructor."""
    adapter = method_adapter("gradabeam")
    with pytest.raises(ValueError, match="requires generation_objective"):
        adapter.check_configuration(method_params={}, generation_objective=None, loss_balance=None)
    with pytest.raises(ValueError, match="does not support loss_balance"):
        adapter.check_configuration(method_params={}, generation_objective=object(), loss_balance=object())
    adapter.check_configuration(method_params={}, generation_objective=object(), loss_balance=None)


def test_ledidi_requires_a_zero_legacy_weight_only_under_a_composition():
    """Normalized composition replaces Ledidi's own edit weighting, so it must be zero."""
    from regrex.generating.loss_composition import NormalizedLossComposition

    adapter = method_adapter("ledidi")
    composition = NormalizedLossComposition(output_weight=0.5, edit_budget_fraction=0.1)
    with pytest.raises(ValueError, match="must be 0"):
        adapter.check_configuration(method_params={"l": 0.25}, generation_objective=object(), loss_balance=composition)
    adapter.check_configuration(method_params={"l": 0}, generation_objective=object(), loss_balance=composition)
    # Without a composition Ledidi keeps its own equation, whatever the weight is.
    adapter.check_configuration(method_params={"l": 0.25}, generation_objective=object(), loss_balance=None)


def test_the_owned_keys_are_exactly_the_arguments_the_public_api_sets():
    """One list of them, so a new public argument cannot quietly stay replayable."""
    assert set(OWNED_METHOD_KEYS) == set(PUBLIC_ARGUMENT_KEYS)


@pytest.mark.parametrize("name", ["ledidi", "gradabeam"])
def test_replay_reads_recorded_parameters_back_without_the_owned_keys(name, tmp_path):
    """Keys the public API sets from its own arguments are not replayed as parameters."""
    recorded = dict.fromkeys(PUBLIC_ARGUMENT_KEYS, "recorded") | {"max_iter": 5, "beam_size": 4}
    method_params, recipes = method_adapter(name).replay_parameters(
        recorded, stated={}, chosen={}, executed=True, prepared_objective=False, path=tmp_path / "job.yaml"
    )
    # The whole mapping, so a key that survives the filter is a failure here.
    assert method_params == {"max_iter": 5, "beam_size": 4}
    assert recipes == {}


def test_ledidi_replay_prefers_the_loss_a_job_named_over_a_recorded_descriptor(tmp_path):
    """An unrun job names its losses in its defaults; a record wrote the module down."""
    method_params, recipes = method_adapter("ledidi").replay_parameters(
        {"output_loss": "<a live module>"},
        stated={"input_loss": "l1"},
        chosen={"loss@generator.method_params.output_loss": "poisson"},
        executed=False,
        prepared_objective=False,
        path=tmp_path / "job.yaml",
    )
    assert method_params == {"input_loss": "l1", "output_loss": "poisson"}
    assert recipes == {}


def test_ledidi_replay_drops_the_loss_derived_from_a_prepared_objective(tmp_path):
    """The replay prepares its own derived loss against its own baseline."""
    recorded = {
        "output_loss": {"_target_": "regrex.generating.generator._PreparedObjectiveLoss"},
        "max_iter": 2,
    }
    method_params, _ = method_adapter("ledidi").replay_parameters(
        recorded, stated={}, chosen={}, executed=True, prepared_objective=True, path=tmp_path / "record.yaml"
    )
    assert "output_loss" not in method_params
    assert method_params == {"max_iter": 2}


def test_ledidi_replay_refuses_an_objective_recorded_as_weight_digests(tmp_path):
    """Rebuilding it from the file would give the same class with different numbers."""
    recorded = {
        "output_loss": {
            "_target_": "regrex.generating.generator._PreparedObjectiveLoss",
            "state": {"weight": "sha256:..."},
        }
    }
    with pytest.raises(ValueError, match="supply the original objective explicitly"):
        method_adapter("ledidi").replay_parameters(
            recorded, stated={}, chosen={}, executed=True, prepared_objective=True, path=tmp_path / "record.yaml"
        )


def test_shared_config_composition_follows_the_lookup(monkeypatch):
    """Registering an adapter is enough; config composition keeps no second list of names.

    The lookup is the claim this module exists to protect, and it only holds if every
    gate in front of a method reads it. ``compose_method`` guards the Hydra side, so a
    name the lookup knows must get past it.
    """
    with pytest.raises(ValueError, match="Unknown generation method"):
        compose_method("nosuchmethod")

    monkeypatch.setitem(METHODS, "nosuchmethod", lambda: SimpleNamespace(display_name="NoSuch"))
    with pytest.raises(Exception) as caught:  # noqa: B017 - the preset is missing; the name is not
        compose_method("nosuchmethod")
    assert "Unknown generation method" not in str(caught.value)


def test_each_adapter_names_itself_for_messages():
    """The display name belongs to the method, so no shared code spells it out."""
    assert {name: method_adapter(name).display_name for name in METHODS} == {
        "ledidi": "Ledidi",
        "gradabeam": "GrAdaBeam",
    }
