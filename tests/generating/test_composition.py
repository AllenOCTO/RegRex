"""Composing a generation run from explicit arguments.

Nothing scientific is inherited from a preset the caller never named, so these
tests pin what must be stated and what the engine actually does with it.
"""

import pytest
import torch

from regrex.generating._composition import (
    build_method_params,
    build_target_config,
    resolve_preset,
)
from regrex.generating.objectives import WeightedCompositeObjective

TRACKS = ["cellA", "cellB", "cellC"]


def _target(on_target=("cellA",), off_target="all", track_names=None):
    return build_target_config(
        on_target=list(on_target),
        off_target=off_target,
        track_names=TRACKS if track_names is None else track_names,
        species="human",
        fill=None,
    )


# --------------------------------------------------------------------------- #
# Named presets resolve through the shared config locator
# --------------------------------------------------------------------------- #


def test_objective_preset_resolves_to_the_real_objective():
    assert isinstance(resolve_preset("generation_objective", "composite_specificity"), WeightedCompositeObjective)


def test_loss_preset_resolves_to_a_torch_loss():
    assert isinstance(resolve_preset("loss", "l1"), torch.nn.Module)


def test_unknown_preset_lists_what_exists():
    with pytest.raises(ValueError, match="Available:"):
        resolve_preset("generation_objective", "no_such_objective")


def test_unknown_preset_group_fails_rather_than_guessing_a_path():
    with pytest.raises(ValueError, match="No generation config path"):
        resolve_preset("not_a_group", "anything")


# --------------------------------------------------------------------------- #
# What competes with the design must be stated, not inherited
# --------------------------------------------------------------------------- #


def test_all_makes_every_other_track_compete():
    assert _target(off_target="all")["sparsity_mode"] == "zero"


def test_none_keeps_other_tracks_out_of_the_objective():
    assert _target(off_target="none")["sparsity_mode"] == "ignore"


def test_naming_every_competing_track_is_accepted():
    assert _target(off_target=["cellB", "cellC"])["sparsity_mode"] == "zero"


def test_explicit_competitors_select_only_named_outputs():
    target = _target(off_target=["cellB"])
    assert target["off_target_names"] == ["cellB"]
    assert target["sparsity_mode"] == "zero"


@pytest.mark.parametrize(
    "competitors,match",
    [
        (["cellA"], "disjoint"),
        (["cellB", "cellB"], "repeats a track"),
        (["unknown"], "does not predict"),
    ],
)
def test_explicit_competitors_are_known_unique_and_disjoint(competitors, match):
    with pytest.raises(ValueError, match=match):
        _target(off_target=competitors)


def test_competitor_subset_is_narrowed_per_oracle_without_mixing_policies():
    from regrex.generating._composition import build_target_configs

    configs = build_target_configs(
        on_target=["cellA"],
        off_target=["cellB"],
        oracle_tracks=[["cellA", "unrelated"], ["cellB", "cellA"]],
        species="human",
        fill=None,
    )
    assert [config["off_target_names"] for config in configs] == [[], ["cellB"]]
    assert {config["sparsity_mode"] for config in configs} == {"zero"}


def test_unknown_track_names_are_rejected():
    with pytest.raises(ValueError, match="does not predict"):
        _target(on_target=["nope"])


def test_on_target_must_name_something():
    with pytest.raises(ValueError, match="at least one track"):
        _target(on_target=[])


def test_repeated_on_target_is_rejected():
    with pytest.raises(ValueError, match="repeats a track"):
        _target(on_target=["cellA", "cellA"])


def test_target_config_records_the_named_tracks_in_order():
    assert _target(on_target=["cellC", "cellA"], off_target="none")["target_names"] == ["cellC", "cellA"]


# --------------------------------------------------------------------------- #
# design_window is the editable region; Ledidi freezes the complement
# --------------------------------------------------------------------------- #


def _params(design_window=None, design_length=8, **kwargs):
    defaults = {
        "n_candidates": 4,
        "trajectory": None,
        "input_loss": None,
        "output_loss": None,
        "device": "cpu",
        "extra": None,
    }
    defaults.update(kwargs)
    return build_method_params(design_window=design_window, design_length=design_length, **defaults)


def test_design_window_freezes_everything_outside_it():
    """The API names the editable region; Ledidi's input_mask names frozen positions."""
    assert _params(design_window=(2, 5))["input_mask"] == [0, 1, 6, 7]


def test_design_window_is_inclusive_at_both_ends():
    assert _params(design_window=(0, 7))["input_mask"] == []


def test_no_window_leaves_the_design_unconstrained():
    assert "input_mask" not in _params()


def test_window_outside_the_design_is_rejected():
    with pytest.raises(ValueError, match="falls outside"):
        _params(design_window=(4, 12))


def test_reversed_window_is_rejected():
    with pytest.raises(ValueError, match="is after end"):
        _params(design_window=(6, 2))


def test_malformed_window_is_rejected():
    with pytest.raises(ValueError, match=r"design_window must be"):
        _params(design_window=(1, 2, 3))


# --------------------------------------------------------------------------- #
# Ledidi parameters
# --------------------------------------------------------------------------- #


def test_history_is_always_requested_so_it_survives_the_run():
    assert _params()["return_history"] is True


def test_trajectory_is_off_unless_an_interval_is_given():
    assert "trajectory_interval" not in _params()
    assert _params(trajectory=10)["trajectory_interval"] == 10


def test_extra_parameters_are_passed_through():
    assert _params(extra={"max_iter": 25})["max_iter"] == 25


def test_api_arguments_win_over_extra_parameters():
    """n_candidates is the API's spelling of n_samples; it must not be shadowed."""
    assert _params(n_candidates=4, extra={"n_samples": 99})["n_samples"] == 4


# --------------------------------------------------------------------------- #
# A group at its own package is overridden by name alone
# --------------------------------------------------------------------------- #


def test_fill_preset_resolves_at_its_own_package():
    """fill sits at the config root, so `fill@fill=` would be rejected by Hydra."""
    from regrex.utils.fill_strategies import FillConfig

    assert isinstance(resolve_preset("fill", "random"), FillConfig)


def test_fill_preset_is_seeded_so_repeating_a_run_repeats_its_flanks():
    assert resolve_preset("fill", "random").seed is not None


def test_the_legacy_edit_penalty_matches_the_shipped_configs_not_ledidis_default():
    """Ledidi's own l=0.1 penalises every edit; RegRex ships l=0 and bounds edits elsewhere."""
    assert _params()["l"] == 0


def test_the_legacy_edit_penalty_can_still_be_set():
    assert _params(extra={"l": 0.25})["l"] == 0.25
