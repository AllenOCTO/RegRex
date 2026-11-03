"""Durable generation record: candidate table, loss history, write/read/discover."""

import pandas as pd
import pytest
import torch

from regrex.generating._record import (
    CANDIDATES_FILENAME,
    CONFIG_FILENAME,
    FILL_CONTEXT_FILENAME,
    LOSS_HISTORY_FILENAME,
    build_candidate_table,
    build_loss_history,
    canonical_config,
    discover_runs,
    draw_order_for,
    read_fill_context,
    read_run_record,
    run_id_for,
    write_run_record,
)
from regrex.generating.objectives import MeanOnStrength, WeightedCompositeObjective
from regrex.utils.fill_strategies import FillConfig
from regrex.utils.sequence_encoding import seq_to_one_hot_torch

SEQUENCES = ["ACGTACGT", "TTTTGGGG", "CCCCAAAA"]


def _one_hot(sequences):
    """Stack sequences as the generator stores them: channels-first ``(N, 4, L)``."""
    return torch.stack([seq_to_one_hot_torch(seq, channels_first=True).squeeze(0) for seq in sequences])


def _results(**overrides):
    """A result mapping shaped like ``LedidiGenerator.generate()`` returns."""
    results = {
        "designed_sequences": _one_hot(SEQUENCES),
        "candidate_order": "sample",
        "designed_predictions": torch.tensor([[0.1, 0.9], [0.2, 0.8], [0.3, 0.7]]),
        "edit_counts": torch.tensor([4, 5, 6]),
        "optimization_history": {
            "input_loss": [1.0, 0.8, 0.6],
            "output_loss": [2.0, 1.5, 1.2],
            "total_loss": [3.0, 2.3, 1.8],
            "mean_edits": [1.0, 3.0, 5.0],
        },
        "hard_edit_budget": None,
    }
    results.update(overrides)
    return results


# --------------------------------------------------------------------------- #
# Run identity
# --------------------------------------------------------------------------- #


def test_run_id_is_stable_and_order_independent():
    assert run_id_for({"seed": 0, "name": "a"}) == run_id_for({"name": "a", "seed": 0})


def test_run_id_changes_with_the_seed():
    assert run_id_for({"seed": 0}) != run_id_for({"seed": 1})


# --------------------------------------------------------------------------- #
# Draw order
# --------------------------------------------------------------------------- #


def test_unranked_run_without_a_budget_is_in_draw_order():
    assert draw_order_for(_results(), 3) == [0, 1, 2]


def test_budget_retained_indices_give_draw_order():
    """The budget drops candidates before ranking, preserving order."""
    results = _results(
        hard_edit_budget={"retained_indices": torch.tensor([1, 4, 5])},
    )

    assert draw_order_for(results, 3) == [1, 4, 5]


def test_ranked_run_without_a_recorded_permutation_refuses_to_guess():
    """Sorting discards draw order; inventing one would mislabel every candidate."""
    assert draw_order_for(_results(candidate_order="rank"), 3) is None


def test_recorded_ranking_permutation_recovers_draw_order():
    results = _results(candidate_order="rank", candidate_ranking=torch.tensor([2, 0, 1]))

    assert draw_order_for(results, 3) == [2, 0, 1]


def test_retained_indices_already_name_the_draw_at_each_rank():
    """The generator reorders retained_indices with the same permutation it sorts by.

    They therefore arrive in the candidates' current order and are the answer as
    they stand. This test previously asserted the permutation applied *again*,
    which is the defect the reviewer found as T44-R8: it was written from reading
    the record code rather than from what the generator actually hands it.
    ``test_generate_record_integration`` pins the same contract against the real
    generator, which is what would have caught the mistake.
    """
    results = _results(
        candidate_order="rank",
        candidate_ranking=torch.tensor([2, 0, 1]),
        hard_edit_budget={"retained_indices": torch.tensor([3, 5, 9])},
    )

    assert draw_order_for(results, 3) == [3, 5, 9]


def test_the_ranking_carries_the_draws_when_no_budget_filtered_anything():
    """Without a budget a pre-sort position is its own draw, so the permutation is it."""
    results = _results(candidate_order="rank", candidate_ranking=torch.tensor([2, 0, 1]))

    assert draw_order_for(results, 3) == [2, 0, 1]


# --------------------------------------------------------------------------- #
# Candidate table
# --------------------------------------------------------------------------- #


def test_candidate_table_carries_sequences_and_identity():
    table = build_candidate_table(_results(), run_id="abc123", track_names=["cellA", "cellB"])

    assert list(table["sequence"]) == SEQUENCES
    assert list(table["candidate_id"]) == ["abc123-d000", "abc123-d001", "abc123-d002"]
    assert list(table["draw_index"]) == [0, 1, 2]
    assert list(table["run_id"]) == ["abc123"] * 3


def test_candidate_table_names_prediction_columns_after_tracks():
    table = build_candidate_table(_results(), run_id="r", track_names=["cellA", "cellB"])

    assert table["opt_cellA"].tolist() == pytest.approx([0.1, 0.2, 0.3])
    assert table["opt_cellB"].tolist() == pytest.approx([0.9, 0.8, 0.7])


def test_candidate_table_falls_back_to_positional_track_names():
    """A track-name list that does not match the prediction width is not trusted."""
    table = build_candidate_table(_results(), run_id="r", track_names=["only_one"])

    assert "opt_track0" in table.columns
    assert "opt_only_one" not in table.columns


def test_candidate_table_refuses_to_let_one_track_name_hold_two_columns():
    """Review finding T44-R9: the second column silently replaced the first.

    Columns are keyed by track name, so two oracles both predicting ``cellA``
    left one ``opt_cellA`` holding the later oracle's numbers and no trace of
    the earlier one's.
    """
    with pytest.raises(ValueError, match="collide on"):
        build_candidate_table(_results(), run_id="r", track_names=["cellA", "cellA"])


def test_ranked_run_numbers_ranks_and_marks_ids_by_position():
    results = _results(
        candidate_order="rank",
        objective_losses=torch.tensor([0.1, 0.2, 0.3]),
        objective_component_losses={"AllOn": torch.tensor([0.05, 0.1, 0.15])},
    )
    table = build_candidate_table(results, run_id="r", track_names=["cellA", "cellB"])

    assert list(table["rank"]) == [1, 2, 3]
    assert table["objective_loss"].tolist() == pytest.approx([0.1, 0.2, 0.3])
    assert table["comp_AllOn"].tolist() == pytest.approx([0.05, 0.1, 0.15])
    assert list(table["candidate_id"]) == ["r-p000", "r-p001", "r-p002"]


def test_unranked_run_has_no_rank_or_objective_values():
    table = build_candidate_table(_results(), run_id="r")

    assert table["rank"].isna().all()
    assert table["objective_loss"].isna().all()
    assert list(table["candidate_order"]) == ["sample"] * 3


# --------------------------------------------------------------------------- #
# Loss history
# --------------------------------------------------------------------------- #


def test_loss_history_is_one_row_per_iteration():
    history = build_loss_history(_results())

    assert list(history["iteration"]) == [1, 2, 3]
    assert history["total_loss"].tolist() == pytest.approx([3.0, 2.3, 1.8])
    assert list(history["optimization_run"]) == [0, 0, 0]


def test_loss_history_separates_repeated_runs():
    results = _results(
        optimization_history=[
            {"total_loss": [3.0, 2.0]},
            {"total_loss": [5.0, 4.0, 3.0]},
        ]
    )
    history = build_loss_history(results)

    assert list(history["optimization_run"]) == [0, 0, 1, 1, 1]
    assert list(history["iteration"]) == [1, 2, 1, 2, 3]


def test_loss_history_includes_objective_components():
    results = _results(optimization_history={"total_loss": [3.0, 2.0], "component_losses": {"QuietOff": [1.0, 0.5]}})

    assert build_loss_history(results)["comp_QuietOff"].tolist() == pytest.approx([1.0, 0.5])


def test_absent_history_is_none_not_an_empty_table():
    assert build_loss_history(_results(optimization_history=None)) is None


# --------------------------------------------------------------------------- #
# Write, read, discover
# --------------------------------------------------------------------------- #


def _write_run(directory, *, seed=0, name="design"):
    config = {"seed": seed, "name": name}
    run_id = run_id_for(config)
    results = _results()
    return run_id, write_run_record(
        directory,
        config=config,
        run_id=run_id,
        candidates=build_candidate_table(results, run_id=run_id, track_names=["cellA", "cellB"]),
        loss_history=build_loss_history(results),
    )


def test_record_round_trips_without_losing_precision(tmp_path):
    run_id, written = _write_run(tmp_path / "run")

    assert set(written) == {"config", "candidates", "loss_history", "commit"}
    record = read_run_record(tmp_path / "run")
    assert record.run_id == run_id
    assert record.config["seed"] == 0
    assert record.config["name"] == "design"
    assert list(record.candidates["sequence"]) == SEQUENCES
    assert record.candidates["opt_cellA"].tolist() == pytest.approx([0.1, 0.2, 0.3])
    assert len(record.loss_history) == 3


def test_record_files_are_the_agreed_formats(tmp_path):
    _write_run(tmp_path / "run")

    assert (tmp_path / "run" / CONFIG_FILENAME).exists()
    assert (tmp_path / "run" / CANDIDATES_FILENAME).exists()
    assert (tmp_path / "run" / LOSS_HISTORY_FILENAME).exists()
    assert "seed: 0" in (tmp_path / "run" / CONFIG_FILENAME).read_text()


def test_run_settings_are_read_from_the_record_not_the_directory_name(tmp_path):
    """The point of the config record: no regex over experiment directory names."""
    _write_run(tmp_path / "whatever_the_folder_is_called", seed=7, name="enhancer_A")

    record = read_run_record(tmp_path / "whatever_the_folder_is_called")
    assert record.config["name"] == "enhancer_A"
    assert record.config["seed"] == 7


def test_record_is_found_one_level_down(tmp_path):
    """Runs write artifacts into a subdirectory; a path to the run still resolves."""
    _write_run(tmp_path / "run" / "generated_sequences")

    assert read_run_record(tmp_path / "run").run_id


def test_missing_record_names_the_fallback_reader(tmp_path):
    (tmp_path / "empty").mkdir()

    with pytest.raises(FileNotFoundError, match="parse_design_fasta"):
        read_run_record(tmp_path / "empty")


def test_wandb_pointer_is_recorded_as_ids_only(tmp_path):
    config = {"seed": 0}
    run_id = run_id_for(config)
    results = _results()
    write_run_record(
        tmp_path / "run",
        config=config,
        run_id=run_id,
        candidates=build_candidate_table(results, run_id=run_id),
        wandb_info={"entity": "octo", "project": "regrex", "run_id": "xyz", "url": "https://wandb.ai/x"},
    )

    assert read_run_record(tmp_path / "run").wandb_url == "https://wandb.ai/x"


def test_no_wandb_pointer_is_absent_not_an_error(tmp_path):
    _write_run(tmp_path / "run")

    assert read_run_record(tmp_path / "run").wandb_url is None


def test_discover_finds_every_run_under_a_root(tmp_path):
    _write_run(tmp_path / "sweep" / "job0" / "generated_sequences", seed=1)
    _write_run(tmp_path / "sweep" / "job1" / "generated_sequences", seed=2)
    (tmp_path / "sweep" / "not_a_run").mkdir(parents=True)

    found = discover_runs(tmp_path)
    assert len(found) == 2
    assert {run.parent.name for run in found} == {"job0", "job1"}


def test_discovered_runs_have_distinct_identities(tmp_path):
    _write_run(tmp_path / "a" / "generated_sequences", seed=1)
    _write_run(tmp_path / "b" / "generated_sequences", seed=2)

    ids = {read_run_record(run).run_id for run in discover_runs(tmp_path)}
    assert len(ids) == 2


def test_discover_on_a_missing_root_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        discover_runs(tmp_path / "nope")


def test_candidate_ids_are_unique_across_discovered_runs(tmp_path):
    _write_run(tmp_path / "a" / "generated_sequences", seed=1)
    _write_run(tmp_path / "b" / "generated_sequences", seed=2)

    everything = pd.concat([read_run_record(run).candidates for run in discover_runs(tmp_path)])
    assert everything["candidate_id"].is_unique


@pytest.mark.parametrize("location_key", ["output_path", "output_dir", "save_dir", "run_dir", "log_dir"])
def test_identity_ignores_where_the_run_wrote(location_key):
    """The same design into a second directory is the same run, not a new one.

    Every Hydra run resolves these from its own job output directory, so a design
    repeated tomorrow would otherwise never match the one recorded today.
    """
    design = {"seed": 7, "generator": {"lr": 0.5, location_key: "/runs/a/generated_sequences"}}
    elsewhere = {"seed": 7, "generator": {"lr": 0.5, location_key: "/runs/b/generated_sequences"}}

    assert run_id_for(design) == run_id_for(elsewhere)


def test_identity_still_tracks_the_scientific_settings():
    design = {"seed": 7, "generator": {"lr": 0.5, "output_path": "/runs/a"}}
    different = {"seed": 7, "generator": {"lr": 0.9, "output_path": "/runs/a"}}

    assert run_id_for(design) != run_id_for(different)


def test_output_paths_are_still_written_as_provenance(tmp_path):
    config = {"seed": 0, "generator": {"output_path": "/runs/a/generated_sequences"}}
    write_run_record(
        tmp_path / "run",
        config=config,
        run_id=run_id_for(config),
        candidates=build_candidate_table(_results(), run_id=run_id_for(config)),
    )

    recorded = read_run_record(tmp_path / "run").config
    assert recorded["generator"]["output_path"] == "/runs/a/generated_sequences"


# --------------------------------------------------------------------------- #
# Identities are text, whatever they look like
# --------------------------------------------------------------------------- #


def test_an_all_digit_run_id_reopens_as_text_not_a_number(tmp_path):
    """A run id is 12 hex characters, so roughly one in sixty is all digits."""
    numeric = "315419136651"
    write_run_record(
        tmp_path / "run",
        config={"seed": 1},
        run_id=numeric,
        candidates=build_candidate_table(_results(), run_id=numeric),
    )

    candidates = read_run_record(tmp_path / "run").candidates

    assert list(candidates["run_id"]) == [numeric] * len(candidates)
    assert candidates["run_id"].iloc[0] == numeric


def test_an_all_digit_identity_still_joins_to_its_run(tmp_path):
    """Read as an integer it would compare unequal to the recorded id and drop the run."""
    numeric = "315419136651"
    write_run_record(
        tmp_path / "run",
        config={"seed": 1},
        run_id=numeric,
        candidates=build_candidate_table(_results(), run_id=numeric),
    )
    record = read_run_record(tmp_path / "run")

    settings = pd.DataFrame([{"run_id": record.run_id, "seed": record.config["seed"]}]).set_index("run_id")
    joined = record.candidates.merge(settings, how="left", left_on="run_id", right_index=True)

    assert joined["seed"].notna().all()


def test_writing_a_run_clears_the_flanks_an_earlier_run_left_behind(tmp_path):
    """One directory holds one run; a reader finds the flanks by existence.

    A second run with recording off used to inherit the first run's
    ``fill_context.npz``, so reopening it reported flanks that belonged to another
    design and called a re-measurement an exact replay.
    """
    run = tmp_path / "design"
    config = {"seed": 0, "name": "design"}
    run_id = run_id_for(config)
    results = _results()
    candidates = build_candidate_table(results, run_id=run_id, track_names=["cellA", "cellB"])

    write_run_record(
        run,
        config=config,
        run_id=run_id,
        candidates=candidates,
        fill_context={"oracle0": torch.zeros(1, 8, 4)},
    )
    assert (run / FILL_CONTEXT_FILENAME).exists()

    written = write_run_record(run, config=config, run_id=run_id, candidates=candidates)

    assert "fill_context" not in written
    assert not (run / FILL_CONTEXT_FILENAME).exists()
    assert read_fill_context(run) is None


def test_writing_a_run_clears_a_loss_history_an_earlier_run_left_behind(tmp_path):
    run = tmp_path / "design"
    config = {"seed": 0, "name": "design"}
    run_id = run_id_for(config)
    results = _results()
    candidates = build_candidate_table(results, run_id=run_id, track_names=["cellA", "cellB"])

    write_run_record(run, config=config, run_id=run_id, candidates=candidates, loss_history=build_loss_history(results))
    assert (run / LOSS_HISTORY_FILENAME).exists()

    write_run_record(run, config=config, run_id=run_id, candidates=candidates)

    assert not (run / LOSS_HISTORY_FILENAME).exists()


# --------------------------------------------------------------------------- #
# Identity follows what was configured, not what type it was
# --------------------------------------------------------------------------- #


def test_two_runs_that_differ_only_in_their_initial_weights_are_different_runs():
    """A large tensor used to be recorded by shape and dtype alone.

    Two Ledidi runs started from different initial weights design different
    sequences, so a digest that cannot tell them apart gives two designs one
    identity and merges them in a collection.
    """
    torch.manual_seed(0)
    one = {"seed": 0, "ledidi_params": {"initial_weights": torch.randn(4, 64)}}
    other = {"seed": 0, "ledidi_params": {"initial_weights": torch.randn(4, 64)}}

    assert run_id_for(one) != run_id_for(other)


def test_the_same_initial_weights_keep_one_identity():
    """The digest is of the contents, so repeating a run still reproduces its id."""
    weights = torch.randn(4, 64)

    assert run_id_for({"ledidi_params": {"initial_weights": weights}}) == run_id_for(
        {"ledidi_params": {"initial_weights": weights.clone()}}
    )


def test_an_unsupported_dtype_does_not_break_the_identity():
    """bfloat16 has no numpy equivalent; a run must not fail over its own provenance."""
    config = {"ledidi_params": {"initial_weights": torch.ones(4, 64, dtype=torch.bfloat16)}}

    assert len(run_id_for(config)) == 12


def test_two_fill_placements_are_different_runs():
    """A live object used to be recorded as its class name, which both of these share."""
    left = FillConfig(strategy="N", placement="left")
    right = FillConfig(strategy="N", placement="right")

    assert run_id_for({"fill": left}) != run_id_for({"fill": right})


def test_two_objectives_of_one_class_are_different_runs():
    """What an objective weights is what it optimizes, so it has to reach the digest."""
    one = WeightedCompositeObjective([MeanOnStrength(weight=1.0)])
    other = WeightedCompositeObjective([MeanOnStrength(weight=2.0)])

    assert run_id_for({"generation_objective": one}) != run_id_for({"generation_objective": other})


def test_the_recorded_objective_names_what_it_composed():
    """The record states the objective's terms, not just that one was used."""
    objective = WeightedCompositeObjective([MeanOnStrength(weight=0.25)])

    recorded = canonical_config({"generation_objective": objective})["generation_objective"]

    assert recorded["_target_"].endswith("WeightedCompositeObjective")
    assert recorded["components"]["0"]["weight"] == 0.25


def test_writing_a_run_clears_a_trajectory_an_earlier_run_left_behind(tmp_path):
    """Trajectories are written one per repeat, so they are matched by shape, not named.

    A second run with capture off inherited the first run's trajectory files, and a
    reader that finds them by existence reported them as its own.
    """
    run = tmp_path / "design"
    config = {"seed": 0, "name": "design"}
    run_id = run_id_for(config)
    candidates = build_candidate_table(_results(), run_id=run_id, track_names=["cellA", "cellB"])
    run.mkdir(parents=True)
    stale = run / "optimization_trajectory_1.npz"
    stale.write_bytes(b"not this run's")

    write_run_record(run, config=config, run_id=run_id, candidates=candidates)

    assert not stale.exists()


def test_a_run_keeps_the_trajectory_it_wrote_itself(tmp_path):
    """The run writes its trajectories before its record, so the record must keep them."""
    run = tmp_path / "design"
    config = {"seed": 0, "name": "design"}
    run_id = run_id_for(config)
    candidates = build_candidate_table(_results(), run_id=run_id, track_names=["cellA", "cellB"])
    run.mkdir(parents=True)
    mine = run / "optimization_trajectory_1.npz"
    mine.write_bytes(b"this run's")

    write_run_record(run, config=config, run_id=run_id, candidates=candidates, also_produced=[str(mine)])

    assert mine.exists()


def test_a_design_that_set_nothing_is_not_recorded_as_adenines(tmp_path):
    """T45's witness: an all-protected run returns an unchanged zero one-hot.

    Decoding it by argmax wrote ``AAAA…`` into the record and the FASTA — a
    sequence the optimizer never produced, saved as though it were the result.
    """
    results = _results()
    results["designed_sequences"] = torch.zeros(1, 4, 8)
    run_id = run_id_for({"seed": 0})

    candidates = build_candidate_table(results, run_id=run_id, track_names=["cellA", "cellB"])

    assert candidates["sequence"].tolist() == ["N" * 8]


def test_a_padded_design_keeps_its_padding_in_the_record(tmp_path):
    """Padding is a uniform column, which argmax also reads as an adenine."""
    results = _results()
    designed = torch.zeros(1, 4, 8)
    designed[0, :, :4] = 0.25  # padding
    designed[0, 0, 4:] = 1.0  # AAAA
    results["designed_sequences"] = designed
    run_id = run_id_for({"seed": 0})

    candidates = build_candidate_table(results, run_id=run_id, track_names=["cellA", "cellB"])

    assert candidates["sequence"].tolist() == ["...." + "AAAA"]


def test_evolution_artifact_is_cleared_unless_written_by_current_run(tmp_path):
    config = {"seed": 0}
    run_id = run_id_for(config)
    candidates = build_candidate_table(_results(), run_id=run_id, track_names=["cellA", "cellB"])
    evolution = tmp_path / "sequence_evolution.txt"
    evolution.write_text("previous run")
    write_run_record(tmp_path, config=config, run_id=run_id, candidates=candidates)
    assert not evolution.exists()
    evolution.write_text("current run")
    write_run_record(tmp_path, config=config, run_id=run_id, candidates=candidates, also_produced=[str(evolution)])
    assert evolution.read_text() == "current run"


def test_context_recording_does_not_change_scientific_identity():
    assert run_id_for({"seed": 0, "record_fill_context": True}) == run_id_for({"seed": 0, "record_fill_context": False})


def test_canonical_settings_do_not_rehash_oracles(monkeypatch):
    from regrex.generating.generator import LedidiGenerator

    generator = object.__new__(LedidiGenerator)
    generator.run_config = {"generation": {"on_target": ["cellA"]}}

    def unexpected_hash(*args):
        raise AssertionError("already composed oracle settings must not be recomputed")

    monkeypatch.setattr(generator, "_composed_settings", unexpected_hash)
    assert generator._record_config({}) == generator.run_config


def test_valued_targets_preserve_activation_and_suppression():
    from regrex.generating._settings import composed_settings

    model = torch.nn.Linear(1, 1)
    model.target_names = ["HepG2", "K562"]
    settings = composed_settings(models=[model], target_configs=[{"track_targets": {"HepG2": 4.0, "K562": 0.0}}])
    assert settings["on_target"] == []
    assert settings["off_target"] is None
    assert settings["track_targets"] == [{"HepG2": 4.0, "K562": 0.0}]


@pytest.mark.parametrize("sequence", ["NA", "N", "NN", "AC"])
def test_sequence_text_and_nullable_numbers_survive_record_round_trip(tmp_path, sequence):
    results = _results(designed_sequences=_one_hot([sequence]), designed_predictions=torch.tensor([[0.1, 0.9]]))
    table = build_candidate_table(results, run_id="012345678901")
    write_run_record(tmp_path, config={}, run_id="012345678901", candidates=table)

    record = read_run_record(tmp_path)
    assert record.candidates["sequence"].tolist() == [sequence]
    assert record.candidates["run_id"].tolist() == ["012345678901"]
    for column in ("rank", "objective_loss", "ranking_loss"):
        assert pd.api.types.is_numeric_dtype(record.candidates[column])
        assert record.candidates[column].isna().all()


@pytest.mark.parametrize(
    "filename", ["designed_sequence_rank9.txt", "designed_sequence_sample9.txt", "designed_sequence.txt"]
)
def test_reused_directory_drops_stale_candidate_text(tmp_path, filename):
    table = build_candidate_table(_results(), run_id="r")
    stale = tmp_path / filename
    stale.write_text("old sequence")
    write_run_record(tmp_path, config={}, run_id="r", candidates=table)
    assert not stale.exists()
    stale.write_text("current sequence")
    write_run_record(tmp_path, config={}, run_id="r", candidates=table, also_produced=[str(stale)])
    assert stale.read_text() == "current sequence"


def test_fill_context_is_part_of_the_committed_record(tmp_path):
    table = build_candidate_table(_results(), run_id="r")
    write_run_record(tmp_path, config={}, run_id="r", candidates=table, fill_context={"oracle0": torch.zeros(1, 8, 4)})
    assert read_fill_context(tmp_path)["oracle0"].shape == (1, 8, 4)
    (tmp_path / FILL_CONTEXT_FILENAME).write_bytes(b"changed after publication")
    with pytest.raises(ValueError, match="incomplete or changed"):
        read_run_record(tmp_path)
    with pytest.raises(ValueError, match="incomplete or changed"):
        read_fill_context(tmp_path)
