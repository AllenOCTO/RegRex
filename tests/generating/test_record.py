"""Durable generation record: candidate table, loss history, write/read/discover."""

import pandas as pd
import pytest
import torch

from regrex.generating._record import (
    CANDIDATES_FILENAME,
    CONFIG_FILENAME,
    LOSS_HISTORY_FILENAME,
    build_candidate_table,
    build_loss_history,
    discover_runs,
    draw_order_for,
    read_run_record,
    run_id_for,
    write_run_record,
)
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


def test_ranking_composes_with_the_budget_filter():
    """Budget first, then sort: the permutation indexes into the retained set."""
    results = _results(
        candidate_order="rank",
        candidate_ranking=torch.tensor([2, 0, 1]),
        hard_edit_budget={"retained_indices": torch.tensor([3, 5, 9])},
    )

    assert draw_order_for(results, 3) == [9, 3, 5]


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

    assert set(written) == {"config", "candidates", "loss_history"}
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
        candidates=build_candidate_table(_results(), run_id="r"),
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
