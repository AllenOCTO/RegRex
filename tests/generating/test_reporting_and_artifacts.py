"""The separation between what a run must write and what it optionally reports.

A design writes its sequence files, FASTA and record whether or not anyone is
watching; W&B reporting is optional and must stay silent, and credential-free,
when no run is active. These exercise a real generation on a synthetic oracle.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import wandb

from regrex.generating import read_record
from regrex.generating._artifacts import RunOutputContext, flat_paths, save_sequences
from regrex.generating._reporting import (
    log_optimization_history,
    log_results,
    log_sequence_analysis,
    log_summary_stats,
)
from tests.generating.test_record_release_contracts import _engine


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One real CPU design, with W&B disabled, reused by the checks below."""
    engine = _engine(tmp_path_factory.mktemp("reported"), seed=3)
    results = engine.generate()
    return engine, results


@pytest.fixture
def active_run(tmp_path):
    """A genuinely active W&B run that uploads nothing and needs no credential.

    Disabled mode gives a real ``Run``, so every reporting branch executes instead
    of returning at the ``wandb.run`` guard; only the transport is inert.
    """
    started = wandb.init(mode="disabled", project="t55-reporting", dir=str(tmp_path))
    try:
        yield started
    finally:
        wandb.finish()


def test_a_run_writes_its_outputs_with_no_wandb_run(run):
    """The files a design is for do not depend on reporting being configured."""
    engine, results = run

    assert wandb.run is None
    produced = results["save_paths"]
    assert (engine.output_path / "sequences.fasta").exists()
    assert (engine.output_path / "original_sequence.txt").exists()
    required = flat_paths({key: produced[key] for key in ("original", "designed", "fasta")})
    # One file per designed candidate, plus the reference and the FASTA.
    assert len(required) == len(results["designed_sequences"]) + 2
    for path in required:
        assert Path(path).is_file(), f"{path} was reported but not written"
    assert results["run_id"]


def test_the_writers_run_from_an_explicit_context_without_the_generator(run, tmp_path):
    """The context carries what the writers need, so they are callable on their own."""
    engine, results = run
    context = RunOutputContext(
        output_path=tmp_path,
        per_model_track_names=engine._get_all_track_names(),
        qualified_track_names=engine._get_all_track_names(qualify_duplicates=True),
        log_all_predictions=False,
    )
    produced = save_sequences(results, context)

    original = (tmp_path / "original_sequence.txt").read_text()
    reference = (engine.output_path / "original_sequence.txt").read_text()
    assert original == reference
    assert (tmp_path / "sequences.fasta").read_text() == (engine.output_path / "sequences.fasta").read_text()
    assert produced["fasta"] == str(tmp_path / "sequences.fasta")


@pytest.mark.parametrize("report", ["results", "analysis", "history", "summary"])
def test_reporting_is_silent_without_an_active_run(run, report):
    """No W&B run means no call, no failure and nothing that needs a credential."""
    _engine_unused, results = run
    with patch("wandb.run", None), patch("wandb.log") as logged, patch("wandb.Table") as table:
        if report == "results":
            log_results(results)
        elif report == "analysis":
            log_sequence_analysis(results)
        elif report == "history":
            log_optimization_history(results["optimization_history"])
        else:
            log_summary_stats(results)
    logged.assert_not_called()
    table.assert_not_called()


def test_reporting_does_not_touch_the_candidates_or_their_order(run, active_run):
    """Reporting observes the run; it never decides what the run produced.

    The whole reporting path runs here, heatmaps and tables included, because a
    check made with reporting switched off cannot see reporting corrupt anything.
    """
    _engine_unused, results = run
    before_sequences = results["designed_sequences"].clone()
    before_predictions = results["designed_predictions"].clone()
    before_order = list(results["candidate_order"])
    before_losses = None if results.get("objective_losses") is None else results["objective_losses"].clone()

    log_results(results)

    # Reporting reached the end: without this, everything below would also hold
    # for a run that returned at its first guard.
    assert active_run.summary["design/design_length"] == results["model_info"]["design_length"]
    assert "design/improvement" in active_run.summary

    torch.testing.assert_close(results["designed_sequences"], before_sequences)
    torch.testing.assert_close(results["designed_predictions"], before_predictions)
    assert list(results["candidate_order"]) == before_order
    if before_losses is not None:
        torch.testing.assert_close(results["objective_losses"], before_losses)


def test_the_generator_reports_through_the_reporting_module(run):
    """``SequenceGenerator.log_results`` stays the entry point and the module does the work."""
    engine, results = run
    active = SimpleNamespace(summary={}, define_metric=lambda *args, **kwargs: None)
    with (
        patch("wandb.run", active),
        patch("wandb.log"),
        patch("wandb.Table"),
        patch("wandb.Artifact"),
        patch("wandb.log_artifact"),
        patch("regrex.generating._reporting.log_sequence_analysis") as analysed,
    ):
        engine.log_results(results)
    analysed.assert_called_once()
    assert active.summary["design/design_length"] == results["model_info"]["design_length"]


def test_a_repeated_run_writes_every_trajectory_and_still_records(tmp_path):
    """Two restarts write two archives, and the run still publishes its record.

    Each archive is named for its restart, so writing the second must not depend on
    where the first one landed.
    """
    engine = _engine(tmp_path, seed=3)
    engine.method_params.update(n_repeats=2, trajectory_interval=1, max_iter=2)
    engine.generate()

    archives = sorted(path.name for path in tmp_path.glob("optimization_trajectory*.npz"))
    assert archives == ["optimization_trajectory_run1.npz", "optimization_trajectory_run2.npz"]
    record = read_record(tmp_path)
    assert len(record.candidates) == 16
    # Both restarts reach the reopened history, which is the flattening the record reads.
    assert sorted(record.loss_history["optimization_run"].unique().tolist()) == [0, 1]
