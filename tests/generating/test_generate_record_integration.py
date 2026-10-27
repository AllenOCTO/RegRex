"""generate() writes a record that reopens, through the real generator.

Covers the boundary the unit tests cannot: that a real ``generate()`` call
produces a record whose candidates, identity and loss history match the result
it returned, and that ranking no longer discards which draw each candidate came
from.
"""

from pathlib import Path

import pytest
import torch

from regrex.data.inputs.sequences import YamlSequenceProvider
from regrex.generating._record import (
    CANDIDATES_FILENAME,
    CONFIG_FILENAME,
    discover_runs,
    read_run_record,
)
from regrex.generating.generator import CANDIDATE_ORDER_RANK, LedidiGenerator
from regrex.generating.objectives import MeanOnStrength, WeightedCompositeObjective
from regrex.utils.generation_output_utils import parse_design_fasta

_LENGTH = 8
# Increasing G+C content, so the oracle scores them in a known order.
_CANDIDATES = ["AAAAAAAA", "AAAAAAAG", "AAAAAGGG", "AAGGGGGG"]


class _GcOracle(torch.nn.Module):
    """Scores a candidate by its G+C count, so distinct candidates score distinctly."""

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


def _one_hot(seq: str) -> torch.Tensor:
    index = {"A": 0, "C": 1, "G": 2, "T": 3}
    out = torch.zeros(1, 4, len(seq))
    for position, base in enumerate(seq):
        out[0, index[base], position] = 1.0
    return out


def _generator(tmp_path: Path, objective=None, run_config=None) -> LedidiGenerator:
    generator = LedidiGenerator(
        models=[_GcOracle()],
        sequence_provider=YamlSequenceProvider(["A" * _LENGTH]),
        target_configs=[
            {
                "track_targets": {"gc": 4.0},
                "sparsity_mode": "ignore",
                "fuzzy_match": False,
                "species": "human",
                "reduce": "mean",
            }
        ],
        ledidi_params={"batch_size": 3, "device": "cpu"},
        output_path=str(tmp_path),
        generation_objective=objective,
    )
    generator.run_config = run_config
    return generator


def _run(monkeypatch, generator: LedidiGenerator, candidates=_CANDIDATES):
    stacked = torch.cat([_one_hot(seq) for seq in candidates], dim=0)
    monkeypatch.setattr(
        "regrex.generating.generator.ledidi_with_callback",
        lambda *args, **kwargs: [stacked, None],
    )
    return generator.generate()


# --------------------------------------------------------------------------- #
# The record exists and agrees with the returned result
# --------------------------------------------------------------------------- #


def test_generate_writes_a_reopenable_record(monkeypatch, tmp_path):
    results = _run(monkeypatch, _generator(tmp_path))

    record = read_run_record(tmp_path)
    assert record.run_id == results["run_id"]
    assert list(record.candidates["sequence"]) == _CANDIDATES
    assert len(record.candidates) == len(_CANDIDATES)


def test_record_paths_are_reported_in_save_paths(monkeypatch, tmp_path):
    results = _run(monkeypatch, _generator(tmp_path))

    assert Path(results["save_paths"]["record_candidates"]).name == CANDIDATES_FILENAME
    assert Path(results["save_paths"]["record_config"]).name == CONFIG_FILENAME


def test_record_does_not_replace_the_fasta_report(monkeypatch, tmp_path):
    """The FASTA stays the human-facing artifact and keeps its existing reader."""
    _run(monkeypatch, _generator(tmp_path))

    assert (tmp_path / "sequences.fasta").exists()
    assert len(parse_design_fasta(str(tmp_path / "sequences.fasta"))) == len(_CANDIDATES)


def test_predictions_are_recorded_at_full_precision(monkeypatch, tmp_path):
    """The FASTA rounds to two decimals; the record must not."""
    results = _run(monkeypatch, _generator(tmp_path))

    recorded = read_run_record(tmp_path).candidates["opt_gc"].tolist()
    expected = results["designed_predictions"].reshape(-1).tolist()
    assert recorded == pytest.approx(expected, abs=1e-9)


# --------------------------------------------------------------------------- #
# Ranking no longer discards draw order
# --------------------------------------------------------------------------- #


def test_ranked_run_records_the_sort_permutation(monkeypatch, tmp_path):
    objective = WeightedCompositeObjective([MeanOnStrength(weight=1.0)])
    results = _run(monkeypatch, _generator(tmp_path, objective=objective))

    assert results["candidate_order"] == CANDIDATE_ORDER_RANK
    assert results["candidate_ranking"] is not None
    assert sorted(results["candidate_ranking"].tolist()) == list(range(len(_CANDIDATES)))


def test_ranked_candidates_keep_their_draw_identity(monkeypatch, tmp_path):
    """Sorting reorders rows; the draw each row came from must survive it."""
    objective = WeightedCompositeObjective([MeanOnStrength(weight=1.0)])
    results = _run(monkeypatch, _generator(tmp_path, objective=objective))

    record = read_run_record(tmp_path)
    ranking = results["candidate_ranking"].tolist()
    assert list(record.candidates["draw_index"]) == ranking
    # Every candidate id names its draw, not its rank.
    assert list(record.candidates["candidate_id"]) == [f"{record.run_id}-d{draw:03d}" for draw in ranking]
    assert list(record.candidates["rank"]) == [1, 2, 3, 4]


def test_sequence_follows_its_draw_index_through_the_sort(monkeypatch, tmp_path):
    objective = WeightedCompositeObjective([MeanOnStrength(weight=1.0)])
    _run(monkeypatch, _generator(tmp_path, objective=objective))

    record = read_run_record(tmp_path)
    for _, row in record.candidates.iterrows():
        assert row["sequence"] == _CANDIDATES[int(row["draw_index"])]


def test_unranked_run_is_recorded_in_draw_order(monkeypatch, tmp_path):
    results = _run(monkeypatch, _generator(tmp_path))

    assert results["candidate_ranking"] is None
    record = read_run_record(tmp_path)
    assert list(record.candidates["draw_index"]) == [0, 1, 2, 3]
    assert record.candidates["rank"].isna().all()


# --------------------------------------------------------------------------- #
# Configuration and identity
# --------------------------------------------------------------------------- #


def test_supplied_run_config_is_what_gets_recorded(monkeypatch, tmp_path):
    _run(monkeypatch, _generator(tmp_path, run_config={"seed": 11, "name": "enhancer_A"}))

    config = read_run_record(tmp_path).config
    assert config["seed"] == 11
    assert config["name"] == "enhancer_A"


def test_without_a_supplied_config_the_generator_records_what_it_knows(monkeypatch, tmp_path):
    """No composed config is available, so the record states the generator's own parameters."""
    _run(monkeypatch, _generator(tmp_path))

    config = read_run_record(tmp_path).config
    assert "ledidi_params" in config
    assert "model_info" in config


def test_identity_is_stable_across_runs_of_the_same_configuration(monkeypatch, tmp_path):
    config = {"seed": 3, "name": "same"}
    first = _run(monkeypatch, _generator(tmp_path / "a", run_config=config))
    second = _run(monkeypatch, _generator(tmp_path / "b", run_config=config))

    assert first["run_id"] == second["run_id"]


def test_identity_differs_when_the_configuration_differs(monkeypatch, tmp_path):
    first = _run(monkeypatch, _generator(tmp_path / "a", run_config={"seed": 1}))
    second = _run(monkeypatch, _generator(tmp_path / "b", run_config={"seed": 2}))

    assert first["run_id"] != second["run_id"]


def test_live_objects_in_a_config_do_not_break_identity(monkeypatch, tmp_path):
    """A config can carry a loss module; its repr embeds an address, its identity must not."""
    first = _run(monkeypatch, _generator(tmp_path / "a", run_config={"loss": torch.nn.L1Loss()}))
    second = _run(monkeypatch, _generator(tmp_path / "b", run_config={"loss": torch.nn.L1Loss()}))

    assert first["run_id"] == second["run_id"]
    assert "L1Loss" in str(read_run_record(tmp_path / "a").config["loss"])


# --------------------------------------------------------------------------- #
# Several runs
# --------------------------------------------------------------------------- #


def test_a_sweep_of_runs_is_discoverable_and_distinct(monkeypatch, tmp_path):
    for seed in (1, 2, 3):
        _run(monkeypatch, _generator(tmp_path / f"job{seed}", run_config={"seed": seed}))

    runs = discover_runs(tmp_path)
    assert len(runs) == 3
    records = [read_run_record(run) for run in runs]
    assert len({record.run_id for record in records}) == 3
    assert {record.config["seed"] for record in records} == {1, 2, 3}


def test_loss_history_is_written_when_the_run_kept_one(monkeypatch, tmp_path):
    generator = _generator(tmp_path)
    stacked = torch.cat([_one_hot(seq) for seq in _CANDIDATES], dim=0)
    history = {"input_loss": [1.0, 0.5], "output_loss": [2.0, 1.0], "total_loss": [3.0, 1.5]}
    monkeypatch.setattr(
        "regrex.generating.generator.ledidi_with_callback",
        lambda *args, **kwargs: [stacked, history],
    )
    generator.generate()

    loss_history = read_run_record(tmp_path).loss_history
    assert loss_history is not None
    assert loss_history["total_loss"].tolist() == pytest.approx([3.0, 1.5])
    assert list(loss_history["iteration"]) == [1, 2]
