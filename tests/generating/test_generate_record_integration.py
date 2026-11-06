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
from regrex.generating._settings import SETTINGS_KEY, composed_settings
from regrex.generating.generator import CANDIDATE_ORDER_RANK, SequenceGenerator
from regrex.generating.loss_composition import NormalizedLossComposition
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


#: One stated prediction per candidate, by its G+C count, differing well beyond the
#: two decimals the FASTA keeps. Keyed by content rather than by position because the
#: oracle is called once per optimizer batch, not once per run.
_PRECISE_BY_GC = {0: 0.123456789, 1: 1.987654321, 3: 2.345678912, 6: 3.456789123}
#: The same values in the order ``_CANDIDATES`` are designed in.
_PRECISE_PREDICTIONS = [_PRECISE_BY_GC[count] for count in (0, 1, 3, 6)]


class _PreciseOracle(_GcOracle):
    """Predicts a stated fractional value for each candidate.

    The G+C oracle counts bases, so every prediction is a whole number and survives
    rounding unchanged. Precision can only be checked against values that carry
    decimals to lose.
    """

    def predict_on_design(self, x, **_):
        counts = x[:, 1:3, :].sum(dim=(1, 2)).round().long().tolist()
        values = [_PRECISE_BY_GC[int(count)] for count in counts]
        return torch.tensor(values, dtype=torch.float64).reshape(-1, 1)


def _one_hot(seq: str) -> torch.Tensor:
    index = {"A": 0, "C": 1, "G": 2, "T": 3}
    out = torch.zeros(1, 4, len(seq))
    for position, base in enumerate(seq):
        out[0, index[base], position] = 1.0
    return out


def _generator(
    tmp_path: Path, objective=None, run_config=None, oracle=None, start=None, initialization=None, target_configs=None
) -> SequenceGenerator:
    generator = SequenceGenerator(
        models=[oracle if oracle is not None else _GcOracle()],
        sequence_provider=YamlSequenceProvider([start or "A" * _LENGTH]),
        initialization_sequence_provider=(None if initialization is None else YamlSequenceProvider([initialization])),
        target_configs=target_configs
        or [
            {
                "track_targets": {"gc": 4.0},
                "sparsity_mode": "ignore",
                "fuzzy_match": False,
                "species": "human",
                "reduce": "mean",
            }
        ],
        device="cpu",
        method_params={"batch_size": 3},
        output_path=str(tmp_path),
        generation_objective=objective,
    )
    generator.run_config = run_config
    return generator


def _run(monkeypatch, generator: SequenceGenerator, candidates=_CANDIDATES):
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
    assert Path(results["save_paths"]["record_commit"]).is_file()


def test_record_does_not_replace_the_fasta_report(monkeypatch, tmp_path):
    """The FASTA stays the human-facing artifact and keeps its existing reader."""
    _run(monkeypatch, _generator(tmp_path))

    assert (tmp_path / "sequences.fasta").exists()
    assert len(parse_design_fasta(str(tmp_path / "sequences.fasta"))) == len(_CANDIDATES)


def test_predictions_are_recorded_at_full_precision(monkeypatch, tmp_path):
    """The FASTA rounds to two decimals; the record must not.

    Asserted against predictions this test states itself, because the G+C oracle
    scores in whole numbers: rounding a whole number changes nothing, so the same
    assertion passed whether or not the writer kept any decimals at all.
    """
    results = _run(monkeypatch, _generator(tmp_path, oracle=_PreciseOracle()))

    recorded = read_run_record(tmp_path).candidates["opt_gc"].tolist()

    assert recorded == pytest.approx(_PRECISE_PREDICTIONS[: len(recorded)], abs=1e-9)
    assert results["designed_predictions"].reshape(-1).tolist() == pytest.approx(recorded, abs=1e-9)


def test_losses_are_recorded_at_full_precision(monkeypatch, tmp_path):
    """The evidence that decided the ranking is held to the same standard."""
    objective = WeightedCompositeObjective([MeanOnStrength()])
    results = _run(monkeypatch, _generator(tmp_path, objective=objective, oracle=_PreciseOracle()))

    recorded = read_run_record(tmp_path).candidates["objective_loss"].tolist()
    expected = results["objective_losses"].reshape(-1).tolist()

    assert recorded == pytest.approx(expected, abs=1e-9)
    # The losses have to carry decimals past the second, or writing them rounded
    # would produce exactly these values and the assertion above would prove nothing.
    # The worst candidate scores exactly zero, so this is "most", not "every".
    assert sum(abs(round(value, 2) - value) > 1e-9 for value in recorded) >= len(recorded) - 1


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
    assert "method_params" in config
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


# --------------------------------------------------------------------------- #
# The ranking permutation is applied exactly once
# --------------------------------------------------------------------------- #


def test_ranked_run_with_an_edit_budget_names_the_right_draws(monkeypatch, tmp_path):
    """Review finding T44-R8: retained indices were permuted twice.

    ``generate()`` already reorders ``retained_indices`` when it sorts, so they
    arrive in ranked order. Indexing them by the ranking again double-applied the
    permutation and every candidate id named the wrong draw.

    The draws here have increasing G+C, so the oracle scores the last one best and
    the ranking is a full reversal — an identity permutation would hide the bug.
    """
    generator = _generator(tmp_path, objective=WeightedCompositeObjective([MeanOnStrength(weight=1.0)]))
    generator.hard_edit_budget_fraction = 1.0
    results = _run(monkeypatch, generator)

    record = read_run_record(tmp_path)

    assert list(record.candidates["draw_index"]) == [3, 2, 1, 0]
    assert list(record.candidates["candidate_id"]) == [f"{record.run_id}-d{draw:03d}" for draw in [3, 2, 1, 0]]
    assert results["hard_edit_budget"] is not None


def test_each_ranked_candidate_still_carries_its_own_sequence_under_a_budget(monkeypatch, tmp_path):
    generator = _generator(tmp_path, objective=WeightedCompositeObjective([MeanOnStrength(weight=1.0)]))
    generator.hard_edit_budget_fraction = 1.0
    _run(monkeypatch, generator)

    for _, row in read_run_record(tmp_path).candidates.iterrows():
        assert row["sequence"] == _CANDIDATES[int(row["draw_index"])]


# --------------------------------------------------------------------------- #
# The number the run ranked by is the number the record keeps
# --------------------------------------------------------------------------- #


def _balanced_generator(tmp_path: Path) -> SequenceGenerator:
    """A run that prices edits in, so the composed total decides the order."""
    generator = _generator(tmp_path, objective=WeightedCompositeObjective([MeanOnStrength(weight=1.0)]))
    generator.loss_balance = NormalizedLossComposition(output_weight=0.01, edit_budget_fraction=1.0)
    generator.hard_edit_budget_fraction = 1.0
    return generator


def test_the_recorded_ranking_loss_explains_the_rank(monkeypatch, tmp_path):
    """Review finding T44-R10: only objective_loss was kept, which need not explain rank."""
    _run(monkeypatch, _balanced_generator(tmp_path))

    candidates = read_run_record(tmp_path).candidates

    assert list(candidates["ranking_loss"]) == sorted(candidates["ranking_loss"])


def test_edit_cost_can_order_candidates_against_their_objective_loss(monkeypatch, tmp_path):
    """With edits weighted heavily, the best objective loss is no longer rank 1."""
    _run(monkeypatch, _balanced_generator(tmp_path))

    candidates = read_run_record(tmp_path).candidates

    assert list(candidates["objective_loss"]) != sorted(candidates["objective_loss"])
    assert candidates["ranking_loss"].tolist() != candidates["objective_loss"].tolist()


def test_the_composed_terms_survive_the_reopen(monkeypatch, tmp_path):
    _run(monkeypatch, _balanced_generator(tmp_path))

    columns = read_run_record(tmp_path).candidates.columns

    assert "balance_total_loss" in columns
    assert "balance_edit_fraction" in columns
    assert "balance_weighted_input_contribution" in columns


def test_a_plain_run_ranks_by_its_objective_loss(monkeypatch, tmp_path):
    """Without a composition the two are the same number, and must agree."""
    _run(monkeypatch, _generator(tmp_path, objective=WeightedCompositeObjective([MeanOnStrength(weight=1.0)])))

    candidates = read_run_record(tmp_path).candidates

    assert candidates["ranking_loss"].tolist() == pytest.approx(candidates["objective_loss"].tolist())


# --------------------------------------------------------------------------- #
# A direct run is identified by what decided it
# --------------------------------------------------------------------------- #


def test_two_runs_from_different_starting_sequences_are_different_runs(monkeypatch, tmp_path):
    """Without the CLI's composed config, descriptive metadata was all that was recorded.

    Both runs are served one sequence by the same provider, so their metadata matches
    and their identities collided — although a design started from poly-A and one
    started from poly-T are not the same run.
    """
    from_a = _run(monkeypatch, _generator(tmp_path / "a", start="A" * _LENGTH))
    from_t = _run(monkeypatch, _generator(tmp_path / "t", start="T" * _LENGTH))

    assert from_a["run_id"] != from_t["run_id"]


def test_adding_an_objective_changes_the_run_id(monkeypatch, tmp_path):
    """The objective decides which candidates are kept, so it belongs to the identity."""
    unscored = _run(monkeypatch, _generator(tmp_path / "unscored"))
    scored = _run(
        monkeypatch,
        _generator(tmp_path / "scored", objective=WeightedCompositeObjective([MeanOnStrength()])),
    )

    assert unscored["run_id"] != scored["run_id"]


def test_changing_the_oracle_weights_changes_the_run_id(monkeypatch, tmp_path):
    """A borrowed oracle cannot be rebuilt from the record, so its weights identify it."""
    oracle = _GcOracle()
    first = _run(monkeypatch, _generator(tmp_path / "first", oracle=oracle))

    with torch.no_grad():
        oracle.scale.mul_(2.0)
    second = _run(monkeypatch, _generator(tmp_path / "second", oracle=oracle))

    assert first["run_id"] != second["run_id"]


def test_a_direct_run_states_what_it_cannot_replay(monkeypatch, tmp_path):
    """A reader should not have to infer the limits of a record from what is missing."""
    _run(monkeypatch, _generator(tmp_path))

    replay = read_run_record(tmp_path).config["replay"]

    assert replay["source"] == "direct"
    assert any("models" in entry for entry in replay["unavailable"])


def test_two_runs_initialized_from_different_sequences_are_different_runs(monkeypatch, tmp_path):
    """A staged run is measured against a reference and starts from somewhere else.

    Recording only the reference gave two runs that began from different sequences —
    and so produced different candidates — one identity, and one set of candidate ids.
    """
    from_c = _run(monkeypatch, _generator(tmp_path / "c", initialization="C" * _LENGTH))
    from_g = _run(monkeypatch, _generator(tmp_path / "g", initialization="G" * _LENGTH))

    assert from_c["run_id"] != from_g["run_id"]

    ids = [set(read_run_record(tmp_path / name).candidates["candidate_id"]) for name in ("c", "g")]
    assert ids[0].isdisjoint(ids[1])


def test_the_record_states_both_the_reference_and_the_initialization(monkeypatch, tmp_path):
    _run(monkeypatch, _generator(tmp_path, initialization="C" * _LENGTH))

    recorded = read_run_record(tmp_path).config[SETTINGS_KEY]["input"]

    assert recorded["reference"] != recorded["initialization"]


def test_two_oracles_with_equal_weights_but_different_outputs_are_different_runs(monkeypatch, tmp_path):
    """Equal weights are not one oracle.

    A Sigmoid where the other has a Softplus has no parameters to tell them apart,
    so a weight digest alone recorded two scoring experiments as the same run.
    """
    softplus = _GcOracle()
    sigmoid = _GcOracle()
    sigmoid.load_state_dict(softplus.state_dict())
    sigmoid.output_activation = torch.nn.Sigmoid()
    softplus.output_activation = torch.nn.Softplus()

    first = _run(monkeypatch, _generator(tmp_path / "softplus", oracle=softplus))
    second = _run(monkeypatch, _generator(tmp_path / "sigmoid", oracle=sigmoid))

    assert first["run_id"] != second["run_id"]


@pytest.mark.parametrize("species", [None, "mouse"])
def test_multispecies_generation_records_effective_species(monkeypatch, tmp_path, species):
    class MultiSpeciesOracle(_GcOracle):
        target_names = {"human": ["gc"], "mouse": ["mouse_gc"]}

        def predict_on_design(self, x, species="human", **kwargs):
            assert species == ("human" if selected_species is None else selected_species)
            return super().predict_on_design(x, **kwargs)

    selected_species = species
    track = "gc" if species is None else "mouse_gc"
    config = {"track_targets": {track: 4.0}, "sparsity_mode": "ignore", "fuzzy_match": False}
    if species is not None:
        config["species"] = species
    generator = _generator(tmp_path, oracle=MultiSpeciesOracle(), target_configs=[config])
    results = _run(monkeypatch, generator)
    record = read_run_record(tmp_path)
    oracle = record.config[SETTINGS_KEY]["oracles"][0]
    assert oracle["settings"]["species"] == (species or "human")
    assert oracle["tracks"] == [track]
    assert record.candidates[f"opt_{track}"].tolist() == pytest.approx(
        results["designed_predictions"].reshape(-1).tolist()
    )


def test_real_ledidi_unknown_sequence_survives_record_readback(tmp_path):
    generator = _generator(tmp_path, start="NA")
    generator.max_iter = 1
    generator.method_params.update(
        batch_size=1,
        input_loss=torch.nn.L1Loss(reduction="sum"),
        output_loss=torch.nn.MSELoss(),
        input_mask=[0, 1],
        verbose=False,
    )
    results = generator.generate()
    record = read_run_record(tmp_path)
    assert record.run_id == results["run_id"]
    assert results["generation_params"]["max_iter"] == 1
    assert record.config[SETTINGS_KEY]["max_iter"] == 1
    assert len(results["optimization_history"]["total_loss"]) == 1
    assert record.candidates["sequence"].tolist() == ["NA"]
    assert record.candidates["edit_count"].tolist() == [0]


@pytest.mark.parametrize("target_configs", [[{"species": "mouse"}, {}], [{"species": "mouse"}]])
def test_each_oracle_records_its_own_effective_species(target_configs):
    class MultiSpeciesOracle(_GcOracle):
        target_names = {"human": ["human_gc"], "mouse": ["mouse_gc"]}

    settings = composed_settings(models=[MultiSpeciesOracle(), MultiSpeciesOracle()], target_configs=target_configs)
    assert [oracle["tracks"] for oracle in settings["oracles"]] == [["mouse_gc"], ["human_gc"]]
    assert [oracle["settings"]["species"] for oracle in settings["oracles"]] == ["mouse", "human"]


def test_fuzzy_target_record_uses_resolved_name(monkeypatch, tmp_path):
    oracle = _GcOracle()
    oracle.target_names = ["ATAC:sample"]
    config = {"track_targets": {"ATAC": 1.0}, "fuzzy_match": True, "sparsity_mode": "ignore"}
    _run(monkeypatch, _generator(tmp_path, oracle=oracle, target_configs=[config]))
    record = read_run_record(tmp_path)
    assert record.config[SETTINGS_KEY]["on_target"] == []
    assert record.config[SETTINGS_KEY]["track_targets"] == [{"ATAC": 1.0}]
    settings = record.config[SETTINGS_KEY]["oracles"][0]["settings"]
    assert settings["target_names"] == ["ATAC:sample"]
    assert settings["track_indices"] == [0]
    assert settings["target_tracks"] == [0]
    assert record.config["target_configs"][0]["track_targets"] == {"ATAC": 1.0}


def test_mixed_off_target_policies_are_recorded_per_oracle(monkeypatch, tmp_path):
    generator = SequenceGenerator(
        models=[_GcOracle(), _GcOracle()],
        sequence_provider=YamlSequenceProvider(["A" * _LENGTH]),
        target_configs=[
            {"track_targets": {"gc": 1.0}, "sparsity_mode": "zero"},
            {"track_targets": {"gc": 1.0}, "sparsity_mode": "ignore"},
        ],
        device="cpu",
        method_params={"batch_size": 3},
        output_path=str(tmp_path),
    )
    _run(monkeypatch, generator)
    settings = read_run_record(tmp_path).config[SETTINGS_KEY]
    assert settings["off_target"] is None
    assert [o["settings"]["off_target"] for o in settings["oracles"]] == ["all", "none"]
