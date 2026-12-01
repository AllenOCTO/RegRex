"""Reading designs back: one run, many runs, and on into the existing tooling.

The journey a researcher actually takes — design, inspect, reopen, pick, score —
runs once here against a real (tiny, untrained) oracle, so the pieces are tested
joined up rather than only in isolation. The oracle is random, so these tests
assert about bookkeeping and never about a sequence being good.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import regrex
from regrex.api.generation import GenerationCollection, GenerationResult
from regrex.data.inputs.sequence_data import SequenceData
from regrex.experiments import Generation
from regrex.models.dilated_cnn import create_dilated_cnn
from regrex.utils.fill_strategies import FillConfig

TRACKS = ["cellA", "cellB", "cellC"]
LENGTH = 64
START = "ACGT" * (LENGTH // 4)

_ARCHITECTURE = {
    "first_conv_activation": {"_target_": "torch.nn.GELU"},
    "first_conv_pool": None,
    "filter_size": 3,
    "activation": {"_target_": "torch.nn.ReLU"},
    "normalization": None,
    "dense_bias": True,
}
_TINY = {
    "first_conv_filters": 4,
    "first_conv_filter_size": 3,
    "first_conv_normalization": None,
    "first_conv_dropout": None,
    "n_dil_layers": 1,
    "num_filters": 4,
    "dropout": None,
    "output_activation": {"_target_": "torch.nn.Softplus"},
}


@pytest.fixture(scope="module")
def oracle():
    torch.manual_seed(0)
    return create_dilated_cnn(TRACKS, input_length=LENGTH, output_bins=1, **_ARCHITECTURE, **_TINY)


def _design(oracle, output_dir: Path, *, seed: int = 0, on_target=("cellA",)) -> GenerationResult:
    return Generation(
        model=oracle,
        sequences=SequenceData.from_model([START], model=oracle),
        on_target=list(on_target),
        objective="composite_specificity",
        off_target="all",
        design_window=(16, 47),
        max_edit_fraction=0.5,
        n_candidates=4,
        seed=seed,
        output_dir=output_dir,
        max_iter=3,
        method_params={
            "batch_size": 2,
            "lr": 0.5,
            "input_loss": "l1",
            "output_loss": "poisson",
            "verbose": False,
        },
    ).run()


@pytest.fixture(scope="module")
def design(oracle, tmp_path_factory) -> GenerationResult:
    return _design(oracle, tmp_path_factory.mktemp("runs") / "design-a")


# --------------------------------------------------------------------------- #
# One run, as it comes back from run()
# --------------------------------------------------------------------------- #


def test_a_run_returns_the_candidates_it_designed(design):
    assert len(design) == 4
    assert all(len(sequence) == LENGTH for sequence in design.sequences)


def test_an_objective_ranks_the_candidates(design):
    assert set(design.candidates["candidate_order"]) == {"rank"}
    assert list(design.candidates["rank"]) == [1, 2, 3, 4]


def test_each_candidate_keeps_the_draw_it_came_from(design):
    """Ranking reorders rows; the id names the draw, which sorting does not move."""
    draws = list(design.candidates["draw_index"])

    assert sorted(draws) == [0, 1, 2, 3]
    assert list(design.candidates["candidate_id"]) == [f"{design.run_id}-d{draw:03d}" for draw in draws]


def test_predictions_are_named_after_the_oracles_tracks(design):
    assert design.track_names == TRACKS
    assert list(design.predictions.columns) == TRACKS


def test_the_run_says_what_it_designed_for(design):
    assert design.on_target == ["cellA"]


def test_the_starting_sequence_is_recoverable(design):
    assert design.original == START


def test_scalar_losses_are_kept_per_iteration(design):
    assert design.loss_history is not None
    assert "iteration" in design.loss_history.columns


def test_trajectory_is_absent_unless_it_was_captured(design):
    assert design.trajectory() is None


def test_the_fasta_report_is_still_written(design):
    assert design.artifacts["fasta"].exists()


def test_the_record_is_immutable_where_it_claims_to_be(design):
    with pytest.raises(TypeError):
        design.config["seed"] = 99


# --------------------------------------------------------------------------- #
# Reopening, which is the point
# --------------------------------------------------------------------------- #


def test_reopening_gives_back_the_same_candidates(design):
    reopened = GenerationResult.open(design.run_dir)

    assert reopened.run_id == design.run_id
    pd.testing.assert_frame_equal(reopened.candidates, design.candidates)


def test_reopening_does_not_need_the_notebook_that_launched_it(design):
    """Run settings come from the run's own record, not from its directory name."""
    reopened = GenerationResult.open(design.run_dir)

    assert reopened.on_target == ["cellA"]
    assert reopened.config["hard_edit_budget_fraction"] == 0.5


def test_predictions_survive_reopening_at_full_precision(design):
    """The FASTA rounds to two decimals; reopening must give back what was predicted."""
    reopened = GenerationResult.open(design.run_dir)

    pd.testing.assert_frame_equal(reopened.predictions, design.predictions)


def test_a_directory_with_no_record_says_what_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="No generation record"):
        GenerationResult.open(tmp_path)


def test_the_public_name_is_exported(design):
    assert regrex.GenerationResult.open(design.run_dir).run_id == design.run_id


# --------------------------------------------------------------------------- #
# Re-predicting is a different question from what was recorded
# --------------------------------------------------------------------------- #


def test_re_predicting_with_the_runs_own_oracle_reproduces_the_record(design, oracle):
    """Same oracle, same recorded settings: the two prediction questions agree."""
    fresh = design.predict(oracle)

    pd.testing.assert_frame_equal(fresh, design.predictions, atol=1e-6, check_dtype=False)


def test_re_predicting_names_the_tracks_the_model_predicts(design, oracle):
    assert list(design.predict(oracle).columns) == TRACKS


# --------------------------------------------------------------------------- #
# Handing candidates to the rest of RegRex
# --------------------------------------------------------------------------- #


def test_candidates_become_a_container_carrying_their_own_table(design, oracle):
    container = design.to_sequence_data(model=oracle)

    assert len(container) == len(design)
    assert list(container.metadata_df["candidate_id"]) == list(design.candidates["candidate_id"])


def test_the_original_can_be_carried_alongside_and_is_marked(design, oracle):
    container = design.to_sequence_data(model=oracle, include_original=True)

    assert len(container) == len(design) + 1
    assert list(container.metadata_df["is_original"]) == [True, False, False, False, False]


def test_selecting_candidates_keeps_the_order_asked_for(design, oracle):
    wanted = list(design.candidates["candidate_id"])[::-1][:2]

    chosen = design.select(wanted, model=oracle)

    assert list(chosen.metadata_df["candidate_id"]) == wanted


def test_selecting_an_unknown_candidate_names_it(design, oracle):
    with pytest.raises(KeyError, match="no-such-candidate"):
        design.select(["no-such-candidate"], model=oracle)


def test_selected_candidates_go_straight_into_contribution_scores(design, oracle):
    """The container is what regrex.interpretation already takes; no new code on that side."""
    from regrex.interpretation import contribution_scores

    chosen = design.select(list(design.candidates["candidate_id"])[:2], model=oracle)
    scores, _ = contribution_scores(oracle, chosen, target_idx=0, method="saliency")

    assert scores.shape[0] == 2
    assert scores.shape[-2:] == (LENGTH, 4)


# --------------------------------------------------------------------------- #
# Many runs
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def sweep(oracle, tmp_path_factory) -> GenerationCollection:
    root = tmp_path_factory.mktemp("sweep")
    for index, seed in enumerate((1, 2, 3)):
        _design(oracle, root / f"job{index}", seed=seed)
    return GenerationCollection.open(root)


def test_every_run_under_a_root_is_found(sweep):
    assert len(sweep) == 3


def test_runs_that_differ_in_a_setting_are_distinct(sweep):
    summary = sweep.summary()

    assert len(set(summary["run_id"])) == 3
    assert sorted(summary["config.seed"]) == [1, 2, 3]


def test_a_run_can_be_looked_up_by_its_id(sweep):
    wanted = sweep.summary()["run_id"].iloc[1]

    assert sweep[wanted].run_id == wanted


def test_an_unknown_run_id_is_rejected(sweep):
    with pytest.raises(KeyError, match="no-such-run"):
        sweep["no-such-run"]


def test_every_candidate_carries_its_runs_settings(sweep):
    """Runs are found from their own records, not by parsing the experiment directory name."""
    table = sweep.candidates

    assert len(table) == 12
    assert "config.seed" in table.columns
    assert table["config.seed"].notna().all()


def test_the_collection_table_is_built_without_fragmenting(sweep):
    """Every flattened setting becomes a column; adding them one at a time warned in notebooks."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        table = sweep.candidates
    assert table.columns.is_unique


def test_the_whole_sweep_becomes_one_container(sweep, oracle):
    container = sweep.to_sequence_data(model=oracle)

    assert len(container) == 12


def test_the_shared_original_is_carried_once_not_once_per_run(sweep, oracle):
    """The same starting sequence repeats in every run; one container holds it once."""
    container = sweep.to_sequence_data(model=oracle, include_originals=True)

    assert len(container) == 13
    assert int(container.metadata_df["is_original"].sum()) == 1


def test_candidates_can_be_picked_across_runs(sweep, oracle):
    table = sweep.candidates
    picked = table.sort_values("opt_cellA", ascending=False).head(5)

    chosen = sweep.select(picked["candidate_id"], model=oracle)

    assert list(chosen.metadata_df["candidate_id"]) == list(picked["candidate_id"])


def test_the_same_configuration_run_twice_makes_selection_ambiguous(oracle, tmp_path):
    """Identity ignores where output landed, so two copies of one run share their ids."""
    for name in ("copy-a", "copy-b"):
        _design(oracle, tmp_path / name, seed=11)
    duplicated = GenerationCollection.open(tmp_path)

    with pytest.raises(KeyError, match="more than once"):
        duplicated.select([duplicated.runs[0].candidates["candidate_id"].iloc[0]], model=oracle)


# --------------------------------------------------------------------------- #
# Trajectory capture is opt-in
# --------------------------------------------------------------------------- #


def test_captured_trajectory_is_readable_after_reopening(oracle, tmp_path):
    captured = Generation(
        model=oracle,
        sequences=SequenceData.from_model([START], model=oracle),
        on_target=["cellA"],
        objective="composite_specificity",
        off_target="all",
        n_candidates=2,
        seed=0,
        trajectory=1,
        output_dir=tmp_path / "with-trajectory",
        max_iter=3,
        method_params={
            "batch_size": 2,
            "input_loss": "l1",
            "output_loss": "poisson",
            "verbose": False,
        },
    ).run()

    arrays = GenerationResult.open(captured.run_dir).trajectory()

    assert arrays is not None
    assert arrays
    assert all(value.ndim >= 1 for value in arrays.values())


def test_repeated_settings_do_not_multiply_the_collection_table(oracle, tmp_path):
    """Regression: a join on the shared run_id made a Cartesian product.

    run_id deliberately ignores where a run wrote, so one configuration run twice
    shares an id. Joining settings on it paired every candidate with both runs'
    settings: two 2-candidate runs became 8 rows instead of 4.
    """
    for name in ("copy-a", "copy-b"):
        _design(oracle, tmp_path / name, seed=11)
    duplicated = GenerationCollection.open(tmp_path)

    table = duplicated.candidates

    assert len(table) == sum(len(run) for run in duplicated)
    assert len(table) == 8  # two runs of four candidates, not sixteen


def test_each_candidate_keeps_the_directory_it_was_written_in(oracle, tmp_path):
    """run_dir is what tells two executions of one configuration apart."""
    for name in ("copy-a", "copy-b"):
        _design(oracle, tmp_path / name, seed=11)

    table = GenerationCollection.open(tmp_path).candidates

    assert table["run_dir"].nunique() == 2
    assert table.groupby("run_dir").size().tolist() == [4, 4]


def test_a_repeated_configuration_still_builds_one_container_per_candidate(oracle, tmp_path):
    for name in ("copy-a", "copy-b"):
        _design(oracle, tmp_path / name, seed=11)
    duplicated = GenerationCollection.open(tmp_path)

    assert len(duplicated.to_sequence_data(model=oracle)) == 8


def test_an_empty_root_is_an_empty_collection_not_a_failure(tmp_path):
    assert len(GenerationCollection.open(tmp_path)) == 0


def test_a_root_that_does_not_exist_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        GenerationCollection.open(tmp_path / "nowhere")


def test_a_model_with_a_different_window_is_refused(design, tmp_path):
    """Regression: from_model would centre-pad the designs instead."""
    torch.manual_seed(1)
    wider = create_dilated_cnn(TRACKS, input_length=LENGTH * 2, output_bins=1, **_ARCHITECTURE, **_TINY)

    with pytest.raises(ValueError, match="not an oracle of run"):
        design.to_sequence_data(model=wider)


def test_selecting_with_a_mismatched_model_is_refused_too(design):
    torch.manual_seed(1)
    wider = create_dilated_cnn(TRACKS, input_length=LENGTH * 2, output_bins=1, **_ARCHITECTURE, **_TINY)

    with pytest.raises(ValueError, match="not an oracle of run"):
        design.select(design.candidates["candidate_id"].head(1), model=wider)


def test_the_refusal_names_what_differs_from_the_recorded_oracle(design):
    torch.manual_seed(1)
    wider = create_dilated_cnn(TRACKS, input_length=LENGTH * 2, output_bins=1, **_ARCHITECTURE, **_TINY)

    with pytest.raises(ValueError, match=f"input_length {LENGTH} vs {LENGTH * 2}"):
        design.predict(wider)


def test_a_model_that_renames_the_tracks_is_refused(design):
    """Regression: same geometry, different quantities, same column labels."""
    torch.manual_seed(0)
    renamed = create_dilated_cnn(
        [f"other{name[-1]}" for name in TRACKS], input_length=LENGTH, output_bins=1, **_ARCHITECTURE, **_TINY
    )

    with pytest.raises(ValueError, match="tracks"):
        design.predict(renamed)


# --------------------------------------------------------------------------- #
# Handing designs on as a container
# --------------------------------------------------------------------------- #


def _short_design(oracle, output_dir: Path, fill) -> GenerationResult:
    """A 32 bp design inside a 64 bp oracle, placed under a stated fill."""
    half = LENGTH // 2
    return Generation(
        model=oracle,
        sequences=SequenceData.from_integer_encoded(
            torch.tensor([[0, 1, 2, 3] * (half // 4)]), input_length=half, bin_size=1
        ),
        on_target=["cellA"],
        objective="composite_specificity",
        off_target="all",
        n_candidates=2,
        seed=0,
        output_dir=output_dir,
        fill=fill,
        record_fill_context=True,
        max_iter=3,
        method_params={"batch_size": 2, "lr": 0.5, "input_loss": "l1", "output_loss": "poisson"},
    ).run()


def test_a_padded_flank_stays_padding_in_the_container(oracle, tmp_path):
    """A container built by spelling the window out claimed invented context as content.

    ``pad_token`` fills with a uniform column, which reading the window as bases
    turns into a run of adenines — biological content the run never designed.
    """
    result = _short_design(oracle, tmp_path / "short", FillConfig(strategy="pad_token", placement="left"))

    container = result.to_sequence_data(model=oracle)
    flank = container.one_hot[0][LENGTH // 2 :]

    assert torch.allclose(flank, torch.full_like(flank, 0.25))
    assert not container.content_mask[0][LENGTH // 2 :].any()


def test_a_container_holds_the_window_the_run_scored(oracle, tmp_path):
    """The container is the input the run was scored on, flanks included.

    Spelling the window out as bases put real nucleotides where the run had none,
    so the container described a different sequence than the one that was designed.
    """
    result = _short_design(oracle, tmp_path / "short", FillConfig(strategy="N", placement="left"))

    container = result.to_sequence_data(model=oracle)
    flanks = torch.as_tensor(result.fill_context()["oracle0"])

    design, filled = container.one_hot[:, : LENGTH // 2], container.one_hot[:, LENGTH // 2 :]
    assert torch.allclose(filled, flanks[:, LENGTH // 2 :].to(filled.dtype))
    assert design.sum(dim=-1).eq(1).all()  # every designed position is still one base


def test_a_container_re_predicts_what_the_run_recorded(oracle, tmp_path):
    """Forwarding the run's own container has to reproduce the run's own numbers.

    Asserting on ``predict()`` instead tested the placement and skipped the
    container, which is what the rest of the toolkit is handed: a mask that calls a
    drawn flank "designed" changes what the oracle is shown, and the predictions
    with it.
    """
    result = _short_design(oracle, tmp_path / "short", FillConfig(strategy="N", placement="left"))

    container = result.to_sequence_data(model=oracle)

    assert not container.content_mask[:, LENGTH // 2 :].any(), "drawn flanks are not designed positions"
    assert int(container.content_mask[0].sum()) == LENGTH // 2
    oracle.eval()
    with torch.no_grad():
        actual = oracle.forward_onehot(container.one_hot, content_mask=container.content_mask).squeeze(1)
    np.testing.assert_allclose(actual.numpy(), result.predictions.to_numpy(), atol=1e-6)


def test_a_randomly_filled_design_does_not_claim_its_flanks(oracle, tmp_path):
    """A random flank is made of ordinary bases, so nothing in the encoding marks it.

    Re-deriving the mask from the placed encoding therefore called all 64 positions
    content for a 32 bp design, and the container described a longer design than the
    run ever made.
    """
    result = _short_design(oracle, tmp_path / "random", FillConfig(strategy="random", placement="left", seed=0))

    container = result.to_sequence_data(model=oracle)

    assert int(container.content_mask[0].sum()) == LENGTH // 2


def test_a_collection_places_each_design_through_its_own_run(oracle, tmp_path):
    """A short design is its own run's business, and that run recorded a fill for it."""
    _short_design(oracle, tmp_path / "runs" / "short", FillConfig(strategy="pad_token", placement="left"))
    runs = GenerationCollection.open(tmp_path / "runs")

    container = runs.to_sequence_data(model=oracle)

    assert container.input_length == LENGTH
    assert not container.content_mask[0][LENGTH // 2 :].any()


def test_a_collection_refuses_an_oracle_its_runs_did_not_use(oracle, tmp_path):
    """A collection refuses this, as the single-run API does."""
    _design(oracle, tmp_path / "runs" / "design")
    runs = GenerationCollection.open(tmp_path / "runs")
    torch.manual_seed(0)
    renamed = create_dilated_cnn(
        ["otherA", "otherB", "otherC"], input_length=LENGTH, output_bins=1, **_ARCHITECTURE, **_TINY
    )

    with pytest.raises(ValueError, match="not an oracle of run"):
        runs.to_sequence_data(model=renamed)


@pytest.mark.parametrize("strategy", ["random", "pad_token"])
def test_a_selected_candidate_keeps_the_mask_its_reference_had(oracle, tmp_path, strategy):
    """A padded reference, selected back out of a saved run.

    The reference carries real bases in only part of its window, and the selected
    container marks only those as biological content; a string round trip could not
    say "not content here" and would mark all 64 positions.
    """
    half = LENGTH // 2
    reference = torch.full((1, half), -1, dtype=torch.long)
    reference[0, 14:18] = torch.tensor([0, 4, 3, 3])  # ANTT, the rest padding
    result = Generation(
        model=oracle,
        sequences=SequenceData.from_integer_encoded(reference, input_length=half, bin_size=1),
        on_target=["cellA"],
        objective="composite_specificity",
        off_target="all",
        design_window=(14, 17),
        n_candidates=2,
        seed=0,
        output_dir=tmp_path / "short",
        fill=FillConfig(strategy=strategy, placement="center"),
        record_fill_context=True,
        max_iter=3,
        method_params={"batch_size": 2, "lr": 0.5, "input_loss": "l1", "output_loss": "poisson"},
    ).run()

    container = result.select(result.candidates["candidate_id"][:1], model=oracle)

    expected = torch.zeros(1, LENGTH, dtype=torch.bool)
    expected[:, 30:34] = True
    torch.testing.assert_close(container.content_mask, expected)
    reopened = GenerationResult.open(result.run_dir)
    torch.testing.assert_close(
        reopened.select(result.candidates["candidate_id"][:1], model=oracle).content_mask, expected
    )


def test_a_collection_places_each_execution_through_its_own_run(oracle, tmp_path):
    """Legacy configuration-only identities can share a run id but not their flanks.

    Keyed by that id, the lookup kept only the second execution and used its drawn
    flanks for the first execution's candidates — rows scored against context the
    run that produced them never saw.
    """
    for name in ("copy-a", "copy-b"):
        _legacy_engine_run(oracle, tmp_path / name)
    runs = GenerationCollection.open(tmp_path)
    assert runs.runs[0].run_id == runs.runs[1].run_id, "this test needs two executions of one configuration"

    contexts = [run.fill_context()["oracle0"] for run in runs.runs]
    assert not np.array_equal(contexts[0][:, 32:], contexts[1][:, 32:]), "distinct captured flanks required"
    container = runs.to_sequence_data(model=oracle)

    rows = runs.candidates
    for position, run_dir in enumerate(rows["run_dir"]):
        own = GenerationResult.open(Path(run_dir)).to_sequence_data(model=oracle)
        offset = list(rows[rows["run_dir"] == run_dir].index).index(position)
        assert torch.equal(container.one_hot[position], own.one_hot[offset]), (
            "a candidate was placed in another execution's flanks"
        )


def test_matching_oracles_use_weights_to_choose_the_saved_context(design, oracle, tmp_path):
    from copy import deepcopy
    from dataclasses import replace

    from regrex.generating._settings import composed_settings

    second = deepcopy(oracle)
    with torch.no_grad():
        next(second.parameters()).add_(1)
    config = deepcopy(dict(design.config))
    target = {"target_names": ["cellA"], "sparsity_mode": "zero"}
    config["generation"] = composed_settings(models=[oracle, second], target_configs=[target, target])
    np.savez(tmp_path / "fill_context.npz", oracle0=np.zeros((1, LENGTH, 4)), oracle1=np.ones((1, LENGTH, 4)))
    (tmp_path / "generation.yaml").write_bytes((design.run_dir / "generation.yaml").read_bytes())
    (tmp_path / "candidates.csv").write_bytes((design.run_dir / "candidates.csv").read_bytes())
    result = replace(GenerationResult.open(tmp_path), config=config)
    assert result._oracle_index(second) == 1
    np.testing.assert_array_equal(result._placement(second)["fill_template"], np.ones((1, LENGTH, 4)))


def test_identical_oracles_refuse_ambiguous_saved_context(design, oracle):
    from copy import deepcopy
    from dataclasses import replace

    config = deepcopy(dict(design.config))
    config["generation"]["oracles"] *= 2
    result = replace(design, config=config)
    with pytest.raises(ValueError, match="ambiguous"):
        result.select(result.candidates.candidate_id.head(1), model=oracle)


def test_mixed_length_collection_keeps_exact_authoritative_masks(oracle, tmp_path):
    runs = []
    expected = torch.zeros(2, LENGTH, dtype=torch.bool)
    for row, (length, offset) in enumerate([(LENGTH, 10), (LENGTH // 2, 14)]):
        mask = torch.zeros(1, length, dtype=torch.bool)
        mask[:, offset : offset + 4] = True
        # Ordinary A bases outside the content region prove that the reader uses
        # the authoritative source mask, not nucleotide/padding inference.
        source = SequenceData.from_integer_encoded(
            torch.zeros(1, length, dtype=torch.long), input_length=length, content_mask=mask
        )
        result = Generation(
            model=oracle,
            sequences=source,
            on_target=["cellA"],
            off_target="all",
            objective="composite_specificity",
            design_window=(offset, offset + 3),
            n_candidates=1,
            seed=17,
            fill="random",
            record_fill_context=True,
            output_dir=tmp_path / str(length),
            max_iter=2,
            method_params={"batch_size": 1, "input_loss": "l1", "output_loss": "poisson"},
        ).run()
        runs.append(GenerationResult.open(result.run_dir))
        placed_offset = (LENGTH - length) // 2 + offset
        expected[row, placed_offset : placed_offset + 4] = True
        torch.testing.assert_close(runs[-1].to_sequence_data(model=oracle).content_mask, expected[row : row + 1])
    collection = GenerationCollection(runs)
    torch.testing.assert_close(collection.to_sequence_data(model=oracle).content_mask, expected)


def test_matching_multispecies_oracles_uses_each_recorded_species():
    from regrex.generating._settings import composed_settings, matching_oracle_indices

    class MultiSpecies(torch.nn.Module):
        target_names = {"human": ["human_track"], "mouse": ["mouse_track"]}
        input_length = 64
        bin_size = 1

        def __init__(self, value):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(float(value)))

    first, second = MultiSpecies(1), MultiSpecies(2)
    settings = composed_settings(models=[first, second], target_configs=[{"species": "mouse"}, {"species": "human"}])
    assert matching_oracle_indices(settings["oracles"], second, "mouse") == [1]


@pytest.mark.parametrize(
    "length,strategy,placement",
    [
        (64, "random", "center"),
        (64, "pad_token", "center"),
        (32, "random", "center"),
        (32, "random", "left"),
        (32, "pad_token", "right"),
    ],
)
@pytest.mark.parametrize("method", ["ledidi", "gradabeam"])
def test_authoritative_mask_reaches_optimization_and_container_forward(
    oracle, tmp_path, monkeypatch, length, strategy, placement, method
):
    from regrex.models.dilated_cnn import DilatedCNN

    encoded = torch.zeros((1, length), dtype=torch.long)  # ordinary bases outside content
    if strategy == "pad_token":
        encoded.fill_(-1)
    encoded[:, 10:14] = torch.tensor([0, 1, 2, 3])
    mask = torch.zeros_like(encoded, dtype=torch.bool)
    mask[:, 10:14] = True
    expected = torch.zeros((1, LENGTH), dtype=torch.bool)
    start = LENGTH - length if placement == "right" else (LENGTH - length) // 2 if placement == "center" else 0
    expected[:, start + 10 : start + 14] = True
    observed = []
    original_forward = DilatedCNN.forward_onehot

    def observe(self, x, *args, **kwargs):
        if torch.is_grad_enabled() and x.requires_grad:
            observed.append(kwargs.get("content_mask"))
        return original_forward(self, x, *args, **kwargs)

    monkeypatch.setattr(DilatedCNN, "forward_onehot", observe)
    result = Generation(
        model=oracle,
        sequences=SequenceData.from_integer_encoded(encoded, content_mask=mask, input_length=length, bin_size=1),
        on_target=["cellA"],
        off_target="all",
        objective="composite_specificity",
        design_window=(10, 13),
        n_candidates=2,
        seed=0,
        output_dir=tmp_path,
        fill=FillConfig(strategy=strategy, placement=placement),
        record_fill_context=True,
        method=method,
        max_iter=3,
        method_params=(
            {"batch_size": 2, "lr": 0.5, "input_loss": "l1", "output_loss": "poisson"}
            if method == "ledidi"
            else {"beam_size": 4, "max_rollout_len": 2, "n_rollouts_per_root": 1}
        ),
    ).run()
    assert observed, f"observe a real differentiable {method} forward"
    for actual in observed:
        assert actual is not None
        torch.testing.assert_close(actual.cpu(), expected.expand(actual.shape[0], -1))
    container = result.to_sequence_data(model=oracle)
    oracle.eval()
    with torch.no_grad():
        prediction = oracle.forward_onehot(container.one_hot, content_mask=container.content_mask).squeeze(1)
    np.testing.assert_allclose(prediction.numpy(), result.predictions.to_numpy(), atol=1e-6)
    np.testing.assert_allclose(result.predict(oracle).to_numpy(), prediction.numpy(), atol=1e-6)


@pytest.mark.parametrize("same_id", [False, True])
@pytest.mark.parametrize("access", ["fill", "original", "trajectory", "predict", "container"])
def test_retained_result_rejects_directory_replacement(oracle, tmp_path, access, same_id):
    first = _legacy_engine_run(oracle, tmp_path)
    first_context = first.fill_context()["oracle0"].copy()
    first_original = first.original
    assert first_original is not None
    assert first.trajectory()
    second = _legacy_engine_run(oracle, tmp_path, reverse=not same_id)
    assert (first_original == second.original) == same_id
    assert (first.run_id == second.run_id) == same_id
    assert not np.array_equal(first_context[:, 32:], second.fill_context()["oracle0"][:, 32:])
    readers = {
        "fill": first.fill_context,
        "original": lambda: first.original,
        "trajectory": first.trajectory,
        "predict": lambda: first.predict(oracle),
        "container": lambda: first.to_sequence_data(model=oracle),
    }
    with pytest.raises(ValueError, match="replac|changed|publication"):
        readers[access]()


def _legacy_engine_run(oracle, output_dir, *, reverse=False):
    """Publish real executions using the historical configuration-only identity.

    Modern records include RNG state, realization and baseline predictions in
    their identity. Legacy records do not: retaining this case tests publication
    binding independently of that newer protection, without mocking optimization
    or captured contexts.
    """
    from regrex.data.inputs.sequences import SequenceDataProvider
    from regrex.generating.generator import SequenceGenerator
    from regrex.utils.global_state import preserved_module_state

    bases = [3, 2, 1, 0] if reverse else [0, 1, 2, 3]
    sequences = SequenceData.from_integer_encoded(torch.tensor([bases * 8]), input_length=32, bin_size=1)
    with preserved_module_state([oracle]):
        generator = SequenceGenerator(
            models=[oracle],
            sequence_provider=SequenceDataProvider(sequences),
            target_configs={
                "track_targets": {"cellA": 1.0},
                "sparsity_mode": "zero",
                "fill": FillConfig(strategy="random", placement="left"),
            },
            max_iter=3,
            method_params={
                "batch_size": 2,
                "n_samples": 2,
                "input_loss": torch.nn.L1Loss(),
                "output_loss": torch.nn.PoissonNLLLoss(log_input=False),
                "trajectory_interval": 1,
            },
            output_path=str(output_dir),
            record_fill_context=True,
        )
        generator.generate()
    from regrex.generating._record import read_run_record, run_id_for, write_run_record

    record = read_run_record(output_dir)

    def legacy_config(value):
        if isinstance(value, dict):
            return {
                key: legacy_config(item)
                for key, item in value.items()
                if key
                not in {"randomness", "realization", "seed", "original_predictions", "initialization_predictions"}
            }
        if isinstance(value, list):
            return [legacy_config(item) for item in value]
        return value

    config = legacy_config(record.config)
    legacy_id = run_id_for(config)
    assert legacy_id != record.run_id, "modern execution identity must include the RNG state and realization"
    candidates = record.candidates.copy()
    candidates["candidate_id"] = candidates["candidate_id"].str.replace(record.run_id, legacy_id, regex=False)
    if "run_id" in candidates:
        candidates["run_id"] = legacy_id
    import json

    ancillary = json.loads((Path(output_dir) / "record_commit.json").read_text())["artifacts"]
    write_run_record(
        output_dir,
        config=config,
        run_id=legacy_id,
        candidates=candidates,
        loss_history=record.loss_history,
        fill_context=GenerationResult.open(output_dir).fill_context(),
        also_produced=list(ancillary),
    )
    return GenerationResult.open(output_dir)


@pytest.mark.parametrize("during_read", [False, True])
def test_artifact_read_rejects_partial_or_concurrent_publication(oracle, tmp_path, monkeypatch, during_read):
    import shutil

    first = _legacy_engine_run(oracle, tmp_path / "a")
    second = _legacy_engine_run(oracle, tmp_path / "b")
    assert first.run_id == second.run_id
    assert not np.array_equal(first.fill_context()["oracle0"][:, 32:], second.fill_context()["oracle0"][:, 32:])
    original_read = Path.read_bytes
    if during_read:
        replaced = False

        def replace_after_read(path):
            nonlocal replaced
            data = original_read(path)
            if path == first.run_dir / "fill_context.npz" and not replaced:
                replaced = True
                for artifact in second.run_dir.iterdir():
                    if artifact.is_file():
                        shutil.copyfile(artifact, first.run_dir / artifact.name)
            return data

        monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    else:
        # Engines write ancillary artifacts before core publication starts. The
        # old commit still exists, so a publication-ID check alone is insufficient.
        (first.run_dir / "original_sequence.txt").write_text("A" * 32)
    with pytest.raises(ValueError, match="publication|changed"):
        _ = first.original
    if during_read:
        assert replaced, "the replacement happened inside the reader"


def test_frozen_noncanonical_positions_survive_real_optimization(oracle, tmp_path):
    from regrex.utils.sequence_encoding import indices_to_seq

    encoded = torch.full((1, 32), -1, dtype=torch.long)
    encoded[:, 2] = 4  # N has no categorical base to freeze in Ledidi's logits.
    encoded[:, 10:14] = torch.tensor([0, 1, 2, 3])
    source = SequenceData.from_integer_encoded(encoded, input_length=32, bin_size=1)
    result = Generation(
        model=oracle,
        sequences=source,
        on_target=["cellA"],
        off_target="all",
        objective="composite_specificity",
        fill=FillConfig(strategy="N", placement="left"),
        design_window=(10, 13),
        n_candidates=2,
        seed=0,
        trajectory=1,
        output_dir=tmp_path,
        max_iter=3,
        method_params={"batch_size": 2, "input_loss": "l1", "output_loss": "poisson"},
    ).run()
    original = indices_to_seq(encoded[0].numpy())
    for candidate in result.sequences:
        assert candidate[:10] == original[:10]
        assert candidate[14:] == original[14:]
    sampled = result.trajectory()["sampled_sequence_indices"]
    expected = np.broadcast_to(encoded.numpy(), sampled.shape)
    np.testing.assert_array_equal(sampled[..., :10], expected[..., :10])
    np.testing.assert_array_equal(sampled[..., 14:], expected[..., 14:])
    assert np.isfinite(result.predictions.to_numpy()).all()


def test_all_track_report_uses_the_optimization_context(oracle, tmp_path, monkeypatch):
    from regrex.data.inputs.sequences import SequenceDataProvider
    from regrex.generating.generator import DesignOracle, SequenceGenerator
    from regrex.utils.global_state import preserved_module_state

    encoded = torch.zeros((1, 32), dtype=torch.long)
    mask = torch.zeros_like(encoded, dtype=torch.bool)
    mask[:, 28:] = True
    source = SequenceData.from_integer_encoded(encoded, content_mask=mask, input_length=32, bin_size=1)
    contexts = {}
    original_forward = DesignOracle.forward

    def observe(self, x):
        out = original_forward(self, x)
        contexts[id(self)] = self._fill_template.detach().clone()
        return out

    monkeypatch.setattr(DesignOracle, "forward", observe)
    with preserved_module_state([oracle]):
        results = SequenceGenerator(
            models=[oracle],
            sequence_provider=SequenceDataProvider(source),
            target_configs={
                "track_targets": {"cellA": 1.0},
                "sparsity_mode": "ignore",
                "fill": FillConfig(strategy="random", placement="left"),
            },
            max_iter=3,
            method_params={
                "batch_size": 2,
                "n_samples": 2,
                "input_mask": list(range(28)),
                "input_loss": torch.nn.L1Loss(),
                "output_loss": torch.nn.PoissonNLLLoss(log_input=False),
            },
            output_path=str(tmp_path),
            record_fill_context=True,
            log_all_predictions=True,
        ).generate()
    assert len(contexts) == 2, "exercise optimization and the separate all-track reporting oracle"
    optimization, report = contexts.values()
    torch.testing.assert_close(optimization[:, 32:], report[:, 32:])
    torch.testing.assert_close(results["designed_predictions"], results["all_predictions_designed"][:, :1])


def test_include_fill_query_preserves_biological_mask_and_replays_unmasked(oracle, tmp_path):
    result = _short_design(
        oracle,
        tmp_path / "short",
        FillConfig(strategy="random", placement="left", seed=17, include_fill_in_signal=True),
    )
    container = result.to_sequence_data(model=oracle)
    assert container.content_mask[:, :32].all()
    assert not container.content_mask[:, 32:].any()
    oracle.eval()
    with torch.no_grad():
        unmasked = oracle.forward_onehot(container.one_hot).squeeze(1)
        biological = oracle.forward_onehot(container.one_hot, content_mask=container.content_mask).squeeze(1)
    assert not torch.allclose(unmasked, biological, atol=1e-6), "the two query policies must give different scores"
    np.testing.assert_allclose(unmasked.numpy(), result.predictions.to_numpy(), atol=1e-6)
    np.testing.assert_allclose(result.predict(oracle).to_numpy(), unmasked.numpy(), atol=1e-6)


@pytest.mark.parametrize("access", ["fill", "original", "trajectory", "predict", "container"])
def test_seeded_republication_has_same_run_id_but_a_new_publication(oracle, tmp_path, access):
    first = _design(oracle, tmp_path)
    previous_id = first.run_id
    first_predictions = first.predictions.copy()
    second = _design(oracle, tmp_path)
    assert second.run_id == previous_id
    np.testing.assert_array_equal(first_predictions, second.predictions)
    readers = {
        "fill": first.fill_context,
        "original": lambda: first.original,
        "trajectory": first.trajectory,
        "predict": lambda: first.predict(oracle),
        "container": lambda: first.to_sequence_data(model=oracle),
    }
    with pytest.raises(ValueError, match="replac|changed|publication"):
        readers[access]()
