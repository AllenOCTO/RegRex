"""Composing a design run: what must be stated, and what fails before optimization.

Construction is where a researcher finds out they named a track the oracle does
not predict, so these tests pin that it fails there and not an hour later.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from regrex.api._contracts import _OMITTED
from regrex.data.inputs.sequence_data import SequenceData
from regrex.experiments import Generation
from regrex.generating._settings import SETTINGS_KEY
from regrex.models.dilated_cnn import create_dilated_cnn

TRACKS = ["cellA", "cellB", "cellC"]
LENGTH = 64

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


@pytest.fixture()
def oracle():
    torch.manual_seed(0)
    return create_dilated_cnn(TRACKS, input_length=LENGTH, output_bins=1, **_ARCHITECTURE, **_TINY)


@pytest.fixture()
def start(oracle):
    return SequenceData.from_model(["ACGT" * (LENGTH // 4)], model=oracle)


@pytest.fixture()
def saved_oracle(tmp_path):
    """The same oracle, but persisted — so an exported job can load its weights back."""
    import regrex
    from regrex.models.lightning_module import BaseLightningModule

    torch.manual_seed(0)
    module = BaseLightningModule(
        mode="single-species",
        species="human",
        target_names=TRACKS,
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


def _generation(oracle, start, tmp_path: Path, **kwargs) -> Generation:
    settings = {
        "model": oracle,
        "sequences": start,
        "on_target": ["cellA"],
        # An objective and a scope are both required, so they are defaults here;
        # the tests that check those refusals pass OMITTED back in explicitly.
        "objective": "composite_specificity",
        "off_target": "all",
        "output_dir": tmp_path / "design",
        "max_iter": 2,
        "method_params": {
            "batch_size": 2,
            "input_loss": "l1",
            "output_loss": "poisson",
            "verbose": False,
        },
    }
    settings.update(kwargs)
    return Generation(**settings)


# --------------------------------------------------------------------------- #
# What the run was composed from
# --------------------------------------------------------------------------- #


def test_preview_describes_the_run_without_building_anything(oracle, start, tmp_path):
    preview = _generation(oracle, start, tmp_path).preview()

    assert preview[SETTINGS_KEY]["on_target"] == ["cellA"]
    assert not (tmp_path / "design").exists()


def test_preview_is_read_only(oracle, start, tmp_path):
    preview = _generation(oracle, start, tmp_path).preview()

    with pytest.raises(Exception, match="read-only|ReadonlyConfigError"):
        preview["seed"] = 99


def test_preview_survives_the_live_objects_a_composed_run_holds(oracle, start, tmp_path):
    """input_loss is a torch module; a config node rejects one and its repr carries an address."""
    preview = _generation(
        oracle, start, tmp_path, method_params={"input_loss": "l1", "output_loss": "poisson"}
    ).preview()

    assert "L1Loss" in str(preview["method_params"]["input_loss"])
    assert "0x" not in str(preview["method_params"]["input_loss"])


def test_the_oracle_is_part_of_what_the_run_was_composed_from(oracle, start, tmp_path):
    """The same settings against a different oracle are a different run."""
    model = _generation(oracle, start, tmp_path).preview()[SETTINGS_KEY]

    assert [entry["model_class"] for entry in model["oracles"]] == ["DilatedCNN"]
    assert model["input"]["input_length"] == LENGTH


# --------------------------------------------------------------------------- #
# Stating the design problem
# --------------------------------------------------------------------------- #


def test_unknown_on_target_track_fails_at_construction(oracle, start, tmp_path):
    with pytest.raises(ValueError, match="does not predict"):
        _generation(oracle, start, tmp_path, on_target=["cellZ"])


def test_omitting_off_target_with_an_objective_is_refused(oracle, start, tmp_path):
    """The off-target scope is required, never chosen for the caller.

    Defaulting it would silently score the design against every other track the
    oracle predicts, which is a scientific choice the caller never made.
    """
    with pytest.raises(ValueError, match="off_target is required"):
        _generation(oracle, start, tmp_path, off_target=_OMITTED)


def test_the_refusal_names_every_way_to_state_the_scope(oracle, start, tmp_path):
    with pytest.raises(ValueError) as error:
        _generation(oracle, start, tmp_path, off_target=_OMITTED)

    assert "'all'" in str(error.value)
    assert "'none'" in str(error.value)
    assert "full list" in str(error.value)


def test_stating_all_makes_every_other_track_compete(oracle, start, tmp_path):
    target = _generation(oracle, start, tmp_path, off_target="all").preview()["target_configs"][0]

    assert target["sparsity_mode"] == "zero"


def test_a_run_without_an_objective_is_refused_where_it_is_composed(oracle, start, tmp_path):
    """The engine needs one to turn named tracks into targets.

    Omitting it fails here, not in the middle of the run with an error about
    ``generation_objective`` — an argument this API never takes.
    """
    with pytest.raises(ValueError, match="objective is required"):
        _generation(oracle, start, tmp_path, objective=None)


def test_off_target_none_keeps_other_tracks_out_of_the_objective(oracle, start, tmp_path):
    from regrex.generating.objectives import MeanOnStrength, WeightedCompositeObjective

    target = _generation(
        oracle, start, tmp_path, off_target="none", objective=WeightedCompositeObjective([MeanOnStrength()])
    ).preview()["target_configs"][0]

    assert target["sparsity_mode"] == "ignore"


def test_unknown_objective_preset_lists_what_exists(oracle, start, tmp_path):
    with pytest.raises(ValueError, match="Available:"):
        _generation(oracle, start, tmp_path, objective="no_such_objective")


def test_window_outside_the_sequence_fails_at_construction(oracle, start, tmp_path):
    with pytest.raises(ValueError, match="falls outside"):
        _generation(oracle, start, tmp_path, design_window=(0, LENGTH))


def test_edit_fraction_outside_the_unit_interval_fails(oracle, start, tmp_path):
    with pytest.raises(ValueError):
        _generation(oracle, start, tmp_path, max_edit_fraction=1.5)


def test_candidate_count_must_be_a_positive_integer(oracle, start, tmp_path):
    with pytest.raises(ValueError, match="positive integer"):
        _generation(oracle, start, tmp_path, n_candidates=0)


# --------------------------------------------------------------------------- #
# One API name per thing
# --------------------------------------------------------------------------- #


def test_setting_an_owned_ledidi_key_is_rejected_rather_than_overridden(oracle, start, tmp_path):
    """n_samples is n_candidates under Ledidi's name; two spellings would hide which won."""
    with pytest.raises(ValueError, match="n_candidates instead"):
        _generation(oracle, start, tmp_path, method_params={"n_samples": 4})


def test_input_mask_is_rejected_in_favour_of_design_window(oracle, start, tmp_path):
    with pytest.raises(ValueError, match="design_window instead"):
        _generation(oracle, start, tmp_path, method_params={"input_mask": [0, 1]})


def test_history_cannot_be_turned_off(oracle, start, tmp_path):
    with pytest.raises(ValueError, match="always on"):
        _generation(oracle, start, tmp_path, method_params={"return_history": False})


def test_design_window_becomes_the_frozen_complement(oracle, start, tmp_path):
    params = _generation(oracle, start, tmp_path, design_window=(16, 47)).preview()["method_params"]

    assert list(params["input_mask"]) == [*range(16), *range(48, LENGTH)]


# --------------------------------------------------------------------------- #
# Inputs the API refuses to guess at
# --------------------------------------------------------------------------- #


def test_a_bare_sequence_string_is_refused_with_the_container_to_build(oracle, tmp_path):
    with pytest.raises(TypeError, match="SequenceData.from_model"):
        _generation(oracle, "ACGT" * 16, tmp_path)


def test_several_sequences_need_an_explicit_index(oracle, tmp_path):
    container = SequenceData.from_model(["ACGT" * 16, "TGCA" * 16], model=oracle)

    with pytest.raises(ValueError, match="sequence_index"):
        _generation(oracle, container, tmp_path)


def test_a_named_sequence_index_is_recorded(oracle, tmp_path):
    container = SequenceData.from_model(["ACGT" * 16, "TGCA" * 16], model=oracle)

    generation = _generation(oracle, container, tmp_path, sequence_index=1)

    assert generation.preview()[SETTINGS_KEY]["input"]["index"] == 1


class _MultiSpeciesOracle(torch.nn.Module):
    """Only ``target_names`` matters here; composition fails before anything runs."""

    target_names = {"human": ["cellA"], "mouse": ["cellB"]}

    def predict_on_design(self, x, **_):  # pragma: no cover - never reached
        raise AssertionError("composition should fail before the oracle is queried")


def test_a_multi_species_oracle_needs_the_species_named(start, tmp_path):
    with pytest.raises(ValueError, match="species must name"):
        _generation(_MultiSpeciesOracle(), start, tmp_path)


def test_an_unknown_species_lists_the_ones_the_oracle_predicts(start, tmp_path):
    with pytest.raises(ValueError, match="does not predict species"):
        _generation(_MultiSpeciesOracle(), start, tmp_path, species="rat")


# --------------------------------------------------------------------------- #
# Settings round-trip
# --------------------------------------------------------------------------- #


def test_settings_written_and_read_back_compose_the_same_run(saved_oracle, start, tmp_path):
    original = _generation(
        saved_oracle, start, tmp_path, design_window=(16, 47), seed=7, n_candidates=3, off_target="all"
    )
    path = original.to_yaml(tmp_path / "settings.yaml")

    replayed = Generation.from_yaml(path, model=saved_oracle, sequences=start, output_dir=tmp_path / "again")

    assert replayed.preview()[SETTINGS_KEY]["on_target"] == ["cellA"]
    assert replayed.preview()["seed"] == 7
    assert replayed.preview()["method_params"]["n_samples"] == 3
    assert list(replayed.preview()["method_params"]["input_mask"]) == [*range(16), *range(48, LENGTH)]
    assert "L1Loss" in str(replayed.preview()["method_params"]["input_loss"])


def test_replaying_settings_does_not_write_into_the_first_runs_directory(saved_oracle, start, tmp_path):
    path = _generation(saved_oracle, start, tmp_path).to_yaml(tmp_path / "settings.yaml")

    replayed = Generation.from_yaml(path, model=saved_oracle, sequences=start, output_dir=tmp_path / "again")

    assert replayed.preview()["output_path"].endswith("again")


def test_a_tensor_ledidi_setting_is_refused_rather_than_exported_as_a_digest(saved_oracle, start, tmp_path):
    """A record stores a tensor as a digest of its contents, which reopens as a string.

    Writing the file anyway produced a replay that handed Ledidi that string where
    the original run had weights, under a file that claimed to describe the run.
    """
    design = _generation(
        saved_oracle,
        start,
        tmp_path,
        max_iter=2,
        method_params={"initial_weights": torch.zeros(1, 4, LENGTH)},
    )

    with pytest.raises(ValueError, match="initial_weights"):
        design.to_yaml(tmp_path / "settings.yaml")


def test_a_file_that_is_not_generation_settings_fails_clearly(oracle, start, tmp_path):
    path = tmp_path / "nope.yaml"
    path.write_text("- just\n- a list\n")

    with pytest.raises(ValueError, match="does not hold generation settings"):
        Generation.from_yaml(path, model=oracle, sequences=start)


def test_an_objective_the_generator_cannot_score_with_is_rejected_early(oracle, start, tmp_path):
    """Failing at construction beats failing deep inside the optimization."""
    with pytest.raises(TypeError, match="WeightedCompositeObjective"):
        _generation(oracle, start, tmp_path, objective=torch.nn.L1Loss())


def test_a_bfloat16_oracle_can_still_be_composed(oracle, start, tmp_path):
    """Provenance is a description of the run; computing it must not restrict what can run.

    Hashing the weights through numpy refused bfloat16 outright, so a model in a
    dtype the oracle itself supports failed before preview, let alone optimization.
    """
    design = _generation(oracle.to(torch.bfloat16), start, tmp_path, off_target="all")

    recorded = design.preview()[SETTINGS_KEY]["oracles"][0]
    assert recorded["weights"]


def test_a_live_loss_in_a_record_comes_back_as_that_loss(oracle, start, tmp_path):
    """A record stores a live loss as what it computes, which is enough to rebuild it.

    Reading only the caller's stated preset names dropped it instead, and the replay
    ran under Ledidi's own default loss while the file said otherwise.
    """
    design = _generation(
        oracle, start, tmp_path, max_iter=2, method_params={"batch_size": 2, "input_loss": torch.nn.MSELoss()}
    )
    design.run()

    replayed = Generation.from_yaml(
        tmp_path / "design" / "generation.yaml", model=oracle, sequences=start, output_dir=tmp_path / "again"
    )

    assert "MSELoss" in str(replayed.preview()["method_params"]["input_loss"])


def test_a_record_reopens_at_the_sequence_the_run_designed_from(oracle, tmp_path):
    """A run designs from one sequence of its container, and says which.

    Omitting the index made a two-sequence container impossible to reopen: the
    replay was asked to guess which sequence the run had been about.
    """
    pair = SequenceData.from_model(["ACGT" * (LENGTH // 4), "TTTT" * (LENGTH // 4)], model=oracle)
    _generation(oracle, pair, tmp_path, sequence_index=1).run()

    replayed = Generation.from_yaml(
        tmp_path / "design" / "generation.yaml", model=oracle, sequences=pair, output_dir=tmp_path / "again"
    )

    assert replayed.preview()[SETTINGS_KEY]["input"]["index"] == 1


def test_an_exported_job_names_the_config_dirs_the_run_was_composed_from(saved_oracle, start, tmp_path):
    """Presets came from the caller's directories, so the job has to say where.

    Re-capturing the context at export time instead named whatever was current then,
    and the exported job could not compose the objective it was exported with.
    """
    extra = tmp_path / "conf"
    extra.mkdir()
    design = _generation(saved_oracle, start, tmp_path, config_dirs=[extra])

    exported = yaml.safe_load(design.to_yaml(tmp_path / "job.yaml").read_text())

    assert any(str(extra) in entry for entry in exported["hydra"]["searchpath"])


def test_fill_is_snapshotted_with_its_nested_settings(oracle, start, tmp_path):
    from regrex.utils.fill_strategies import FillConfig

    fill = FillConfig(seed=None, strategy_kwargs={"nested": [1]})
    design = _generation(oracle, start, tmp_path, seed=17, fill=fill)
    before = design.preview()
    fill.placement = "left"
    fill.strategy_kwargs["nested"].append(2)
    assert design.preview() == before
    assert design.preview().generation.oracles[0].settings.fill.seed == 17


def test_implicit_runs_and_replays_have_separate_destinations(oracle, start, tmp_path):
    kwargs = {
        "model": oracle,
        "sequences": start,
        "on_target": ["cellA"],
        "off_target": "all",
        "objective": "composite_specificity",
    }
    first = Generation(**kwargs)
    second = Generation(**kwargs)
    assert first.preview().output_path != second.preview().output_path
    assert isinstance(first.preview().seed, int)
    assert first.preview().seed != second.preview().seed


@pytest.mark.parametrize("scope,targets", [("none", ["cellA"]), ("all", TRACKS)])
def test_objective_needing_competitors_fails_during_composition(oracle, start, tmp_path, scope, targets):
    with pytest.raises(ValueError, match="on-target-only objective"):
        _generation(oracle, start, tmp_path, off_target=scope, on_target=targets)
    assert not (tmp_path / "design").exists()


def test_export_restores_context_and_uses_fresh_destination(saved_oracle, start, tmp_path):
    extra = tmp_path / "conf"
    extra.mkdir()
    design = _generation(saved_oracle, start, tmp_path, config_dirs=[extra], record_fill_context=True, seed=3)
    path = design.to_yaml(tmp_path / "job.yaml")
    replay = Generation.from_yaml(path, model=saved_oracle, sequences=start)
    assert replay.preview().output_path != design.preview().output_path
    assert replay.preview().record_fill_context is True
    assert replay._context.searchpath() == design._context.searchpath()


def test_same_named_objective_records_resolved_weights(oracle, start, tmp_path):
    from regrex.generating._record import run_id_for

    designs = []
    for weight in [1, 2]:
        extra = tmp_path / str(weight)
        group = extra / "generation_objective"
        group.mkdir(parents=True)
        (group / "custom.yaml").write_text(
            "_target_: regrex.generating.objectives.WeightedCompositeObjective\n"
            "components:\n  - _target_: regrex.generating.objectives.MeanOnStrength\n"
            f"    weight: {weight}\n"
        )
        designs.append(_generation(oracle, start, tmp_path, objective="custom", config_dirs=[extra], seed=0))
    assert run_id_for(designs[0]._config) != run_id_for(designs[1]._config)


def test_live_genome_fill_reopens_from_its_path(oracle, start, tmp_path):
    import pandas as pd
    from pyfaidx import Fasta

    from regrex.api.generation import GenerationResult
    from regrex.generating._record import canonical_config
    from regrex.utils.fill_strategies import FillConfig

    fasta_path = tmp_path / "genome.fa"
    fasta_path.write_text(">chr1\n" + "ACGT" * 100 + "\n")
    with Fasta(str(fasta_path)) as genome:
        fill = FillConfig(
            strategy="genomic", strategy_kwargs={"genome": genome, "chrom": "chr1", "start": 64, "end": 128}
        )
        design = _generation(oracle, start, tmp_path, fill=fill)
        config = canonical_config(design._config)
    result = GenerationResult(
        run_dir=tmp_path, run_id="synthetic", config=config, candidates=pd.DataFrame(), artifacts={}
    )
    restored = result._recorded_fill()
    assert restored.strategy_kwargs["genome"] == str(fasta_path)
    # The genome handle can be closed; both API and CLI record canonicalization retain a usable filename.
    from regrex.utils.fill_strategies import fill_design_to_length

    encoded = torch.zeros(1, 64, 4)
    filled, _ = fill_design_to_length(encoded, 96, bin_size=1, config=restored)
    assert filled.shape == (1, 96, 4)


@pytest.mark.parametrize("edit_before_composition", [True, False])
def test_export_refuses_checkpoint_weights_changed_in_memory(saved_oracle, start, tmp_path, edit_before_composition):
    def mutate():
        with torch.no_grad():
            next(saved_oracle.module.parameters()).add_(1)

    if edit_before_composition:
        mutate()
    design = _generation(saved_oracle, start, tmp_path)
    if not edit_before_composition:
        mutate()
    with pytest.raises(ValueError, match="current weights"):
        design.to_yaml(tmp_path / "job.yaml")
    assert not (tmp_path / "job.yaml").exists()


def test_repeated_implicit_execution_preserves_previous_artifacts(oracle, start, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    design = _generation(oracle, start, tmp_path, output_dir=None, seed=0)
    first = design.run()
    saved = (first.run_dir / "generation.yaml").read_bytes()
    second = design.run()
    assert first.run_dir != second.run_dir
    assert (first.run_dir / "generation.yaml").read_bytes() == saved
    assert first.sequences == second.sequences


def _record_settings(design, path):
    from omegaconf import OmegaConf

    OmegaConf.save(design.preview(), path)
    return path


def test_short_design_with_entropy_fill_is_refused(oracle, tmp_path):
    short = SequenceData.from_integer_encoded(torch.tensor([[0, 1, 2, 3]]), input_length=4)
    with pytest.raises(ValueError, match="fill=None.*short design"):
        _generation(oracle, short, tmp_path, fill=None, seed=17)


@pytest.mark.parametrize("mask", [[1, 3], list(range(LENGTH))])
def test_replay_refuses_masks_that_are_not_one_editable_window(oracle, start, tmp_path, mask):
    design = _generation(oracle, start, tmp_path)
    design._config["method_params"]["input_mask"] = mask
    path = _record_settings(design, tmp_path / "settings.yaml")
    with pytest.raises(ValueError, match="input_mask.*design_window"):
        Generation.from_yaml(path, model=oracle, sequences=start)


def test_replay_normalizes_cli_mask_ranges(oracle, start, tmp_path):
    design = _generation(oracle, start, tmp_path)
    design._config["method_params"]["input_mask"] = {"ranges": [[0, 15], [48, 63]]}
    path = _record_settings(design, tmp_path / "settings.yaml")
    replay = Generation.from_yaml(path, model=oracle, sequences=start)
    assert list(replay.preview().method_params.input_mask) == [*range(16), *range(48, 64)]


def test_replay_refuses_small_tensor_descriptions(oracle, start, tmp_path):
    design = _generation(oracle, start, tmp_path, method_params={"initial_weights": torch.zeros(1, 4, 4)})
    path = _record_settings(design, tmp_path / "settings.yaml")
    with pytest.raises(ValueError, match="initial_weights.*tensor"):
        Generation.from_yaml(path, model=oracle, sequences=start)


@pytest.mark.parametrize("field,value", [("reduce", "sum"), ("padding_mode", "n")])
def test_replay_refuses_query_defaults_it_cannot_preserve(oracle, start, tmp_path, field, value):
    design = _generation(oracle, start, tmp_path)
    design._config["generation"]["oracles"][0]["settings"][field] = value
    path = _record_settings(design, tmp_path / "settings.yaml")
    with pytest.raises(ValueError, match="reduce/padding_mode"):
        Generation.from_yaml(path, model=oracle, sequences=start)


@pytest.mark.parametrize("field,value", [("species", "mouse"), ("fill", None)])
def test_replay_refuses_distinct_per_oracle_queries(oracle, start, tmp_path, field, value):
    from copy import deepcopy

    design = _generation(oracle, start, tmp_path)
    settings = design._config["generation"]["oracles"]
    settings.append(deepcopy(settings[0]))
    settings[1]["settings"][field] = value
    path = _record_settings(design, tmp_path / "settings.yaml")
    with pytest.raises(ValueError, match=f"Per-oracle {field}"):
        Generation.from_yaml(path, model=[oracle, oracle], sequences=start)


def test_checkpoint_loader_preserves_rng_and_rejects_changed_file(saved_oracle, start, tmp_path):
    import hydra
    from omegaconf import OmegaConf

    design = _generation(saved_oracle, start, tmp_path)
    exported = yaml.safe_load(design.to_yaml(tmp_path / "job.yaml").read_text())
    torch.manual_seed(17)
    before = torch.get_rng_state().clone()
    hydra.utils.instantiate(OmegaConf.create(exported["model"]))
    assert torch.equal(torch.get_rng_state(), before)
    path = tmp_path / "oracle.ckpt"
    checkpoint = torch.load(path, weights_only=False)
    next(iter(checkpoint["state_dict"].values())).add_(1)
    torch.save(checkpoint, path)
    with pytest.raises(Exception, match="Checkpoint contents differ"):
        hydra.utils.instantiate(OmegaConf.create(exported["model"]))


def test_checkpoint_declaration_adaptations_are_not_silently_exported(saved_oracle, start, tmp_path):
    import regrex

    model = regrex.Model("crested", checkpoint=tmp_path / "oracle.ckpt", output_tracks=["cellA", "cellB"])
    model._build(seed=7)
    design = _generation(model, start, tmp_path)
    with pytest.raises(ValueError, match="adaptations"):
        design.to_yaml(tmp_path / "job.yaml")


def test_run_record_restores_custom_preset_search_path(oracle, start, tmp_path):
    root = tmp_path / "conf"
    group = root / "generation_objective"
    group.mkdir(parents=True)
    (group / "custom.yaml").write_text(
        "_target_: regrex.generating.objectives.WeightedCompositeObjective\n"
        "components:\n  - _target_: regrex.generating.objectives.MeanOnStrength\n"
    )
    design = _generation(oracle, start, tmp_path, objective="custom", config_dirs=[root])
    path = _record_settings(design, tmp_path / "generation.yaml")
    replay = Generation.from_yaml(path, model=oracle, sequences=start)
    assert replay.preview().generation.resolved_objective == design.preview().generation.resolved_objective


def test_heterogeneous_parameter_or_buffer_devices_fail_before_mutation():
    from regrex.utils.global_state import preserved_module_state

    model = torch.nn.Linear(2, 1)
    model.register_buffer("elsewhere", torch.empty(1, device="meta"))
    with pytest.raises(ValueError, match="heterogeneous devices"), preserved_module_state([model]):
        pytest.fail("must reject before entering the run")
    assert next(model.parameters()).device.type == "cpu"
    assert model.elsewhere.device.type == "meta"


def test_completed_replay_uses_executed_settings_not_stale_provenance(oracle, start, tmp_path):
    from regrex.generating._record import module_structure

    design = _generation(
        oracle,
        start,
        tmp_path,
        seed=17,
        n_candidates=2,
        design_window=(16, 47),
        max_edit_fraction=0.125,
    )
    result = design.run()
    expected_objective = module_structure(design._objective)
    assert dict(result.objective) == expected_objective
    document = yaml.safe_load((result.run_dir / "generation.yaml").read_text())
    config = document["config"]
    config["seed"] = 99
    config["hard_edit_budget_fraction"] = 1.0
    config["target_configs"] = [{"track_targets": {"cellB": 100.0}}]
    config["method_params"] = {"n_samples": 9, "input_mask": []}
    config["stated"] = {"design_window": [0, 63], "input_loss": "mse"}
    config["generation_objective"] = {"_target_": "invalid.stale.Objective"}
    config["initialization_sequence_provider"] = {"_target_": "invalid.stale.Provider"}
    config["loss_balance"] = {"output_weight": 0.9, "edit_budget_fraction": 0.1}
    assert config["generation"]["input"]["separate_initialization"] is False
    path = tmp_path / "stale-provenance.yaml"
    path.write_text(yaml.safe_dump(document))
    replay = Generation.from_yaml(path, model=oracle, sequences=start, output_dir=tmp_path / "replay")
    preview = replay.preview()
    assert preview.seed == 17
    assert preview.hard_edit_budget_fraction == 0.125
    assert preview.method_params.n_samples == 2
    assert list(preview.method_params.input_mask) == [*range(16), *range(48, 64)]
    assert isinstance(replay._method_params["input_loss"], torch.nn.L1Loss)
    assert module_structure(replay._objective) == expected_objective
    actual = replay.run()
    assert actual.sequences == result.sequences
    np.testing.assert_allclose(actual.predictions, result.predictions, atol=1e-6)


def test_executed_objective_reconstruction_refuses_unrepresented_semantics(oracle, start, tmp_path):
    result = _generation(oracle, start, tmp_path, seed=17).run()
    document = yaml.safe_load((result.run_dir / "generation.yaml").read_text())
    document["config"]["generation"]["objective"]["unknown_behavior"] = "must not disappear"
    path = tmp_path / "unreconstructable.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="cannot reconstruct the executed module"):
        Generation.from_yaml(path, model=oracle, sequences=start)


@pytest.mark.parametrize("method", ["ledidi", "gradabeam"])
def test_explicit_competitors_preserve_indices_predictions_and_replay(saved_oracle, start, tmp_path, method):
    """A subset excludes unrelated assays and keeps original model indices on disk."""
    import pandas as pd

    from regrex import GenerationResult
    from regrex.utils.fill_strategies import FillConfig

    params = {"batch_size": 2}
    if method == "ledidi":
        params["verbose"] = False
    else:
        params.update(beam_size=2, max_rollout_len=1, n_rollouts_per_root=1)
    design = _generation(
        saved_oracle,
        start,
        tmp_path,
        on_target=["cellC"],
        off_target=["cellB"],
        method=method,
        device="cpu",
        max_iter=2,
        method_params=params,
        seed=7,
        n_candidates=2,
        design_window=(16, 19),
        max_edits=4,
        fill=FillConfig(strategy="random", seed=7),
        record_fill_context=True,
    )
    job = design.to_yaml(tmp_path / "job.yaml")
    assert Generation.from_yaml(job, model=saved_oracle, sequences=start).preview()["generation"]["off_target"] == [
        "cellB"
    ]
    result = design.run()
    query = result.config["generation"]["oracles"][0]["settings"]
    assert query["track_indices"] == [2]
    assert query["target_tracks"] == [1, 2]
    assert query["on_target_prediction_indices"] == [1]
    assert list(result.predictions.columns) == ["cellB", "cellC"]
    assert result.off_target == ["cellB"]
    opened = GenerationResult.open(tmp_path / "design")
    pd.testing.assert_frame_equal(opened.predict(saved_oracle), result.predictions, check_dtype=False)
    replay = Generation.from_yaml(
        tmp_path / "design" / "generation.yaml", model=saved_oracle, sequences=start, output_dir=tmp_path / "replay"
    ).run()
    columns = [column for column in result.candidates if column not in {"run_id", "candidate_id"}]
    pd.testing.assert_frame_equal(replay.candidates[columns], result.candidates[columns])
    pd.testing.assert_frame_equal(replay.loss_history, result.loss_history)


@pytest.mark.parametrize("method", ["ledidi", "gradabeam"])
@pytest.mark.parametrize("completed", [False, True])
def test_replay_rejects_unrepresentable_per_oracle_scopes(oracle, start, tmp_path, method, completed):
    """The CLI can ask A versus B and A versus C of identical track inventories."""
    from copy import deepcopy

    from omegaconf import OmegaConf

    models = [oracle, deepcopy(oracle)]
    params = {"batch_size": 1}
    params.update({"verbose": False} if method == "ledidi" else {"beam_size": 1, "max_rollout_len": 1})
    design = _generation(models, start, tmp_path, method=method, device="cpu", max_iter=1, method_params=params, seed=7)
    # These are valid CLI queries; the public constructor only has a global scope.
    for config, competitor in zip(design._config["target_configs"], ["cellB", "cellC"], strict=True):
        config["off_target_names"] = [competitor]
    if completed:
        result = design.run()
        assert result.predictions.shape[1] == 4
        path = result.run_dir / "generation.yaml"
    else:
        path = tmp_path / "job.yaml"
        document = OmegaConf.to_container(design.preview(), resolve=True)
        document.pop("generation")
        document["defaults"] = [{"generation_objective@generator.generation_objective": "composite_specificity"}]
        document["method_params"].pop("input_loss", None)
        document["method_params"].pop("output_loss", None)
        OmegaConf.save(OmegaConf.create(document), path)
    with pytest.raises(ValueError, match="[Pp]er-oracle.*scopes.*CLI"):
        Generation.from_yaml(path, model=models, sequences=start)


@pytest.mark.parametrize("method", ["ledidi", "gradabeam"])
def test_replay_rejects_conflicting_local_target_orders(oracle, start, tmp_path, method):
    """A CLI ensemble can request A before B and B before A; no global order can."""
    from copy import deepcopy

    params = {"batch_size": 1}
    params.update({"verbose": False} if method == "ledidi" else {"beam_size": 1, "max_rollout_len": 1})
    models = [oracle, deepcopy(oracle)]
    design = _generation(
        models,
        start,
        tmp_path,
        on_target=["cellA", "cellB"],
        off_target=["cellC"],
        method=method,
        device="cpu",
        max_iter=1,
        method_params=params,
        seed=7,
    )
    design._config["target_configs"][1]["target_names"] = ["cellB", "cellA"]
    result = design.run()
    with pytest.raises(ValueError, match="[Pp]er-oracle.*(orders|scopes).*CLI"):
        Generation.from_yaml(result.run_dir / "generation.yaml", model=models, sequences=start)


@pytest.mark.parametrize("method", ["ledidi", "gradabeam"])
@pytest.mark.parametrize("local_competitor", [True, False])
def test_replay_global_subset_narrows_by_inventory(oracle, start, tmp_path, method, local_competitor):
    """A missing competitor differs from deliberately excluding an available one."""
    import pandas as pd
    from omegaconf import OmegaConf

    tracks = ["cellD", "cellA", "cellB"] if local_competitor else ["cellD", "cellA"]
    second = create_dilated_cnn(tracks, input_length=LENGTH, output_bins=1, **_ARCHITECTURE, **_TINY)
    models = [oracle, second]
    params = {"batch_size": 2}
    params.update({"verbose": False} if method == "ledidi" else {"beam_size": 2, "max_rollout_len": 1})
    design = _generation(
        models,
        start,
        tmp_path,
        on_target=["cellA"],
        off_target=["cellB", "cellC"],
        method=method,
        device="cpu",
        max_iter=1,
        method_params=params,
        seed=7,
        n_candidates=2,
    )
    path = tmp_path / "job.yaml"
    document = OmegaConf.to_container(design.preview(), resolve=True)
    document.pop("generation")
    document["defaults"] = [{"generation_objective@generator.generation_objective": "composite_specificity"}]
    document["method_params"].pop("input_loss", None)
    document["method_params"].pop("output_loss", None)
    OmegaConf.save(OmegaConf.create(document), path)
    original = design.run()
    for index, query in enumerate(original.config["generation"]["oracles"]):
        settings = query["settings"]
        assert settings["track_indices"] == ([0] if index == 0 else [1])
        assert settings["target_tracks"] == ([0, 1, 2] if index == 0 else [1, 2] if local_competitor else [1])
        assert settings["on_target_prediction_indices"] == [0]
    from regrex.generating._composition import resolve_objective
    from regrex.utils.sequence_encoding import seq_to_one_hot_torch

    encoded = torch.stack([seq_to_one_hot_torch(seq).T for seq in original.sequences])
    baseline_encoded = seq_to_one_hot_torch("ACGT" * (LENGTH // 4)).T.unsqueeze(0)
    second_indices = [1, 2] if local_competitor else [1]
    expected_labels = ["model_1/cellA", "model_1/cellB", "model_1/cellC", "model_2/cellA"]
    if local_competitor:
        expected_labels.append("model_2/cellB")
    assert list(original.predictions.columns) == expected_labels
    with torch.no_grad():
        predictions = torch.cat(
            [oracle.forward_onehot(encoded)[:, 0], second.forward_onehot(encoded)[:, 0, second_indices]], dim=1
        )
        baseline = torch.cat(
            [
                oracle.forward_onehot(baseline_encoded)[:, 0],
                second.forward_onehot(baseline_encoded)[:, 0, second_indices],
            ],
            dim=1,
        )
    torch.testing.assert_close(torch.tensor(original.predictions.to_numpy(), dtype=torch.float32), predictions)
    objective = resolve_objective("composite_specificity")
    objective.prepare(baseline, [0, 3])
    torch.testing.assert_close(
        torch.tensor(original.candidates["objective_loss"].to_numpy(), dtype=torch.float32),
        objective.per_sequence_loss(predictions),
    )
    for source in [path, original.run_dir / "generation.yaml"]:
        replay = Generation.from_yaml(source, model=models, sequences=start, output_dir=tmp_path / source.stem).run()
        assert replay.sequences == original.sequences
        pd.testing.assert_frame_equal(
            replay.predictions.reset_index(drop=True), original.predictions.reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(replay.loss_history, original.loss_history)
        assert replay.config["generation"]["oracles"] == original.config["generation"]["oracles"]


@pytest.fixture(params=["ledidi", "gradabeam"])
def generation_for_replay(request):
    """Exercise parent replay guards through both implementations of the common API."""
    from functools import partial

    parameters = {"batch_size": 2}
    if request.param == "ledidi":
        parameters["verbose"] = False
    else:
        parameters.update(beam_size=2, max_rollout_len=1, n_rollouts_per_root=1)
    return partial(_generation, method=request.param, device="cpu", max_iter=2, method_params=parameters)


@pytest.mark.parametrize("layout", ["job", "preview"])
@pytest.mark.parametrize("component", ["initialization_sequence_provider", "loss_balance"])
def test_replay_refuses_unsupported_components_before_execution(
    saved_oracle, start, tmp_path, layout, component, generation_for_replay
):
    from copy import deepcopy

    import hydra
    from omegaconf import OmegaConf

    design = generation_for_replay(saved_oracle, start, tmp_path, seed=17)
    exported = yaml.safe_load(design.to_yaml(tmp_path / "job.yaml").read_text())
    if component == "initialization_sequence_provider":
        value = deepcopy(exported["data"])
        value["seq_data"]["integer_encoded"]["data"][0][16] = 3
        value.pop("source_selection", None)
        provider = hydra.utils.instantiate(OmegaConf.create(value))
        assert not torch.equal(provider.get_sequences(1), start.one_hot.permute(0, 2, 1))
    else:
        value = {
            "_target_": "regrex.generating.loss_composition.NormalizedLossComposition",
            "output_weight": 0.9,
            "edit_budget_fraction": 0.1,
        }
        assert hydra.utils.instantiate(OmegaConf.create(value)).output_weight == 0.9
    document = exported if layout == "job" else OmegaConf.to_container(design.preview(), resolve=True)
    source = document["generator"] if layout == "job" else document
    source[component] = value
    path = tmp_path / f"{layout}-{component}.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match=component + ".*CLI"):
        Generation.from_yaml(path, model=saved_oracle, sequences=start)


def test_replay_refuses_loss_balance_selected_in_job_defaults(saved_oracle, start, tmp_path, generation_for_replay):
    design = generation_for_replay(saved_oracle, start, tmp_path, seed=17)
    path = design.to_yaml(tmp_path / "job.yaml")
    document = yaml.safe_load(path.read_text())
    document["defaults"].insert(0, {"loss_balance@generator.loss_balance": "normalized"})
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="loss_balance.*CLI"):
        Generation.from_yaml(path, model=saved_oracle, sequences=start)


@pytest.mark.parametrize("has_run_config", [False, True])
def test_replay_refuses_actual_staged_execution(oracle, start, tmp_path, has_run_config, generation_for_replay):
    from regrex.data.inputs.sequences import SequenceDataProvider
    from regrex.generating.generator import SequenceGenerator
    from regrex.utils.global_state import preserved_module_state

    encoded = start.integer_encoded.clone()
    encoded[:, 16] = 3
    initialization = SequenceData.from_integer_encoded(encoded, input_length=LENGTH, bin_size=1)
    design = generation_for_replay(oracle, start, tmp_path, seed=17, n_candidates=2)
    with preserved_module_state([oracle]):
        results = SequenceGenerator(
            models=[oracle],
            sequence_provider=SequenceDataProvider(start),
            initialization_sequence_provider=SequenceDataProvider(initialization),
            target_configs=design._config["target_configs"],
            generation_objective=design._objective,
            method=design._config["method"],
            method_params=design._method_params,
            seed=17,
            output_path=str(tmp_path / "staged"),
            # The executed record must describe the separate input even when its
            # supplied provenance was composed for an ordinary single-input run.
            run_config=design._config if has_run_config else None,
        ).generate()
    torch.testing.assert_close(results["original_sequences"], start.one_hot.permute(0, 2, 1))
    torch.testing.assert_close(results["initialization_sequences"], initialization.one_hot.permute(0, 2, 1))
    assert not torch.equal(results["initialization_sequences"], results["original_sequences"])
    assert not torch.equal(results["original_predictions"], design._objective.components[0].baseline.cpu())
    with pytest.raises(ValueError, match="initialization_sequence_provider.*CLI"):
        Generation.from_yaml(tmp_path / "staged" / "generation.yaml", model=oracle, sequences=start)
    older = yaml.safe_load((tmp_path / "staged" / "generation.yaml").read_text())
    older["config"]["generation"]["input"].pop("separate_initialization")
    legacy = tmp_path / "without-initialization-flag.yaml"
    legacy.write_text(yaml.safe_dump(older))
    with pytest.raises(ValueError, match="initialization_sequence_provider.*CLI"):
        Generation.from_yaml(legacy, model=oracle, sequences=start)


@pytest.mark.parametrize("layout", ["job", "preview"])
def test_replay_accepts_absent_optional_components(saved_oracle, start, tmp_path, layout, generation_for_replay):
    from omegaconf import OmegaConf

    design = generation_for_replay(saved_oracle, start, tmp_path, seed=17)
    if layout == "job":
        document = yaml.safe_load(design.to_yaml(tmp_path / "export.yaml").read_text())
        document["defaults"].insert(0, {"optional loss_balance@generator.loss_balance": None})
        source = document["generator"]
    else:
        document = OmegaConf.to_container(design.preview(), resolve=True)
        source = document
    source["initialization_sequence_provider"] = None
    source["loss_balance"] = None
    path = tmp_path / "disabled.yaml"
    path.write_text(yaml.safe_dump(document))
    replay = Generation.from_yaml(path, model=saved_oracle, sequences=start)
    assert replay.preview().seed == 17
    assert replay.preview().target_configs == design.preview().target_configs


@pytest.mark.parametrize("sequence_index", [1, -1])
def test_legacy_single_input_record_checks_selected_reference(oracle, tmp_path, sequence_index, generation_for_replay):
    pair = SequenceData.from_model(["ACGT" * (LENGTH // 4), "TTTT" * (LENGTH // 4)], model=oracle)
    result = generation_for_replay(oracle, pair, tmp_path, sequence_index=sequence_index, seed=17).run()
    document = yaml.safe_load((result.run_dir / "generation.yaml").read_text())
    recorded = document["config"][SETTINGS_KEY]["input"]
    assert recorded.pop("separate_initialization") is False
    # Different serialization formats must not be mistaken for staged inputs.
    assert recorded["reference"] != recorded["initialization"]
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(document))
    for source in (pair, pair[1]):
        replay = Generation.from_yaml(path, model=oracle, sequences=source)
        actual = replay.run()
        assert actual.original == result.original
        assert actual.sequences == result.sequences
        np.testing.assert_allclose(actual.predictions, result.predictions, atol=1e-6)
    with pytest.raises(ValueError, match="Supply the original selected sequence.*CLI"):
        Generation.from_yaml(path, model=oracle, sequences=pair[0])


def test_automatic_device_replays_as_automatic(oracle, start, tmp_path, generation_for_replay):
    """A record keeps the requested device, so it replays on a host without the executed one."""
    design = generation_for_replay(oracle, start, tmp_path, seed=17, n_candidates=2, device=None)
    assert design._config["device"] is None
    result = design.run()
    executed = "cuda" if torch.cuda.is_available() else "cpu"
    assert result.config["generation"]["device"] is None
    assert result.config["generation"]["executed_device"].startswith(executed)
    replay = Generation.from_yaml(result.run_dir / "generation.yaml", model=oracle, sequences=start)
    assert replay._config["device"] is None


def _direct_generator(oracle, start, tmp_path, design, provider=None):
    from regrex.data.inputs.sequences import SequenceDataProvider
    from regrex.generating.generator import SequenceGenerator

    return SequenceGenerator(
        models=[oracle],
        sequence_provider=SequenceDataProvider(start) if provider is None else provider,
        target_configs=design._config["target_configs"],
        generation_objective=design._objective,
        method=design._config["method"],
        method_params=design._method_params,
        seed=17,
        output_path=str(tmp_path / "direct"),
        run_config=design._config,
    )


def _result_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _result_tensors(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _result_tensors(item)


def test_generator_results_are_detached_on_cpu(oracle, start, tmp_path, generation_for_replay):
    """Result tensors come back detached on the CPU; the record names the concrete device."""
    from regrex.utils.global_state import preserved_module_state

    design = generation_for_replay(oracle, start, tmp_path, seed=17, n_candidates=2, device=None)
    with preserved_module_state([oracle]):
        results = _direct_generator(oracle, start, tmp_path, design).generate()
    expected = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    assert results["generation_params"]["device"] == expected
    tensors = list(_result_tensors({key: value for key, value in results.items() if key != "generation_params"}))
    assert tensors
    assert {tensor.device for tensor in tensors} == {torch.device("cpu")}
    assert not any(tensor.requires_grad for tensor in tensors)


def test_provider_metadata_keeps_named_results_and_custom_objects(oracle, start, tmp_path, generation_for_replay):
    """Named PyTorch results keep their fields; a provider's own objects come back as supplied."""
    from dataclasses import dataclass

    from regrex.data.inputs.sequences import SequenceDataProvider
    from regrex.utils.global_state import preserved_module_state

    @dataclass
    class Custom:
        weights: torch.Tensor

    scores = torch.tensor([[0.1, 0.7, 0.2], [0.9, 0.3, 0.4]])
    custom = Custom(torch.ones(3, requires_grad=True))

    class Provider(SequenceDataProvider):
        def get_metadata(self):
            return {**super().get_metadata(), "summary": torch.max(scores, dim=1), "custom": custom}

    design = generation_for_replay(oracle, start, tmp_path, seed=17, n_candidates=2, device=None)
    with preserved_module_state([oracle]):
        results = _direct_generator(oracle, start, tmp_path, design, provider=Provider(start)).generate()
    summary = results["sequence_metadata"]["summary"]
    torch.testing.assert_close(summary.values, torch.tensor([0.7, 0.9]))
    torch.testing.assert_close(summary.indices, torch.tensor([1, 0]))
    assert results["sequence_metadata"]["custom"] is custom
    assert custom.weights.requires_grad
    assert results["designed_predictions"].device == torch.device("cpu")
    assert not results["designed_predictions"].requires_grad


def test_device_assigned_after_construction_is_recorded_as_text(oracle, start, tmp_path, generation_for_replay):
    """A ``torch.device`` set on the generator still writes a record that replays."""
    from regrex.utils.global_state import preserved_module_state

    design = generation_for_replay(oracle, start, tmp_path, seed=17, n_candidates=2, device=None)
    generator = _direct_generator(oracle, start, tmp_path, design)
    generator.device = torch.device("cpu")
    with preserved_module_state([oracle]):
        generator.generate()
    record = tmp_path / "direct" / "generation.yaml"
    assert yaml.safe_load(record.read_text())["config"]["generation"]["device"] == "cpu"
    assert Generation.from_yaml(record, model=oracle, sequences=start)._config["device"] == "cpu"


@pytest.mark.parametrize("method", ["ledidi", "gradabeam"])
def test_shared_controls_and_hydra_overrides_are_recorded(oracle, start, tmp_path, method):
    """The public controls survive execution and replay with their own config fields."""
    import inspect

    assert {"max_iter", "device", "overrides"} <= inspect.signature(Generation).parameters.keys()
    design = Generation(
        model=oracle,
        sequences=start,
        on_target=["cellA"],
        off_target="all",
        objective="composite_specificity",
        method=method,
        max_iter=2,
        device="cpu",
        seed=17,
        n_candidates=2,
        output_dir=tmp_path / method,
        overrides=["generator.method_params.batch_size=2"],
    )
    preview = design.preview()
    assert preview.max_iter == 2
    assert preview.device == "cpu"
    assert preview.method_params.batch_size == 2
    result = design.run()
    assert result.config["generation"]["max_iter"] == 2
    assert result.config["generation"]["device"] == "cpu"
    assert result.config["generation"]["method_params"]["batch_size"] == 2


@pytest.mark.parametrize("method", ["ledidi", "gradabeam"])
def test_hydra_controls_preserve_omission_and_reject_duplicate_arguments(oracle, start, tmp_path, method):
    options = {
        "model": oracle,
        "sequences": start,
        "on_target": ["cellA"],
        "off_target": "all",
        "objective": "composite_specificity",
        "method": method,
        "seed": 17,
        "output_dir": tmp_path,
    }
    design = Generation(**options, overrides=["generator.max_iter=3", "generator.device=cpu"])
    assert design.preview().max_iter == 3
    assert design.preview().device == "cpu"
    with pytest.raises(ValueError, match="conflicts.*max_iter"):
        Generation(**options, max_iter=3, overrides=["generator.max_iter=3"])
    with pytest.raises(ValueError, match="conflicts.*device"):
        Generation(**options, device="cpu", overrides=["generator.device=cpu"])
    with pytest.raises(ValueError, match="conflicts.*batch_size"):
        Generation(**options, method_params={"batch_size": 2}, overrides=["generator.method_params.batch_size=2"])
    with pytest.raises(ValueError, match="Unknown.*parameter"):
        Generation(**options, overrides=["+generator.method_params.bogus_option=1"])


@pytest.mark.parametrize(
    "setting, argument",
    [("n_samples=3", "n_candidates"), ("input_mask=[0]", "design_window"), ("return_history=false", "history")],
)
def test_overrides_cannot_shadow_scientific_inputs(oracle, start, tmp_path, setting, argument):
    with pytest.raises(ValueError, match=argument):
        Generation(
            model=oracle,
            sequences=start,
            on_target=["cellA"],
            off_target="all",
            objective="composite_specificity",
            max_iter=1,
            device="cpu",
            seed=7,
            output_dir=tmp_path,
            overrides=[f"generator.method_params.{setting}"],
        )


@pytest.mark.parametrize("method", ["ledidi", "gradabeam"])
def test_omitted_shared_controls_use_hydra_method_defaults(oracle, start, tmp_path, method, monkeypatch):
    """An isolated preset proves that defaults are resolved rather than copied into Python."""
    import shutil

    import yaml

    from regrex._config import hydra as hydra_config

    root = tmp_path / "config"
    shutil.copytree(Path(__file__).resolve().parents[2] / "conf", root)
    preset = root / "generator" / "method" / f"{method}.yaml"
    config = yaml.safe_load(preset.read_text())
    config.update(max_iter=7, device="cpu")
    preset.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(hydra_config, "_config_path", lambda: str(root))
    arguments = {
        "model": oracle,
        "sequences": start,
        "on_target": ["cellA"],
        "off_target": "all",
        "objective": "composite_specificity",
        "method": method,
        "seed": 7,
        "config_dirs": [],
        "output_dir": tmp_path / "run",
    }
    inherited = Generation(**arguments)
    assert inherited.preview().max_iter == 7
    assert inherited.preview().device == "cpu"
    explicit = Generation(**arguments, max_iter=0, device=None)
    assert explicit.preview().max_iter == 0
    assert explicit.preview().device is None


@pytest.mark.parametrize("value", [-1, None, True, 1.5, "4"])
def test_iteration_limit_is_validated_before_execution(oracle, start, tmp_path, value):
    with pytest.raises(ValueError, match="max_iter must be a nonnegative integer"):
        Generation(
            model=oracle,
            sequences=start,
            on_target=["cellA"],
            off_target="all",
            objective="composite_specificity",
            max_iter=value,
            output_dir=tmp_path / "run",
        )
    assert not (tmp_path / "run").exists()
