"""End-to-end witnesses for record credentials, randomness, and execution metadata."""

from copy import deepcopy
from functools import partial

import pandas as pd
import pytest
import torch

from regrex.data.inputs.sequences import YamlSequenceProvider
from regrex.generating._record import canonical_config, read_run_record, run_id_for, write_run_record
from regrex.generating.generator import SequenceGenerator
from regrex.generating.objectives import MeanOnStrength, WeightedCompositeObjective
from regrex.models.base import BaseModel
from regrex.utils.sequence_encoding import indices_to_onehot


def _credential_loader(hf_token="synthetic-default", *, api_key="synthetic-key", scale=1):
    return scale


def _variadic_loader(*args):
    return args


@pytest.mark.parametrize("position", ["default", "positional", "keyword"])
def test_callable_credentials_are_bound_before_recording(tmp_path, position):
    original = _credential_loader.__defaults__
    identities = []
    try:
        for index, token in enumerate(("synthetic-one", "synthetic-two")):
            if position == "default":
                _credential_loader.__defaults__ = (token,)
                value = _credential_loader
            elif position == "positional":
                value = partial(_credential_loader, token)
            else:
                value = partial(_credential_loader, hf_token=token)
            cfg = {"loader": value}
            identities.append(run_id_for(cfg))
            write_run_record(
                tmp_path / str(index),
                config=cfg,
                run_id=identities[-1],
                candidates=pd.DataFrame({"run_id": [identities[-1]], "sequence": ["NA"]}),
            )
            for artifact in (tmp_path / str(index)).iterdir():
                if artifact.is_file():
                    assert b"synthetic-" not in artifact.read_bytes()
        assert identities[0] == identities[1]
    finally:
        _credential_loader.__defaults__ = original


def test_unnameable_partial_arguments_are_rejected():
    with pytest.raises(ValueError, match="argument|parameter|signature"):
        canonical_config({"loader": partial(_variadic_loader, "synthetic-secret")})


class TinyOracle(BaseModel):
    """Differentiable three-track CPU model: mean A/C/G fractions plus 0.25."""

    input_length = 16
    bin_size = 16
    output_bins = 1
    target_names = ["A_track", "C_track", "G_track"]

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.eye(4)[:, :3])

    def forward(self, x, species=None):
        return self.forward_onehot(indices_to_onehot(x), species=species)

    def forward_onehot(self, x, species=None):
        return (x.mean(dim=1) @ self.weight + 0.25).unsqueeze(1)


def _engine(path, *, config=None, model=None, targets=None, start="AAAAAAAAAAAAAAAA", seed=None, **engine_kwargs):
    return SequenceGenerator(
        models=[TinyOracle() if model is None else model],
        sequence_provider=YamlSequenceProvider([start]),
        target_configs=targets or [{"target_names": ["G_track"], "sparsity_mode": "zero", "fuzzy_match": False}],
        generation_objective=WeightedCompositeObjective([MeanOnStrength()]),
        device="cpu",
        max_iter=6,
        method_params={
            "batch_size": 8,
            "n_samples": 8,
            "lr": 1.0,
            "l": 0,
            "input_loss": torch.nn.L1Loss(reduction="sum"),
            "output_loss": torch.nn.MSELoss(),
            "verbose": False,
        },
        output_path=str(path),
        run_config=config,
        seed=seed,
        **engine_kwargs,
    )


def test_real_stochastic_runs_have_distinct_identity(tmp_path):
    records = []
    for seed in (5, 9):
        engine = _engine(tmp_path / str(seed))
        torch.manual_seed(seed)
        engine.generate()
        records.append(read_run_record(tmp_path / str(seed)))
    assert records[0].candidates["sequence"].tolist() != records[1].candidates["sequence"].tolist()
    assert records[0].run_id != records[1].run_id
    assert set(records[0].candidates["candidate_id"]).isdisjoint(records[1].candidates["candidate_id"])
    for record in records:
        assert record.candidates["opt_G_track"].max() > 0.25


def test_precomposed_block_is_provenance_not_execution_truth(tmp_path):
    config = {
        "seed": 7,
        "replay": {"source": "python"},
        "generation": {
            "on_target": ["stale"],
            "off_target": "none",
            "objective": "stale",
            "max_iter": 999,
            "method_params": {},
            "hard_edit_budget_fraction": 0.0,
            "oracles": [{"tracks": ["stale"], "weights": "stale", "checkpoint": {"reference": "fixture"}}],
            "input": {"reference": "stale"},
        },
    }
    original = deepcopy(config)
    _engine(tmp_path, config=config).generate()
    record = read_run_record(tmp_path)
    settings = record.config["generation"]
    assert settings["on_target"] == ["G_track"]
    assert settings["off_target"] == "all"
    assert settings["max_iter"] == 6
    assert settings["method_params"]["return_history"] is True
    assert settings["method_params"]["output_loss"]["_target_"] == (
        "regrex.generating.generator._PreparedObjectiveLoss"
    )
    assert settings["hard_edit_budget_fraction"] is None
    assert settings["oracles"][0]["tracks"] == ["A_track", "C_track", "G_track"]
    assert settings["oracles"][0]["weights"] != "stale"
    assert settings["oracles"][0]["checkpoint"] == {"reference": "fixture"}
    assert settings["input"]["reference"] != "stale"
    assert record.config["replay"] == {"source": "python"}
    assert config == original


def test_reordered_index_targets_record_original_and_prediction_axes(tmp_path):
    targets = [{"tracks": [2, 0], "signals": [1.0, 1.0], "species": "human"}]
    engine = _engine(tmp_path, targets=targets)
    results = engine.generate()
    record = read_run_record(tmp_path)
    settings = record.config["generation"]["oracles"][0]["settings"]
    assert settings["target_names"] == ["G_track", "A_track"]
    assert settings["track_indices"] == [2, 0]
    assert settings["target_tracks"] == [2, 0]
    assert settings["on_target_prediction_indices"] == [0, 1]
    assert results["prediction_track_names"] == ["G_track", "A_track"]
    expected = torch.stack(
        [results["designed_sequences"][:, 2].mean(-1) + 0.25, results["designed_sequences"][:, 0].mean(-1) + 0.25],
        dim=1,
    )
    torch.testing.assert_close(results["designed_predictions"], expected)
    assert record.candidates["opt_G_track"].tolist() == pytest.approx(expected[:, 0].tolist())


@pytest.mark.parametrize("kind", ["mapping", "dataclass", "module", "nested_partial"])
def test_credential_rotation_across_all_containers(tmp_path, kind):
    from dataclasses import dataclass

    @dataclass
    class LoaderConfig:
        hf_token: str
        scale: int = 2

    class CredentialModule(torch.nn.Module):
        def __init__(self, hf_token, api_key):
            super().__init__()
            self.hf_token = hf_token
            self._api_key = api_key
            self.scale = 2

        @property
        def api_key(self):
            return self._api_key

    ids = []
    for index, token in enumerate(("synthetic-first", "synthetic-second")):
        values = {
            "mapping": {"credentials": {"token": token}, "scale": 2},
            "dataclass": LoaderConfig(token),
            "module": CredentialModule(token, token),
            "nested_partial": partial(partial(_credential_loader, token), api_key=token, scale=2),
        }
        config = {"loader": values[kind]}
        ids.append(run_id_for(config))
        write_run_record(
            tmp_path / str(index), config=config, run_id=ids[-1], candidates=pd.DataFrame({"run_id": [ids[-1]]})
        )
        assert "synthetic-" not in (tmp_path / str(index) / "generation.yaml").read_text()
    assert ids[0] == ids[1]
    assert run_id_for({"loader": partial(_credential_loader, "synthetic-first", scale=2)}) != run_id_for(
        {"loader": partial(_credential_loader, "synthetic-first", scale=3)}
    )


def test_seeded_repeated_runs_are_equivalent_across_directories(tmp_path):
    import random

    import numpy as np

    engine = _engine(tmp_path / "first", seed=42, start="AAAAAAAA")
    random.seed(120)
    np.random.seed(130)
    torch.manual_seed(140)
    state = torch.get_rng_state().clone()
    first = engine.generate()
    torch.testing.assert_close(torch.get_rng_state(), state)
    engine.output_path = tmp_path / "second"
    random.seed(220)
    np.random.seed(230)
    torch.manual_seed(240)
    second = engine.generate()
    assert first["run_id"] == second["run_id"]
    torch.testing.assert_close(first["designed_sequences"], second["designed_sequences"])
    torch.testing.assert_close(first["designed_predictions"], second["designed_predictions"])
    a, b = read_run_record(tmp_path / "first"), read_run_record(tmp_path / "second")
    assert a.config["generation"]["randomness"] == b.config["generation"]["randomness"]
    assert a.config["generation"]["oracles"][0]["settings"]["fill"]["seed"] is not None


def test_provider_reseeding_does_not_replace_optimizer_randomness(tmp_path):
    from regrex.data.inputs.sequences import RandomSequenceProvider

    runs = []
    for seed in (5, 9):
        engine = _engine(tmp_path / str(seed), seed=seed)
        engine.sequence_provider = RandomSequenceProvider(length=16, random_state=81)
        runs.append(engine.generate())
    torch.testing.assert_close(runs[0]["original_sequences"], runs[1]["original_sequences"])
    assert not torch.equal(runs[0]["designed_sequences"], runs[1]["designed_sequences"])
    assert runs[0]["run_id"] != runs[1]["run_id"]


def test_multispecies_multi_oracle_indices_and_objective_axes(tmp_path):
    class MultiSpeciesOracle(TinyOracle):
        target_names = {"human": ["hA", "hC", "hG"], "mouse": ["mA", "mC", "mG"]}

    engine = _engine(tmp_path)
    engine.models = [MultiSpeciesOracle(), MultiSpeciesOracle()]
    engine.target_configs = [
        {"tracks": [2, 0], "signals": [1.0, 1.0], "species": "mouse"},
        {"tracks": [1], "signals": [1.0], "species": "human"},
    ]
    result = engine.generate()
    record = read_run_record(tmp_path)
    settings = record.config["generation"]["oracles"]
    assert [o["settings"]["target_names"] for o in settings] == [["mG", "mA"], ["hC"]]
    assert [o["settings"]["track_indices"] for o in settings] == [[2, 0], [1]]
    assert [o["settings"]["on_target_prediction_indices"] for o in settings] == [[0, 1], [0]]
    assert result["prediction_track_names"] == ["mG", "mA", "hC"]
    assert engine._objective_on_target_indices(result["target_metadata"]) == [0, 1, 2]
    expected = result["designed_sequences"][:, [2, 0, 1]].mean(-1) + 0.25
    torch.testing.assert_close(result["designed_predictions"], expected)
    assert record.candidates["opt_mG"].tolist() == pytest.approx(expected[:, 0].tolist())
    assert record.candidates["opt_hC"].tolist() == pytest.approx(expected[:, 2].tolist())


def test_seeded_random_provider_does_not_reseed_caller_stream():
    from regrex.data.inputs.sequences import RandomSequenceProvider

    torch.manual_seed(123)
    before = torch.get_rng_state().clone()
    provider = RandomSequenceProvider(length=16, random_state=81)
    first = provider.get_sequences()
    torch.testing.assert_close(torch.get_rng_state(), before)
    torch.testing.assert_close(first, provider.get_sequences())


def test_mixed_policy_records_and_fasta_share_prediction_indices(tmp_path):
    from regrex.utils.generation_output_utils import parse_design_fasta

    engine = _engine(tmp_path, seed=17)
    engine.models = [TinyOracle(), TinyOracle()]
    engine.generation_objective = None
    engine.target_configs = [
        {"track_targets": {"G_track": 1.0}, "sparsity_mode": "zero", "fuzzy_match": False},
        {"tracks": [1], "signals": [1.0]},
    ]
    result = engine.generate()
    record = read_run_record(tmp_path)
    assert record.config["generation"]["off_target"] is None
    assert [o["settings"]["off_target"] for o in record.config["generation"]["oracles"]] == ["all", "none"]
    assert [o["settings"]["on_target_prediction_indices"] for o in record.config["generation"]["oracles"]] == [[2], [0]]
    expected = result["designed_sequences"][:, [0, 1, 2, 1]].mean(-1) + 0.25
    torch.testing.assert_close(result["designed_predictions"], expected)
    fasta = parse_design_fasta(str(tmp_path / "sequences.fasta"))
    for name, index in (("model_1/G_track", 2), ("model_2/C_track", 3)):
        assert fasta[f"opt_{name}"].tolist() == [round(value, 2) for value in expected[:, index].tolist()]
        assert record.candidates[f"opt_{name}"].tolist() == pytest.approx(expected[:, index].tolist())


def test_api_provider_handoff_refreshes_authoritative_source_mask(tmp_path):
    from regrex.data.inputs.sequence_data import SequenceData
    from regrex.data.inputs.sequences import SequenceDataProvider

    encoded = torch.zeros((2, 16), dtype=torch.long)
    mask = torch.zeros((2, 16), dtype=torch.bool)
    mask[0, 2:14] = True
    mask[1, 4:12] = True
    data = SequenceData.from_integer_encoded(encoded, input_length=16, content_mask=mask)
    config = {"generation": {"input": {"content_ranges": [[0, 16]], "index": 0}}}
    engine = _engine(tmp_path, config=config, seed=42)
    engine.sequence_provider = SequenceDataProvider(data, index=1)
    engine.method_params["input_mask"] = [0, 1, 2, 3, 12, 13, 14, 15]
    engine.generate()
    record = read_run_record(tmp_path)
    assert record.config["generation"]["input"]["content_ranges"] == [[4, 12]]
    assert record.config["generation"]["input"]["index"] == 1
    assert record.config["generation_provenance"]["input"]["content_ranges"] == [[0, 16]]


@pytest.mark.parametrize("artifact", ["csv", "fasta"])
def test_duplicate_biological_names_keep_oracle_values_distinct(tmp_path, artifact):
    from regrex.utils.generation_output_utils import parse_design_fasta

    engine = _engine(tmp_path, seed=42)
    second = TinyOracle()
    with torch.no_grad():
        second.weight.mul_(2)
    engine.models.append(second)
    engine.target_configs = [
        {"tracks": [2, 0], "signals": [1.0, 1.0]},
        {"tracks": [2], "signals": [2.0]},
    ]
    result = engine.generate()
    expected_names = ["model_1/G_track", "model_1/A_track", "model_2/G_track"]
    expected = torch.stack(
        [
            result["designed_sequences"][:, 2].mean(-1) + 0.25,
            result["designed_sequences"][:, 0].mean(-1) + 0.25,
            2 * result["designed_sequences"][:, 2].mean(-1) + 0.25,
        ],
        dim=1,
    )
    if artifact == "csv":
        table = read_run_record(tmp_path).candidates
        for index, name in enumerate(expected_names):
            assert table[f"opt_{name}"].tolist() == pytest.approx(expected[:, index].tolist())
    else:
        table = parse_design_fasta(str(tmp_path / "sequences.fasta"))
        assert table.iloc[0]["target_tracks"] == dict(zip(expected_names, [1.0, 1.0, 2.0], strict=True))
        for index, name in enumerate(expected_names):
            assert table[f"opt_{name}"].tolist() == [round(value, 2) for value in expected[:, index].tolist()]
