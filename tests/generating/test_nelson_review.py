"""Regression witnesses for logging invariance and self-contained objective records."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from regrex.data.inputs.sequences import YamlSequenceProvider
from regrex.generating._ledidi import ledidi_with_callback
from regrex.generating._record import read_run_record
from regrex.generating.generator import DesignOracle, LoggingWrapper
from regrex.utils.fill_strategies import FillConfig
from tests.generating.test_fill_resampling import WindowOracle, _insert
from tests.generating.test_record_release_contracts import TinyOracle, _engine


def test_logged_predictions_are_the_differentiable_predictions_returned(monkeypatch):
    logged = []
    monkeypatch.setattr("wandb.run", SimpleNamespace())
    monkeypatch.setattr("wandb.log", lambda values, **kwargs: logged.append(values))
    model = WindowOracle()
    oracle = DesignOracle(model, fill=FillConfig(seed=17, resample_each_call=True, include_fill_in_signal=True))
    x = _insert("random").permute(0, 2, 1).repeat(2, 1, 1).requires_grad_()
    wrapper = LoggingWrapper(oracle, x[:1].detach(), log_every_n=1)
    predictions = wrapper(x)
    assert len(model._observed) == 1
    assert logged[0]["generation_realtime__mean_prediction"] == predictions.detach().mean().item()
    predictions.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_logging_cadence_does_not_change_real_resampled_optimization(monkeypatch):
    monkeypatch.setattr("wandb.run", SimpleNamespace())
    monkeypatch.setattr("wandb.log", lambda *args, **kwargs: None)
    outcomes = []
    for cadence in (None, 1, 3):
        torch.manual_seed(42)
        model = WindowOracle()
        oracle = DesignOracle(model, fill=FillConfig(seed=17, resample_each_call=True, include_fill_in_signal=True))
        x = _insert("random").permute(0, 2, 1)
        wrapped = oracle if cadence is None else LoggingWrapper(oracle, x, log_every_n=cadence)
        result = ledidi_with_callback(
            wrapped,
            x,
            torch.ones((1, 1)),
            device="cpu",
            max_iter=4,
            batch_size=2,
            n_samples=2,
            return_history=True,
            input_loss=torch.nn.L1Loss(reduction="sum"),
            output_loss=torch.nn.MSELoss(),
            l=0,
            verbose=False,
        )
        outcomes.append((result, model._observed))
    for result, inputs in outcomes[1:]:
        assert len(inputs) == len(outcomes[0][1])
        for actual, expected in zip(inputs, outcomes[0][1], strict=True):
            torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(result[0], outcomes[0][0][0])
        torch.testing.assert_close(result[1], outcomes[0][0][1])


@pytest.mark.parametrize("staged", [False, True])
def test_saved_baselines_reconstruct_scores_in_prediction_order(tmp_path, staged):
    engine = _engine(tmp_path, seed=42)
    engine.models = [TinyOracle(), TinyOracle()]
    engine.target_configs = [
        {"tracks": [2, 0], "signals": [1.0, 1.0]},
        {"tracks": [1], "signals": [1.0]},
    ]
    if staged:
        engine.initialization_sequence_provider = YamlSequenceProvider(["CCCCAAAAGGGGTTTT"])
    engine.generate()
    record = read_run_record(tmp_path)
    settings = record.config["generation"]
    names = ["model_1/G_track", "model_1/A_track", "model_2/C_track"]
    assert settings["prediction_track_names"] == names
    assert settings["original_predictions"] == [[0.25, 1.25, 0.25]]
    assert settings["initialization_predictions"] == ([[0.5, 0.5, 0.5]] if staged else [[0.25, 1.25, 0.25]])
    for row in record.candidates.to_dict("records"):
        expected_predictions = np.array([row["sequence"].count(base) / 16 + 0.25 for base in "GAC"])
        np.testing.assert_allclose([row["opt_" + name] for name in names], expected_predictions, rtol=0, atol=1e-7)
        baseline = np.array(settings["initialization_predictions"])[0]
        expected_loss = -(np.log1p(expected_predictions) - np.log1p(baseline)).mean()
        assert row["objective_loss"] == pytest.approx(expected_loss, abs=2e-7)


def test_baselines_with_many_tracks_are_values_not_tensor_digests(tmp_path):
    class WideOracle(TinyOracle):
        target_names = [f"track_{i}" for i in range(40)]

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((4, 40), 0.025))

    engine = _engine(tmp_path, model=WideOracle(), targets=[{"tracks": 40, "signals": [1.0] * 40}], seed=42)
    engine.generate()
    settings = read_run_record(tmp_path).config["generation"]
    for name in ("original_predictions", "initialization_predictions"):
        assert isinstance(settings[name], list)
        np.testing.assert_allclose(settings[name], [[0.275] * 40], rtol=0, atol=1e-7)


def test_public_record_reader_reopens_a_real_run(tmp_path):
    from regrex.generating import read_record

    _engine(tmp_path, seed=42).generate()
    assert read_record(tmp_path).run_id == read_run_record(tmp_path).run_id


@pytest.mark.parametrize("tracks", [True, 0, -1, [], [False], [0.5], [-1], [3], [0, 0]])
def test_index_validation_preserves_invalid_selection_rejection(tmp_path, tracks):
    engine = _engine(tmp_path)
    with pytest.raises(ValueError):
        engine._prepare_target_from_indices(
            torch.device("cpu"), {"tracks": tracks, "signals": [1.0]}, model=engine.models[0]
        )
