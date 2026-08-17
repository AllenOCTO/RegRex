from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from regrex.generating.adaptive_objectives import (
    AdaptiveAbsoluteBoundsObjective,
    load_normalization_scales,
)
from regrex.generating.generator import LedidiGenerator, LedidiWithCallback


def _write_artifacts(tmp_path: Path) -> tuple[Path, Path]:
    bounds_path = tmp_path / "off_target_bounds.yaml"
    bounds_path.write_text("off_B: 2.0\noff_C: 3.0\n")
    scales_path = tmp_path / "normalization_scales.tsv"
    scales_path.write_text("track_name\tnormalization_scale\noff_C\t4.0\nselected\t2.0\noff_B\t1.0\n")
    return bounds_path, scales_path


def _make_objective(tmp_path: Path, **kwargs) -> AdaptiveAbsoluteBoundsObjective:
    bounds_path, scales_path = _write_artifacts(tmp_path)
    return AdaptiveAbsoluteBoundsObjective(
        normalization_scales_path=str(scales_path),
        off_target_bounds_path=str(bounds_path),
        penalty_coefficient=2.0,
        dual_learning_rate=0.1,
        initial_multiplier=0.5,
        **kwargs,
    )


def _prepare(objective: AdaptiveAbsoluteBoundsObjective) -> torch.Tensor:
    return objective.prepare_targets(
        baseline=torch.zeros(1, 3),
        configured_targets=torch.tensor([[5.0, 0.0, 0.0]]),
        on_target_indices=[0],
        track_names=["selected", "off_B", "off_C"],
    )


def test_scales_align_by_exact_track_name_and_raw_reporting_is_unchanged(tmp_path: Path) -> None:
    objective = _make_objective(tmp_path)
    targets = _prepare(objective)
    predictions = torch.tensor([[3.0, 3.0, 7.0]])

    torch.testing.assert_close(objective.normalization_scales(), torch.tensor([[2.0, 1.0, 4.0]]))
    torch.testing.assert_close(objective.per_target_loss(predictions, targets), torch.tensor([[2.0, 1.0, 4.0]]))
    torch.testing.assert_close(
        objective.normalized_per_target_loss(predictions, targets),
        torch.ones(1, 3),
    )
    torch.testing.assert_close(
        objective.normalized_per_target_margin(predictions, targets),
        -torch.ones(1, 3),
    )


def test_phr_math_gradients_and_fixed_selection_loss(tmp_path: Path) -> None:
    objective = _make_objective(tmp_path)
    targets = _prepare(objective)
    predictions = torch.tensor([[3.0, 3.0, 7.0]], requires_grad=True)

    terms = objective.per_target_adaptive_terms(predictions, targets)
    selection_before = objective.per_sequence_selection_loss(predictions, targets)
    torch.testing.assert_close(terms, torch.full((1, 3), 1.5))
    torch.testing.assert_close(selection_before, torch.ones(1))

    objective(predictions, targets).backward()
    assert predictions.grad is not None
    assert predictions.grad[0, 0] < 0
    assert torch.all(predictions.grad[0, 1:] > 0)

    objective.after_optimizer_step(predictions.detach(), targets, iteration=1)
    torch.testing.assert_close(objective.adaptive_multipliers(), torch.full((1, 3), 0.6))
    torch.testing.assert_close(
        objective.per_sequence_selection_loss(predictions.detach(), targets),
        selection_before.detach(),
    )
    before = objective.adaptive_multipliers().clone()
    components = objective.component_per_sequence_losses(predictions.detach(), targets)
    diagnostics = objective.optimization_state_diagnostics(top_k=2)
    torch.testing.assert_close(objective.adaptive_multipliers(), before)
    assert components["optimizer_step_count"].item() == 1
    assert diagnostics["optimizer_step_count"] == 1
    assert len(diagnostics["top_multipliers"]) == 2


def test_state_update_is_ordered_capped_and_resettable(tmp_path: Path) -> None:
    objective = _make_objective(tmp_path, multiplier_max=0.55)
    targets = _prepare(objective)
    predictions = torch.tensor([[3.0, 3.0, 7.0]])

    objective.after_optimizer_step(predictions, targets, iteration=1)
    torch.testing.assert_close(objective.adaptive_multipliers(), torch.full((1, 3), 0.55))
    with pytest.raises(ValueError, match="expected iteration 2"):
        objective.after_optimizer_step(predictions, targets, iteration=1)

    snapshot = objective.optimization_state_snapshot()
    assert snapshot["optimizer_step_count"].item() == 1
    assert snapshot["dual_update_count"].item() == 1
    objective.reset_optimization_state()
    torch.testing.assert_close(objective.adaptive_multipliers(), torch.full((1, 3), 0.5))
    assert objective.optimization_state_snapshot()["optimizer_step_count"].item() == 0


@pytest.mark.parametrize(
    "artifact,match",
    [
        ("track_name\tnormalization_scale\na\t0\n", "positive and finite"),
        ("track_name\tnormalization_scale\na\t1\na\t2\n", "duplicate"),
    ],
)
def test_invalid_scale_artifacts_fail(tmp_path: Path, artifact: str, match: str) -> None:
    path = tmp_path / "scales.tsv"
    path.write_text(artifact)
    with pytest.raises(ValueError, match=match):
        load_normalization_scales(path)


def test_missing_or_unknown_scale_names_fail_before_optimization(tmp_path: Path) -> None:
    bounds_path, scales_path = _write_artifacts(tmp_path)
    scales_path.write_text("track_name\tnormalization_scale\nselected\t2\noff_B\t1\nunknown\t4\n")
    objective = AdaptiveAbsoluteBoundsObjective(
        normalization_scales_path=str(scales_path),
        off_target_bounds_path=str(bounds_path),
    )
    with pytest.raises(ValueError, match="must match all oracle tracks"):
        _prepare(objective)


def test_hydra_instantiates_adaptive_objective(tmp_path: Path) -> None:
    bounds_path, scales_path = _write_artifacts(tmp_path)
    config_dir = str(Path(__file__).parents[2] / "conf")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(
            config_name="config_generate",
            overrides=[
                "generation_objective@generator.ledidi_params.output_loss=adaptive_absolute_bounds",
                f"generator.ledidi_params.output_loss.normalization_scales_path={scales_path}",
                f"generator.ledidi_params.output_loss.off_target_bounds_path={bounds_path}",
            ],
        )

    objective = instantiate(cfg.generator.ledidi_params.output_loss)
    assert isinstance(objective, AdaptiveAbsoluteBoundsObjective)


class _DifferentiableOracle(torch.nn.Module):
    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        signal = sequence[:, 0].mean(dim=-1, keepdim=True)
        return torch.cat((signal, signal, signal), dim=-1)


def test_optimizer_calls_adaptive_hooks_once_and_captures_state(tmp_path: Path) -> None:
    objective = _make_objective(tmp_path)
    targets = _prepare(objective)
    designer = LedidiWithCallback(
        _DifferentiableOracle(),
        shape=(4, 8),
        output_loss=objective,
        trajectory_interval=1,
        return_history=True,
        max_iter=2,
        early_stopping_iter=10,
        batch_size=3,
        verbose=False,
    )
    sequence = torch.zeros(1, 4, 8)
    sequence[:, 0, :] = 1.0

    _, history = designer.fit_transform(sequence, targets)

    assert len(history["selection_loss"]) == 2
    assert len(history["selection_total_loss"]) == 2
    assert objective.optimization_state_snapshot()["optimizer_step_count"].item() == 2
    assert objective.optimization_state_snapshot()["dual_update_count"].item() == 2
    assert [entry["objective_state"]["optimizer_step_count"].item() for entry in history["trajectory"]] == [1, 2]
    assert history["trajectory"][0]["objective_state"]["adaptive_multipliers"].shape == (3,)


def test_existing_objective_history_schema_is_unchanged() -> None:
    designer = LedidiWithCallback(
        _DifferentiableOracle(),
        shape=(4, 8),
        trajectory_interval=1,
        return_history=True,
        max_iter=1,
        early_stopping_iter=10,
        batch_size=2,
        verbose=False,
    )
    sequence = torch.zeros(1, 4, 8)
    sequence[:, 0, :] = 1.0

    _, history = designer.fit_transform(sequence, torch.zeros(1, 3))

    assert "selection_loss" not in history
    assert "selection_total_loss" not in history
    assert "selection_loss" not in history["trajectory"][0]
    assert "objective_state" not in history["trajectory"][0]


def test_adaptive_trajectory_persists_selection_and_multiplier_state(tmp_path: Path) -> None:
    objective = _make_objective(tmp_path)
    targets = _prepare(objective)
    designer = LedidiWithCallback(
        _DifferentiableOracle(),
        shape=(4, 8),
        output_loss=objective,
        trajectory_interval=1,
        return_history=True,
        max_iter=2,
        early_stopping_iter=10,
        batch_size=2,
        verbose=False,
    )
    sequence = torch.zeros(1, 4, 8)
    sequence[:, 0, :] = 1.0
    _, history = designer.fit_transform(sequence, targets)
    generator = LedidiGenerator.__new__(LedidiGenerator)
    generator.output_path = tmp_path

    trajectory_path = generator._save_optimization_trajectories(history)[0]

    with np.load(trajectory_path) as trajectory:
        assert trajectory["selection_loss"].shape == (2,)
        assert trajectory["sampled_selection_total_loss"].shape == (2, 2)
        assert trajectory["objective_state__adaptive_multipliers"].shape == (2, 3)
        np.testing.assert_array_equal(
            trajectory["objective_state__optimizer_step_count"],
            np.array([1, 2]),
        )


def test_wandb_history_includes_optional_adaptive_metrics() -> None:
    generator = LedidiGenerator.__new__(LedidiGenerator)
    history = {
        "input_loss": [0.0],
        "output_loss": [1.0],
        "total_loss": [1.0],
        "selection_loss": [0.5],
        "selection_total_loss": [0.5],
        "component_losses": {"max_multiplier": [0.7]},
    }
    with patch("wandb.run") as run, patch("wandb.log") as log:
        run.__bool__ = lambda self: True
        generator._log_optimization_history(history)

    logged = log.call_args.args[0]
    assert logged["ledidi/selection_loss"] == 0.5
    assert logged["ledidi/selection_total_loss"] == 0.5
    assert logged["ledidi/component/max_multiplier"] == 0.7
