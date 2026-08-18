"""Tests for fixed-scale LeDidi output/edit loss composition."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from regrex.generating.generator import FixedScaleLossBalance, LedidiGenerator, LedidiWithCallback


def _balance(edit_units: str = "count", **overrides: object) -> dict[str, object]:
    config: dict[str, object] = {
        "mode": "fixed_scales",
        "output_scale": 2.0,
        "edit_scale": 0.1,
        "output_weight": 0.5,
        "edit_weight": 0.5,
        "edit_units": edit_units,
    }
    config.update(overrides)
    return config


class _ChannelOneOracle(torch.nn.Module):
    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        """Return channel-one occupancy for channels-first input ``(B, 4, L)``."""
        return sequences[:, 1, :].sum(dim=1, keepdim=True)


def test_omitted_balance_preserves_legacy_equation_exactly() -> None:
    designer = LedidiWithCallback(_ChannelOneOracle(), shape=(4, 4), l=0.3)
    output_loss = torch.tensor(0.007)
    edit_loss = torch.tensor(0.003)

    losses = designer._compose_losses(output_loss, edit_loss)

    assert torch.equal(losses["final_total_loss"], output_loss + designer.l * edit_loss)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("output_scale", 0.0),
        ("edit_scale", -1.0),
        ("output_scale", float("inf")),
        ("edit_scale", float("nan")),
        ("output_weight", 0.0),
        ("edit_weight", -0.5),
        ("output_weight", float("inf")),
    ],
)
def test_balance_rejects_nonpositive_or_nonfinite_values(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        FixedScaleLossBalance.from_config(_balance(**{field: value}), "count")


def test_balance_rejects_incomplete_configuration() -> None:
    config = _balance()
    del config["edit_scale"]

    with pytest.raises(ValueError, match="missing fields.*edit_scale"):
        FixedScaleLossBalance.from_config(config, "count")


def test_balance_rejects_nonzero_legacy_weight() -> None:
    with pytest.raises(ValueError, match="l must be 0"):
        LedidiWithCallback(
            _ChannelOneOracle(),
            shape=(4, 4),
            l=1.0,
            loss_balance=_balance(),
        )


@pytest.mark.parametrize(
    ("edit_mode", "edit_units"),
    [
        ("count", "count"),
        ("fraction", "fraction"),
        ("budget_fraction", "budget_fraction_excess"),
    ],
)
def test_edit_scale_units_must_match_edit_penalty_mode(edit_mode: str, edit_units: str) -> None:
    balance = FixedScaleLossBalance.from_config(_balance(edit_units=edit_units), edit_mode)
    assert balance is not None
    assert balance.edit_units == edit_units

    wrong_units = "fraction" if edit_mode == "count" else "count"
    with pytest.raises(ValueError, match="edit_units"):
        FixedScaleLossBalance.from_config(_balance(edit_units=wrong_units), edit_mode)


@pytest.mark.parametrize(
    ("edit_mode", "edit_units", "edit_budget", "expected_raw_edit"),
    [
        ("count", "count", None, 2.0),
        ("fraction", "fraction", None, 0.2),
        ("budget_fraction", "budget_fraction_excess", 0.1, 0.1),
    ],
)
def test_edit_modes_keep_distinct_raw_units(
    edit_mode: str,
    edit_units: str,
    edit_budget: float | None,
    expected_raw_edit: float,
) -> None:
    designer = LedidiWithCallback(
        _ChannelOneOracle(),
        shape=(4, 10),
        l=0.0,
        edit_penalty_mode=edit_mode,
        edit_budget_fraction=edit_budget,
        loss_balance=_balance(edit_units=edit_units),
    )

    raw_edit = designer._edit_penalty(torch.tensor(2.0), design_length=10)

    torch.testing.assert_close(raw_edit, torch.tensor(expected_raw_edit))


def test_composite_equation_reports_fields_and_preserves_both_gradients() -> None:
    balance = FixedScaleLossBalance.from_config(_balance(), "count")
    assert balance is not None
    output_loss = torch.tensor(4.0, requires_grad=True)
    edit_loss = torch.tensor(0.2, requires_grad=True)

    losses = balance.compose(output_loss, edit_loss)

    assert set(losses) == {
        "raw_output_loss",
        "raw_edit_loss",
        "output_scale",
        "edit_scale",
        "normalized_output_loss",
        "normalized_edit_loss",
        "weighted_output_contribution",
        "weighted_edit_contribution",
        "final_total_loss",
    }
    torch.testing.assert_close(losses["normalized_output_loss"], torch.tensor(2.0))
    torch.testing.assert_close(losses["normalized_edit_loss"], torch.tensor(2.0))
    torch.testing.assert_close(losses["final_total_loss"], torch.tensor(2.0))

    losses["final_total_loss"].backward()
    torch.testing.assert_close(output_loss.grad, torch.tensor(0.25))
    torch.testing.assert_close(edit_loss.grad, torch.tensor(5.0))


def test_declared_scales_make_rescaled_outputs_equivalent() -> None:
    small = FixedScaleLossBalance.from_config(_balance(output_scale=0.001), "count")
    large = FixedScaleLossBalance.from_config(_balance(output_scale=1.0), "count")
    assert small is not None and large is not None

    small_losses = small.compose(torch.tensor(0.001), torch.tensor(0.1))
    large_losses = large.compose(torch.tensor(1.0), torch.tensor(0.1))

    torch.testing.assert_close(
        small_losses["weighted_output_contribution"],
        large_losses["weighted_output_contribution"],
    )
    torch.testing.assert_close(small_losses["final_total_loss"], large_losses["final_total_loss"])


def test_fraction_units_have_identical_semantics_across_sequence_lengths() -> None:
    balance = FixedScaleLossBalance.from_config(_balance(edit_units="fraction", edit_scale=0.05), "fraction")
    assert balance is not None

    short_fraction = torch.tensor(1.0 / 10)
    long_fraction = torch.tensor(10.0 / 100)
    short = balance.compose(torch.tensor(2.0), short_fraction)
    long = balance.compose(torch.tensor(2.0), long_fraction)

    torch.testing.assert_close(short["weighted_edit_contribution"], long["weighted_edit_contribution"])
    torch.testing.assert_close(short["final_total_loss"], long["final_total_loss"])


def test_checkpoint_and_trajectory_selection_use_fixed_composite() -> None:
    designer = LedidiWithCallback(
        _ChannelOneOracle(),
        shape=(4, 4),
        l=0.0,
        loss_balance=_balance(output_scale=1.0, edit_scale=1.0, output_weight=0.5, edit_weight=0.25),
        batch_size=1,
        max_iter=1,
        early_stopping_iter=2,
        trajectory_interval=1,
        return_history=True,
        verbose=False,
    )
    original = torch.zeros(1, 4, 4)
    original[:, 0, :] = 1.0
    one_edit = original.clone()
    one_edit[:, 0, 0] = 0.0
    one_edit[:, 1, 0] = 1.0

    def sampled_sequence(_sequence: torch.Tensor) -> torch.Tensor:
        return one_edit + 0.0 * designer.weights.sum()

    designer.forward = sampled_sequence  # type: ignore[method-assign]
    selected, history = designer.fit_transform(original, torch.tensor([[1.0]]))

    torch.testing.assert_close(selected, one_edit)
    torch.testing.assert_close(torch.tensor(history["final_total_loss"]), torch.tensor([0.25]))
    trajectory = history["trajectory"][0]
    assert trajectory["best_sample_index"] == 0
    assert trajectory["final_total_loss"] == pytest.approx(0.25)
    assert trajectory["total_loss"] == pytest.approx(0.25)


def test_candidate_ranking_uses_fixed_composite_and_reports_diagnostics() -> None:
    generator = LedidiGenerator(
        models=[],
        sequence_provider=None,
        target_configs=[],
        ledidi_params={
            "l": 0.0,
            "edit_penalty_mode": "fraction",
            "loss_balance": _balance(edit_units="fraction", output_scale=0.01, edit_scale=0.25),
        },
    )
    original = torch.zeros(1, 4, 4)
    original[:, 0, :] = 1.0
    candidates = original.expand(2, -1, -1).clone()
    candidates[0, 0, 0] = 0.0
    candidates[0, 1, 0] = 1.0
    predictions = torch.tensor([[0.1], [0.0]])

    _, _, scores = generator._rank_candidates(
        original,
        candidates,
        predictions,
        torch.zeros(1, 1),
        torch.nn.MSELoss(),
    )

    assert scores is not None
    torch.testing.assert_close(scores["final_total_loss"], scores["total_score"])
    torch.testing.assert_close(
        scores["final_total_loss"],
        scores["weighted_output_contribution"] + scores["weighted_edit_contribution"],
    )
    assert scores["original_index"].tolist() == [1, 0]


def test_candidate_report_adds_fixed_balance_fields(tmp_path: Path) -> None:
    generator = LedidiGenerator(
        models=[],
        sequence_provider=None,
        target_configs=[],
        ledidi_params={
            "l": 0.0,
            "edit_penalty_mode": "count",
            "loss_balance": _balance(),
        },
        output_path=str(tmp_path),
    )
    original = torch.zeros(1, 4, 4)
    original[:, 0, :] = 1.0
    _, _, scores = generator._rank_candidates(
        original,
        original.clone(),
        torch.tensor([[0.1]]),
        torch.zeros(1, 1),
        torch.nn.MSELoss(),
    )

    report = generator._save_candidate_scores({"candidate_scores": scores})

    assert report is not None
    header = report.read_text().splitlines()[0].split("\t")
    assert "output_loss" in header
    assert "total_score" in header
    assert "raw_output_loss" in header
    assert "normalized_edit_loss" in header
    assert "weighted_output_contribution" in header
    assert "final_total_loss" in header


def test_wandb_history_adds_fixed_balance_fields() -> None:
    generator = LedidiGenerator(models=[], sequence_provider=None, target_configs=[])
    history = {
        "input_loss": [0.1],
        "output_loss": [0.2],
        "total_loss": [0.3],
        "raw_output_loss": [0.2],
        "raw_edit_loss": [0.1],
        "output_scale": [0.4],
        "edit_scale": [0.2],
        "normalized_output_loss": [0.5],
        "normalized_edit_loss": [0.5],
        "weighted_output_contribution": [0.25],
        "weighted_edit_contribution": [0.25],
        "final_total_loss": [0.5],
    }

    with patch("regrex.generating.generator.wandb") as mock_wandb:
        mock_wandb.run = object()
        generator._log_optimization_history(history)

    logged = mock_wandb.log.call_args.args[0]
    assert logged["ledidi/output_loss"] == 0.2
    assert logged["ledidi__raw_output_loss"] == 0.2
    assert logged["ledidi__normalized_edit_loss"] == 0.5
    assert logged["ledidi__final_total_loss"] == 0.5


def test_hydra_composes_and_serializes_readable_loss_balance() -> None:
    config_dir = str(Path(__file__).parents[2] / "conf")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(
            config_name="config_generate",
            overrides=["loss_balance@generator.ledidi_params.loss_balance=fixed_scales"],
        )

    balance = config.generator.ledidi_params.loss_balance
    assert balance.mode == "fixed_scales"
    assert balance.edit_units == "count"
    serialized = OmegaConf.to_yaml(balance)
    assert "output_scale: 1.0" in serialized
    assert "output_weight: 0.5" in serialized
