"""Integration tests for normalized Ledidi loss composition."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from regrex.data.inputs.sequences import RandomSequenceProvider, YamlSequenceProvider
from regrex.generating._ledidi import LedidiWithCallback
from regrex.generating.generator import SequenceGenerator, _PreparedObjectiveLoss
from regrex.generating.loss_composition import NormalizedLossComposition
from regrex.generating.objectives import MeanOnStrength, WeightedCompositeObjective
from tests.generating.test_generator import MockEnformer


class _ChannelOneOracle(torch.nn.Module):
    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        """Return channel-one occupancy for channels-first input ``(B, 4, L)``."""
        return sequences[:, 1, :].sum(dim=1, keepdim=True)


def _prepared_strength_loss() -> _PreparedObjectiveLoss:
    objective = WeightedCompositeObjective([MeanOnStrength()])
    return _PreparedObjectiveLoss(objective, torch.zeros(1, 1), [0])


def test_canonical_composition_preserves_ledidi_equation() -> None:
    designer = LedidiWithCallback(_ChannelOneOracle(), shape=(4, 4), l=0.3)
    output_loss = torch.tensor(0.007)
    input_loss = torch.tensor(0.003)

    losses = designer._compose_losses(output_loss, input_loss, torch.tensor(0.1))

    torch.testing.assert_close(losses["total_loss"], output_loss + designer.l * input_loss)


def test_canonical_trajectory_skips_normalized_edit_proxy() -> None:
    designer = LedidiWithCallback(
        _ChannelOneOracle(),
        shape=(4, 4),
        trajectory_interval=1,
        return_history=True,
        max_iter=1,
        early_stopping_iter=2,
        verbose=False,
    )
    original = torch.zeros(1, 4, 4)
    original[:, 0, :] = 1.0

    with patch.object(designer, "_per_sequence_edit_count", side_effect=AssertionError("unexpected edit proxy")):
        _, history = designer.fit_transform(original, torch.zeros(1, 1))

    assert len(history["trajectory"]) == 1


def test_canonical_history_schema_is_unchanged() -> None:
    designer = LedidiWithCallback(
        _ChannelOneOracle(),
        shape=(4, 4),
        return_history=True,
        max_iter=1,
        early_stopping_iter=2,
        verbose=False,
    )
    original = torch.zeros(1, 4, 4)
    original[:, 0, :] = 1.0

    _, history = designer.fit_transform(original, torch.zeros(1, 1))

    assert set(history) == {
        "mean_edits",
        "input_loss",
        "output_loss",
        "total_loss",
        "component_losses",
        "trajectory",
        "batch_size",
    }


@pytest.mark.parametrize(
    ("objective", "legacy_weight", "message"),
    [
        (None, 0.0, "requires generation_objective"),
        (WeightedCompositeObjective([MeanOnStrength()]), 0.1, "l must be 0"),
    ],
)
def test_generator_rejects_incomplete_normalized_mode(
    objective: WeightedCompositeObjective | None,
    legacy_weight: float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        SequenceGenerator(
            models=[],
            sequence_provider=None,
            target_configs=[],
            method_params={"l": legacy_weight},
            generation_objective=objective,
            loss_balance=NormalizedLossComposition(0.5, 0.1),
        )


@pytest.mark.parametrize("legacy_weight", [None, "not-a-number"])
def test_generator_rejects_invalid_legacy_weight(legacy_weight: object) -> None:
    with pytest.raises(ValueError, match=r"^method_params\.l must be 0"):
        SequenceGenerator(
            models=[],
            sequence_provider=None,
            target_configs=[],
            method_params={"l": legacy_weight},
            generation_objective=WeightedCompositeObjective([MeanOnStrength()]),
            loss_balance=NormalizedLossComposition(0.5, 0.1),
        )


def test_direct_ledidi_rejects_invalid_legacy_weight() -> None:
    with pytest.raises(ValueError, match=r"^l must be 0"):
        LedidiWithCallback(
            _ChannelOneOracle(),
            shape=(4, 4),
            output_loss=_prepared_strength_loss(),
            l=None,
            loss_balance=NormalizedLossComposition(0.5, 0.1),
        )


def test_direct_ledidi_rejects_positional_legacy_weight() -> None:
    with pytest.raises(ValueError, match=r"^l must be 0"):
        LedidiWithCallback(
            _ChannelOneOracle(),
            (4, 4),
            None,
            torch.nn.L1Loss(),
            _prepared_strength_loss(),
            1,
            0.1,
            loss_balance=NormalizedLossComposition(0.5, 0.1),
        )


def test_direct_ledidi_requires_prepared_objective() -> None:
    with pytest.raises(ValueError, match="prepared generation_objective"):
        LedidiWithCallback(
            _ChannelOneOracle(),
            shape=(4, 4),
            output_loss=torch.nn.MSELoss(),
            l=0,
            loss_balance=NormalizedLossComposition(0.5, 0.1),
        )


def test_normalized_edit_fraction_uses_full_design_length_with_frozen_positions() -> None:
    diagnostics: list[dict[str, float]] = []

    def callback(*_args: object, loss_diagnostics: dict[str, float]) -> None:
        diagnostics.append(loss_diagnostics)

    designer = LedidiWithCallback(
        _ChannelOneOracle(),
        shape=(4, 4),
        output_loss=_prepared_strength_loss(),
        input_mask=[0, 1],
        l=0,
        loss_balance=NormalizedLossComposition(0.9, 0.25),
        trajectory_interval=1,
        return_history=True,
        callback=callback,
        batch_size=2,
        max_iter=1,
        early_stopping_iter=2,
        verbose=False,
    )
    original = torch.zeros(1, 4, 4)
    original[:, 0, :] = 1.0
    one_edit = original.clone()
    one_edit[:, 0, 2] = 0.0
    one_edit[:, 1, 2] = 1.0
    samples = torch.cat([one_edit, original], dim=0)
    designer.forward = (  # type: ignore[method-assign]
        lambda _sequence: samples + 0.0 * designer.weights[:, :, 2:].sum()
    )

    _, history = designer.fit_transform(original, torch.zeros(1, 1))

    trajectory = history["trajectory"][0]
    assert set(history).issuperset(
        {
            "edit_fraction",
            "normalized_output_loss",
            "normalized_input_loss",
            "weighted_output_contribution",
            "weighted_input_contribution",
        }
    )
    assert trajectory["best_sample_index"] == 0
    torch.testing.assert_close(trajectory["sampled_normalized_input_loss"], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(
        trajectory["sampled_total_loss"].mean(),
        torch.tensor(history["total_loss"][0]),
    )
    assert diagnostics[0]["normalized_input_loss"] == pytest.approx(0.5)
    assert diagnostics[0]["edit_fraction"] == pytest.approx(0.125)


def _mean_a_prediction(x, **_kwargs):
    return x[:, 0, :].mean(dim=1, keepdim=True) + 1


@patch("regrex.generating._ledidi.ledidi_with_callback")
def test_final_candidates_are_ranked_by_same_normalized_total(mock_ledidi, tmp_path: Path) -> None:
    model = MockEnformer(output_shape=(1, 1))
    model.predict_on_design = _mean_a_prediction

    def candidates(_oracle: torch.nn.Module, sequence: torch.Tensor, _targets: torch.Tensor, **_kwargs: object):
        all_a = torch.zeros_like(sequence)
        all_a[:, 0, :] = 1.0
        return torch.cat([all_a, sequence], dim=0)

    mock_ledidi.side_effect = candidates
    balance = NormalizedLossComposition(output_weight=0.0, edit_budget_fraction=0.1)
    generator = SequenceGenerator(
        models=[model],
        sequence_provider=RandomSequenceProvider(length=16, random_state=42),
        target_configs={"target_names": ["track_0"], "sparsity_mode": "zero", "fuzzy_match": False},
        generation_objective=WeightedCompositeObjective([MeanOnStrength()]),
        loss_balance=balance,
        method_params={"l": 0},
        output_path=str(tmp_path),
    )

    results = generator.generate()

    torch.testing.assert_close(results["designed_sequences"][0:1], results["original_sequences"])
    contributions = results["candidate_loss_contributions"]
    torch.testing.assert_close(contributions["total_loss"], contributions["normalized_input_loss"])
    assert contributions["total_loss"][0] == 0
    assert results["generation_params"]["loss_balance"] == {
        "output_weight": 0.0,
        "edit_budget_fraction": 0.1,
    }
    assert mock_ledidi.call_args.kwargs["loss_balance"] is balance


@patch("regrex.generating._ledidi.ledidi_with_callback")
def test_final_candidate_ranking_does_not_alias_ambiguous_reference_to_a(mock_ledidi, tmp_path: Path) -> None:
    def candidates(_oracle: torch.nn.Module, sequence: torch.Tensor, _targets: torch.Tensor, **_kwargs: object):
        c_at_ambiguous = sequence.clone()
        c_at_ambiguous[:, 1, 0] = 1.0
        a_at_ambiguous = sequence.clone()
        a_at_ambiguous[:, 0, 0] = 1.0
        return torch.cat([c_at_ambiguous, a_at_ambiguous], dim=0)

    mock_ledidi.side_effect = candidates
    generator = SequenceGenerator(
        models=[MockEnformer(output_shape=(1, 1))],
        sequence_provider=YamlSequenceProvider(["N" + "A" * 15]),
        target_configs={"target_names": ["track_0"], "sparsity_mode": "zero", "fuzzy_match": False},
        generation_objective=WeightedCompositeObjective([MeanOnStrength()]),
        loss_balance=NormalizedLossComposition(output_weight=0.0, edit_budget_fraction=0.1),
        method_params={"l": 0},
        output_path=str(tmp_path),
    )

    results = generator.generate()

    edit_fractions = results["candidate_loss_contributions"]["edit_fraction"]
    assert results["designed_sequences"][0, 1, 0] == 1
    torch.testing.assert_close(
        edit_fractions,
        torch.full_like(edit_fractions, 1 / 16),
    )


@patch("regrex.generating._ledidi.ledidi_with_callback")
def test_normalized_callback_uses_wandb_key_contract(mock_ledidi, tmp_path: Path) -> None:
    def run_optimizer(_oracle, sequence, _targets, callback, **_kwargs):
        callback(
            1,
            1.0,
            -0.5,
            0.0,
            1.0,
            0,
            loss_diagnostics={"normalized_input_loss": 1.0},
        )
        return sequence.detach()

    mock_ledidi.side_effect = run_optimizer
    generator = SequenceGenerator(
        models=[MockEnformer(output_shape=(1, 1))],
        sequence_provider=RandomSequenceProvider(length=16, random_state=42),
        target_configs={"target_names": ["track_0"], "sparsity_mode": "zero", "fuzzy_match": False},
        generation_objective=WeightedCompositeObjective([MeanOnStrength()]),
        loss_balance=NormalizedLossComposition(0.5, 0.1),
        method_params={"l": 0},
        output_path=str(tmp_path),
    )

    with (
        patch("regrex.generating.generator.wandb.run") as mock_run,
        patch("regrex.generating.generator.wandb.log") as mock_log,
    ):
        mock_run.configure_mock(id="test", project="test", entity="test", url=None)
        mock_run.__bool__ = lambda _self: True
        generator.generate()

    realtime = [call.args[0] for call in mock_log.call_args_list if "generation_realtime__iteration" in call.args[0]]
    assert len(realtime) == 1
    logged = realtime[0]
    assert "generation_realtime__normalized_input_loss" in logged
    assert all("/" not in key for key in logged)


def test_hydra_composes_optional_normalized_preset() -> None:
    config_dir = str(Path(__file__).parents[2] / "conf")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(
            config_name="config_generate",
            overrides=["loss_balance@generator.loss_balance=normalized"],
        )

    balance = instantiate(cfg.generator.loss_balance)
    assert isinstance(balance, NormalizedLossComposition)
    assert balance.output_weight == 0.5
    assert balance.edit_budget_fraction == 0.1
