"""Integration tests for persistent edit references and hard edit caps."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import get_class

from regrex.data.inputs.sequences import FileSequenceProvider, YamlSequenceProvider
from regrex.generating._ledidi import LedidiWithCallback
from regrex.generating.generator import SequenceGenerator, _PreparedObjectiveLoss
from regrex.generating.loss_composition import NormalizedLossComposition
from regrex.generating.objectives import MeanOnStrength, WeightedCompositeObjective
from regrex.utils.sequence_encoding import ONEHOT_PAD


class _ChannelOneModel(torch.nn.Module):
    target_names = ["track"]

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        """Return channel-one occupancy for channels-first input ``(B, 4, L)``."""
        return sequences[:, 1, :].sum(dim=1, keepdim=True)

    def predict_on_design(self, sequences: torch.Tensor, **_kwargs: object) -> torch.Tensor:
        """Return channel-one occupancy for channels-first input ``(B, 4, L)``."""
        return self(sequences)


def _sequence(channels: list[int]) -> torch.Tensor:
    sequence = torch.zeros(1, 4, len(channels))
    for position, channel in enumerate(channels):
        sequence[0, channel, position] = 1
    return sequence


def test_fit_uses_original_for_initial_loss_and_trajectory_edits() -> None:
    original = _sequence([0, 0, 0, 0])
    initialization = _sequence([1, 1, 0, 0])
    designer = LedidiWithCallback(
        _ChannelOneModel(),
        shape=(4, 4),
        input_loss=torch.nn.L1Loss(reduction="sum"),
        output_loss=torch.nn.MSELoss(),
        l=1,
        batch_size=1,
        max_iter=1,
        early_stopping_iter=2,
        trajectory_interval=1,
        return_history=True,
        verbose=False,
    )
    designer.forward = lambda sequence: sequence + 0.0 * designer.weights.sum()  # type: ignore[method-assign,union-attr]

    _, history = designer.fit_transform(
        initialization,
        torch.tensor([[2.0]]),
        edit_reference=original,
    )

    assert history["initial_input_loss"] == 2.0
    assert history["initial_total_loss"] == 2.0
    assert history["input_loss"] == [2.0]
    assert history["mean_edits"] == [2.0]
    assert history["trajectory"][0]["edit_count"] == 2
    assert history["trajectory"][0]["sampled_edit_count"].tolist() == [2]


def test_canonical_l1_counts_n_to_base_and_excludes_padding() -> None:
    reference = torch.zeros(1, 4, 3)
    reference[0, 0, 0] = 1.0
    reference[0, :, 2] = torch.tensor(ONEHOT_PAD)
    initialization = reference.clone()
    initialization[0, 0, 1] = 1.0
    candidate = _sequence([0, 0, 0])
    designer = LedidiWithCallback(
        _ChannelOneModel(),
        shape=(4, 3),
        input_loss=torch.nn.L1Loss(reduction="sum"),
        output_loss=torch.nn.MSELoss(),
        l=1,
        batch_size=1,
        max_iter=1,
        early_stopping_iter=2,
        trajectory_interval=1,
        return_history=True,
        verbose=False,
    )
    designer.forward = lambda _sequence: candidate + 0.0 * designer.weights.sum()  # type: ignore[method-assign,union-attr]

    _, history = designer.fit_transform(initialization, torch.zeros(1, 1), edit_reference=reference)

    assert history["initial_input_loss"] == 1.0
    assert history["input_loss"] == [1.0]
    assert history["mean_edits"] == [1.0]
    torch.testing.assert_close(history["trajectory"][0]["sampled_input_loss"], torch.tensor([1.0]))


@pytest.mark.parametrize(
    ("loss_balance", "expected_total_loss"),
    [
        (None, 1.0),
        (NormalizedLossComposition(output_weight=0.0, edit_budget_fraction=0.5), 2 / 3),
    ],
    ids=["canonical", "normalized"],
)
def test_edit_losses_count_concrete_base_to_n(
    loss_balance: NormalizedLossComposition | None,
    expected_total_loss: float,
) -> None:
    reference = _sequence([0, 0, 0])
    initialization = reference.clone()
    initialization[:, :, 1] = 0.0
    output_loss = (
        torch.nn.MSELoss()
        if loss_balance is None
        else _PreparedObjectiveLoss(
            WeightedCompositeObjective([MeanOnStrength()]),
            torch.zeros(1, 1),
            [0],
        )
    )
    designer = LedidiWithCallback(
        _ChannelOneModel(),
        shape=(4, 3),
        input_loss=torch.nn.L1Loss(reduction="sum"),
        output_loss=output_loss,
        l=1 if loss_balance is None else 0,
        loss_balance=loss_balance,
        batch_size=1,
        max_iter=1,
        early_stopping_iter=2,
        trajectory_interval=1,
        return_history=True,
        verbose=False,
    )
    designer.forward = lambda _sequence: initialization + 0.0 * designer.weights.sum()  # type: ignore[method-assign,union-attr]

    _, history = designer.fit_transform(initialization, torch.zeros(1, 1), edit_reference=reference)
    assert history["initial_input_loss"] == 1.0
    assert history["initial_total_loss"] == pytest.approx(expected_total_loss)
    assert history["input_loss"] == [1.0]
    torch.testing.assert_close(history["trajectory"][0]["sampled_input_loss"], torch.tensor([1.0]))


def test_canonical_l1_base_substitution_is_unchanged_without_edit_reference() -> None:
    original = _sequence([0, 0])
    candidate = _sequence([1, 0])
    designer = LedidiWithCallback(
        _ChannelOneModel(),
        shape=(4, 2),
        input_loss=torch.nn.L1Loss(reduction="sum"),
        output_loss=torch.nn.MSELoss(),
        l=1,
        batch_size=1,
        max_iter=1,
        early_stopping_iter=2,
        trajectory_interval=1,
        return_history=True,
        verbose=False,
    )
    designer.forward = lambda _sequence: candidate + 0.0 * designer.weights.sum()  # type: ignore[method-assign,union-attr]

    _, history = designer.fit_transform(original, torch.zeros(1, 1))

    assert history["input_loss"] == [1.0]
    torch.testing.assert_close(history["trajectory"][0]["sampled_input_loss"], torch.tensor([1.0]))


def test_normalized_edit_proxy_counts_n_and_excludes_padding() -> None:
    reference = torch.zeros(1, 4, 3)
    reference[0, 0, 0] = 1.0
    reference[0, :, 2] = torch.tensor(ONEHOT_PAD)
    initialization = reference.clone()
    initialization[0, 0, 1] = 1.0
    candidate = _sequence([0, 0, 0])
    objective = WeightedCompositeObjective([MeanOnStrength()])
    objective.prepare(torch.zeros(1, 1), [0])
    designer = LedidiWithCallback(
        _ChannelOneModel(),
        shape=(4, 3),
        output_loss=_PreparedObjectiveLoss(objective, torch.zeros(1, 1), [0]),
        l=0,
        loss_balance=NormalizedLossComposition(output_weight=0.0, edit_budget_fraction=0.5),
        batch_size=1,
        max_iter=1,
        early_stopping_iter=2,
        trajectory_interval=1,
        return_history=True,
        verbose=False,
    )
    designer.forward = lambda _sequence: candidate + 0.0 * designer.weights.sum()  # type: ignore[method-assign,union-attr]

    _, history = designer.fit_transform(initialization, torch.zeros(1, 1), edit_reference=reference)

    assert history["initial_input_loss"] == 1.0
    assert history["initial_edit_fraction"] == pytest.approx(1 / 3)
    assert history["input_loss"] == [1.0]
    assert history["mean_edits"] == [1.0]
    trajectory = history["trajectory"][0]
    assert trajectory["edit_count"] == 1
    assert trajectory["sampled_edit_count"].tolist() == [1]
    torch.testing.assert_close(trajectory["sampled_input_loss"], torch.tensor([1.0]))
    torch.testing.assert_close(trajectory["sampled_edit_fraction"], torch.tensor([1 / 3]))


def test_normalized_initial_total_uses_cumulative_fraction() -> None:
    original = _sequence([0, 0, 0, 0])
    initialization = _sequence([1, 1, 0, 0])
    objective = WeightedCompositeObjective([MeanOnStrength()])
    objective.prepare(torch.tensor([[2.0]]), [0])
    designer = LedidiWithCallback(
        _ChannelOneModel(),
        shape=(4, 4),
        output_loss=_PreparedObjectiveLoss(objective, torch.tensor([[2.0]]), [0]),
        l=0,
        loss_balance=NormalizedLossComposition(output_weight=0.5, edit_budget_fraction=0.5),
        batch_size=1,
        max_iter=1,
        early_stopping_iter=2,
        return_history=True,
        verbose=False,
    )
    designer.forward = lambda sequence: sequence + 0.0 * designer.weights.sum()  # type: ignore[method-assign,union-attr]

    _, history = designer.fit_transform(initialization, torch.zeros(1, 1), edit_reference=original)

    assert history["initial_edit_fraction"] == 0.5
    assert history["initial_total_loss"] == 0.5


@patch("regrex.generating._ledidi.ledidi_with_callback")
def test_generator_reports_a_to_b_to_c_and_prepares_from_b(mock_ledidi, tmp_path: Path) -> None:
    original = YamlSequenceProvider(["AAAA"])
    initialization = YamlSequenceProvider(["CCAA"])
    candidate = _sequence([1, 1, 2, 0])
    mock_ledidi.side_effect = lambda _oracle, sequence, _targets, **_kwargs: candidate.to(sequence.device)
    objective = WeightedCompositeObjective([MeanOnStrength()])
    generator = SequenceGenerator(
        models=[_ChannelOneModel()],
        sequence_provider=original,
        initialization_sequence_provider=initialization,
        target_configs={"tracks": [0], "signals": [3.0]},
        generation_objective=objective,
        output_path=str(tmp_path),
    )

    results = generator.generate()

    torch.testing.assert_close(mock_ledidi.call_args.args[1].cpu(), initialization.get_sequences(1))
    torch.testing.assert_close(mock_ledidi.call_args.kwargs["edit_reference"].cpu(), original.get_sequences(1))
    torch.testing.assert_close(results["initialization_sequences"].cpu(), initialization.get_sequences(1))
    torch.testing.assert_close(results["original_predictions"].cpu(), torch.tensor([[0.0]]))
    torch.testing.assert_close(results["initialization_predictions"].cpu(), torch.tensor([[2.0]]))
    torch.testing.assert_close(objective.components[0].baseline.cpu(), torch.tensor([[2.0]]))
    assert results["cumulative_edit_counts"].tolist() == [3]
    assert results["stage_edit_counts"].tolist() == [1]
    torch.testing.assert_close(results["cumulative_edit_fractions"], torch.tensor([0.75]))
    torch.testing.assert_close(results["stage_edit_fractions"], torch.tensor([0.25]))
    assert results["hard_edit_budget"] is None


@patch("regrex.generating._ledidi.ledidi_with_callback")
def test_generator_hard_cap_filters_in_stable_order(mock_ledidi, tmp_path: Path) -> None:
    original = _sequence([0] * 10)
    one_edit = original.clone()
    one_edit[:, 0, 0] = 0
    one_edit[:, 1, 0] = 1
    two_edits = one_edit.clone()
    two_edits[:, 0, 1] = 0
    two_edits[:, 1, 1] = 1
    candidates = torch.cat([one_edit, two_edits, original])
    mock_ledidi.side_effect = lambda _oracle, sequence, _targets, **_kwargs: candidates.to(sequence.device)
    generator = SequenceGenerator(
        models=[_ChannelOneModel()],
        sequence_provider=YamlSequenceProvider(["A" * 10]),
        target_configs={"tracks": [0], "signals": [1.0]},
        hard_edit_budget_fraction=0.1,
        output_path=str(tmp_path),
    )

    results = generator.generate()

    torch.testing.assert_close(results["designed_sequences"].cpu(), torch.cat([one_edit, original]))
    assert results["cumulative_edit_counts"].tolist() == [1, 0]
    assert results["hard_edit_budget"]["allowance"] == 1
    assert results["hard_edit_budget"]["candidate_counts"].tolist() == [1, 0]
    assert results["hard_edit_budget"]["feasible"].tolist() == [True, True]
    assert results["hard_edit_budget"]["retained_indices"].tolist() == [0, 2]


@patch("regrex.generating._ledidi.ledidi_with_callback")
def test_hard_budget_metadata_follows_objective_ranked_candidates(mock_ledidi, tmp_path: Path) -> None:
    original = _sequence([0] * 10)
    one_edit = original.clone()
    one_edit[:, 0, 0] = 0
    one_edit[:, 1, 0] = 1
    two_edits = one_edit.clone()
    two_edits[:, 0, 1] = 0
    two_edits[:, 1, 1] = 1
    candidates = torch.cat([original, one_edit, two_edits])
    mock_ledidi.side_effect = lambda _oracle, sequence, _targets, **_kwargs: candidates.to(sequence.device)
    generator = SequenceGenerator(
        models=[_ChannelOneModel()],
        sequence_provider=YamlSequenceProvider(["A" * 10]),
        target_configs={"tracks": [0], "signals": [1.0]},
        generation_objective=WeightedCompositeObjective([MeanOnStrength()]),
        hard_edit_budget_fraction=0.1,
        output_path=str(tmp_path),
    )

    results = generator.generate()

    torch.testing.assert_close(results["designed_sequences"].cpu(), torch.cat([one_edit, original]))
    budget = results["hard_edit_budget"]
    assert budget["candidate_counts"].tolist() == [1, 0]
    assert budget["feasible"].tolist() == [True, True]
    assert budget["retained_indices"].tolist() == [1, 0]
    assert results["cumulative_edit_counts"].tolist() == budget["candidate_counts"].tolist()


@patch("regrex.generating._ledidi.ledidi_with_callback")
def test_generator_hard_cap_reports_no_feasible_candidate(mock_ledidi, tmp_path: Path) -> None:
    candidate = _sequence([1] + [0] * 9)
    mock_ledidi.side_effect = lambda _oracle, sequence, _targets, **_kwargs: candidate.to(sequence.device)
    generator = SequenceGenerator(
        models=[_ChannelOneModel()],
        sequence_provider=YamlSequenceProvider(["A" * 10]),
        target_configs={"tracks": [0], "signals": [1.0]},
        hard_edit_budget_fraction=0.05,
        output_path=str(tmp_path),
    )

    with pytest.raises(ValueError, match="allowance=0; best observed edit count=1"):
        generator.generate()


def test_initialization_provider_conflicts_with_raw_weights() -> None:
    with pytest.raises(ValueError, match="cannot both be configured"):
        SequenceGenerator(
            models=[],
            sequence_provider=YamlSequenceProvider(["AAAA"]),
            initialization_sequence_provider=YamlSequenceProvider(["CCAA"]),
            target_configs=[],
            method_params={"initial_weights": torch.zeros(1, 4, 4)},
        )


# A stage-1 run names its candidates for how they are ordered: "rank" only when a
# generation objective scored them, "sample" otherwise. Stage 2 consumes either.
@pytest.mark.parametrize("stage_one_file", ["designed_sequence_rank1.txt", "designed_sequence_sample1.txt"])
def test_hydra_reuses_generation_fasta_provider_for_initialization(stage_one_file: str) -> None:
    config_dir = str(Path(__file__).parents[2] / "conf")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(
            config_name="config_generate",
            overrides=[
                "data@generator.initialization_sequence_provider=generate/fasta",
                f"generator.initialization_sequence_provider.file_path=/runs/stage1/{stage_one_file}",
                "generator.initialization_sequence_provider.file_format=txt",
            ],
        )

    provider = cfg.generator.initialization_sequence_provider
    assert get_class(provider._target_) is FileSequenceProvider
    assert provider.file_format == "txt"
    assert provider.file_path.endswith(stage_one_file)


def test_canonical_fit_keeps_history_schema_and_zero_initial_edits() -> None:
    sequence = _sequence([0, 0, 0, 0])
    designer = LedidiWithCallback(
        _ChannelOneModel(),
        shape=(4, 4),
        max_iter=1,
        return_history=True,
        verbose=False,
    )

    _, history = designer.fit_transform(sequence, torch.zeros(1, 1))

    assert "initial_total_loss" not in history
    assert history["mean_edits"] == [0.0]
