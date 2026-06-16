"""Tests for validated enhancer evaluation mode."""

from __future__ import annotations

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from enhancerdesigner.evaluation.manifest import load_validated_enhancer_entry
from enhancerdesigner.evaluation.metrics_registry import (
    validated_enhancer_specificity_ratio,
    validated_enhancer_target_rank,
    validated_enhancer_top1_accuracy,
    validated_enhancer_top1_top2_gap,
    validated_enhancer_topk_accuracy,
)
from enhancerdesigner.evaluation.validated_enhancers import run_validated_enhancer_eval
from enhancerdesigner.models.base import BaseModel


class _PresetScoreModel(BaseModel):
    def __init__(
        self, scores: torch.Tensor, target_names: list[str], input_length: int = 8, output_bins: int = 2
    ) -> None:
        super().__init__()
        self._scores = scores.float()
        self._target_names = target_names
        self._input_length = input_length
        self._output_bins = output_bins
        self._cursor = 0
        self._dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor:  # pragma: no cover - only forward_onehot is used in this eval mode
        batch_size = x.shape[0]
        return torch.zeros(batch_size, self._output_bins, len(self._target_names))

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        batch_size = x.shape[0]
        batch_scores = self._scores[self._cursor : self._cursor + batch_size]
        self._cursor += batch_size
        return batch_scores.unsqueeze(1).repeat(1, self._output_bins, 1)

    @property
    def target_names(self) -> list[str]:
        return self._target_names

    @property
    def input_length(self) -> int:
        return self._input_length

    @property
    def bin_size(self) -> int:
        return 1

    @property
    def output_bins(self) -> int:
        return self._output_bins


def _write_table(tmp_path, rows: list[dict]) -> str:
    path = tmp_path / "validated.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _build_entry(
    table_path: str,
    mapping: dict[str, str | list[str] | None],
    metrics: list[str] | None = None,
) -> dict:
    return {
        "entry_type": "validated_enhancer_eval",
        "model": "dummy",
        "enhancer_table": table_path,
        "sequence_column": "enhancer_sequence",
        "enhancer_id_column": "Enhancer ID",
        "target_column": "Primary TCP",
        "target_to_track": mapping,
        "batch_size": 2,
        "topk": 2,
        "metrics": metrics
        or [
            "validated_enhancer_top1_accuracy",
            "validated_enhancer_topk_accuracy",
            "validated_enhancer_target_rank",
            "validated_enhancer_specificity_ratio",
        ],
    }


class TestValidatedEnhancerEval:
    def test_synthetic_top1_accuracy(self, tmp_path) -> None:
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "enhancer_sequence": "AAAAAAAA", "Primary TCP": "L0"},
                {"Enhancer ID": "e2", "enhancer_sequence": "CCCCCCCC", "Primary TCP": "L1"},
                {"Enhancer ID": "e3", "enhancer_sequence": "GGGGGGGG", "Primary TCP": "L2"},
                {"Enhancer ID": "e4", "enhancer_sequence": "TTTTTTTT", "Primary TCP": "L2"},
                {"Enhancer ID": "e5", "enhancer_sequence": "ACGTACGT", "Primary TCP": "L1"},
            ],
        )
        scores = torch.tensor(
            [
                [0.9, 0.1, 0.0],
                [0.2, 0.8, 0.1],
                [0.1, 0.3, 0.7],
                [0.6, 0.2, 0.1],
                [0.2, 0.6, 0.4],
            ]
        )
        model = _PresetScoreModel(scores=scores, target_names=["track0", "track1", "track2"])
        entry = load_validated_enhancer_entry(
            _build_entry(table_path, {"L0": "track0", "L1": "track1", "L2": "track2"}),
            model=model,
        )
        result = run_validated_enhancer_eval(
            entry=entry, model=model, cfg=OmegaConf.create({"output_dir": str(tmp_path)})
        )

        top1 = result.summary_table[result.summary_table["metric"] == "validated_enhancer_top1_accuracy"]["value"].iloc[
            0
        ]
        assert top1 == pytest.approx(0.8)
        assert len(result.per_row_table) == 5

        plots_dir = tmp_path / "plots"
        expected = {
            "per_celltype_top1_accuracy.png",
            "per_celltype_gap.png",
            "per_celltype_normalized_rank.png",
            "confusion_target_vs_predicted.png",
            "gap_vs_correctness.png",
        }
        assert {p.name for p in plots_dir.iterdir()} == expected

    def test_manifest_validation_missing_and_extra_keys(self, tmp_path) -> None:
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "enhancer_sequence": "AAAA", "Primary TCP": "A"},
                {"Enhancer ID": "e2", "enhancer_sequence": "CCCC", "Primary TCP": "B"},
            ],
        )
        model = _PresetScoreModel(scores=torch.ones((2, 2)), target_names=["track_a", "track_b"])

        with pytest.raises(ValueError, match="missing keys.*B"):
            load_validated_enhancer_entry(_build_entry(table_path, {"A": "track_a"}), model=model)

        with pytest.raises(ValueError, match="extra keys.*C"):
            load_validated_enhancer_entry(
                _build_entry(table_path, {"A": "track_a", "B": "track_b", "C": "track_a"}), model=model
            )

    def test_manifest_validation_unknown_track_name(self, tmp_path) -> None:
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "enhancer_sequence": "AAAA", "Primary TCP": "A"},
                {"Enhancer ID": "e2", "enhancer_sequence": "CCCC", "Primary TCP": "B"},
            ],
        )
        model = _PresetScoreModel(scores=torch.ones((2, 2)), target_names=["track_a", "track_b"])

        with pytest.raises(ValueError, match="not in model.target_names.*not_a_track"):
            load_validated_enhancer_entry(_build_entry(table_path, {"A": "track_a", "B": "not_a_track"}), model=model)

    def test_skip_behavior_for_null_mapping_and_missing_sequence(self, tmp_path) -> None:
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "enhancer_sequence": "AAAAAA", "Primary TCP": "A"},
                {"Enhancer ID": "e2", "enhancer_sequence": None, "Primary TCP": "A"},
                {"Enhancer ID": "e3", "enhancer_sequence": "CCCCCC", "Primary TCP": "SKIP"},
                {"Enhancer ID": "e4", "enhancer_sequence": "GGGGGG", "Primary TCP": "B"},
            ],
        )
        model = _PresetScoreModel(
            scores=torch.tensor([[1.0, 0.0], [0.0, 1.0]]), target_names=["track_a", "track_b"], input_length=6
        )
        entry = load_validated_enhancer_entry(
            _build_entry(table_path, {"A": "track_a", "B": "track_b", "SKIP": None}),
            model=model,
        )
        result = run_validated_enhancer_eval(
            entry=entry, model=model, cfg=OmegaConf.create({"output_dir": str(tmp_path)})
        )

        assert len(result.per_row_table) == 2
        assert set(result.skipped_table["drop_reason"].tolist()) == {"missing_sequence", "unmapped_target"}

    def test_crop_behavior_reports_original_lengths(self, tmp_path) -> None:
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "enhancer_sequence": "AAAAAACCCC", "Primary TCP": "A"},
                {"Enhancer ID": "e2", "enhancer_sequence": "CCCCCC", "Primary TCP": "B"},
            ],
        )
        model = _PresetScoreModel(
            scores=torch.tensor([[1.0, 0.0], [0.0, 1.0]]), target_names=["track_a", "track_b"], input_length=6
        )
        entry = load_validated_enhancer_entry(_build_entry(table_path, {"A": "track_a", "B": "track_b"}), model=model)
        result = run_validated_enhancer_eval(
            entry=entry, model=model, cfg=OmegaConf.create({"output_dir": str(tmp_path)})
        )

        assert result.cropped_count == 1
        assert result.max_original_length == 10

    def test_multi_track_target_mapping(self, tmp_path) -> None:
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "enhancer_sequence": "AAAAAAAA", "Primary TCP": "Pvalb"},
                {"Enhancer ID": "e2", "enhancer_sequence": "CCCCCCCC", "Primary TCP": "Vip"},
            ],
        )
        # Pvalb maps to two tracks; row 1 argmax lands on a Pvalb track → top-1 hit.
        scores = torch.tensor(
            [
                [0.1, 0.7, 0.2, 0.6],  # Pvalb tracks at idx 1, 3 → argmax=1 → hit
                [0.8, 0.1, 0.1, 0.1],  # Vip track at idx 2 → argmax=0 → miss
            ]
        )
        model = _PresetScoreModel(scores=scores, target_names=["other", "pvalb_a", "vip", "pvalb_b"], input_length=8)
        entry = load_validated_enhancer_entry(
            _build_entry(table_path, {"Pvalb": ["pvalb_a", "pvalb_b"], "Vip": "vip"}),
            model=model,
        )
        result = run_validated_enhancer_eval(
            entry=entry, model=model, cfg=OmegaConf.create({"output_dir": str(tmp_path)})
        )

        top1 = result.summary_table[result.summary_table["metric"] == "validated_enhancer_top1_accuracy"]["value"].iloc[
            0
        ]
        assert top1 == pytest.approx(0.5)

        per_row = result.per_row_table.set_index("enhancer_id")
        assert per_row.loc["e1", "target_tracks"] == ["pvalb_a", "pvalb_b"]
        assert per_row.loc["e2", "target_tracks"] == ["vip"]
        assert per_row.loc["e1", "best_target_score"] == pytest.approx(0.7)
        # e1 best target rank: target=0.7 has 0 scores above → rank 1; normalized = 1.0.
        assert per_row.loc["e1", "target_rank_normalized"] == pytest.approx(1.0)

    def test_empty_list_treated_as_skip(self, tmp_path) -> None:
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "enhancer_sequence": "AAAAAA", "Primary TCP": "A"},
                {"Enhancer ID": "e2", "enhancer_sequence": "CCCCCC", "Primary TCP": "SKIP"},
            ],
        )
        model = _PresetScoreModel(
            scores=torch.tensor([[1.0, 0.0]]), target_names=["track_a", "track_b"], input_length=6
        )
        entry = load_validated_enhancer_entry(
            _build_entry(table_path, {"A": "track_a", "SKIP": []}),
            model=model,
        )
        result = run_validated_enhancer_eval(
            entry=entry, model=model, cfg=OmegaConf.create({"output_dir": str(tmp_path)})
        )

        assert len(result.per_row_table) == 1
        assert result.skipped_table["drop_reason"].tolist() == ["unmapped_target"]

    def test_list_mapping_validation_unknown_track(self, tmp_path) -> None:
        table_path = _write_table(
            tmp_path,
            [{"Enhancer ID": "e1", "enhancer_sequence": "AAAA", "Primary TCP": "A"}],
        )
        model = _PresetScoreModel(scores=torch.ones((1, 2)), target_names=["track_a", "track_b"])

        with pytest.raises(ValueError, match="not in model.target_names.*not_a_track"):
            load_validated_enhancer_entry(_build_entry(table_path, {"A": ["track_a", "not_a_track"]}), model=model)


class TestValidatedEnhancerMetrics:
    def test_metric_correctness(self) -> None:
        scores = torch.tensor(
            [
                [0.9, 0.1, 0.0],
                [0.2, 0.8, 0.1],
                [0.4, 0.3, 0.5],
            ]
        )
        target_idx = torch.tensor([0, 2, 1])
        target_mask = torch.nn.functional.one_hot(target_idx, num_classes=3).bool()

        top1 = validated_enhancer_top1_accuracy(scores, target_mask)
        topk = validated_enhancer_topk_accuracy(scores, target_mask, topk=2)
        rank = validated_enhancer_target_rank(scores, target_mask)
        spec = validated_enhancer_specificity_ratio(scores, target_mask)

        assert top1["validated_enhancer_top1_accuracy"] == pytest.approx(1.0 / 3.0)
        assert topk["validated_enhancer_topk_accuracy"] == pytest.approx(1.0 / 3.0)
        assert rank["validated_enhancer_target_rank_mean"] == pytest.approx(1.0 / 3.0)
        assert rank["validated_enhancer_target_rank_median"] == pytest.approx(0.0)
        expected_ratio_row_1 = 0.9 / ((0.1 + 0.0) / 2.0)
        expected_ratio_row_2 = 0.1 / ((0.2 + 0.8) / 2.0)
        expected_ratio_row_3 = 0.3 / ((0.4 + 0.5) / 2.0)
        expected_mean_ratio = (expected_ratio_row_1 + expected_ratio_row_2 + expected_ratio_row_3) / 3.0
        assert spec["validated_enhancer_specificity_ratio"] == pytest.approx(expected_mean_ratio)

    def test_metric_correctness_multi_track_target(self) -> None:
        # Row 0 has two target tracks (0 and 2); row 1 has a single target track (1).
        scores = torch.tensor(
            [
                [0.6, 0.9, 0.4],  # argmax=1 (non-target), top-2={1,0}; target tracks={0,2}
                [0.1, 0.7, 0.2],  # argmax=1 (target); target tracks={1}
            ]
        )
        target_mask = torch.tensor(
            [
                [True, False, True],
                [False, True, False],
            ]
        )

        top1 = validated_enhancer_top1_accuracy(scores, target_mask)
        topk = validated_enhancer_topk_accuracy(scores, target_mask, topk=2)
        rank = validated_enhancer_target_rank(scores, target_mask)
        spec = validated_enhancer_specificity_ratio(scores, target_mask)

        # Row 0 argmax=1 (not a target) → miss; row 1 argmax=1 (target) → hit.
        assert top1["validated_enhancer_top1_accuracy"] == pytest.approx(0.5)
        # Row 0 top-2 = {1, 0}; track 0 is a target → hit. Row 1 → hit.
        assert topk["validated_enhancer_topk_accuracy"] == pytest.approx(1.0)
        # Row 0 best target = score 0.6 (rank 2 of 3) → normalized 0.5; row 1 best=0.7 (rank 1) → 1.0.
        assert rank["validated_enhancer_target_rank_mean"] == pytest.approx(0.75)
        # Row 0: max(target)=0.6, mean(non-target)=0.9; row 1: 0.7 / ((0.1+0.2)/2)=4.6667.
        expected_row0 = 0.6 / 0.9
        expected_row1 = 0.7 / ((0.1 + 0.2) / 2.0)
        assert spec["validated_enhancer_specificity_ratio"] == pytest.approx((expected_row0 + expected_row1) / 2.0)

    def test_top1_top2_gap_metric(self) -> None:
        scores = torch.tensor(
            [
                [0.9, 0.1, 0.0],  # gap = 0.8
                [0.4, 0.5, 0.3],  # gap = 0.1
                [0.2, 0.2, 0.7],  # gap = 0.5
            ]
        )
        target_mask = torch.eye(3, dtype=torch.bool)

        gap = validated_enhancer_top1_top2_gap(scores, target_mask)
        assert gap["validated_enhancer_top1_top2_gap_mean"] == pytest.approx((0.8 + 0.1 + 0.5) / 3.0)
        assert gap["validated_enhancer_top1_top2_gap_min"] == pytest.approx(0.1)
