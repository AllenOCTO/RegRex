"""
test pearson correlation function and torchmetrics wrappers
"""

from pathlib import Path

import pytest
import torch
from scipy.stats import pearsonr

from regrex.training.metrics import (
    ConcordanceCorrelationCoefficient,
    MaskedCosineSimilarity,
    MaskedMeanAbsoluteError,
    MaskedMeanSquaredError,
    MulticlassAUROCMetric,
    MulticlassAveragePrecisionMetric,
    MulticlassBalancedAccuracyMetric,
    MulticlassF1Metric,
    MulticlassMCCMetric,
    MultilabelAUROCMetric,
    MultilabelAveragePrecisionMetric,
    MultilabelF1Metric,
    PearsonCorrAcrossBatchPerTarget,
    PearsonCorrMeanAcrossBatchPerTarget,
    PearsonCorrMeanPerTarget,
    PearsonCorrPerSequencePerTarget,
    ZeroPenaltyMetric,
    load_track_label_map,
    parse_assay_groups,
    pearson_correlation_across_batch,
    pearson_correlation_per_sequence_per_target,
)


def _onehot(indices: list[int], num_classes: int) -> torch.Tensor:
    """One-hot targets in the [B, 1, C] classification shape."""
    return torch.nn.functional.one_hot(torch.tensor(indices), num_classes).unsqueeze(1).float()


class TestParseAssayGroups:
    def test_groups_by_first_token(self) -> None:
        names = ["CHIP_seq_CTCF__ENC001", "DNase_seq__ENC002", "CHIP_seq_H3K4__ENC003"]
        groups = parse_assay_groups(names)
        assert groups == {"CHIP": [0, 2], "DNase": [1]}

    def test_names_without_double_underscore(self) -> None:
        names = ["ATAC_seq", "CHIP_seq", "ATAC_broad"]
        groups = parse_assay_groups(names)
        assert groups == {"ATAC": [0, 2], "CHIP": [1]}

    def test_names_without_underscore(self) -> None:
        names = ["CAGE", "CAGE", "DNase"]
        groups = parse_assay_groups(names)
        assert groups == {"CAGE": [0, 1], "DNase": [2]}

    def test_preserves_index_order(self) -> None:
        names = [f"CHIP_track{i}__id{i}" for i in range(5)]
        groups = parse_assay_groups(names)
        assert groups == {"CHIP": [0, 1, 2, 3, 4]}

    def test_empty_input(self) -> None:
        assert parse_assay_groups([]) == {}

    def test_group_re_basic(self) -> None:
        names = ["B_cell", "NK_cell", "Core_B_cell_memory", "T_cell"]
        groups = parse_assay_groups(names, group_re="(B_cell|NK_cell|T_cell)")
        assert groups == {"B_cell": [0, 2], "NK_cell": [1], "T_cell": [3]}

    def test_group_re_nonmatching_goes_to_other(self) -> None:
        names = ["B_cell", "Unknown_type"]
        groups = parse_assay_groups(names, group_re="(B_cell|NK_cell)")
        assert groups == {"B_cell": [0], "Other": [1]}

    def test_group_re_overrides_n_tokens(self) -> None:
        # When group_re is set, n_tokens is ignored
        names = ["CHIP_seq__ENC001", "DNase_seq__ENC002"]
        groups = parse_assay_groups(names, n_tokens=99, group_re="(CHIP|DNase)")
        assert groups == {"CHIP": [0], "DNase": [1]}

    def test_group_re_named_groups(self) -> None:
        names = ["CD8_T_cell", "Core_naive_B_cell", "Core_CD14_monocyte", "Unknown"]
        groups = parse_assay_groups(
            names,
            group_re="(?P<T_NK>CD8|CD4|NK)|(?P<B_cell>B_cell|Plasma)|(?P<Myeloid>monocyte|cDC|pDC)",
        )
        assert groups == {"T_NK": [0], "B_cell": [1], "Myeloid": [2], "Other": [3]}

    def test_name_to_label_resolves_opaque_names(self) -> None:
        names = ["ENC001", "ENC002", "ENC003"]
        label_map = {"ENC001": "DNASE:liver", "ENC002": "CAGE:brain", "ENC003": "DNASE:lung"}
        groups = parse_assay_groups(names, group_re="^([A-Z]+):", name_to_label=label_map)
        assert groups == {"DNASE": [0, 2], "CAGE": [1]}

    def test_name_to_label_falls_back_to_raw_name(self) -> None:
        names = ["ENC001", "DNASE:lung"]
        groups = parse_assay_groups(names, group_re="^([A-Z]+):", name_to_label={"ENC001": "CAGE:brain"})
        assert groups == {"CAGE": [0], "DNASE": [1]}

    def test_invalid_n_tokens_raises(self) -> None:
        with pytest.raises(ValueError, match="n_tokens must be >= 1"):
            parse_assay_groups(["CHIP_seq_CTCF__ENC001"], n_tokens=0)

    def test_group_re_without_capture_group_raises(self) -> None:
        with pytest.raises(ValueError, match="capture group"):
            parse_assay_groups(["B_cell"], group_re="B_cell")


class TestLoadTrackLabelMap:
    @staticmethod
    def _write_table(path: Path, rows: list[tuple[str, str]]) -> None:
        lines = ["identifier\tdescription", *(f"{i}\t{d}" for i, d in rows)]
        path.write_text("\n".join(lines) + "\n")

    def test_merges_multiple_tables(self, tmp_path: Path) -> None:
        a, b = tmp_path / "a.txt", tmp_path / "b.txt"
        self._write_table(a, [("ENC001", "DNASE:liver")])
        self._write_table(b, [("ENC002", "CAGE:brain")])
        assert load_track_label_map([a, b]) == {"ENC001": "DNASE:liver", "ENC002": "CAGE:brain"}

    def test_single_path_accepted(self, tmp_path: Path) -> None:
        table = tmp_path / "a.txt"
        self._write_table(table, [("ENC001", "DNASE:liver")])
        assert load_track_label_map(table) == {"ENC001": "DNASE:liver"}

    def test_conflicting_labels_raise(self, tmp_path: Path) -> None:
        a, b = tmp_path / "a.txt", tmp_path / "b.txt"
        self._write_table(a, [("ENC001", "DNASE:liver")])
        self._write_table(b, [("ENC001", "CAGE:brain")])
        with pytest.raises(ValueError, match="Conflicting labels"):
            load_track_label_map([a, b])

    def test_missing_column_raises(self, tmp_path: Path) -> None:
        table = tmp_path / "a.txt"
        table.write_text("identifier\tnotes\nENC001\tliver\n")
        with pytest.raises(ValueError, match="missing column"):
            load_track_label_map(table)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            load_track_label_map(tmp_path / "absent.txt")

    def test_resolves_packaged_table(self) -> None:
        """Relative paths fall back to the shipped regrex.data tables."""
        label_map = load_track_label_map("enformer_targets/targets_human.txt")
        assert len(label_map) == 5313
        assert label_map["ENCFF833POA"].startswith("DNASE:")


class TestPearsonCorrelationPerSamplePerCelltype:
    def test_basic_no_mask(self):
        torch.manual_seed(42)
        B, L, C = 2, 5, 3
        pred = torch.randn(B, L, C)
        target = pred + torch.randn(B, L, C) * 0.1  # Highly correlated

        corrs = pearson_correlation_per_sequence_per_target(pred, target, mask=None)

        # Check shape
        assert corrs.shape == (B, C)

        # Verify against loop-based calculation
        for b in range(B):
            for c in range(C):
                pred_bc = pred[b, :, c].numpy()
                target_bc = target[b, :, c].numpy()
                expected_corr, _ = pearsonr(pred_bc, target_bc)

                assert pytest.approx(corrs[b, c].item(), abs=1e-5) == expected_corr

    def test_correlation_with_mask(self):
        """Test correlation with mask."""
        torch.manual_seed(42)
        B, L, C = 2, 10, 2
        pred = torch.randn(B, L, C)
        target = pred + torch.randn(B, L, C) * 0.1

        # Create mask - some positions invalid
        mask = torch.ones(B, L, C)
        mask[0, 5:, 0] = 0  # Mask out last 5 positions for sample 0, celltype 0
        mask[1, :3, 1] = 0  # Mask out first 3 positions for sample 1, celltype 1

        corrs = pearson_correlation_per_sequence_per_target(pred, target, mask)

        # Verify against scipy with masking
        for b in range(B):
            for c in range(C):
                mask_bc = mask[b, :, c].bool()
                pred_bc = pred[b, :, c][mask_bc].numpy()
                target_bc = target[b, :, c][mask_bc].numpy()

                if len(pred_bc) >= 2:
                    expected_corr, _ = pearsonr(pred_bc, target_bc)
                    assert pytest.approx(corrs[b, c].item(), abs=1e-5) == expected_corr
                else:
                    assert corrs[b, c].item() == 0.0

    def test_known_correlation_values(self):
        B, L, C = 1, 6, 3

        # Create data with known correlations
        pred = torch.zeros(B, L, C)
        target = torch.zeros(B, L, C)

        # Cell type 0: perfect positive correlation
        pred[0, :, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        target[0, :, 0] = torch.tensor([2.0, 4.0, 6.0, 8.0, 10.0, 12.0])

        # Cell type 1: perfect negative correlation
        pred[0, :, 1] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        target[0, :, 1] = torch.tensor([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])

        # Cell type 2: no correlation
        pred[0, :, 2] = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        target[0, :, 2] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

        corrs = pearson_correlation_per_sequence_per_target(pred, target, mask=None)

        assert pytest.approx(corrs[0, 0].item(), abs=1e-6) == 1.0
        assert pytest.approx(corrs[0, 1].item(), abs=1e-6) == -1.0
        assert pytest.approx(corrs[0, 2].item(), abs=1e-6) == 0.0

    def test_multiple_celltypes(self):
        torch.manual_seed(42)
        B, L, C = 3, 20, 5
        pred = torch.randn(B, L, C)
        target = torch.randn(B, L, C)

        # Make celltype 2 highly correlated for all samples
        target[:, :, 2] = pred[:, :, 2] + torch.randn(B, L) * 0.01

        corrs = pearson_correlation_per_sequence_per_target(pred, target)

        # Celltype 2 should have higher correlation
        for b in range(B):
            assert corrs[b, 2] > 0.9  # High correlation
            # Other celltypes should have lower correlation on average
            assert corrs[b, 0] < 0.9 or corrs[b, 1] < 0.9


# ---------------------------------------------------------------------------
# TorchMetrics wrapper tests
# ---------------------------------------------------------------------------


class TestPearsonCorrMeanPerTarget:
    """PearsonCorrMeanPerTarget — scalar train metric for multi-bin models."""

    def test_output_is_scalar(self):
        metric = PearsonCorrMeanPerTarget()
        B, L, C = 3, 10, 4
        pred = torch.randn(B, L, C)
        target = pred + torch.randn(B, L, C) * 0.1
        metric.update(pred, target)
        result = metric.compute()
        assert result.ndim == 0

    def test_accumulates_across_batches(self):
        torch.manual_seed(0)
        metric = PearsonCorrMeanPerTarget()
        for _ in range(3):
            pred = torch.randn(4, 8, 5)
            target = pred + torch.randn(4, 8, 5) * 0.1
            metric.update(pred, target)
        result = metric.compute()
        assert 0.0 < result.item() <= 1.0

    def test_reset_clears_state(self):
        metric = PearsonCorrMeanPerTarget()
        pred = torch.randn(2, 5, 3)
        target = pred + 0.1
        metric.update(pred, target)
        metric.reset()
        assert metric.count.item() == 0

    def test_log_key_attribute(self):
        assert PearsonCorrMeanPerTarget.log_key == "corr"
        assert PearsonCorrMeanPerTarget.is_per_target is False


class TestPearsonCorrPerSequencePerTarget:
    """PearsonCorrPerSequencePerTarget — per-target val metric for multi-bin models."""

    def test_output_shape(self):
        metric = PearsonCorrPerSequencePerTarget()
        B, L, C = 4, 20, 6
        pred = torch.randn(B, L, C)
        target = pred + torch.randn(B, L, C) * 0.05
        metric.update(pred, target)
        result = metric.compute()
        assert result.shape == (C,)

    def test_high_correlation_detected(self):
        torch.manual_seed(1)
        metric = PearsonCorrPerSequencePerTarget()
        B, L, C = 8, 30, 4
        pred = torch.randn(B, L, C)
        target = pred + torch.randn(B, L, C) * 0.01
        metric.update(pred, target)
        result = metric.compute()
        assert (result > 0.95).all()

    def test_accumulates_across_batches_matches_concat(self):
        """Accumulating two batches equals computing on their concatenation."""
        torch.manual_seed(2)
        B, L, C = 4, 10, 3
        pred1 = torch.randn(B, L, C)
        target1 = pred1 + torch.randn(B, L, C) * 0.2
        pred2 = torch.randn(B, L, C)
        target2 = pred2 + torch.randn(B, L, C) * 0.2

        metric = PearsonCorrPerSequencePerTarget()
        metric.update(pred1, target1)
        metric.update(pred2, target2)
        accumulated = metric.compute()

        # Manual: concat and compute
        corr1 = pearson_correlation_per_sequence_per_target(pred1, target1)  # [B, C]
        corr2 = pearson_correlation_per_sequence_per_target(pred2, target2)  # [B, C]
        expected = torch.cat([corr1, corr2], dim=0).mean(dim=0)  # [C]
        assert torch.allclose(accumulated, expected, atol=1e-5)

    def test_is_per_target_attribute(self):
        assert PearsonCorrPerSequencePerTarget.is_per_target is True
        assert PearsonCorrPerSequencePerTarget.log_key == "corr"

    def test_legacy_alias_resolves_to_renamed_class(self):
        """Checkpoints predating the #182 rename reference the old dotted path."""
        from hydra.utils import get_class

        from regrex.training.metrics import PearsonCorrPerSamplePerTarget

        assert PearsonCorrPerSamplePerTarget is PearsonCorrPerSequencePerTarget
        assert get_class("regrex.training.metrics.PearsonCorrPerSamplePerTarget") is PearsonCorrPerSequencePerTarget


class TestPearsonCorrAcrossBatchPerTarget:
    """PearsonCorrAcrossBatchPerTarget — per-target val metric for scalar models."""

    def test_output_shape(self):
        metric = PearsonCorrAcrossBatchPerTarget()
        B, C = 16, 5
        pred = torch.randn(B, 1, C)
        target = torch.randn(B, 1, C)
        metric.update(pred, target)
        result = metric.compute()
        assert result.shape == (C,)

    def test_accepts_2d_input(self):
        metric = PearsonCorrAcrossBatchPerTarget()
        pred = torch.randn(8, 4)
        target = torch.randn(8, 4)
        metric.update(pred, target)
        result = metric.compute()
        assert result.shape == (4,)

    def test_known_correlation_values(self):
        """Results should match scipy pearsonr across the sample dimension."""
        torch.manual_seed(3)
        C = 3
        N = 20
        pred = torch.randn(N, C)
        target = torch.randn(N, C)

        metric = PearsonCorrAcrossBatchPerTarget()
        metric.update(pred, target)
        result = metric.compute()

        for c in range(C):
            expected, _ = pearsonr(pred[:, c].numpy(), target[:, c].numpy())
            assert pytest.approx(result[c].item(), abs=1e-5) == expected

    def test_accumulates_across_batches(self):
        """Splitting into batches gives same result as one big batch."""
        torch.manual_seed(4)
        C = 3
        all_pred = torch.randn(20, C)
        all_target = torch.randn(20, C)

        # One big batch
        metric_full = PearsonCorrAcrossBatchPerTarget()
        metric_full.update(all_pred, all_target)
        result_full = metric_full.compute()

        # Two smaller batches
        metric_split = PearsonCorrAcrossBatchPerTarget()
        metric_split.update(all_pred[:10], all_target[:10])
        metric_split.update(all_pred[10:], all_target[10:])
        result_split = metric_split.compute()

        assert torch.allclose(result_full, result_split, atol=1e-5)

    def test_mask_is_ignored(self):
        """mask parameter is accepted but ignored (GAP output, no bin padding)."""
        metric = PearsonCorrAcrossBatchPerTarget()
        pred = torch.randn(8, 1, 3)
        target = torch.randn(8, 1, 3)
        mask = torch.ones(8, 1, 3)
        metric.update(pred, target, mask=mask)  # should not raise


class TestPearsonCorrMeanAcrossBatchPerTarget:
    """PearsonCorrMeanAcrossBatchPerTarget — scalar train metric for scalar models."""

    def test_output_is_scalar(self):
        metric = PearsonCorrMeanAcrossBatchPerTarget()
        pred = torch.randn(10, 1, 4)
        target = pred + torch.randn(10, 1, 4) * 0.1
        metric.update(pred, target)
        result = metric.compute()
        assert result.ndim == 0

    def test_mean_of_per_target(self):
        """compute() == PearsonCorrAcrossBatchPerTarget.compute().mean()."""
        torch.manual_seed(5)
        pred = torch.randn(12, 3)
        target = torch.randn(12, 3)

        scalar_metric = PearsonCorrMeanAcrossBatchPerTarget()
        scalar_metric.update(pred, target)

        vector_metric = PearsonCorrAcrossBatchPerTarget()
        vector_metric.update(pred, target)

        assert pytest.approx(scalar_metric.compute().item(), abs=1e-5) == vector_metric.compute().mean().item()

    def test_is_per_target_false(self):
        assert PearsonCorrMeanAcrossBatchPerTarget.is_per_target is False


class TestMaskedMeanAbsoluteError:
    def test_no_mask_matches_torch(self):
        pred = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1)
        target = torch.tensor([2.0, 2.0, 2.0]).reshape(1, 3, 1)
        metric = MaskedMeanAbsoluteError()
        metric.update(pred, target)
        expected = (1.0 + 0.0 + 1.0) / 3
        assert pytest.approx(metric.compute().item(), abs=1e-6) == expected

    def test_mask_excludes_positions(self):
        pred = torch.tensor([[[1.0], [10.0], [3.0]]])  # [1, 3, 1]
        target = torch.tensor([[[2.0], [2.0], [2.0]]])
        mask = torch.tensor([[[1.0], [0.0], [1.0]]])  # exclude middle
        metric = MaskedMeanAbsoluteError()
        metric.update(pred, target, mask=mask)
        expected = (1.0 + 1.0) / 2  # only positions 0 and 2
        assert pytest.approx(metric.compute().item(), abs=1e-6) == expected

    def test_accumulates(self):
        metric = MaskedMeanAbsoluteError()
        for _ in range(4):
            pred = torch.zeros(2, 5, 3)
            target = torch.ones(2, 5, 3)
            metric.update(pred, target)
        assert pytest.approx(metric.compute().item(), abs=1e-6) == 1.0

    def test_log_key(self):
        assert MaskedMeanAbsoluteError.log_key == "mae"


class TestMaskedMeanSquaredError:
    def test_no_mask(self):
        pred = torch.tensor([[[0.0, 0.0]]])  # [1, 1, 2]
        target = torch.tensor([[[3.0, 4.0]]])
        metric = MaskedMeanSquaredError()
        metric.update(pred, target)
        expected = (9.0 + 16.0) / 2
        assert pytest.approx(metric.compute().item(), abs=1e-6) == expected

    def test_mask(self):
        pred = torch.tensor([[[0.0, 999.0]]])
        target = torch.tensor([[[3.0, 0.0]]])
        mask = torch.tensor([[[1.0, 0.0]]])
        metric = MaskedMeanSquaredError()
        metric.update(pred, target, mask=mask)
        assert pytest.approx(metric.compute().item(), abs=1e-6) == 9.0

    def test_log_key(self):
        assert MaskedMeanSquaredError.log_key == "mse"


class TestMaskedCosineSimilarity:
    def test_identical_vectors_give_one(self):
        pred = torch.tensor([[[1.0, 0.0, 0.0]]])  # [1, 1, 3]
        target = torch.tensor([[[1.0, 0.0, 0.0]]])
        metric = MaskedCosineSimilarity()
        metric.update(pred, target)
        assert pytest.approx(metric.compute().item(), abs=1e-5) == 1.0

    def test_orthogonal_vectors_give_zero(self):
        pred = torch.tensor([[[1.0, 0.0]]])
        target = torch.tensor([[[0.0, 1.0]]])
        metric = MaskedCosineSimilarity()
        metric.update(pred, target)
        assert pytest.approx(metric.compute().item(), abs=1e-5) == 0.0

    def test_mask_selects_bins(self):
        # Two bins: first valid, second masked
        pred = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])  # [1, 2, 2]
        target = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
        # Only first bin is valid (any channel unmasked)
        mask = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
        metric = MaskedCosineSimilarity()
        metric.update(pred, target, mask=mask)
        assert pytest.approx(metric.compute().item(), abs=1e-5) == 1.0

    def test_log_key(self):
        assert MaskedCosineSimilarity.log_key == "cosine"


class TestPearsonCorrelationAcrossBatch:
    """Test correlation across batch dimension (for scalar outputs)."""

    def test_scalar_output_basic(self):
        """Test basic case with scalar outputs (L=1)."""
        torch.manual_seed(42)
        B, L, C = 10, 1, 2

        # Create predictions and targets with known correlation
        pred = torch.randn(B, L, C)
        target = pred * 2.0 + torch.randn(B, L, C) * 0.1  # Highly correlated

        corrs = pearson_correlation_across_batch(pred, target, mask=None)

        # Check shape
        assert corrs.shape == (C,)

        # Verify against scipy for each celltype
        for c in range(C):
            pred_c = pred[:, 0, c].numpy()
            target_c = target[:, 0, c].numpy()
            expected_corr, _ = pearsonr(pred_c, target_c)
            assert pytest.approx(corrs[c].item(), abs=1e-5) == expected_corr

    def test_known_correlation_values_across_batch(self):
        """Test with known correlation values."""
        B, L, C = 6, 1, 3

        pred = torch.zeros(B, L, C)
        target = torch.zeros(B, L, C)

        # Celltype 0: perfect positive correlation across samples
        pred[:, 0, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        target[:, 0, 0] = torch.tensor([2.0, 4.0, 6.0, 8.0, 10.0, 12.0])

        # Celltype 1: perfect negative correlation across samples
        pred[:, 0, 1] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        target[:, 0, 1] = torch.tensor([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])

        # Celltype 2: no correlation (constant predictions)
        pred[:, 0, 2] = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        target[:, 0, 2] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

        corrs = pearson_correlation_across_batch(pred, target, mask=None)

        assert pytest.approx(corrs[0].item(), abs=1e-6) == 1.0
        assert pytest.approx(corrs[1].item(), abs=1e-6) == -1.0
        assert pytest.approx(corrs[2].item(), abs=1e-6) == 0.0

    def test_multi_bin_aggregation(self):
        """Test that it works with multi-bin outputs too (aggregates across B*L)."""
        torch.manual_seed(42)
        B, L, C = 5, 3, 2

        pred = torch.randn(B, L, C)
        target = pred * 1.5 + torch.randn(B, L, C) * 0.2

        corrs = pearson_correlation_across_batch(pred, target, mask=None)

        # Check shape
        assert corrs.shape == (C,)

        # Verify: should flatten B*L and compute correlation
        for c in range(C):
            pred_c = pred[:, :, c].flatten().numpy()
            target_c = target[:, :, c].flatten().numpy()
            expected_corr, _ = pearsonr(pred_c, target_c)
            assert pytest.approx(corrs[c].item(), abs=1e-5) == expected_corr

    def test_with_mask(self):
        """Test correlation with masking."""
        torch.manual_seed(42)
        B, L, C = 8, 1, 2

        pred = torch.randn(B, L, C)
        target = pred * 2.0 + torch.randn(B, L, C) * 0.1

        # Create mask - mask out some samples
        mask = torch.ones(B, L, C)
        mask[0:2, :, 0] = 0  # Mask out first 2 samples for celltype 0
        mask[5:7, :, 1] = 0  # Mask out samples 5-6 for celltype 1

        corrs = pearson_correlation_across_batch(pred, target, mask)

        # Verify against scipy with masking
        for c in range(C):
            mask_c = mask[:, :, c].flatten().bool()
            pred_c = pred[:, :, c].flatten()[mask_c].numpy()
            target_c = target[:, :, c].flatten()[mask_c].numpy()
            expected_corr, _ = pearsonr(pred_c, target_c)
            assert pytest.approx(corrs[c].item(), abs=1e-5) == expected_corr

    def test_insufficient_samples(self):
        """Test with insufficient samples (< 2) returns 0."""
        B, L, C = 1, 1, 2

        pred = torch.randn(B, L, C)
        target = torch.randn(B, L, C)

        corrs = pearson_correlation_across_batch(pred, target, mask=None)

        # Should return 0 for all celltypes (not enough samples)
        assert corrs[0].item() == 0.0
        assert corrs[1].item() == 0.0


# ---------------------------------------------------------------------------
# DDP / empty-state robustness tests
# ---------------------------------------------------------------------------


class TestPearsonCorrPerSequencePerTargetDDP:
    """PearsonCorrPerSequencePerTarget — DDP and empty-state edge cases."""

    def test_compute_empty_state_returns_scalar_zero(self):
        """compute() on a freshly-created metric should not crash."""
        metric = PearsonCorrPerSequencePerTarget()
        result = metric.compute()
        assert result.item() == 0.0

    def test_compute_handles_tensor_state(self):
        """After DDP sync, self.corrs may be a Tensor instead of a list."""
        metric = PearsonCorrPerSequencePerTarget()
        # Simulate two batches
        B, L, C = 4, 10, 3
        pred = torch.randn(B, L, C)
        target = pred + torch.randn(B, L, C) * 0.1
        metric.update(pred, target)
        metric.update(pred, target)

        # Simulate what DDP dist_reduce_fx="cat" does: concat into a Tensor
        metric.corrs = torch.cat(metric.corrs, dim=0)
        assert isinstance(metric.corrs, torch.Tensor)

        result = metric.compute()
        assert result.shape == (C,)


class TestPearsonCorrAcrossBatchPerTargetDDP:
    """PearsonCorrAcrossBatchPerTarget — DDP and empty-state edge cases."""

    def test_compute_empty_state_returns_scalar_zero(self):
        metric = PearsonCorrAcrossBatchPerTarget()
        result = metric.compute()
        assert result.item() == 0.0

    def test_compute_handles_tensor_state(self):
        """After DDP sync, preds_list/targets_list may be Tensors."""
        metric = PearsonCorrAcrossBatchPerTarget()
        C = 3
        pred = torch.randn(8, C)
        target = torch.randn(8, C)
        metric.update(pred, target)
        metric.update(pred, target)

        # Simulate DDP reduction
        metric.preds_list = torch.cat(metric.preds_list, dim=0)
        metric.targets_list = torch.cat(metric.targets_list, dim=0)

        result = metric.compute()
        assert result.shape == (C,)


class TestConcordanceCorrelationCoefficient:
    """ConcordanceCorrelationCoefficient — basic correctness + DDP robustness."""

    def test_output_shape(self):
        metric = ConcordanceCorrelationCoefficient()
        pred = torch.randn(10, 1, 4)
        target = torch.randn(10, 1, 4)
        metric.update(pred, target)
        result = metric.compute()
        assert result.shape == (4,)

    def test_perfect_agreement_gives_one(self):
        metric = ConcordanceCorrelationCoefficient()
        pred = torch.arange(20, dtype=torch.float).unsqueeze(1).expand(-1, 3)
        target = pred.clone()
        metric.update(pred, target)
        result = metric.compute()
        assert torch.allclose(result, torch.ones(3), atol=1e-5)

    def test_zero_shift_less_than_pearson(self):
        """CCC penalises location shift, so CCC < r when means differ."""
        metric_ccc = ConcordanceCorrelationCoefficient()
        metric_pearson = PearsonCorrAcrossBatchPerTarget()

        torch.manual_seed(10)
        pred = torch.randn(30, 2)
        target = pred + 5.0  # same shape, shifted mean

        metric_ccc.update(pred, target)
        metric_pearson.update(pred, target)

        ccc = metric_ccc.compute()
        r = metric_pearson.compute()
        assert (ccc < r).all()

    def test_accumulates_across_batches(self):
        torch.manual_seed(11)
        all_pred = torch.randn(20, 3)
        all_target = torch.randn(20, 3)

        full = ConcordanceCorrelationCoefficient()
        full.update(all_pred, all_target)

        split = ConcordanceCorrelationCoefficient()
        split.update(all_pred[:10], all_target[:10])
        split.update(all_pred[10:], all_target[10:])

        assert torch.allclose(full.compute(), split.compute(), atol=1e-5)

    def test_compute_empty_state_returns_scalar_zero(self):
        metric = ConcordanceCorrelationCoefficient()
        result = metric.compute()
        assert result.item() == 0.0

    def test_compute_handles_tensor_state(self):
        """After DDP sync, preds_list/targets_list may be Tensors."""
        metric = ConcordanceCorrelationCoefficient()
        pred = torch.randn(8, 3)
        target = torch.randn(8, 3)
        metric.update(pred, target)

        metric.preds_list = torch.cat(metric.preds_list, dim=0)
        metric.targets_list = torch.cat(metric.targets_list, dim=0)

        result = metric.compute()
        assert result.shape == (3,)

    def test_log_key(self):
        assert ConcordanceCorrelationCoefficient.log_key == "ccc"
        assert ConcordanceCorrelationCoefficient.is_per_target is True


class TestZeroPenaltyMetric:
    """ZeroPenaltyMetric — basic tests."""

    def test_all_silent_targets(self):
        metric = ZeroPenaltyMetric(zero_threshold=0.5)
        pred = torch.tensor([[0.3, 0.5]])  # [1, 2]
        target = torch.tensor([[0.1, 0.2]])  # both < 0.5
        metric.update(pred, target)
        result = metric.compute()
        assert pytest.approx(result.item(), abs=1e-5) == 0.4  # mean(0.3, 0.5)

    def test_no_silent_targets(self):
        metric = ZeroPenaltyMetric(zero_threshold=0.5)
        pred = torch.tensor([[0.3, 0.5]])
        target = torch.tensor([[1.0, 2.0]])  # both >= 0.5
        metric.update(pred, target)
        result = metric.compute()
        # count=0, should return 0 (clamped denominator)
        assert result.item() == 0.0

    def test_log_key(self):
        assert ZeroPenaltyMetric.log_key == "zero_penalty"
        assert ZeroPenaltyMetric.is_per_target is False


class TestPearsonCorrLogOption:
    """log_transform option on PearsonCorrAcrossBatchPerTarget (CREsted-style log Pearson)."""

    def test_log_key_switches(self):
        assert PearsonCorrAcrossBatchPerTarget().log_key == "corr"
        assert PearsonCorrAcrossBatchPerTarget(log_transform=True).log_key == "corr_log"

    def test_matches_manual_log_space_pearson(self):
        torch.manual_seed(0)
        N, C, mult = 128, 4, 1000.0
        pred = torch.rand(N, C) * 3.0
        target = torch.rand(N, C) * 3.0

        m = PearsonCorrAcrossBatchPerTarget(log_transform=True, log_multiplier=mult)
        m.update(pred.unsqueeze(1), target.unsqueeze(1))
        got = m.compute()  # [C]

        lp = torch.log1p(mult * pred.clamp(min=0))
        lt = torch.log1p(mult * target.clamp(min=0))
        for c in range(C):
            exp = pearsonr(lp[:, c].numpy(), lt[:, c].numpy()).statistic
            assert got[c].item() == pytest.approx(exp, abs=1e-5)

    def test_log_differs_from_raw(self):
        torch.manual_seed(1)
        pred = (torch.rand(256, 3) ** 3) * 10  # heavy-tailed -> log changes the correlation
        target = pred + torch.rand(256, 3)
        raw = PearsonCorrAcrossBatchPerTarget()
        log = PearsonCorrAcrossBatchPerTarget(log_transform=True)
        raw.update(pred.unsqueeze(1), target.unsqueeze(1))
        log.update(pred.unsqueeze(1), target.unsqueeze(1))
        assert not torch.allclose(raw.compute(), log.compute(), atol=1e-3)


class TestClassificationMetrics:
    """torchmetrics.classification wrappers under the update(preds, target, mask) contract."""

    # Class 2 is absent from targets; classes 0 and 1 are perfectly separable by the logits.
    LOGITS = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, -1.0], [-1.0, 2.0, 0.0], [3.0, 0.0, -2.0]]).unsqueeze(
        1
    )  # [4, 1, 3]
    TARGET = _onehot([0, 1, 1, 0], 3)  # [4, 1, 3]

    def test_accepts_squeezed_and_binned_shapes(self):
        binned = MulticlassAUROCMetric()
        binned.update(self.LOGITS, self.TARGET)
        squeezed = MulticlassAUROCMetric()
        squeezed.update(self.LOGITS.squeeze(1), self.TARGET.squeeze(1))
        assert squeezed.compute().item() == pytest.approx(binned.compute().item())

    def test_absent_class_excluded_from_macro(self):
        """Perfect on classes 0/1, class 2 absent -> macro is 1.0, not (1+1+0)/3."""
        m = MulticlassAUROCMetric()
        m.update(self.LOGITS, self.TARGET)
        assert m.compute().item() == pytest.approx(1.0)

    def test_per_class_variant_marks_absent_nan(self):
        m = MulticlassAUROCMetric(average=None)
        m.update(self.LOGITS, self.TARGET)
        per_class = m.compute()
        assert per_class.shape == (3,)
        assert per_class[0].item() == pytest.approx(1.0)
        assert per_class[1].item() == pytest.approx(1.0)
        assert torch.isnan(per_class[2])
        assert m.is_per_target is True

    def test_single_class_batch_is_nan(self):
        """AUROC and MCC are undefined when only one class is present."""
        target = _onehot([0, 0, 0, 0], 3)
        for cls in (MulticlassAUROCMetric, MulticlassMCCMetric):
            m = cls()
            m.update(self.LOGITS, target)
            assert torch.isnan(m.compute()), cls.__name__

    def test_empty_state_is_nan(self):
        assert torch.isnan(MulticlassAUROCMetric().compute())

    def test_streaming_matches_one_shot(self):
        streamed = MulticlassAUROCMetric(num_classes=3)
        streamed.update(self.LOGITS[:2], self.TARGET[:2])
        streamed.update(self.LOGITS[2:], self.TARGET[2:])
        one_shot = MulticlassAUROCMetric(num_classes=3)
        one_shot.update(self.LOGITS, self.TARGET)
        torch.testing.assert_close(torch.nan_to_num(streamed.compute()), torch.nan_to_num(one_shot.compute()))

    def test_reset_clears_inner_and_allows_reuse(self):
        m = MulticlassAUROCMetric(num_classes=3)
        m.update(self.LOGITS, self.TARGET)
        m.reset()
        assert float(m.total) == 0
        assert torch.isnan(m.compute())  # no crash from the emptied inner metric
        m.update(self.LOGITS, self.TARGET)
        assert m.compute().item() == pytest.approx(1.0)

    def test_all_multiclass_metrics_finite_on_valid_data(self):
        target = _onehot([0, 1, 2, 0, 1, 2], 3)
        logits = torch.randn(6, 1, 3, generator=torch.Generator().manual_seed(0))
        for cls in (
            MulticlassAUROCMetric,
            MulticlassAveragePrecisionMetric,
            MulticlassF1Metric,
            MulticlassMCCMetric,
            MulticlassBalancedAccuracyMetric,
        ):
            m = cls()
            m.update(logits, target)
            assert torch.isfinite(m.compute()), cls.__name__
            assert m.is_per_target is False

    def test_multilabel_metrics(self):
        logits = torch.tensor([[2.0, -1.0, 0.0], [-1.0, 2.0, 1.0], [1.0, -2.0, -1.0], [0.0, 3.0, 2.0]]).unsqueeze(1)
        target = torch.tensor([[1, 0, 0], [0, 1, 1], [1, 0, 0], [0, 1, 1]]).unsqueeze(1).float()
        for cls in (MultilabelAUROCMetric, MultilabelAveragePrecisionMetric, MultilabelF1Metric):
            m = cls()
            m.update(logits, target)
            assert torch.isfinite(m.compute()), cls.__name__

    def test_invalid_average_raises(self):
        with pytest.raises(ValueError, match="average must be"):
            MulticlassAUROCMetric(average="micro")

    def test_class_attrs(self):
        assert MulticlassAUROCMetric.log_key == "auroc"
        assert MulticlassAveragePrecisionMetric.log_key == "auprc"
        assert MulticlassF1Metric.log_key == "f1"
        assert MulticlassMCCMetric.log_key == "mcc"
        assert MulticlassBalancedAccuracyMetric.log_key == "balanced_acc"
        assert MulticlassAUROCMetric.higher_is_better is True

    def test_rejects_multi_bin_and_bad_rank(self):
        """L != 1 or an unexpected rank raises rather than feeding bad shapes downstream."""
        m = MulticlassAUROCMetric()
        with pytest.raises(ValueError, match="single bin"):
            m.update(torch.randn(4, 3, 3), self.TARGET)  # L=3
        with pytest.raises(ValueError, match="rank 2"):
            m.update(torch.randn(4), self.TARGET)  # rank 1

    def test_support_counters_are_integer(self):
        """support/total are integer counters (exact over long runs)."""
        m = MulticlassAUROCMetric(num_classes=3)
        m.update(self.LOGITS, self.TARGET)
        assert m.support.dtype == torch.long
        assert m.total.dtype == torch.long
        assert int(m.total) == self.TARGET.shape[0]
