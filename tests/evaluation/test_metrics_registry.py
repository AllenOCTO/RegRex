"""Tests for the metrics registry.

Key invariant: torchmetrics-based metrics computed via the registry must produce
the same values as the training metric classes on identical input. This guards
against issue #1 (metric-granularity divergence).
"""

from itertools import permutations

import numpy as np
import pytest
import torch

from regrex.evaluation.metrics_registry import (
    METRIC_REGISTRY,
    _pearson_normal_scores_per_target,
    _pearson_per_locus,
    _r2_per_target,
    _spearman_per_target,
    compute_numpy_metric,
    compute_torchmetrics_metric,
)
from regrex.training.metrics import (
    MaskedCosineSimilarity,
    MaskedMeanAbsoluteError,
    MaskedMeanSquaredError,
    PearsonCorrPerSequencePerTarget,
)


class TestRegistryConsistency:
    """Assert registry metrics match training metrics on identical input."""

    @pytest.fixture()
    def synthetic_data(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Synthetic (B, L, C) data for metric testing."""
        torch.manual_seed(123)
        B, L, C = 8, 32, 5
        preds = torch.randn(B, L, C)
        targets = preds + torch.randn(B, L, C) * 0.3
        mask = torch.ones(B, L, C)
        # Mask out some bins
        mask[:, -4:, :] = 0.0
        return preds, targets, mask

    def test_pearson_per_target_matches_training(
        self, synthetic_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> None:
        preds, targets, mask = synthetic_data

        # Via registry
        spec = METRIC_REGISTRY["pearson_per_target"]
        registry_result = compute_torchmetrics_metric(spec, preds, targets, mask)

        # Via training class directly
        metric = PearsonCorrPerSequencePerTarget()
        metric.update(preds, targets, mask)
        training_result = metric.compute()

        torch.testing.assert_close(registry_result, training_result)

    def test_mae_matches_training(self, synthetic_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
        preds, targets, mask = synthetic_data

        spec = METRIC_REGISTRY["mae"]
        registry_result = compute_torchmetrics_metric(spec, preds, targets, mask)

        metric = MaskedMeanAbsoluteError()
        metric.update(preds, targets, mask)
        training_result = metric.compute()

        torch.testing.assert_close(registry_result, training_result)

    def test_mse_matches_training(self, synthetic_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
        preds, targets, mask = synthetic_data

        spec = METRIC_REGISTRY["mse"]
        registry_result = compute_torchmetrics_metric(spec, preds, targets, mask)

        metric = MaskedMeanSquaredError()
        metric.update(preds, targets, mask)
        training_result = metric.compute()

        torch.testing.assert_close(registry_result, training_result)

    def test_cosine_matches_training(self, synthetic_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
        preds, targets, mask = synthetic_data

        spec = METRIC_REGISTRY["cosine"]
        registry_result = compute_torchmetrics_metric(spec, preds, targets, mask)

        metric = MaskedCosineSimilarity()
        metric.update(preds, targets, mask)
        training_result = metric.compute()

        torch.testing.assert_close(registry_result, training_result)

    def test_batch_size_does_not_change_result(
        self, synthetic_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> None:
        """The torchmetrics chunk size is a memory knob only — results must be identical."""
        preds, targets, mask = synthetic_data
        spec = METRIC_REGISTRY["pearson_per_target"]
        torch.testing.assert_close(
            compute_torchmetrics_metric(spec, preds, targets, mask, batch_size=3),
            compute_torchmetrics_metric(spec, preds, targets, mask, batch_size=64),
        )


class TestClassificationRegistry:
    """Classification metrics computed via the registry match the training class."""

    @pytest.fixture()
    def classification_data(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(N, 1, C) logits + one-hot targets + mask, the eval torchmetrics view."""
        torch.manual_seed(7)
        preds = torch.randn(12, 1, 4)
        target = torch.nn.functional.one_hot(torch.tensor([0, 1, 2, 3] * 3), 4).unsqueeze(1).float()
        mask = torch.ones(12, 1, 4)
        return preds, target, mask

    @pytest.mark.parametrize("name", ["multiclass_auroc", "multiclass_auprc", "multiclass_f1", "multiclass_mcc"])
    def test_registry_matches_training_class(
        self, name: str, classification_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> None:
        preds, target, mask = classification_data
        spec = METRIC_REGISTRY[name]
        registry_result = compute_torchmetrics_metric(spec, preds, target, mask)

        metric = spec.torchmetrics_class()
        metric.update(preds, target, mask)
        torch.testing.assert_close(registry_result, metric.compute())

    def test_num_classes_inferred_and_chunk_invariant(
        self, classification_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> None:
        """Chunk size is a memory knob only; num_classes is inferred from C, kwargs stay empty."""
        preds, target, mask = classification_data
        spec = METRIC_REGISTRY["multiclass_auroc"]
        assert spec.kwargs == {}
        torch.testing.assert_close(
            compute_torchmetrics_metric(spec, preds, target, mask, batch_size=3),
            compute_torchmetrics_metric(spec, preds, target, mask, batch_size=64),
        )


class TestNumpyMetrics:
    """Test NumPy-based metrics produce valid, finite results."""

    @pytest.fixture()
    def collapsed_data(self) -> tuple[np.ndarray, np.ndarray]:
        """Synthetic (N, C) collapsed data."""
        rng = np.random.default_rng(42)
        N, C = 100, 5
        targets = rng.standard_normal((N, C))
        preds = targets + rng.standard_normal((N, C)) * 0.3
        return preds, targets

    def test_spearman_range(self, collapsed_data: tuple[np.ndarray, np.ndarray]) -> None:
        preds, targets = collapsed_data
        result = _spearman_per_target(preds, targets)
        assert result.shape == (5,)
        assert np.all(np.isfinite(result))
        assert np.all(result >= -1.0) and np.all(result <= 1.0)

    def test_r2_finite(self, collapsed_data: tuple[np.ndarray, np.ndarray]) -> None:
        preds, targets = collapsed_data
        result = _r2_per_target(preds, targets)
        assert result.shape == (5,)
        assert np.all(np.isfinite(result))

    def test_r2_perfect_prediction(self) -> None:
        data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        result = _r2_per_target(data, data)
        np.testing.assert_allclose(result, [1.0, 1.0])

    def test_r2_matches_sklearn(self, collapsed_data: tuple[np.ndarray, np.ndarray]) -> None:
        """Results should match sklearn r2_score."""
        from sklearn.metrics import r2_score

        preds, targets = collapsed_data
        result = _r2_per_target(preds, targets)
        expected = r2_score(targets, preds, multioutput="raw_values")
        np.testing.assert_allclose(result, expected)

    def test_log_mse_non_negative(self, collapsed_data: tuple[np.ndarray, np.ndarray]) -> None:
        preds, targets = collapsed_data
        # log_mse requires non-negative inputs
        preds_pos = np.abs(preds)
        targets_pos = np.abs(targets)
        from regrex.evaluation.metrics_registry import _log_mse_per_target

        result = _log_mse_per_target(preds_pos, targets_pos)
        assert result.shape == (5,)
        assert np.all(result >= 0.0)
        assert np.all(np.isfinite(result))

    def test_pearson_per_locus(self, collapsed_data: tuple[np.ndarray, np.ndarray]) -> None:
        preds, targets = collapsed_data
        result = _pearson_per_locus(preds, targets)
        assert result.shape == (100,)
        assert np.all(np.isfinite(result))
        assert np.all(result >= -1.0) and np.all(result <= 1.0)

    def test_normal_scores_range(self, collapsed_data: tuple[np.ndarray, np.ndarray]) -> None:
        preds, targets = collapsed_data
        result = _pearson_normal_scores_per_target(preds, targets)
        assert result.shape == (5,)
        assert np.all(np.isfinite(result))
        assert np.all(result >= -1.0) and np.all(result <= 1.0)

    def test_compute_numpy_metric_interface(self, collapsed_data: tuple[np.ndarray, np.ndarray]) -> None:
        preds, targets = collapsed_data
        spec = METRIC_REGISTRY["r2"]
        result = compute_numpy_metric(spec, preds, targets)
        assert isinstance(result, np.ndarray)
        assert result.shape == (5,)


class TestSpecificityMetric:
    """Specificity measures differential activity, not shared sequence strength."""

    @staticmethod
    def compute(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
        return compute_numpy_metric(METRIC_REGISTRY["pearson_specificity"], preds, targets)

    def test_shared_profile_has_no_specificity(self, caplog: pytest.LogCaptureFixture) -> None:
        rng = np.random.default_rng(42)
        shared = rng.normal(3.0, 1.5, (200, 1))
        targets = np.exp(shared + rng.normal(0.0, 0.3, (200, 4)))
        preds = np.repeat(np.exp(shared), 4, axis=1)

        assert np.mean(_pearson_normal_scores_per_target(preds, targets)) > 0.9
        np.testing.assert_allclose(self.compute(preds, targets), np.zeros(4), atol=1e-12)
        assert "constant residuals" in caplog.text

    def test_matches_log_then_quantile_normalize_then_center(self) -> None:
        """A hand-calculated reference distinguishes normalization order and tie handling."""
        preds_log = np.array([[0, 3, 5], [2, 0, 1], [4, 1, 0], [6, 1, 2]], dtype=float)
        targets_log = np.array([[0, 4, 6], [3, 0, 1], [3, 1, 0], [7, 2, 3]], dtype=float)
        # Means of sorted log-columns: predictions [0, 4/3, 7/3, 14/3],
        # targets [0, 5/3, 8/3, 17/3]. Ties average the reference values.
        pred_qn = np.array([[0, 14 / 3, 14 / 3], [4 / 3, 0, 4 / 3], [7 / 3, 11 / 6, 0], [14 / 3, 11 / 6, 7 / 3]])
        target_qn = np.array([[0, 17 / 3, 17 / 3], [13 / 6, 0, 5 / 3], [13 / 6, 5 / 3, 0], [17 / 3, 8 / 3, 8 / 3]])
        pred_residuals = pred_qn - pred_qn.mean(axis=1, keepdims=True)
        target_residuals = target_qn - target_qn.mean(axis=1, keepdims=True)
        expected = np.array([np.corrcoef(pred_residuals[:, c], target_residuals[:, c])[0, 1] for c in range(3)])

        np.testing.assert_allclose(self.compute(np.exp2(preds_log) - 1, np.exp2(targets_log) - 1), expected)

    def test_perfect_specificity_and_target_permutation(self) -> None:
        rng = np.random.default_rng(7)
        targets = rng.lognormal(size=(50, 4))
        np.testing.assert_allclose(self.compute(targets, targets), np.ones(4))
        permuted = targets[:, [2, 0, 3, 1]]
        assert np.mean(self.compute(permuted, targets)) < 0.0
        np.testing.assert_allclose(
            self.compute(permuted[:, ::-1], targets[:, ::-1]), self.compute(permuted, targets)[::-1]
        )

    def test_constant_residual_is_invariant_to_target_order(self) -> None:
        targets = np.array([[1.0, 0.0, 3.0], [1.0, 1.0, 1.0], [1.0, 3.0, 0.0]])
        expected = np.array([0.0, 1.0, 1.0])
        for order in permutations(range(3)):
            permuted = self.compute(targets[:, order], targets[:, order])
            np.testing.assert_allclose(permuted[np.argsort(order)], expected, atol=1e-12)

    @pytest.mark.parametrize("scale", [1e-18, 1e-160, 1e-300])
    def test_small_varying_activity_remains_resolvable(self, scale: float) -> None:
        targets = scale * np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]])
        np.testing.assert_allclose(self.compute(targets, targets), np.ones(2))

    def test_small_variation_on_a_nonzero_baseline_is_not_constant(self) -> None:
        targets = 1.0 + 1e-15 * np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 3.0]])
        np.testing.assert_allclose(self.compute(targets, targets), np.ones(2))

    def test_constant_measurements_return_zero(self) -> None:
        rng = np.random.default_rng(7)
        np.testing.assert_allclose(self.compute(rng.random((10, 3)), np.zeros((10, 3))), np.zeros(3))


class TestProportionMetric:
    """Proportion retains cell identity while removing each sequence's total activity."""

    @staticmethod
    def compute(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
        return compute_numpy_metric(METRIC_REGISTRY["pearson_proportion"], preds, targets)

    def test_matches_reference_and_perfect_prediction(self) -> None:
        preds = np.array([[1, 2, 7], [6, 2, 2], [4, 4, 0], [1, 1, 2]])
        targets = np.array([[2, 6, 2], [5, 4, 1], [1, 2, 1], [3, 0, 1]])
        pred_shares = np.array([[0.1, 0.2, 0.7], [0.6, 0.2, 0.2], [0.5, 0.5, 0], [0.25, 0.25, 0.5]])
        target_shares = np.array([[0.2, 0.6, 0.2], [0.5, 0.4, 0.1], [0.25, 0.5, 0.25], [0.75, 0, 0.25]])
        expected = np.array([np.corrcoef(pred_shares[:, c], target_shares[:, c])[0, 1] for c in range(3)])

        np.testing.assert_allclose(self.compute(preds, targets), expected)
        np.testing.assert_allclose(self.compute(targets, targets), np.ones(3))

    def test_independent_sequence_scaling_invariance(self) -> None:
        preds = np.array([[0.9, 0.8, 0.7], [0.7, 0.9, 0.8], [0.8, 0.7, 0.9]])
        targets = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.4, 0.1, 0.5]])
        expected = self.compute(preds, targets)
        # Finite activities can still overflow a naive row sum.
        pred_scale = np.array([1e308, 1e-300, 3.0])[:, None]
        target_scale = np.array([1e-300, 4.0, 1e308])[:, None]
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            np.testing.assert_allclose(self.compute(preds * pred_scale, targets * target_scale), expected)

    def test_cell_identity_matters_not_max_over_sum(self) -> None:
        targets = np.array([[1, 9], [2, 8], [6, 4], [8, 2]])
        preds = targets[:, ::-1]
        np.testing.assert_allclose(preds.max(axis=1) / preds.sum(axis=1), targets.max(axis=1) / targets.sum(axis=1))
        np.testing.assert_allclose(self.compute(preds, targets), [-1.0, -1.0])

    def test_zero_totals_use_common_row_mask(self, caplog: pytest.LogCaptureFixture) -> None:
        preds = np.array([[0, 0], [1, 3], [0, 0], [2, 3], [4, 1]])
        targets = np.array([[3, 1], [0, 0], [0, 0], [1, 4], [3, 2]])
        np.testing.assert_allclose(self.compute(preds, targets), self.compute(preds[3:], targets[3:]))
        assert "excludes 3 sequences" in caplog.text

    @pytest.mark.parametrize("valid_count", [0, 1])
    def test_insufficient_valid_rows_fail(self, valid_count: int, caplog: pytest.LogCaptureFixture) -> None:
        preds = np.array([[0, 0], [1, 2], [3, 4]])
        targets = np.array([[1, 2], [0, 0], [0, valid_count]])
        with pytest.raises(ValueError, match="at least two valid sequences"):
            self.compute(preds, targets)
        assert f"excludes {3 - valid_count} sequences" in caplog.text

    @pytest.mark.parametrize("swap", [False, True])
    def test_constant_share_columns_return_zero(self, swap: bool, caplog: pytest.LogCaptureFixture) -> None:
        preds = np.array([[4, 0, 1, 3], [4, 0, 2, 2], [4, 0, 3, 1]])
        targets = np.array([[1, 3, 3, 1], [2, 2, 2, 2], [3, 1, 1, 3]])
        if swap:
            preds, targets = targets, preds
        np.testing.assert_allclose(self.compute(preds, targets), [0, 0, -1, -1])
        assert "undefined for 2 targets with constant shares" in caplog.text

    def test_identical_nonbinary_shares_return_zero(self, caplog: pytest.LogCaptureFixture) -> None:
        activities = np.tile([1.0, 2.0, 7.0], (7, 1))
        np.testing.assert_array_equal(self.compute(activities, activities), np.zeros(3))
        assert "undefined for 3 targets with constant shares" in caplog.text

    def test_constant_share_with_varying_row_maxima(self, caplog: pytest.LogCaptureFixture) -> None:
        activities = np.array([[10, 1, 89], [10, 2, 88], [10, 32, 58], [10, 73, 17]])
        np.testing.assert_allclose(self.compute(activities, activities), [0, 1, 1])
        assert "undefined for 1 targets with constant shares" in caplog.text

    def test_tiny_varying_share_preserves_correlation(self) -> None:
        activities = np.array([[1, 1e-200], [1, 2e-200], [1, 4e-200]])
        np.testing.assert_allclose(self.compute(activities, activities), [0, 1])


class TestActivityMetricInputs:
    """Activity-based correlations share shape, finiteness, and sign requirements."""

    @pytest.mark.parametrize("metric", ["specificity", "proportion"])
    @pytest.mark.parametrize(
        ("preds", "targets"),
        [
            (np.ones(3), np.ones(3)),
            (np.ones((3, 2)), np.ones((3, 3))),
            (np.ones((1, 3)), np.ones((1, 3))),
            (np.ones((3, 1)), np.ones((3, 1))),
            (np.ones((0, 3)), np.ones((0, 3))),
            (np.full((3, 2), -1.0), np.ones((3, 2))),
            (np.ones((3, 2)), np.full((3, 2), np.nan)),
            (np.full((3, 2), np.inf), np.ones((3, 2))),
        ],
    )
    def test_invalid_inputs_fail_explicitly(self, metric: str, preds: np.ndarray, targets: np.ndarray) -> None:
        with pytest.raises(ValueError, match=f"{metric.capitalize()} requires"):
            compute_numpy_metric(METRIC_REGISTRY[f"pearson_{metric}"], preds, targets)


class TestRegistryCompleteness:
    """Test that the registry is well-formed."""

    def test_all_specs_have_required_fields(self) -> None:
        for name, spec in METRIC_REGISTRY.items():
            assert spec.engine in ("torchmetrics", "numpy"), f"{name}: invalid engine"
            assert spec.input_view in ("per_bin_masked", "collapsed_scalar"), f"{name}: invalid input_view"
            assert isinstance(spec.higher_is_better, bool), f"{name}: higher_is_better not bool"
            assert isinstance(spec.is_per_target, bool), f"{name}: is_per_target not bool"

    def test_torchmetrics_specs_have_class(self) -> None:
        for name, spec in METRIC_REGISTRY.items():
            if spec.engine == "torchmetrics":
                assert spec.torchmetrics_class is not None, f"{name}: missing torchmetrics_class"

    def test_numpy_specs_have_fn(self) -> None:
        for name, spec in METRIC_REGISTRY.items():
            if spec.engine == "numpy":
                assert spec.numpy_fn is not None, f"{name}: missing numpy_fn"
                assert callable(spec.numpy_fn), f"{name}: numpy_fn not callable"


class TestValidatedEnhancerMetricRegistry:
    """The validated-enhancer registry carries higher_is_better and dispatches by name."""

    def test_specs_carry_higher_is_better(self) -> None:
        from regrex.evaluation.metrics_registry import (
            _VALIDATED_ENHANCER_METRICS,
            ValidatedEnhancerMetricSpec,
        )

        assert _VALIDATED_ENHANCER_METRICS
        for name, spec in _VALIDATED_ENHANCER_METRICS.items():
            assert isinstance(spec, ValidatedEnhancerMetricSpec), f"{name}: not a spec"
            assert isinstance(spec.higher_is_better, bool), f"{name}: higher_is_better not bool"
            assert callable(spec.fn), f"{name}: fn not callable"

    def test_compute_validated_enhancer_metric_dispatches(self) -> None:
        from regrex.evaluation.metrics_registry import (
            compute_validated_enhancer_metric,
            compute_validated_enhancer_per_row,
        )

        scores = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
        target_mask = torch.tensor([[True, False], [False, True]])
        per_row = compute_validated_enhancer_per_row(scores, target_mask, topk=1)
        result = compute_validated_enhancer_metric("validated_enhancer_top1_accuracy", per_row)
        assert result == {"validated_enhancer_top1_accuracy": pytest.approx(1.0)}

    def test_unknown_metric_raises(self) -> None:
        from regrex.evaluation.metrics_registry import (
            compute_validated_enhancer_metric,
            compute_validated_enhancer_per_row,
        )

        per_row = compute_validated_enhancer_per_row(torch.tensor([[0.9, 0.1]]), torch.tensor([[True, False]]), topk=1)
        with pytest.raises(ValueError, match="Unknown validated-enhancer metric"):
            compute_validated_enhancer_metric("nope", per_row)
