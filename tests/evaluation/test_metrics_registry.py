"""Tests for the metrics registry.

Key invariant: torchmetrics-based metrics computed via the registry must produce
the same values as the training metric classes on identical input. This guards
against issue #1 (metric-granularity divergence).
"""

import numpy as np
import pytest
import torch

from regrex.evaluation.metrics_registry import (
    METRIC_REGISTRY,
    _pearson_per_locus,
    _pearson_qn_centered_per_target,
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

    def test_qn_centered_range(self, collapsed_data: tuple[np.ndarray, np.ndarray]) -> None:
        preds, targets = collapsed_data
        result = _pearson_qn_centered_per_target(preds, targets)
        assert result.shape == (5,)
        assert np.all(np.isfinite(result))
        assert np.all(result >= -1.0) and np.all(result <= 1.0)

    def test_compute_numpy_metric_interface(self, collapsed_data: tuple[np.ndarray, np.ndarray]) -> None:
        preds, targets = collapsed_data
        spec = METRIC_REGISTRY["r2"]
        result = compute_numpy_metric(spec, preds, targets)
        assert isinstance(result, np.ndarray)
        assert result.shape == (5,)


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
