"""
Test suite for training/metrics.py module.

Tests MetricsAccumulator class.
"""

import time

import pytest

from enhancerdesigner.training.metrics import MetricsAccumulator


class TestMetricsAccumulator:
    """Test MetricsAccumulator class."""

    def test_initialization(self):
        """Test initialization with keys."""
        metrics = MetricsAccumulator(keys=["human", "mouse", "rat"])

        assert metrics.keys == ["human", "mouse", "rat"]
        assert metrics.losses == {"human": 0.0, "mouse": 0.0, "rat": 0.0}
        assert metrics.counts == {"human": 0, "mouse": 0, "rat": 0}

    def test_update_single_key(self):
        """Test updating metrics for single key."""
        metrics = MetricsAccumulator(keys=["human"])

        metrics.update("human", loss=0.5, batch_size=32)

        assert metrics.losses["human"] == 0.5 * 32
        assert metrics.counts["human"] == 32

    def test_update_multiple_times(self):
        """Test updating metrics multiple times."""
        metrics = MetricsAccumulator(keys=["human"])

        metrics.update("human", loss=0.5, batch_size=32)
        metrics.update("human", loss=0.3, batch_size=16)

        expected_loss = 0.5 * 32 + 0.3 * 16
        expected_count = 32 + 16

        assert metrics.losses["human"] == expected_loss
        assert metrics.counts["human"] == expected_count

    def test_update_multiple_keys(self):
        """Test updating different keys."""
        metrics = MetricsAccumulator(keys=["human", "mouse"])

        metrics.update("human", loss=0.5, batch_size=32)
        metrics.update("mouse", loss=0.3, batch_size=16)

        assert metrics.losses["human"] == 0.5 * 32
        assert metrics.losses["mouse"] == 0.3 * 16
        assert metrics.counts["human"] == 32
        assert metrics.counts["mouse"] == 16

    def test_update_invalid_key(self):
        """Test updating with invalid key raises error."""
        metrics = MetricsAccumulator(keys=["human"])

        with pytest.raises(ValueError, match="Key .* not in tracked keys"):
            metrics.update("mouse", loss=0.5, batch_size=32)

    def test_get_average_single_key(self):
        """Test getting average for single key."""
        metrics = MetricsAccumulator(keys=["human"])

        metrics.update("human", loss=0.5, batch_size=32)
        metrics.update("human", loss=0.3, batch_size=16)

        avg = metrics.get_average("human")
        expected = (0.5 * 32 + 0.3 * 16) / (32 + 16)

        assert pytest.approx(avg) == expected

    def test_get_average_all_keys(self):
        """Test getting average for all keys."""
        metrics = MetricsAccumulator(keys=["human", "mouse"])

        metrics.update("human", loss=0.5, batch_size=32)
        metrics.update("mouse", loss=0.3, batch_size=16)

        averages = metrics.get_average()

        assert "human" in averages
        assert "mouse" in averages
        assert pytest.approx(averages["human"]) == 0.5
        assert pytest.approx(averages["mouse"]) == 0.3

    def test_get_average_zero_count(self):
        """Test getting average with zero count returns 0."""
        metrics = MetricsAccumulator(keys=["human", "mouse"])

        metrics.update("human", loss=0.5, batch_size=32)
        # mouse not updated

        averages = metrics.get_average()

        assert averages == {"human": 0.5}  # Only human has samples

    def test_get_total_samples(self):
        """Test getting total sample count."""
        metrics = MetricsAccumulator(keys=["human", "mouse"])

        metrics.update("human", loss=0.5, batch_size=32)
        metrics.update("mouse", loss=0.3, batch_size=16)

        total = metrics.get_total_samples()
        assert total == 48

    def test_get_throughput(self):
        """Test getting throughput."""
        metrics = MetricsAccumulator(keys=["human"])

        metrics.update("human", loss=0.5, batch_size=100)
        time.sleep(0.1)  # Wait 100ms

        throughput = metrics.get_throughput()

        # Should be around 100 / 0.1 = 1000 samples/sec
        # But allow some tolerance
        assert throughput > 500  # At least 500 samples/sec
        assert throughput < 2000  # At most 2000 samples/sec

    def test_reset(self):
        """Test resetting metrics."""
        metrics = MetricsAccumulator(keys=["human", "mouse"])

        metrics.update("human", loss=0.5, batch_size=32)
        metrics.update("mouse", loss=0.3, batch_size=16)

        metrics.reset()

        assert metrics.losses == {"human": 0.0, "mouse": 0.0}
        assert metrics.counts == {"human": 0, "mouse": 0}

    def test_weighted_average_unequal_batches(self):
        """Test that weighted average handles unequal batch sizes correctly."""
        metrics = MetricsAccumulator(keys=["human"])

        # Two batches with different sizes and losses
        metrics.update("human", loss=1.0, batch_size=32)  # contributes 32.0
        metrics.update("human", loss=0.5, batch_size=8)  # contributes 4.0

        avg = metrics.get_average("human")
        expected = (1.0 * 32 + 0.5 * 8) / (32 + 8)  # = 36.0 / 40 = 0.9

        assert pytest.approx(avg) == expected

    def test_single_species_mode(self):
        """Test with single key (Mode 1 usage)."""
        metrics = MetricsAccumulator(keys=["total"])

        metrics.update("total", loss=0.5, batch_size=32)

        avg = metrics.get_average("total")
        assert pytest.approx(avg) == 0.5

    def test_multi_species_mode(self):
        """Test with multiple keys (Mode 2/3 usage)."""
        metrics = MetricsAccumulator(keys=["human", "mouse", "rat"])

        metrics.update("human", loss=0.5, batch_size=32)
        metrics.update("mouse", loss=0.3, batch_size=16)
        metrics.update("rat", loss=0.4, batch_size=24)

        averages = metrics.get_average()

        assert len(averages) == 3
        assert pytest.approx(averages["human"]) == 0.5
        assert pytest.approx(averages["mouse"]) == 0.3
        assert pytest.approx(averages["rat"]) == 0.4

    def test_empty_metrics(self):
        """Test with no updates."""
        metrics = MetricsAccumulator(keys=["human"])

        assert metrics.get_total_samples() == 0
        assert metrics.get_average() == {}  # No keys with samples

    def test_partial_updates(self):
        """Test when only some species are updated."""
        metrics = MetricsAccumulator(keys=["human", "mouse", "rat"])

        # Only update human and rat
        metrics.update("human", loss=0.5, batch_size=32)
        metrics.update("rat", loss=0.4, batch_size=24)

        averages = metrics.get_average()

        # Should only return human and rat
        assert len(averages) == 2
        assert "human" in averages
        assert "rat" in averages
        assert "mouse" not in averages


class TestMetricsAccumulatorEdgeCases:
    """Test edge cases for MetricsAccumulator."""

    def test_zero_batch_size(self):
        """Test handling zero batch size."""
        metrics = MetricsAccumulator(keys=["human"])

        metrics.update("human", loss=0.5, batch_size=0)

        avg = metrics.get_average("human")
        assert avg == 0.0  # Should handle division by zero

    def test_very_small_loss(self):
        """Test with very small loss values."""
        metrics = MetricsAccumulator(keys=["human"])

        metrics.update("human", loss=1e-10, batch_size=32)

        avg = metrics.get_average("human")
        assert pytest.approx(avg, abs=1e-9) == 1e-10

    def test_very_large_loss(self):
        """Test with very large loss values."""
        metrics = MetricsAccumulator(keys=["human"])

        metrics.update("human", loss=1e10, batch_size=32)

        avg = metrics.get_average("human")
        assert pytest.approx(avg) == 1e10

    def test_many_updates(self):
        """Test with many updates (numerical stability)."""
        metrics = MetricsAccumulator(keys=["human"])

        # Update 1000 times
        for _ in range(1000):
            metrics.update("human", loss=0.5, batch_size=32)

        avg = metrics.get_average("human")
        assert pytest.approx(avg) == 0.5

    def test_negative_loss(self):
        """Test with negative loss (shouldn't happen but should handle)."""
        metrics = MetricsAccumulator(keys=["human"])

        metrics.update("human", loss=-0.5, batch_size=32)

        avg = metrics.get_average("human")
        assert pytest.approx(avg) == -0.5

    def test_throughput_immediate(self):
        """Test throughput immediately after initialization."""
        metrics = MetricsAccumulator(keys=["human"])

        # No updates yet
        throughput = metrics.get_throughput()
        assert throughput == 0.0  # No samples, so 0 throughput
