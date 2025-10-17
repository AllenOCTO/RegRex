"""
Metrics tracking for training.
"""

import time


class MetricsAccumulator:
    """Accumulates training metrics across batches."""

    def __init__(self, keys: list[str]):
        """
        Args:
            keys: List of metric keys to track (e.g., species names or ['total'])
        """

        self.keys = keys
        self.losses = {k: 0.0 for k in keys}  # noqa: C420  bc dict.fromkeys() creates a dictionary where all keys point to the same object in memory.
        self.counts = {k: 0 for k in keys}  # noqa: C420  bc dict.fromkeys() creates a dictionary where all keys point to the same object in memory.
        self.start_time = time.time()

    def update(self, key: str, loss: float, batch_size: int):
        """Update metrics for a given key."""
        if key not in self.losses:
            raise ValueError(f"Key {key} not in tracked keys: {self.keys}")
        self.losses[key] += loss * batch_size
        self.counts[key] += batch_size

    def get_average(self, key: str | None = None) -> dict[str, float] | float:
        """
        Get average loss(es).

        Args:
            key: If provided, return average for this key only.
                 Otherwise return dict of all averages.
        """
        if key is not None:
            return self.losses[key] / self.counts[key] if self.counts[key] > 0 else 0.0

        return {k: self.losses[k] / self.counts[k] for k in self.keys if self.counts[k] > 0}

    def get_total_samples(self) -> int:
        """Get total number of samples processed."""
        return sum(self.counts.values())

    def get_throughput(self) -> float:
        """Get samples per second."""
        elapsed = time.time() - self.start_time
        total_samples = self.get_total_samples()
        return total_samples / elapsed if elapsed > 0 else 0.0

    def reset(self):
        """Reset all metrics."""
        self.losses = {k: 0.0 for k in self.keys}  # noqa: C420  bc dict.fromkeys() creates a dictionary where all keys point to the same object in memory.
        self.counts = {k: 0 for k in self.keys}  # noqa: C420  bc dict.fromkeys() creates a dictionary where all keys point to the same object in memory.
        self.start_time = time.time()
