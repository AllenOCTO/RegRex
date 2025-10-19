#!/usr/bin/env python3
"""
Quick test script to verify correlation tracking is working.
"""

import torch

from enhancerdesigner.training.metrics import MetricsAccumulator, pearson_correlation


def test_pearson_correlation():
    """Test the pearson correlation function."""
    print("Testing Pearson correlation calculation...")

    # Test perfect correlation
    x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    y = torch.tensor([2.0, 4.0, 6.0, 8.0, 10.0])  # Perfect linear correlation
    corr = pearson_correlation(x, y)
    print(f"Perfect correlation: {corr:.4f} (should be 1.0)")

    # Test no correlation
    x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    y = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0])  # No variation
    corr = pearson_correlation(x, y)
    print(f"No correlation (constant y): {corr:.4f} (should be 0.0)")

    # Test with mask
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    y = torch.tensor([[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    corr = pearson_correlation(x, y, mask)
    print(f"Masked correlation: {corr:.4f}")


def test_metrics_accumulator():
    """Test the enhanced MetricsAccumulator."""
    print("\nTesting MetricsAccumulator with correlation tracking...")

    metrics = MetricsAccumulator(keys=["human", "mouse"])

    # Simulate some batch data
    pred_human = torch.tensor([[[1.0, 2.0, 3.0]], [[2.0, 3.0, 4.0]]])
    target_human = torch.tensor([[[0.9, 1.8, 2.7]], [[1.9, 2.8, 3.7]]])

    pred_mouse = torch.tensor([[[1.5, 2.5, 3.5]], [[2.5, 3.5, 4.5]]])
    target_mouse = torch.tensor([[[1.4, 2.3, 3.2]], [[2.4, 3.3, 4.2]]])

    # Update metrics
    metrics.update("human", loss=0.1, batch_size=2, pred=pred_human, target=target_human)
    metrics.update("mouse", loss=0.15, batch_size=2, pred=pred_mouse, target=target_mouse)

    # Check results
    avg_losses = metrics.get_average()
    avg_correlations = metrics.get_correlation()
    dist_stats = metrics.get_distribution_stats()

    print(f"Average losses: {avg_losses}")
    print(f"Average correlations: {avg_correlations}")
    print("Distribution stats:")
    for species, stats in dist_stats.items():
        print(f"  {species}:")
        print(f"    Pred: mean={stats['pred']['mean']:.3f}, std={stats['pred']['std']:.3f}")
        print(f"    Target: mean={stats['target']['mean']:.3f}, std={stats['target']['std']:.3f}")


if __name__ == "__main__":
    test_pearson_correlation()
    test_metrics_accumulator()
    print("\nAll tests completed!")
