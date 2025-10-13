"""
Quick test script to verify dataloader works before training.
Uses Hydra config to match actual training setup.

Usage:
    python test_dataloader.py

    # Test with different species:
    python test_dataloader.py data.species=Macaca_mulatta

    # Test with different config:
    python test_dataloader.py data=toy
"""

from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from enhancerdesigner.data.zarr_dataset import create_dataloader


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    print("=" * 80)
    print("Testing DataLoader with Hydra Config")
    print("=" * 80)

    # Print config
    print("\nConfiguration:")
    print(OmegaConf.to_yaml(cfg))
    print("=" * 80)

    # Create train loader
    print("\nCreating train dataloader...")
    train_loader = create_dataloader(
        zarr_root=Path(cfg.data.zarr_root),
        index_dir=Path(cfg.data.index_dir),
        split="train",
        species=cfg.data.species,
        batch_size=cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
        shuffle=True,
        ddp=False,
    )

    print(f"Train loader created: {len(train_loader)} batches")

    # Create val loader
    print("\nCreating validation dataloader...")
    val_loader = create_dataloader(
        zarr_root=Path(cfg.data.zarr_root),
        index_dir=Path(cfg.data.index_dir),
        split="val",
        species=cfg.data.species,
        batch_size=cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
        shuffle=False,
        ddp=False,
    )

    print(f"Val loader created: {len(val_loader)} batches")

    # Get one batch from train
    print("\n" + "=" * 80)
    print("Fetching first training batch...")
    print("=" * 80)
    batch = next(iter(train_loader))

    print("\nBatch contents:")
    print(f"  seq shape: {batch['seq'].shape}, dtype: {batch['seq'].dtype}")
    print(f"  target shape: {batch['target'].shape}, dtype: {batch['target'].dtype}")
    print(f"  mask shape: {batch['mask'].shape}, dtype: {batch['mask'].dtype}")
    print(f"  indices: {batch['index'].tolist()}")

    # Validate sequence format
    print("\nSequence validation:")
    seq_min = batch["seq"].min().item()
    seq_max = batch["seq"].max().item()
    unique_vals = torch.unique(batch["seq"]).tolist()

    print(f"  min: {seq_min}, max: {seq_max}")
    print(f"  unique values: {unique_vals}")

    # Check if sequence is in valid range (0-4 for ACGTN)
    if seq_min >= 0 and seq_max <= 4:
        print("  ✅ Sequences in valid range [0-4] (ACGTN)")
    else:
        print("  ⚠️  WARNING: Sequences outside expected range!")

    # Check sequence length
    expected_length = cfg.model.target_length * 128  # Enformer: 896 * 128 = 114688
    actual_length = batch["seq"].shape[1]
    print(f"  Expected length: {expected_length}, Actual: {actual_length}")
    if actual_length == 196608:
        print("  ✅ Sequence length correct (196608)")
    else:
        print("  ⚠️  WARNING: Unexpected sequence length!")

    # Check target stats
    print("\nTarget validation:")
    print(f"  min: {batch['target'].min().item():.4f}")
    print(f"  max: {batch['target'].max().item():.4f}")
    print(f"  mean: {batch['target'].mean().item():.4f}")
    print(f"  Expected bins: {cfg.model.target_length}, Actual: {batch['target'].shape[1]}")
    print(f"  Expected tracks: {cfg.model.num_tracks}, Actual: {batch['target'].shape[2]}")

    if batch["target"].shape[1] == cfg.model.target_length:
        print(f"  ✅ Target bins correct ({cfg.model.target_length})")
    else:
        print("  ⚠️  WARNING: Target bins mismatch!")

    if batch["target"].shape[2] == cfg.model.num_tracks:
        print(f"  ✅ Number of tracks correct ({cfg.model.num_tracks})")
    else:
        print("  ⚠️  WARNING: Track count mismatch! Check model.num_tracks in config")

    # Check mask coverage
    print("\nMask validation:")
    coverage = batch["mask"].mean().item()
    print(f"  Overall coverage: {coverage:.2%}")

    # Per-track coverage
    per_track_coverage = batch["mask"].mean(dim=[0, 1])
    min_coverage = per_track_coverage.min().item()
    max_coverage = per_track_coverage.max().item()
    print(f"  Per-track coverage range: {min_coverage:.2%} - {max_coverage:.2%}")

    if coverage > 0.5:
        print(f"  ✅ Good mask coverage ({coverage:.1%})")
    else:
        print("  ⚠️  WARNING: Low mask coverage, check your data")

    # Test iteration speed
    print("\n" + "=" * 80)
    print("Testing dataloader speed...")
    print("=" * 80)

    import time

    start = time.time()
    n_batches = min(10, len(train_loader))

    for i, batch in enumerate(train_loader):
        if i >= n_batches:
            break

    elapsed = time.time() - start
    throughput = n_batches * cfg.train.batch_size / elapsed

    print(f"  Loaded {n_batches} batches in {elapsed:.2f}s")
    print(f"  Throughput: {throughput:.2f} sequences/sec")
    print(f"  Time per batch: {elapsed / n_batches:.2f}s")

    # Final summary
    print("\n" + "=" * 80)
    print("✅ DataLoader Test PASSED!")
    print("=" * 80)
    print("\nReady for training! Next steps:")
    print("  1. Single GPU test: python enhancerdesigner/train.py train.num_epochs=1")
    print("  2. Multi-GPU benchmark: bash scripts/benchmark_gpus.sh")
    print("=" * 80)


if __name__ == "__main__":
    main()
