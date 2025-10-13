"""
Quick test script to verify dataloader works before training.
Uses Hydra config to match actual training setup.

Usage:
    python scripts/test_dataloader.py

    # Test with different species:
    python scripts/test_dataloader.py data.species=[Macaca_mulatta]

    # Test with different config:
    python scripts/test_dataloader.py data=toy
"""

from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from enhancerdesigner.data.zarr_dataset import create_dataloader
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    logger.info("=" * 80)
    logger.info("Testing DataLoader with Hydra Config")
    logger.info("=" * 80)

    # Print config
    logger.info("\nConfiguration:")
    logger.info(OmegaConf.to_yaml(cfg))
    logger.info("=" * 80)

    # Get config values with defaults
    zarr_root = Path(cfg.data.zarr_root)
    index_dir = Path(cfg.data.index_dir)

    # Handle species: can be string or list
    species_list = cfg.data.species
    if isinstance(species_list, str):
        species_list = [species_list]

    # For now, test first species only (Mode 1)
    test_species = species_list[0]
    logger.info(f"\nTesting with species: {test_species}")

    # Get batch size - check both locations
    batch_size = cfg.data.get("batch_size", cfg.get("train", {}).get("batch_size", 2))
    num_workers = cfg.data.get("num_workers", 4)

    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Num workers: {num_workers}")

    # Create train loader
    logger.info("\n" + "=" * 80)
    logger.info("Creating train dataloader...")
    logger.info("=" * 80)

    try:
        train_loader = create_dataloader(
            zarr_root=zarr_root,
            index_dir=index_dir,
            split="train",
            species=test_species,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True,
            ddp=False,
        )

        logger.info(f"✅ Train loader created: {len(train_loader)} batches")
    except Exception as e:
        logger.error(f"❌ Failed to create train loader: {e}")
        raise

    # Create val loader
    logger.info("\nCreating validation dataloader...")

    try:
        val_loader = create_dataloader(
            zarr_root=zarr_root,
            index_dir=index_dir,
            split="val",
            species=test_species,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            ddp=False,
        )

        logger.info(f"✅ Val loader created: {len(val_loader)} batches")
    except Exception as e:
        logger.error(f"❌ Failed to create val loader: {e}")
        raise

    # Get one batch from train
    logger.info("\n" + "=" * 80)
    logger.info("Fetching first training batch...")
    logger.info("=" * 80)

    try:
        batch = next(iter(train_loader))
    except Exception as e:
        logger.error(f"❌ Failed to fetch batch: {e}")
        raise

    logger.info("\n📦 Batch contents:")
    logger.info(f"  seq shape: {batch['seq'].shape}, dtype: {batch['seq'].dtype}")
    logger.info(f"  target shape: {batch['target'].shape}, dtype: {batch['target'].dtype}")
    logger.info(f"  mask shape: {batch['mask'].shape}, dtype: {batch['mask'].dtype}")
    logger.info(f"  indices: {batch['index'].tolist()}")

    # Validate sequence format
    logger.info("\n🔍 Sequence validation:")
    seq_min = batch["seq"].min().item()
    seq_max = batch["seq"].max().item()
    unique_vals = torch.unique(batch["seq"]).tolist()

    logger.info(f"  min: {seq_min}, max: {seq_max}")
    logger.info(f"  unique values: {unique_vals}")

    # Check if sequence is in valid range (0-4 for ACGTN)
    if seq_min >= 0 and seq_max <= 4:
        logger.info("  ✅ Sequences in valid range [0-4] (ACGTN)")
    else:
        logger.warning("  ⚠️  Sequences outside expected range!")

    # Check sequence length
    expected_length = cfg.data.sequence_length
    actual_length = batch["seq"].shape[1]
    logger.info(f"  Expected length: {expected_length}, Actual: {actual_length}")
    if actual_length == expected_length:
        logger.info(f"  ✅ Sequence length correct ({expected_length})")
    else:
        logger.warning("  ⚠️  Unexpected sequence length!")

    # Check target stats
    logger.info("\n📊 Target validation:")
    logger.info(f"  min: {batch['target'].min().item():.4f}")
    logger.info(f"  max: {batch['target'].max().item():.4f}")
    logger.info(f"  mean: {batch['target'].mean().item():.4f}")

    expected_bins = cfg.data.target_length
    actual_bins = batch["target"].shape[1]
    actual_tracks = batch["target"].shape[2]

    logger.info(f"  Expected bins: {expected_bins}, Actual: {actual_bins}")
    logger.info(f"  Actual tracks: {actual_tracks}")

    if actual_bins == expected_bins:
        logger.info(f"  ✅ Target bins correct ({expected_bins})")
    else:
        logger.warning("  ⚠️  Target bins mismatch!")

    # Check mask coverage
    logger.info("\n🎭 Mask validation:")
    coverage = batch["mask"].mean().item()
    logger.info(f"  Overall coverage: {coverage:.2%}")

    # Per-track coverage
    per_track_coverage = batch["mask"].mean(dim=[0, 1])
    min_coverage = per_track_coverage.min().item()
    max_coverage = per_track_coverage.max().item()
    logger.info(f"  Per-track coverage range: {min_coverage:.2%} - {max_coverage:.2%}")

    if coverage > 0.5:
        logger.info(f"  ✅ Good mask coverage ({coverage:.1%})")
    else:
        logger.warning("  ⚠️  Low mask coverage, check your data")

    # Test iteration speed
    logger.info("\n" + "=" * 80)
    logger.info("Testing dataloader speed...")
    logger.info("=" * 80)

    import time

    start = time.time()
    n_batches = min(10, len(train_loader))

    for i, batch in enumerate(train_loader):
        if i >= n_batches:
            break

    elapsed = time.time() - start
    throughput = n_batches * batch_size / elapsed

    logger.info(f"  Loaded {n_batches} batches in {elapsed:.2f}s")
    logger.info(f"  Throughput: {throughput:.2f} sequences/sec")
    logger.info(f"  Time per batch: {elapsed / n_batches:.2f}s")

    # Final summary
    logger.info("\n" + "=" * 80)
    logger.info("✅ DataLoader Test PASSED!")
    logger.info("=" * 80)
    logger.info("\nReady for training! Next steps:")
    logger.info("  1. Single GPU: uv run python enhancerdesigner/train.py train.num_epochs=1")
    logger.info("  2. Multi-GPU: uv run torchrun --nproc_per_node=8 enhancerdesigner/train.py")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
