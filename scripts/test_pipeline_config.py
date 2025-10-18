#!/usr/bin/env python3
"""
Validate pipeline configuration before running.
Checks that files exist and parameters are reasonable.
"""

import sys
from pathlib import Path
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, level="INFO")


def validate_config(config_path: Path) -> bool:
    """Validate pipeline configuration."""

    logger.info("=" * 80)
    logger.info("PIPELINE CONFIG VALIDATION")
    logger.info("=" * 80)
    logger.info(f"Config: {config_path}")
    logger.info("")

    # Load config
    try:
        with open(config_path) as f:
            config = yaml.safe_load(f)
    except Exception as e:
        logger.error(f"Failed to parse config file: {e}")
        return False

    all_valid = True

    # Check HAL file
    hal_file = Path(config["hal"]["file"])
    if hal_file.exists():
        size_gb = hal_file.stat().st_size / (1024**3)
        logger.info(f"✓ HAL file exists: {hal_file}")
        logger.info(f"  Size: {size_gb:.2f} GB")
    else:
        logger.error(f"✗ HAL file not found: {hal_file}")
        all_valid = False

    # Check species
    species = config["species"]
    logger.info("")
    logger.info(f"✓ Species count: {len(species)}")
    for sp in species:
        logger.info(f"  - {sp}")

    # Check window parameters
    win_size = config["windows"]["size"]
    win_step = config["windows"]["step"]

    logger.info("")
    logger.info("✓ Window parameters:")
    logger.info(f"  Size: {win_size:,} bp")
    logger.info(f"  Step: {win_step:,} bp")

    if win_step < win_size:
        overlap_pct = (1 - win_step / win_size) * 100
        logger.info(f"  Overlap: {overlap_pct:.1f}%")
    elif win_step == win_size:
        logger.info("  Overlap: None (non-overlapping)")
    else:
        logger.warning(f"  ⚠ Step > Size (gaps between windows)")

    # Check output directory
    output_base = Path(config["output"]["base_dir"])
    logger.info("")
    logger.info(f"✓ Output directory: {output_base}")

    if output_base.exists():
        # Check for existing stages
        existing_stages = list(output_base.glob(".stage*.done"))
        if existing_stages:
            logger.warning(f"  ⚠ {len(existing_stages)} completed stages found")
            logger.warning("    Pipeline will skip these stages on rerun")
            logger.info("    To restart from scratch, delete checkpoint files:")
            logger.info(f"      rm {output_base}/.stage*.done")
    else:
        logger.info("  (Will be created)")

    # Check parallel jobs
    n_jobs = config["parallel"]["jobs"]
    logger.info("")
    logger.info(f"✓ Parallel jobs: {n_jobs}")

    # Check alignment parameters
    min_interval = config["alignment"]["min_interval_size"]
    threshold = config["alignment"]["threshold_percent"]
    logger.info("")
    logger.info("✓ Alignment parameters:")
    logger.info(f"  Min interval size: {min_interval} bp")
    logger.info(f"  Threshold: {threshold}%")

    # Summary
    logger.info("")
    logger.info("=" * 80)
    if all_valid:
        logger.info("✓ Configuration valid - ready to run pipeline")
        logger.info("")
        logger.info("To run:")
        logger.info(f"  bash scripts/prepare_multi_species_data.sh {config_path}")
        return True
    else:
        logger.error("✗ Configuration has errors - fix before running")
        return False


if __name__ == "__main__":
    if len(sys.argv) != 2:
        logger.error("Usage: python test_pipeline_config.py <config.yaml>")
        sys.exit(1)

    config_path = Path(sys.argv[1])

    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)

    valid = validate_config(config_path)
    sys.exit(0 if valid else 1)
