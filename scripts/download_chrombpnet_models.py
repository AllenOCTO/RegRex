#!/usr/bin/env python3
"""Download pretrained ChromBPNet models from Synapse (syn59449898).

Downloads the GSE267154 H1ESC ATAC-seq 5-fold ChromBPNet nobias models.
The archive ``models.GSE267154.tar.gz`` (Synapse entity syn63862585, ~723 MB)
is downloaded once and cached; individual h5 files are extracted on demand.

Models are cached in ``~/.cache/enhancerdesigner/model_zoo/synapse/``.

Requirements
------------
Install the synapse dependency group and authenticate::

    uv sync --group synapse
    synapse login          # stores credentials in ~/.synapseConfig

Usage
-----
Download all 5 folds::

    uv run --group synapse python scripts/download_chrombpnet_models.py

Download and verify (runs a forward pass after loading)::

    uv run --group synapse python scripts/download_chrombpnet_models.py --verify

Download a specific fold::

    uv run --group synapse python scripts/download_chrombpnet_models.py --folds 0 1

List available models without downloading::

    uv run --group synapse python scripts/download_chrombpnet_models.py --list
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the package is importable when run from the repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from enhancerdesigner.models.model_zoo import DEFAULT_CACHE_DIR, _download_from_synapse, _load_registry
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

SYNAPSE_CACHE = DEFAULT_CACHE_DIR / "synapse"


def list_chrombpnet_models() -> dict[str, dict]:
    """Return all chrombpnet entries from the model zoo registry."""
    registry = _load_registry()
    return {name: entry for name, entry in registry.items() if entry.get("architecture") == "chrombpnet"}


def download_model(name: str, entry: dict) -> Path | None:
    """Download and extract a single ChromBPNet model from Synapse.

    Args:
        name: Model name from the registry.
        entry: Registry entry dict.

    Returns:
        Local path to the extracted h5 file, or None on failure.
    """
    synapse_path: str = entry["path"]
    try:
        return _download_from_synapse(synapse_path, DEFAULT_CACHE_DIR)
    except Exception as exc:
        logger.error("[%s] Download failed: %s", name, exc)
        return None


def verify_model(name: str, h5_path: Path) -> bool:
    """Load the h5 model and run a dummy forward pass to verify correctness.

    Args:
        name: Model name (used for logging).
        h5_path: Path to the downloaded nobias h5 file.

    Returns:
        True if verification passed, False otherwise.
    """
    import torch

    from enhancerdesigner.models.chrombpnet import ChromBPNetModel

    logger.info("[%s] Verifying model at %s ...", name, h5_path)
    try:
        model = ChromBPNetModel.from_keras_h5(h5_path, target_names=[name])
        model.eval()

        # Dummy forward pass with random one-hot input
        with torch.no_grad():
            x = torch.rand(1, model.input_length, 4)
            profile = model.forward_onehot(x)
            counts = model.forward_counts(x)

        assert profile.shape == (1, model.output_bins, 1), f"Unexpected profile shape: {profile.shape}"
        assert counts.shape == (1, 1), f"Unexpected counts shape: {counts.shape}"

        logger.info(
            "[%s] OK — input_length=%d, output_bins=%d, profile=%s, counts=%s",
            name,
            model.input_length,
            model.output_bins,
            tuple(profile.shape),
            tuple(counts.shape),
        )
        return True

    except Exception as exc:
        logger.error("[%s] Verification failed: %s", name, exc)
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pretrained ChromBPNet models from Synapse.")
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        metavar="N",
        help="Download only these fold numbers (0–4). Default: all 5 folds.",
    )
    parser.add_argument("--verify", action="store_true", help="Run a forward-pass verification after downloading.")
    parser.add_argument("--list", action="store_true", help="List available models and exit.")
    args = parser.parse_args()

    models = list_chrombpnet_models()

    if args.list:
        print(f"\n{'Model name':<45}  Description")
        print("-" * 110)
        for name, entry in sorted(models.items()):
            print(f"  {name:<43}  {entry['description']}")
        print()
        return

    # Filter by fold if requested
    if args.folds:
        selected = {
            name: entry
            for name, entry in models.items()
            if any(f"fold{n}" in name or f"fold_{n}" in name for n in args.folds)
        }
        if not selected:
            logger.error("No models matched folds: %s", args.folds)
            sys.exit(1)
    else:
        selected = models

    logger.info("Downloading %d ChromBPNet model(s)...", len(selected))

    results: dict[str, bool] = {}
    for name, entry in sorted(selected.items()):
        h5_path = download_model(name, entry)
        if h5_path is None:
            results[name] = False
            continue

        if args.verify:
            results[name] = verify_model(name, h5_path)
        else:
            results[name] = True

    # Summary
    print("\n--- Download summary ---")
    passed = sum(v for v in results.values())
    for name, ok in sorted(results.items()):
        status = "OK" if ok else "FAILED"
        print(f"  [{status}] {name}")
    print(f"\n{passed}/{len(results)} models {'verified' if args.verify else 'downloaded'} successfully.")

    if passed < len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
