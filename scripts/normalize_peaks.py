"""Normalize scalar peak targets in a built zarr and plot per-track weights.

Usage:
    uv run python scripts/normalize_peaks.py \
        preprocess.zarr_root=/path/to/dataset.zarr \
        preprocess.species='[mouse]'
"""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from regrex.data.peak_normalization import normalize_peaks, plot_normalization_weights
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def run(cfg: dict) -> list[Path]:
    """Normalize configured species and return generated plot paths."""
    zarr_root = Path(cfg["zarr_root"])
    if not zarr_root.exists():
        msg = f"zarr_root does not exist: {zarr_root}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    configured_species = cfg["species"]
    species_list = [configured_species] if isinstance(configured_species, str) else list(configured_species)
    peak_threshold = float(cfg.get("peak_threshold", 0.0))
    gini_std_threshold = float(cfg.get("gini_std_threshold", 1.0))
    top_k_percent = float(cfg.get("top_k_percent", 0.01))
    chunk_size = int(cfg.get("chunk_size", 8192))

    plot_cfg = cfg.get("plot") or {}
    plot_enabled = bool(plot_cfg.get("enabled", True))
    plot_dpi = int(plot_cfg.get("dpi", 300))
    configured_plot_dir = plot_cfg.get("output_dir")
    plot_dir = Path(configured_plot_dir) if configured_plot_dir is not None else zarr_root.parent / "plots"

    plot_paths: list[Path] = []
    for species in species_list:
        normalize_peaks(
            zarr_root=zarr_root,
            species=str(species),
            peak_threshold=peak_threshold,
            gini_std_threshold=gini_std_threshold,
            top_k_percent=top_k_percent,
            chunk_size=chunk_size,
            inplace=True,
        )
        if plot_enabled:
            plot_path = plot_dir / f"{species}_peak_normalization_weights.png"
            plot_paths.append(
                plot_normalization_weights(
                    zarr_root=zarr_root,
                    species=str(species),
                    output_path=plot_path,
                    dpi=plot_dpi,
                )
            )

    return plot_paths


@hydra.main(version_base=None, config_path="../conf", config_name="config_normalize_peaks")
def main(cfg: DictConfig) -> None:
    run(OmegaConf.to_container(cfg.preprocess, resolve=True))  # type: ignore[arg-type]
    logger.info("Done.")


if __name__ == "__main__":
    main()
