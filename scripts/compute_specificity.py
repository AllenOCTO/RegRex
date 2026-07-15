"""Compute per-species specificity sidecar parquets from a built zarr.

Usage:
    uv run python scripts/compute_specificity.py \
        preprocess=specificity \
        preprocess.zarr_root=/path/to/dataset.zarr \
        preprocess.species='[Homo_sapiens]' \
        preprocess.method=gini \
        preprocess.rule=std \
        preprocess.std_threshold=1.0

The output is ``<zarr_root>.parent/tables/<species>_specificity.parquet`` for
each species (override via ``preprocess.tables_dir``).
"""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from regrex.data.specificity import compute_specificity, write_specificity_parquet
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def run(cfg: dict) -> None:
    """Compute and write the specificity sidecar for each configured species."""
    zarr_root = Path(cfg["zarr_root"])
    if not zarr_root.exists():
        msg = f"zarr_root does not exist: {zarr_root}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    species = cfg["species"]
    species_list = [species] if isinstance(species, str) else list(species)
    tables_dir = cfg.get("tables_dir")
    tables_dir = Path(tables_dir) if tables_dir is not None else zarr_root.parent / "tables"

    method = str(cfg.get("method", "gini"))
    rule = str(cfg.get("rule", "std"))
    std_threshold = float(cfg.get("std_threshold", 1.0))
    aggregator = str(cfg.get("aggregator", "mean_all"))
    chunk_size = int(cfg.get("chunk_size", 8192))
    overwrite = bool(cfg.get("overwrite", False))

    for species in species_list:
        out_path = tables_dir / f"{species}_specificity.parquet"
        if out_path.exists() and not overwrite:
            msg = f"[{species}] {out_path} already exists. Pass preprocess.overwrite=true to replace it."
            logger.error(msg)
            raise FileExistsError(msg)

        df, meta = compute_specificity(
            zarr_root=zarr_root,
            species=species,
            method=method,  # type: ignore[arg-type]
            rule=rule,  # type: ignore[arg-type]
            std_threshold=std_threshold,
            aggregator=aggregator,  # type: ignore[arg-type]
            chunk_size=chunk_size,
        )
        write_specificity_parquet(df, meta, out_path)


@hydra.main(version_base=None, config_path="../conf", config_name="config_specificity")
def main(cfg: DictConfig) -> None:
    run(OmegaConf.to_container(cfg.preprocess, resolve=True))  # type: ignore[arg-type]
    logger.info("Done.")


if __name__ == "__main__":
    main()
