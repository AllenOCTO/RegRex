"""Compute per-species specificity tables from a built zarr.

Usage:
    uv run python scripts/compute_specificity.py \
        preprocess=specificity \
        preprocess.zarr_root=/path/to/dataset.zarr \
        preprocess.species='[Homo_sapiens]' \
        preprocess.method=gini \
        preprocess.rule=std \
        preprocess.std_threshold=1.0

``preprocess.zarr_root`` accepts either the dataset directory or the ``*.zarr`` store inside it.
Each species' table is stored natively in the store at ``<species>/tables/specificity`` and
registered in the dataset table inventory.
"""

from __future__ import annotations

import hydra
import zarr
from omegaconf import DictConfig, OmegaConf

from regrex.data.dataset import resolve_store_path
from regrex.data.specificity import compute_specificity
from regrex.data.table_access import publish_native_table, resolve_table
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import path_exists

logger = setup_logger(__name__)


def _resolve_species(cfg: dict) -> tuple[str, list[str]]:
    """The store path and species list from a preprocess config.

    Paths stay strings throughout: ``pathlib.Path`` mangles fsspec URLs
    (``gs://b/x`` -> ``gs:/b/x``), which would corrupt remote datasets.
    """
    store_path = resolve_store_path(cfg["zarr_root"])
    species = cfg["species"]
    species_list = [species] if isinstance(species, str) else list(species)
    return store_path, species_list


def _already_registered(store_path: str, species: str) -> bool:
    """True when this species already has a registered (native) specificity table."""
    try:
        resolve_table(store_path, species, "specificity", verify=False)
    except FileNotFoundError:
        return False
    return True


def run(cfg: dict) -> None:
    """Compute and publish the specificity table for each configured species."""
    store_path, species_list = _resolve_species(cfg)
    if not path_exists(store_path):
        msg = f"zarr_root does not exist: {store_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    method = str(cfg.get("method", "gini"))
    rule = str(cfg.get("rule", "std"))
    std_threshold = float(cfg.get("std_threshold", 1.0))
    aggregator = str(cfg.get("aggregator", "mean_all"))
    chunk_size = int(cfg.get("chunk_size", 8192))
    overwrite = bool(cfg.get("overwrite", False))

    for species in species_list:
        if _already_registered(store_path, species) and not overwrite:
            msg = (
                f"[{species}] a specificity table is already registered. Pass preprocess.overwrite=true to replace it."
            )
            logger.error(msg)
            raise FileExistsError(msg)

        df, meta = compute_specificity(
            zarr_root=store_path,
            species=species,
            method=method,  # type: ignore[arg-type]
            rule=rule,  # type: ignore[arg-type]
            std_threshold=std_threshold,
            aggregator=aggregator,  # type: ignore[arg-type]
            chunk_size=chunk_size,
        )
        # Published (registered) only after it was written and read back.
        species_group = zarr.open_group(store_path, mode="a")[species]
        publish_native_table(
            store_path,
            species_group,  # type: ignore[arg-type]
            "specificity",
            df,
            produced_by="scripts/compute_specificity.py",
            provenance=meta,
        )


@hydra.main(version_base=None, config_path="../conf", config_name="config_specificity")
def main(cfg: DictConfig) -> None:
    run(OmegaConf.to_container(cfg.preprocess, resolve=True))  # type: ignore[arg-type]
    logger.info("Done.")


if __name__ == "__main__":
    main()
