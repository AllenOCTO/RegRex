"""Compute per-species specificity sidecar parquets from a built zarr.

Usage:
    uv run python scripts/compute_specificity.py \
        preprocess=specificity \
        preprocess.zarr_root=/path/to/dataset.zarr \
        preprocess.species='[Homo_sapiens]' \
        preprocess.method=gini \
        preprocess.rule=std \
        preprocess.std_threshold=1.0

``preprocess.zarr_root`` accepts either the dataset directory or the ``*.zarr`` store
inside it. By default each species' table is stored natively in the store at
``<species>/tables/specificity`` and registered in the dataset table inventory. Set
``preprocess.tables_dir`` to write the legacy ``<tables_dir>/<species>_specificity.parquet``
sidecar there instead (also registered).
"""

from __future__ import annotations

import hydra
import zarr
from omegaconf import DictConfig, OmegaConf

from regrex.data.dataset import resolve_store_path
from regrex.data.specificity import compute_specificity, write_specificity_parquet
from regrex.data.table_access import publish_native_table, resolve_table, resolve_tables_dir
from regrex.data.table_inventory import register_table
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import path_exists, rjoin

logger = setup_logger(__name__)


def resolve_output_paths(cfg: dict) -> tuple[str, list[str], dict[str, str | None]]:
    """Resolve the store, species, and per-species output parquet paths.

    Paths stay strings throughout: ``pathlib.Path`` mangles fsspec URLs
    (``gs://b/x`` -> ``gs:/b/x``), which would corrupt remote datasets.

    Args:
        cfg: Preprocess config with ``zarr_root``, ``species``, and optional ``tables_dir``.

    Returns:
        Tuple of (store path, species list, mapping of species to output parquet path). The
        path is ``None`` when ``tables_dir`` is unset: the table is then stored natively in
        the store rather than as a parquet sidecar.
    """
    store_path = resolve_store_path(cfg["zarr_root"])
    species = cfg["species"]
    species_list = [species] if isinstance(species, str) else list(species)
    if cfg.get("tables_dir") is None:
        return store_path, species_list, dict.fromkeys(species_list)
    tables_dir = resolve_tables_dir(store_path, cfg["tables_dir"])
    out_paths = {sp: rjoin(tables_dir, f"{sp}_specificity.parquet") for sp in species_list}
    return store_path, species_list, out_paths


def _existing_table_location(store_path: str, species: str, out_path: str | None) -> str | None:
    """Location of a specificity table that would be overwritten, or ``None``.

    A registered table whose file/group went missing counts as absent: there is nothing to overwrite.
    """
    if out_path is not None:
        return out_path if path_exists(out_path) else None
    try:
        ref = resolve_table(store_path, species, "specificity", verify=False)
    except FileNotFoundError:
        return None
    return ref.location if ref.exists else None


def run(cfg: dict) -> None:
    """Compute and write the specificity sidecar for each configured species."""
    # Accept either the dataset directory or the store path inside it.
    store_path, species_list, out_paths = resolve_output_paths(cfg)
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
        out_path = out_paths[species]
        existing = _existing_table_location(store_path, species, out_path)
        if existing is not None and not overwrite:
            msg = f"[{species}] {existing} already exists. Pass preprocess.overwrite=true to replace it."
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
        if out_path is None:
            # Native table; published (registered) only after it was written and read back.
            species_group = zarr.open_group(store_path, mode="a")[species]
            publish_native_table(
                store_path,
                species_group,  # type: ignore[arg-type]
                "specificity",
                df,
                produced_by="scripts/compute_specificity.py",
                provenance=meta,
            )
        else:
            write_specificity_parquet(df, meta, out_path)
            # Publish to the dataset inventory only after a successful write.
            register_table(
                store_path=store_path,
                species=species,
                kind="specificity",
                table_path=out_path,
                produced_by="scripts/compute_specificity.py",
            )


@hydra.main(version_base=None, config_path="../conf", config_name="config_specificity")
def main(cfg: DictConfig) -> None:
    run(OmegaConf.to_container(cfg.preprocess, resolve=True))  # type: ignore[arg-type]
    logger.info("Done.")


if __name__ == "__main__":
    main()
