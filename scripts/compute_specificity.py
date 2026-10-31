"""Compute per-species specificity and write it into the ``sequences`` annotation.

Usage:
    uv run python scripts/compute_specificity.py \
        preprocess=specificity \
        preprocess.zarr_root=/path/to/dataset.zarr \
        preprocess.species='[Homo_sapiens]' \
        preprocess.method=gini \
        preprocess.rule=std \
        preprocess.std_threshold=1.0

``preprocess.zarr_root`` accepts either the dataset directory or the ``*.zarr`` store inside it.
Each species' scores are written as the ``specificity_score`` and ``is_specific`` variables of its
``sequences`` annotation (see :mod:`regrex.data.storage.annotations`); pass ``preprocess.overwrite=true`` to
replace them.
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig, OmegaConf

from regrex.data.storage.annotation_access import set_annotation_variables
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import AnnotationVariable
from regrex.data.storage.dataset import resolve_store_path
from regrex.data.storage.specificity import compute_specificity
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


def _already_has_specificity(store_path: str, species: str) -> bool:
    """True when this species' ``sequences`` annotation already carries specificity scores."""
    ref = resolve(store_path, species, "sequences", verify=False)
    return "specificity_score" in ref.dataset().data_vars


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
        if _already_has_specificity(store_path, species) and not overwrite:
            msg = (
                f"[{species}] specificity_score is already registered in the sequence annotation. "
                "Pass preprocess.overwrite=true to replace it."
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

        ref = resolve(store_path, species, "sequences", verify=False)
        n_rows = int(ref.dataset().sizes[ref.axis.dim])
        if len(df) != n_rows:
            msg = f"[{species}] specificity scores cover {len(df)} rows but the sequence annotation has {n_rows}."
            logger.error(msg)
            raise ValueError(msg)

        variables = {
            "specificity_score": AnnotationVariable(
                df["specificity"].to_numpy(),
                description=(
                    f"Specificity score computed via the {method!r} method over targets "
                    f"({aggregator!r}); rule={rule!r} flags scores above {meta['score_threshold']:.6g} "
                    "as specific (see is_specific)."
                ),
                attrs={
                    "method": method,
                    "rule": rule,
                    "std_threshold": std_threshold,
                    "threshold": meta["score_threshold"],
                    "aggregator": aggregator,
                    "source": "target",
                },
            ),
            "is_specific": AnnotationVariable(
                df["is_specific"].to_numpy(),
                description=(
                    f"True where specificity_score exceeds the {rule!r} threshold ({meta['score_threshold']:.6g})."
                ),
                attrs={
                    "method": method,
                    "rule": rule,
                    "std_threshold": std_threshold,
                    "threshold": meta["score_threshold"],
                    "source": "specificity_score",
                },
            ),
        }
        set_annotation_variables(
            store_path,
            species,
            "sequences",
            variables,
            produced_by="scripts/compute_specificity.py",
            overwrite=overwrite,
        )
        logger.info(
            f"[{species}] wrote specificity_score/is_specific to the sequence annotation "
            f"({meta['n_specific']}/{meta['n_total']} specific)."
        )


@hydra.main(version_base=None, config_path="../conf", config_name="config_specificity")
def main(cfg: DictConfig) -> None:
    run(OmegaConf.to_container(cfg.preprocess, resolve=True))  # type: ignore[arg-type]
    logger.info("Done.")


if __name__ == "__main__":
    main()
