"""Run metadata embedded in every checkpoint the training runner writes.

Each checkpoint carries, under :data:`RUN_METADATA_KEY`, the complete resolved run config and a
small provenance block: package and git versions, the seed, the accelerator, device count and
precision the run used, and the identity of the data it trained on (store path, species and a
:func:`data_digest`). :func:`read_run_metadata` reads the block back; checkpoint loaders attach
it to the loaded module as ``BaseModel.run_metadata``, which ``Model.training_config`` and
``Model.provenance`` expose. The block holds plain Python values only, so a checkpoint still
loads with ``torch.load(weights_only=True)``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from typing import Any, cast

import lightning as L
import torch
from omegaconf import DictConfig, OmegaConf

import regrex
from regrex.data.dataset import open_dataset
from regrex.data.lightning_datamodule import ZarrDataModule
from regrex.training.data_defaults import metadata_defaults
from regrex.utils.logger import setup_logger
from regrex.utils.versioning import get_git_info

logger = setup_logger(__name__)

RUN_METADATA_KEY = "regrex"
RUN_METADATA_VERSION = 1
# The keys of the ``data`` config node that identify what was trained on; loader settings
# (batch size, workers, augmentation) are deliberately not part of the identity.
DATA_IDENTITY_KEYS = ("zarr_root", "mode", "species", "split_config", "selection", "target_array")


def data_digest(data_config: Mapping[str, Any]) -> str:
    """Return a SHA-256 hex digest of the data identity in a resolved ``data`` config node.

    Only :data:`DATA_IDENTITY_KEYS` take part, as canonical JSON with sorted keys, so two runs
    on the same store, species, split, selection and target array share a digest whatever
    their loader settings, and a different split or selection changes it.
    """
    identity = {key: data_config[key] for key in DATA_IDENTITY_KEYS if key in data_config}
    canonical = json.dumps(identity, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def resolved_run_config(cfg: DictConfig) -> dict[str, Any]:
    """Return *cfg* resolved to plain values, without Hydra's own ``hydra`` node.

    That node describes where and how Hydra ran (job, sweep, search path), not the
    experiment; it may hold values Hydra fills only in a multirun. ``${hydra:...}``
    interpolations elsewhere in *cfg* still resolve through the active Hydra runtime.
    """
    experiment = OmegaConf.masked_copy(cfg, [str(key) for key in cfg if key != "hydra"])
    return cast(dict[str, Any], OmegaConf.to_container(experiment, resolve=True))


def read_run_metadata(checkpoint: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the run metadata block of a loaded checkpoint, or ``None`` when it has none.

    A block of another version is returned as is; readers compare ``version`` themselves.
    """
    block = checkpoint.get(RUN_METADATA_KEY)
    if block is None:
        return None
    if not isinstance(block, Mapping) or "training_config" not in block or "provenance" not in block:
        msg = f"Checkpoint key {RUN_METADATA_KEY!r} is not a run metadata block: {type(block).__name__}."
        logger.error(msg)
        raise ValueError(msg)
    return copy.deepcopy(dict(block))


class RunMetadata(L.Callback):
    """Write the run's resolved config and provenance into every checkpoint the trainer saves.

    ``config`` is resolved when the callback is created; ``provenance`` is completed on
    ``fit`` start, when the trainer's accelerator, device count and precision are known.
    ``extra`` adds caller-owned provenance entries (for example the Model's origin).
    """

    def __init__(self, cfg: DictConfig, *, extra: Mapping[str, Any] | None = None) -> None:
        self.config = resolved_run_config(cfg)
        self._extra = copy.deepcopy(dict(extra or {}))
        self.provenance: dict[str, Any] | None = None

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        data = self.config.get("data") or {}
        extra = copy.deepcopy(self._extra)
        datamodule = getattr(trainer, "datamodule", None)
        if isinstance(datamodule, ZarrDataModule):
            # Inspect declarations only: no DNA, target or annotation value scans. Resolve
            # at execution time so CLI replay never depends on an API-only provenance blob.
            defaults = {}
            for info in open_dataset(datamodule.zarr_root).species:
                if info.name not in datamodule.species:
                    continue
                applied = metadata_defaults(
                    (name for name in info.target_arrays if name not in info.target_metadata),
                    strand_declared=info.strand_variable is not None,
                )
                if applied:
                    defaults[info.name] = applied
                    logger.warning(
                        "Training [%s]: missing metadata; using defaults %s. Source data is unchanged.",
                        info.name,
                        applied,
                    )
            extra["defaults"] = defaults
        git = get_git_info()
        self.provenance = {
            "versions": {
                "regrex": regrex.__version__,
                "torch": str(torch.__version__),  # a TorchVersion is not a plain value
                "lightning": L.__version__,
                "git_commit": git["commit"],
                "git_dirty": git["dirty"],
            },
            "seed": self.config.get("seed"),
            "accelerator": type(trainer.accelerator).__name__,
            "devices": trainer.num_devices,
            "precision": str(trainer.precision),
            "data": {"path": data.get("zarr_root"), "species": data.get("species"), "digest": data_digest(data)},
            **extra,
        }

    @property
    def block(self) -> dict[str, Any]:
        """The block written to checkpoints; available once ``fit`` has started."""
        if self.provenance is None:
            msg = "RunMetadata.block is available once training has started (on_fit_start)."
            logger.error(msg)
            raise RuntimeError(msg)
        return {
            "version": RUN_METADATA_VERSION,
            "training_config": copy.deepcopy(self.config),
            "provenance": copy.deepcopy(self.provenance),
        }

    def on_save_checkpoint(self, trainer: L.Trainer, pl_module: L.LightningModule, checkpoint: dict[str, Any]) -> None:
        checkpoint[RUN_METADATA_KEY] = self.block
