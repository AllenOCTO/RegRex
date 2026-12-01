"""Synthetic inputs for public ``Training.run`` tests: split stores, reduced-width model configs, bounded runs.

``tests/experiments/test_training_run.py``, ``tests/integration/test_gpu_public_workflows.py`` and the
DDP rank script ``tests/integration/training_run_witness.py`` build their runs from these. The helpers
only build inputs; each test computes its own expectations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

import regrex as rr
from regrex._config import _config_path
from regrex.data.storage.annotation_access import add_split
from regrex.data.storage.target_storage import publish_target_metadata
from tests.data.store_helpers import make_store

SPECIES = "human"
SPLIT = "fold_0"
CPU_FP32 = ("trainer.accelerator=cpu", "trainer.precision=32")
# No progress or summary output, no pinned memory and no plotting callbacks (they log to W&B only).
QUIET = (
    "trainer.enable_progress_bar=false",
    "trainer.enable_model_summary=false",
    "data.pin_memory=false",
    "matmul_precision=null",
    "callbacks.correlation_heatmap=null",
    "callbacks.visualize_tracks=null",
)


def split_data(
    root: Path,
    name: str,
    *,
    n_train: int,
    n_val: int,
    input_length: int,
    output_bins: int,
    tracks: Sequence[str],
) -> tuple[str, rr.Data]:
    """Write a synthetic continuous-target store at ``root/<name>.zarr`` and return it with its Data.

    The ``fold_0`` split puts the first ``n_train`` rows in training and the remaining ``n_val`` in
    validation; the returned Data selects the species and that split.
    """
    store = make_store(
        root / f"{name}.zarr",
        species=SPECIES,
        n_sequences=n_train + n_val,
        input_length=input_length,
        output_bins=output_bins,
        track_ids=tracks,
    )
    add_split(store, SPECIES, SPLIT, ["train"] * n_train + ["val"] * n_val, description="Synthetic fold.")
    publish_target_metadata(store, SPECIES, {"target": {"kind": "continuous"}})
    return store, rr.Data(store).select(species=SPECIES).split(SPLIT)


def reduced_model_config(root: Path, model: str, values: Mapping[str, Any]) -> Path:
    """Write the packaged ``model/<model>.yaml`` with *values* replaced as ``model/tiny_<model>.yaml``.

    Returns the config directory, ``root/conf``, to pass as ``config_dirs``. *values* carries the
    reduced width and the geometry the data needs, for example ``input_length`` and ``output_bins``.
    """
    config = yaml.safe_load((Path(_config_path()) / "model" / f"{model}.yaml").read_text())
    directory = root / "conf" / "model"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"tiny_{model}.yaml").write_text(yaml.safe_dump({**config, **values}))
    return root / "conf"


def bounded_overrides(*, cpu: bool, devices: int = 1, trainer: str | None = None) -> tuple[str, ...]:
    """Hydra overrides for a short test run: no W&B logger, no plotting callbacks, no progress output.

    Args:
        cpu: Pin the run to the CPU in fp32; otherwise the packaged trainer's device and precision apply.
        devices: ``trainer.devices``.
        trainer: A packaged ``trainer/`` setup to select first, for example ``"ddp"``.
    """
    return (
        "~logger",
        *((f"trainer={trainer}",) if trainer is not None else ()),
        *(CPU_FP32 if cpu else ()),
        f"trainer.devices={devices}",
        *QUIET,
    )
