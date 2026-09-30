"""Unified model zoo: a single entry point for loading any model.

:func:`load_model` resolves a reference to a :class:`BaseModel`, dispatching on
what the reference is:

- a **registered name** (see :func:`list_models`) — the registry lives in
  ``regrex/models/model_zoo.yaml`` and each entry declares its
  ``source`` (``pretrained`` or ``checkpoint``);
- an **S3 URI** (``s3://bucket/key.ckpt``);
- a **local Lightning checkpoint** (``path/to/my.ckpt``);
- a **HuggingFace repo ID** (``org/model``) not in the registry.

This module only resolves the reference; loading lives in
:mod:`regrex.models.checkpoint_utils`. All checkpoint-based paths share one
primitive — :func:`~regrex.models.checkpoint_utils.load_lightning_checkpoint`
auto-detects the architecture from the checkpoint and dispatches to the matching
``load_<arch>_from_lightning_checkpoint`` loader::

    from regrex.models import load_model
    model = load_model("BG-human-dilatedCNN")          # registry name
    model = load_model("path/to/my.ckpt")              # local checkpoint
    model = load_model("AllenInstitute/BG-human")      # HuggingFace repo ID

To share a new model via the zoo, add an entry to ``model_zoo.yaml``. The
train/finetune entrypoints use a separate Hydra-based construction path
(``hydra.utils.instantiate(cfg.model)`` with configs under ``conf/model/``).
"""

from importlib.resources import files
from pathlib import Path
from typing import Literal

import yaml

from regrex.models import checkpoint_utils
from regrex.models.base import BaseModel
from regrex.models.checkpoint_utils import DEFAULT_CACHE_DIR
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

REGISTRY_PATH = Path(str(files("regrex.models") / "model_zoo.yaml"))


# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------
_REQUIRED_FIELDS = {"description", "architecture", "source", "path"}


def _load_registry(path: Path | None = None) -> dict[str, dict]:
    """Read the YAML model registry and validate entries.

    Raises
    ------
    ValueError
        If the registry file is empty, not a mapping, or any model entry is
        not a mapping or is missing required fields.
    """
    path = path or REGISTRY_PATH
    with open(path) as f:
        raw_registry = yaml.safe_load(f)
    if raw_registry is None:
        raise ValueError(f"Model registry {path} is empty.")
    if not isinstance(raw_registry, dict):
        raise ValueError(
            f"Model registry {path} must be a mapping from names to entries, got {type(raw_registry).__name__}."
        )
    registry: dict[str, dict] = {}
    for name, entry in raw_registry.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Model '{name}' in {path} must be a mapping, got {type(entry).__name__}.")
        missing = _REQUIRED_FIELDS - set(entry)
        if missing:
            msg = f"Model '{name}' in {path} is missing fields: {missing}"
            logger.error(msg)
            raise ValueError(msg)
        registry[name] = entry
    return registry


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def list_models(registry_path: Path | None = None) -> dict[str, str]:
    """Return ``{name: description}`` for every registered model."""
    registry = _load_registry(registry_path)
    return {name: entry["description"] for name, entry in registry.items()}


def load_model(
    name: str,
    *,
    device: str | None = None,
    mode: Literal["eval", "train"] = "eval",
    cache_dir: str | Path | None = None,
    registry_path: Path | None = None,
    s3_kwargs: dict | None = None,
    hf_token: str | None = None,
) -> BaseModel:
    """Load a model from any source through a single entry point.

    *name* is resolved in this order:

    1. **Registered model** (see :func:`list_models`) — dispatched by the
       entry's ``source`` (``pretrained`` or ``checkpoint``).
    2. **S3 URI** (``s3://bucket/key.ckpt``) — downloaded, then loaded with the
       architecture auto-detected from the checkpoint.
    3. **Local checkpoint** (an existing ``.ckpt`` file) — loaded with the
       architecture auto-detected from the checkpoint.
    4. **HuggingFace repo ID** (``org/model``) — the repo's ``.ckpt`` is
       downloaded and loaded with the architecture auto-detected. Enables
       loading private models that are not in the public registry.

    Parameters
    ----------
    name
        Registered model name, ``s3://`` URI, local ``.ckpt`` path, or
        HuggingFace repo ID (e.g. ``"AllenInstitute/BG-human-dilatedCNN"``).
    device
        Map checkpoint weights to this device (e.g. ``"cpu"``, ``"cuda:0"``).
    mode
        Mode the returned model is put in: ``"eval"`` (default) for
        inference, or ``"train"`` when loading a model to continue training.
        Explicit so callers don't silently get eval mode.
    cache_dir
        Local directory for caching downloaded checkpoints.
        Defaults to ``~/.cache/regrex/model_zoo/``.
    registry_path
        Override the default YAML registry file.
    s3_kwargs
        Extra keyword arguments forwarded to ``boto3.client("s3", ...)``.
        Useful for passing credentials, e.g.
        ``{"aws_access_key_id": "...", "aws_secret_access_key": "..."}``.
    hf_token
        HuggingFace Hub token for accessing private models.
        Resolution order: explicit arg → ``HF_TOKEN`` env var → anonymous.

    Returns
    -------
    BaseModel in the requested *mode* (eval by default), moved to *device* when given.
    """
    if mode not in ("eval", "train"):
        msg = f"Invalid mode {mode!r}. Expected 'eval' or 'train'."
        logger.error(msg)
        raise ValueError(msg)

    registry = _load_registry(registry_path)
    cache = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR

    if name in registry:
        model = _load_registered(
            registry[name], name, cache=cache, device=device, s3_kwargs=s3_kwargs, hf_token=hf_token
        )
    elif name.startswith("s3://"):
        model = checkpoint_utils.load_lightning_checkpoint(
            checkpoint_utils.download_from_s3(name, cache_dir=cache, s3_kwargs=s3_kwargs), device=device
        )
    elif Path(name).expanduser().is_file():
        model = checkpoint_utils.load_lightning_checkpoint(Path(name).expanduser(), device=device)
    elif name.endswith(".ckpt"):
        msg = f"Local checkpoint '{name}' does not exist."
        logger.error(msg)
        raise FileNotFoundError(msg)
    elif "/" in name:
        logger.info(f"Model '{name}' not in registry; treating as a HuggingFace repo ID")
        model = checkpoint_utils.load_hf_checkpoint(name, token=hf_token, cache_dir=cache, device=device)
    else:
        available = ", ".join(sorted(registry))
        msg = (
            f"Unknown model '{name}'. Not a registered name, S3 URI, local .ckpt path, "
            f"or HuggingFace repo ID. Available models: {available}"
        )
        logger.error(msg)
        raise ValueError(msg)

    model.train(mode == "train")
    if device is not None:
        model.to(device)
    return model


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _load_registered(
    entry: dict,
    name: str,
    *,
    cache: Path,
    device: str | None,
    s3_kwargs: dict | None,
    hf_token: str | None,
) -> BaseModel:
    """Dispatch a registry entry to the loader matching its ``source``.

    ``source`` values describe the artifact format:

    - ``pretrained`` — native foundation weights loaded via the architecture
      wrapper's ``from_pretrained`` (e.g. the public Enformer/Borzoi models).
    - ``checkpoint`` — a Lightning ``.ckpt`` (what
      :func:`~regrex.hub.push.push_to_hub` produces). Its location is
      inferred from ``path``: an ``s3://`` URI is downloaded from S3, otherwise
      ``path`` is treated as a HuggingFace repo ID.
    """
    source = entry["source"]
    architecture = entry["architecture"]
    path = entry["path"]

    if source == "pretrained":
        return checkpoint_utils.load_pretrained_weights(architecture, path, token=hf_token)
    if source == "checkpoint":
        if path.startswith("s3://"):
            return checkpoint_utils.load_lightning_checkpoint(
                checkpoint_utils.download_from_s3(path, cache_dir=cache, s3_kwargs=s3_kwargs), device=device
            )
        return checkpoint_utils.load_hf_checkpoint(path, token=hf_token, cache_dir=cache, device=device)

    msg = f"Unsupported source '{source}' for model '{name}' in registry. Expected 'pretrained' or 'checkpoint'."
    logger.error(msg)
    raise ValueError(msg)
