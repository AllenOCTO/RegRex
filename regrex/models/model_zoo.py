"""Unified model zoo: a single entry point for loading any model.

:func:`load_model` resolves a reference to a :class:`BaseModel`, dispatching on
what the reference is:

- a **registered name** (see :func:`list_models`) — a zoo name for one of the
  bundled ``conf/checkpoint/`` loader descriptors, listed in
  ``conf/checkpoint/zoo/aliases.yaml``;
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

To share a new model via the zoo, add a loader descriptor to ``conf/checkpoint/``
and a zoo name for it to ``conf/checkpoint/zoo/aliases.yaml``. The same
descriptor can be selected into the finetune configs with
``checkpoint@finetuning.pretrained_model=<descriptor>``.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import yaml
from omegaconf import DictConfig, OmegaConf

from regrex.models import checkpoint_utils
from regrex.models.base import BaseModel
from regrex.models.checkpoint_utils import DEFAULT_CACHE_DIR
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------
_REQUIRED_FIELDS = {"description", "architecture", "source", "path"}

_CHECKPOINT_GROUP = "checkpoint"
_ALIASES_FILE = ("zoo", "aliases.yaml")
_ALIAS_REQUIRED_FIELDS = {"checkpoint", "description"}
_ALIAS_OPTIONAL_FIELDS = {"private"}

# Loader targets a zoo name may select, with the keyword arguments load_model()
# controls for each at call time. A descriptor must not set them.
_PRETRAINED_TARGET = "regrex.models.checkpoint_utils.load_model_from_pretrained"
_CHECKPOINT_TARGET = "regrex.models.model_zoo._load_checkpoint_source"
_CALL_TIME_KWARGS = {
    _PRETRAINED_TARGET: frozenset({"token"}),
    _CHECKPOINT_TARGET: frozenset({"device", "cache_dir", "s3_kwargs", "hf_token"}),
}


@dataclass(frozen=True)
class _CheckpointAlias:
    """A zoo name for one bundled ``conf/checkpoint/`` loader descriptor.

    ``descriptor`` is the descriptor file's content, unchanged: it is
    instantiated exactly as the finetune configs instantiate it, so zoo
    metadata (``description``, ``private``) never reaches the loader.
    """

    checkpoint: str
    description: str
    descriptor: DictConfig


def _load_bundled_registry() -> dict[str, _CheckpointAlias]:
    """Read the bundled zoo names and resolve each to its checkpoint descriptor.

    Configs are located through the common packaged-config discovery, so the
    registry works from an installed wheel as well as a source checkout.

    Raises
    ------
    FileNotFoundError
        If the alias index or a referenced descriptor is missing.
    ValueError
        If the alias index or a descriptor is malformed, or a descriptor uses a
        loader that zoo names cannot select.
    """
    from regrex._config import _config_root

    group = _config_root().joinpath(_CHECKPOINT_GROUP)
    index = group.joinpath(*_ALIASES_FILE)
    index_label = f"{_CHECKPOINT_GROUP}/{'/'.join(_ALIASES_FILE)}"
    raw_aliases = yaml.safe_load(index.read_text(encoding="utf-8"))
    if not isinstance(raw_aliases, dict) or not raw_aliases:
        msg = f"Model zoo index {index_label} must be a non-empty mapping from names to entries."
        logger.error(msg)
        raise ValueError(msg)

    registry: dict[str, _CheckpointAlias] = {}
    for name, entry in raw_aliases.items():
        if not isinstance(entry, dict):
            msg = f"Model '{name}' in {index_label} must be a mapping, got {type(entry).__name__}."
            logger.error(msg)
            raise ValueError(msg)
        missing = _ALIAS_REQUIRED_FIELDS - set(entry)
        unknown = set(entry) - _ALIAS_REQUIRED_FIELDS - _ALIAS_OPTIONAL_FIELDS
        if missing or unknown:
            msg = f"Model '{name}' in {index_label} has missing fields {missing or '{}'} and unknown fields {unknown or '{}'}."
            logger.error(msg)
            raise ValueError(msg)

        checkpoint = entry["checkpoint"]
        descriptor_file = group.joinpath(f"{checkpoint}.yaml")
        if not descriptor_file.is_file():
            msg = f"Model '{name}' in {index_label} selects missing descriptor {_CHECKPOINT_GROUP}/{checkpoint}.yaml."
            logger.error(msg)
            raise FileNotFoundError(msg)
        descriptor = OmegaConf.create(descriptor_file.read_text(encoding="utf-8"))
        _validate_alias_descriptor(name, checkpoint, descriptor)
        registry[name] = _CheckpointAlias(
            checkpoint=checkpoint, description=entry["description"], descriptor=cast(DictConfig, descriptor)
        )
    return registry


def _validate_alias_descriptor(name: str, checkpoint: str, descriptor: object) -> None:
    """Check that a zoo name can load *descriptor* with its call-time arguments."""
    label = f"Descriptor {_CHECKPOINT_GROUP}/{checkpoint}.yaml (model '{name}')"
    if not isinstance(descriptor, DictConfig) or "_target_" not in descriptor:
        msg = f"{label} must be a mapping with a _target_."
        logger.error(msg)
        raise ValueError(msg)
    target = descriptor["_target_"]
    if target not in _CALL_TIME_KWARGS:
        msg = f"{label} uses loader {target!r}; zoo names support: {', '.join(sorted(_CALL_TIME_KWARGS))}."
        logger.error(msg)
        raise ValueError(msg)
    reserved = _CALL_TIME_KWARGS[target] & set(descriptor)
    if reserved:
        msg = f"{label} sets call-time arguments {sorted(reserved)}; load_model() supplies these."
        logger.error(msg)
        raise ValueError(msg)
    if target == _PRETRAINED_TARGET and descriptor.get("source", "huggingface") != "huggingface":
        msg = f"{label} uses source {descriptor['source']!r}; zoo names support only source 'huggingface'."
        logger.error(msg)
        raise ValueError(msg)


def _load_registry(path: Path) -> dict[str, dict]:
    """Read a user-supplied YAML registry file and validate entries.

    This backs the ``registry_path`` argument. Each top-level key
    is a model name; its entry has ``description``, ``architecture``,
    ``source`` (``pretrained`` or ``checkpoint``) and ``path`` (a HuggingFace
    repo ID or ``s3://`` URI), plus an optional ``private`` flag. See
    :func:`_load_registered` for how entries load.

    Raises
    ------
    ValueError
        If the registry file is empty, not a mapping, or any model entry is
        not a mapping or is missing required fields.
    """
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
    """Return ``{name: description}`` for every registered model.

    Parameters
    ----------
    registry_path
        Read this YAML registry file instead of the bundled zoo names.
    """
    if registry_path is not None:
        return {name: entry["description"] for name, entry in _load_registry(registry_path).items()}
    return {name: alias.description for name, alias in _load_bundled_registry().items()}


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

    1. **Registered model** (see :func:`list_models`) — loaded by
       instantiating its ``conf/checkpoint/`` descriptor (or, with
       *registry_path*, dispatched by the file entry's ``source``).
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
        Read registered names from this YAML registry file instead of
        the bundled zoo names (see :func:`_load_registry` for its schema).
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

    registry: dict[str, dict] | dict[str, _CheckpointAlias] = (
        _load_bundled_registry() if registry_path is None else _load_registry(registry_path)
    )
    cache = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR

    if name in registry:
        entry = registry[name]
        if isinstance(entry, _CheckpointAlias):
            model = _load_checkpoint_alias(
                entry, name, cache=cache, device=device, s3_kwargs=s3_kwargs, hf_token=hf_token
            )
        else:
            model = _load_registered(entry, name, cache=cache, device=device, s3_kwargs=s3_kwargs, hf_token=hf_token)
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
def _load_checkpoint_alias(
    alias: _CheckpointAlias,
    name: str,
    *,
    cache: Path,
    device: str | None,
    s3_kwargs: dict | None,
    hf_token: str | None,
) -> BaseModel:
    """Instantiate a zoo name's checkpoint descriptor with call-time arguments.

    The descriptor is instantiated as a partial, exactly as written, and then
    called with the arguments :data:`_CALL_TIME_KWARGS` assigns to its loader:

    - ``load_model_from_pretrained`` (native foundation weights) receives the
      resolved HuggingFace ``token``;
    - :func:`_load_checkpoint_source` (a Lightning ``.ckpt`` in a HuggingFace
      repo or S3) receives ``device``, ``cache_dir``, ``s3_kwargs`` and
      ``hf_token``.

    Call-time arguments bypass OmegaConf, so objects such as a botocore
    ``Config`` in *s3_kwargs* reach the loader unchanged. Loader errors
    propagate; no other source is tried.
    """
    import hydra.utils

    target = alias.descriptor["_target_"]
    if target == _PRETRAINED_TARGET:
        from regrex.hub.auth import get_hf_token

        call_kwargs: dict[str, object] = {"token": get_hf_token(hf_token)}
    else:
        call_kwargs = {"device": device, "cache_dir": cache, "s3_kwargs": s3_kwargs, "hf_token": hf_token}

    logger.info(f"Loading model '{name}' from checkpoint descriptor '{alias.checkpoint}'")
    loader = hydra.utils.instantiate(alias.descriptor, _partial_=True, _convert_="all")
    return cast(BaseModel, loader(**call_kwargs))


def _load_registered(
    entry: dict,
    name: str,
    *,
    cache: Path,
    device: str | None,
    s3_kwargs: dict | None,
    hf_token: str | None,
) -> BaseModel:
    """Dispatch a registry-file entry to the loader matching its ``source``.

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
        return _load_checkpoint_source(path, device=device, cache_dir=cache, s3_kwargs=s3_kwargs, hf_token=hf_token)

    msg = f"Unsupported source '{source}' for model '{name}' in registry. Expected 'pretrained' or 'checkpoint'."
    logger.error(msg)
    raise ValueError(msg)


def _load_checkpoint_source(
    path: str,
    *,
    device: str | None = None,
    cache_dir: str | Path | None = None,
    s3_kwargs: dict | None = None,
    hf_token: str | None = None,
) -> BaseModel:
    """Load a registered Lightning ``.ckpt`` from its fixed remote source.

    An ``s3://`` URI is downloaded from S3; anything else is a HuggingFace repo
    ID. Unlike :func:`load_model`, *path* is never looked up as a registered
    name or a local file, so a registered source cannot be replaced by a file
    in the working directory. Checkpoint descriptors in ``conf/checkpoint/``
    target this loader; the architecture is auto-detected from the checkpoint.
    """
    cache = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
    if path.startswith("s3://"):
        return checkpoint_utils.load_lightning_checkpoint(
            checkpoint_utils.download_from_s3(path, cache_dir=cache, s3_kwargs=s3_kwargs), device=device
        )
    return checkpoint_utils.load_hf_checkpoint(path, token=hf_token, cache_dir=cache, device=device)
