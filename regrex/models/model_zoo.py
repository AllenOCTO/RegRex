"""Unified model zoo: a single entry point for loading any model.

:func:`load_model` resolves a reference to a :class:`BaseModel`, dispatching on
what the reference is:

- a **registered name** (see :func:`list_models`) — a zoo name for one of the
  bundled ``conf/checkpoint/`` loader descriptors, listed in
  ``conf/checkpoint/zoo/aliases.yaml``;
- a **checkpoint config** — a ``conf/checkpoint/`` option such as ``enformer_official``;
- an **S3 URI** (``s3://bucket/key.ckpt``);
- a **HuggingFace repo ID** (``org/model``) not in the registry;
- a **local Lightning checkpoint** (``./my.ckpt`` or an absolute path).

The order and its Hugging Face ambiguity rule live in one place,
:mod:`regrex.models._checkpoint_reference`.
All checkpoint-based paths share one primitive — :func:`_load_local_checkpoint`
auto-detects the architecture from the checkpoint and dispatches to the matching
``load_<arch>_from_lightning_checkpoint`` loader::

    from regrex.models import load_model
    model = load_model("BG-human-dilatedCNN")          # registry name
    model = load_model("./path/to/my.ckpt")            # local checkpoint
    model = load_model("AllenInstitute/BG-human")      # HuggingFace repo ID

To share a new model via the zoo, add a loader descriptor to ``conf/checkpoint/``
and a zoo name for it to ``conf/checkpoint/zoo/aliases.yaml``. The same
descriptor can be selected into the finetune configs with
``checkpoint@finetuning.pretrained_model=<descriptor>``.
"""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal, cast

import yaml
from omegaconf import DictConfig, OmegaConf

from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.models._checkpoint_reference import CheckpointSource

logger = setup_logger(__name__)

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "regrex" / "model_zoo"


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
    checkpoint_source: "CheckpointSource" = "auto",
    device: str | None = None,
    mode: Literal["eval", "train"] = "eval",
    cache_dir: str | Path | None = None,
    registry_path: Path | None = None,
    s3_kwargs: dict | None = None,
    hf_token: str | None = None,
) -> BaseModel:
    """Load a model from any source through a single entry point.

    With ``checkpoint_source="auto"`` (the default), *name* is resolved in this
    order; the first match is final:

    1. **Registered model** (see :func:`list_models`) — loaded by
       instantiating its ``conf/checkpoint/`` descriptor (or, with
       *registry_path*, dispatched by the file entry's ``source``).
    2. **Checkpoint config** (a ``conf/checkpoint/`` option) — its descriptor
       is loaded with the same call-time arguments as a registered name.
    3. **S3 URI** (``s3://bucket/key.ckpt``) — downloaded, then loaded with the
       architecture auto-detected from the checkpoint.
    4. **HuggingFace repo ID** — probed on the Hub; the repo's ``.ckpt`` is
       downloaded and loaded with the architecture auto-detected. Enables
       loading private models that are not in the public registry.
    5. **Local checkpoint** — an existing file, loaded with the architecture
       auto-detected from the checkpoint.

    A bare or single-slash name (``best.ckpt``, ``runs/best.ckpt``) is a valid
    repo ID and is probed on the Hub first; any probe error propagates and no
    same-named local file is used. Pass ``checkpoint_source="local"``, or write
    ``./best.ckpt`` or an absolute path, to skip the Hub.

    Parameters
    ----------
    name
        Registered model name, ``checkpoint/`` config option, ``s3://`` URI,
        HuggingFace repo ID (e.g. ``"AllenInstitute/BG-human-dilatedCNN"``),
        or local checkpoint path.
    checkpoint_source
        ``"auto"`` (default) tries the sources above in order. ``"zoo"``,
        ``"config"``, ``"s3"``, ``"huggingface"`` or ``"local"`` reads *name* as
        that source only and fails if it does not fit; no other source is tried.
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

    Raises
    ------
    FileNotFoundError
        If no source matches, or ``checkpoint_source="local"`` names no file.
    huggingface_hub.errors.HfHubHTTPError, OSError
        Any Hugging Face probe, listing or download failure, unchanged — for
        example ``RepositoryNotFoundError`` or ``GatedRepoError``.
    ValueError
        If *mode* or *checkpoint_source* is invalid, *name* does not fit an
        explicit *checkpoint_source*, a registry is malformed, or a Hugging Face
        repo has no ``.ckpt`` file.
    """
    from regrex.models._checkpoint_reference import _load_checkpoint_reference, _resolve_checkpoint_reference

    if mode not in ("eval", "train"):
        msg = f"Invalid mode {mode!r}. Expected 'eval' or 'train'."
        logger.error(msg)
        raise ValueError(msg)

    registry = None if registry_path is None else _load_registry(registry_path)
    reference = _resolve_checkpoint_reference(
        name, checkpoint_source=checkpoint_source, registry=registry, hf_token=hf_token
    )
    model = _load_checkpoint_reference(
        reference, registry=registry, cache_dir=cache_dir, device=device, s3_kwargs=s3_kwargs, hf_token=hf_token
    )

    model.train(mode == "train")
    if device is not None:
        model.to(device)
    return model


# ---------------------------------------------------------------------------
# Internal helpers — one place for each loading concern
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
    logger.info(f"Loading model '{name}' from checkpoint descriptor '{alias.checkpoint}'")
    return _call_checkpoint_loader(alias.descriptor, cache=cache, device=device, s3_kwargs=s3_kwargs, hf_token=hf_token)


def _call_checkpoint_loader(
    descriptor: DictConfig,
    *,
    cache: Path,
    device: str | None,
    s3_kwargs: dict | None,
    hf_token: str | None,
) -> BaseModel:
    """Instantiate a ``conf/checkpoint/`` descriptor with the call-time arguments its loader takes.

    A loader in :data:`_CALL_TIME_KWARGS` receives exactly its listed arguments
    (see :func:`_load_checkpoint_alias`); any other loader is instantiated as
    written.
    """
    import hydra.utils

    target = descriptor["_target_"]
    if target == _PRETRAINED_TARGET:
        from regrex.hub.auth import get_hf_token

        call_kwargs: dict[str, object] = {"token": get_hf_token(hf_token)}
    elif target == _CHECKPOINT_TARGET:
        call_kwargs = {"device": device, "cache_dir": cache, "s3_kwargs": s3_kwargs, "hf_token": hf_token}
    else:
        return cast(BaseModel, hydra.utils.instantiate(descriptor, _convert_="all"))
    loader = hydra.utils.instantiate(descriptor, _partial_=True, _convert_="all")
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
        return _load_pretrained_weights(architecture, path, hf_token=hf_token)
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
        return _load_local_checkpoint(_download_from_s3(path, cache_dir=cache, s3_kwargs=s3_kwargs), device=device)
    return _load_from_hf_repo(path, hf_token=hf_token, cache_dir=cache, device=device)


def _load_pretrained_weights(
    architecture: str,
    repo_id: str,
    *,
    hf_token: str | None = None,
) -> BaseModel:
    """Load native foundation weights via the architecture wrapper.

    Used for externally published models stored in HuggingFace's native format
    (config + weights), not as a Lightning checkpoint.

    Parameters
    ----------
    architecture
        ``"enformer"`` or ``"borzoi"``.
    repo_id
        HuggingFace repository ID.
    hf_token
        Token for private model access, resolved via
        :func:`~regrex.hub.auth.get_hf_token`.
    """
    from regrex.hub.auth import get_hf_token

    token = get_hf_token(hf_token)

    if architecture == "enformer":
        from regrex.models.enformer import EnformerWrapper

        return EnformerWrapper.from_pretrained(repo_id, token=token)
    if architecture == "borzoi":
        from regrex.models.borzoi import BorzoiWrapper

        return BorzoiWrapper.from_pretrained(repo_id, token=token)

    msg = (
        f"Pretrained-weight loading not supported for architecture '{architecture}'. "
        "Supported architectures: 'enformer', 'borzoi'."
    )
    logger.error(msg)
    raise ValueError(msg)


def _load_from_hf_repo(
    repo_id: str,
    *,
    hf_token: str | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    device: str | None = None,
) -> BaseModel:
    """Download a Lightning ``.ckpt`` from a HuggingFace repo and load it.

    The architecture is auto-detected from the checkpoint (see
    :func:`_load_local_checkpoint`).

    Raises
    ------
    ValueError
        If the repo contains no ``.ckpt`` file.
    huggingface_hub.errors.HfHubHTTPError, OSError
        Any listing or download failure, unchanged (for example
        ``RepositoryNotFoundError`` or ``GatedRepoError``).
    """
    from huggingface_hub import hf_hub_download, list_repo_files

    from regrex.hub.auth import get_hf_token

    token = get_hf_token(hf_token)

    try:
        files = list_repo_files(repo_id, token=token)
    except Exception as exc:
        logger.error("Failed to list files in HuggingFace repo %r (%s: %s).", repo_id, type(exc).__name__, exc)
        raise

    ckpt_files = [f for f in files if f.endswith(".ckpt")]
    if not ckpt_files:
        msg = f"No .ckpt file found in HuggingFace repo '{repo_id}'. Files: {files}"
        logger.error(msg)
        raise ValueError(msg)

    ckpt_filename = ckpt_files[0]
    if len(ckpt_files) > 1:
        logger.warning(f"Multiple .ckpt files in '{repo_id}', using: {ckpt_filename}")

    logger.info(f"Downloading {ckpt_filename} from {repo_id}")
    local_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=ckpt_filename,
            token=token,
            cache_dir=str(cache_dir / "huggingface"),
        )
    )
    return _load_local_checkpoint(local_path, device=device)


def _load_local_checkpoint(checkpoint_path: Path, *, device: str | None = None) -> BaseModel:
    """Load a local Lightning ``.ckpt``, auto-detecting its architecture.

    This is the single place that maps a checkpoint file to a model. It reads
    the architecture from ``hyper_parameters.model_config._target_`` and
    dispatches to the matching loader via :func:`_build_from_architecture`.
    Finetuning-format checkpoints store a ``finetuning_config`` and an empty
    ``model_config`` (no ``_target_``), so the architecture is undetectable; for
    those, the model is rebuilt generically from the LightningModule.

    Raises
    ------
    FileNotFoundError
        If *checkpoint_path* does not exist.
    ValueError
        If the model can be neither identified by architecture nor
        reconstructed from the checkpoint (see :func:`_load_via_lightning_module`).
    """
    import torch

    from regrex.hub.model_card import _get_architecture

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        msg = f"Checkpoint not found: {checkpoint_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    # Read on CPU: this load is only to detect the architecture from
    # hyper_parameters. A checkpoint saved on CUDA would otherwise fail to load
    # on a CPU-only host when device is None. The downstream loader handles
    # weight placement, and load_model() moves the final model to device.
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    architecture = _get_architecture(checkpoint.get("hyper_parameters", {}))
    if architecture is None:
        logger.info("Architecture not declared in checkpoint; using generic LightningModule reconstruction")
        return _load_via_lightning_module(checkpoint_path)

    logger.info(f"Detected architecture: {architecture}")
    return _build_from_architecture(architecture, checkpoint_path, device)


def _build_from_architecture(
    architecture: str,
    checkpoint_path: Path,
    device: str | None,
) -> BaseModel:
    """Dispatch an auto-detected architecture to its checkpoint loader."""
    if architecture == "enformer":
        from regrex.models.enformer import load_enformer_from_lightning_checkpoint

        # load_enformer_from_lightning_checkpoint is typed -> nn.Module because it
        # can also return HeadAdapterWrapper; zoo entries are always BaseModel.
        return cast(BaseModel, load_enformer_from_lightning_checkpoint(checkpoint_path, map_location=device))

    if architecture == "borzoi":
        from regrex.models.borzoi import load_borzoi_from_lightning_checkpoint

        return cast(BaseModel, load_borzoi_from_lightning_checkpoint(checkpoint_path, map_location=device))

    if architecture == "dilated_cnn":
        from regrex.models.dilated_cnn import load_dilated_cnn_from_lightning_checkpoint

        return load_dilated_cnn_from_lightning_checkpoint(checkpoint_path, map_location=device)

    # AlphaGenome (no dedicated loader) and any other architecture: reconstruct
    # generically from the Lightning module.
    return _load_via_lightning_module(checkpoint_path)


def _load_via_lightning_module(checkpoint_path: Path) -> BaseModel:
    """Generic fallback: rebuild a model from a Lightning checkpoint.

    Handles architectures without a dedicated ``load_<arch>_from_lightning_checkpoint``
    loader by reconstructing
    :class:`~regrex.models.lightning_module.BaseLightningModule` from the
    saved ``hyper_parameters`` and extracting its ``model``.

    Raises
    ------
    ValueError
        If the checkpoint has neither ``model_config._target_`` nor a
        ``finetuning_config`` to reconstruct the model from.
    """
    import torch

    from regrex.models.lightning_module import BaseLightningModule

    # Reconstruct on CPU for robustness (a CUDA-saved checkpoint must load on a
    # CPU-only host); load_model() moves the returned model to device.
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    hyper_parameters = checkpoint.get("hyper_parameters", {})
    model_config = hyper_parameters.get("model_config", {})
    has_finetuning_config = bool(hyper_parameters.get("finetuning_config"))
    if "_target_" not in model_config and not has_finetuning_config:
        msg = "Checkpoint model_config missing _target_ and no finetuning_config present; cannot reconstruct model."
        logger.error(msg)
        raise ValueError(msg)

    module = BaseLightningModule(**hyper_parameters)
    module.load_state_dict(checkpoint["state_dict"])
    model = module.model
    model.eval()
    return model


def _download_from_s3(
    s3_path: str,
    cache_dir: Path,
    s3_kwargs: dict | None = None,
) -> Path:
    """Download a checkpoint from S3 if not already cached.

    Uses ``boto3`` for S3 access.  The file is cached under *cache_dir* using
    the S3 key as the relative path so that repeated calls are instant.

    Parameters
    ----------
    s3_kwargs
        Extra keyword arguments forwarded to ``boto3.client("s3", ...)``.
        Credentials are normally resolved from the standard AWS chain
        (environment variables, ``~/.aws/credentials``, ``AWS_PROFILE``, or an
        IAM role); prefer that over passing keys here.

    Returns the local ``Path`` to the cached file.

    Raises
    ------
    ValueError
        If *s3_path* is not a valid ``s3://bucket/key`` URI or the derived
        key would escape *cache_dir*.
    """
    try:
        import boto3
    except ImportError as exc:
        msg = "Loading from S3 requires boto3, which is in the optional 's3' group. Install it with `uv sync --group s3` (or `pip install boto3`)."
        logger.error(msg)
        raise ImportError(msg) from exc

    if not s3_path.startswith("s3://"):
        msg = f"S3 path must start with 's3://', got: {s3_path!r}"
        logger.error(msg)
        raise ValueError(msg)

    without_scheme = s3_path[5:]  # strip "s3://"
    if "/" not in without_scheme:
        msg = f"S3 path must include a key after the bucket: {s3_path!r}"
        logger.error(msg)
        raise ValueError(msg)

    bucket, key = without_scheme.split("/", 1)
    if not bucket or not key:
        msg = f"S3 path must include a non-empty bucket and key: {s3_path!r}"
        logger.error(msg)
        raise ValueError(msg)

    # Normalize the key to prevent path traversal (e.g. ".." segments).
    safe_key = PurePosixPath(key).as_posix()
    local_path = (cache_dir / safe_key).resolve()
    if not local_path.is_relative_to(cache_dir.resolve()):
        msg = f"Derived local path {local_path} escapes cache directory {cache_dir}."
        logger.error(msg)
        raise ValueError(msg)

    if local_path.exists():
        logger.info(f"Using cached checkpoint: {local_path}")
        return local_path

    logger.info(f"Downloading checkpoint from {s3_path} …")
    local_path.parent.mkdir(parents=True, exist_ok=True)

    s3 = boto3.client("s3", **(s3_kwargs or {}))
    # Download to a unique temp file and atomically rename, so an interrupted
    # transfer never leaves a corrupt checkpoint that the cache check trusts.
    fd, tmp_name = tempfile.mkstemp(dir=local_path.parent, suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        s3.download_file(bucket, key, str(tmp_path))
        tmp_path.replace(local_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    logger.info(f"Cached checkpoint at {local_path}")
    return local_path
