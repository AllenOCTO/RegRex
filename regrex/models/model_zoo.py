"""Unified model zoo: a single entry point for loading any model.

:func:`load_model` resolves a reference to a :class:`BaseModel`, dispatching on
what the reference is:

- a **registered name** (see :func:`list_models`) — the registry lives in
  ``regrex/models/model_zoo.yaml`` and each entry declares its
  ``source`` (``pretrained`` or ``checkpoint``);
- an **S3 URI** (``s3://bucket/key.ckpt``);
- a **local Lightning checkpoint** (``path/to/my.ckpt``);
- a **HuggingFace repo ID** (``org/model``) not in the registry.

All checkpoint-based paths share one primitive — :func:`_load_local_checkpoint`
auto-detects the architecture from the checkpoint and dispatches to the matching
``load_<arch>_from_lightning_checkpoint`` loader — so the resolution logic lives
in exactly one place::

    from regrex.models import load_model
    model = load_model("BG-human-dilatedCNN")          # registry name
    model = load_model("path/to/my.ckpt")              # local checkpoint
    model = load_model("AllenInstitute/BG-human")      # HuggingFace repo ID

To share a new model via the zoo, add an entry to ``model_zoo.yaml``. The
train/finetune entrypoints use a separate Hydra-based construction path
(``hydra.utils.instantiate(cfg.model)`` with configs under ``conf/model/``).
"""

import os
import tempfile
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Literal, cast

import yaml

from regrex.models.base import BaseModel
from regrex.models.bigwig_signal import BigWigSignalModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "regrex" / "model_zoo"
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
    elif name.startswith("bigwig:"):
        model = _load_bigwig_manifest(name[len("bigwig:") :])
    elif name.startswith("s3://"):
        model = _load_local_checkpoint(_download_from_s3(name, cache_dir=cache, s3_kwargs=s3_kwargs), device=device)
    elif Path(name).expanduser().is_file():
        model = _load_local_checkpoint(Path(name).expanduser(), device=device)
    elif name.endswith(".ckpt"):
        msg = f"Local checkpoint '{name}' does not exist."
        logger.error(msg)
        raise FileNotFoundError(msg)
    elif "/" in name:
        logger.info(f"Model '{name}' not in registry; treating as a HuggingFace repo ID")
        model = _load_from_hf_repo(name, hf_token=hf_token, cache_dir=cache, device=device)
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
# Internal helpers — one place for each loading concern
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
    - ``bigwig`` — a YAML manifest of per-cell-type bigWig tracks, loaded into a
      :class:`~regrex.models.bigwig_signal.BigWigSignalModel` oracle.
    """
    source = entry["source"]
    architecture = entry["architecture"]
    path = entry["path"]

    if source == "pretrained":
        return _load_pretrained_weights(architecture, path, hf_token=hf_token)
    if source == "checkpoint":
        if path.startswith("s3://"):
            return _load_local_checkpoint(_download_from_s3(path, cache_dir=cache, s3_kwargs=s3_kwargs), device=device)
        return _load_from_hf_repo(path, hf_token=hf_token, cache_dir=cache, device=device)
    if source == "bigwig":
        return _load_bigwig_manifest(path)

    msg = f"Unsupported source '{source}' for model '{name}' in registry. Expected 'pretrained', 'checkpoint', or 'bigwig'."
    logger.error(msg)
    raise ValueError(msg)


def _load_bigwig_manifest(path: str) -> BigWigSignalModel:
    """Build a :class:`BigWigSignalModel` from a YAML bigWig-track manifest.

    The manifest is a YAML file with a ``tracks`` mapping of cell-type name to
    bigWig file path::

        tracks:
          Astrocyte: /data/atac/human/Astrocyte.bw
          Pvalb: /data/atac/human/Pvalb.bw

    Raises
    ------
    FileNotFoundError
        If the manifest file does not exist.
    ValueError
        If the manifest has no non-empty ``tracks`` mapping.
    """
    manifest_path = Path(path).expanduser()
    if not manifest_path.is_file():
        msg = f"bigWig track manifest not found: {manifest_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)
    with open(manifest_path) as f:
        raw = yaml.safe_load(f)
    tracks = raw.get("tracks") if isinstance(raw, dict) else None
    if not isinstance(tracks, dict) or not tracks:
        msg = f"bigWig track manifest {manifest_path} must contain a non-empty 'tracks' mapping."
        logger.error(msg)
        raise ValueError(msg)
    return BigWigSignalModel({str(name): str(track_path) for name, track_path in tracks.items()})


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
        If listing the repo fails or it contains no ``.ckpt`` file.
    """
    from huggingface_hub import hf_hub_download, list_repo_files

    from regrex.hub.auth import get_hf_token

    token = get_hf_token(hf_token)

    try:
        files = list_repo_files(repo_id, token=token)
    except Exception as e:
        msg = f"Failed to list files in HuggingFace repo '{repo_id}': {e}"
        logger.error(msg)
        raise ValueError(msg) from e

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
