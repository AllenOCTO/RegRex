"""Unified model zoo for loading pretrained and fine-tuned models.

Provides a single entry point (:func:`load_model`) to fetch any registered
model by name.  The registry lives in ``enhancerdesigner/models/model_zoo.yaml``; checkpoints
hosted on S3 are downloaded and cached locally on first use.

There are two model-loading paths in this codebase:

1. **Model zoo** (this module) — look up a published model by name.
   Used by tutorials and interactive notebooks::

       from enhancerdesigner.models import load_model
       model = load_model("BG-human-enformer")

2. **Architecture-specific loaders** — load from a local checkpoint when
   you know the architecture (e.g. you trained the model yourself)::

       from enhancerdesigner.models.enformer import load_enformer_from_lightning_checkpoint
       model = load_enformer_from_lightning_checkpoint("path/to/my.ckpt")

       from enhancerdesigner.models.dilated_cnn import load_dilated_cnn_from_lightning_checkpoint
       model = load_dilated_cnn_from_lightning_checkpoint("path/to/my.ckpt")

To share a new model via the zoo, add an entry to ``conf/model_zoo.yaml``.
The train/finetune/inference entrypoints use a separate Hydra-based loading
path (``hydra.utils.instantiate(cfg.model)`` with configs under ``conf/model/``).
"""

from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import cast

import yaml

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "enhancerdesigner" / "model_zoo"
REGISTRY_PATH = Path(str(files("enhancerdesigner.models") / "model_zoo.yaml"))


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
    cache_dir: str | Path | None = None,
    registry_path: Path | None = None,
    s3_kwargs: dict | None = None,
    hf_token: str | None = None,
) -> BaseModel:
    """Load a model from the zoo by name, or directly from a HuggingFace Hub repo.

    If *name* matches a registered model, loads from the registry. Otherwise,
    if *name* looks like a HuggingFace repo ID (contains ``/``), downloads the
    checkpoint from that repo and auto-detects the architecture. This enables
    loading private models that are not in the public registry.

    Parameters
    ----------
    name
        Registered model name (see :func:`list_models`) **or** a HuggingFace
        repo ID (e.g. ``"AllenInstitute/BG-human"``).
    device
        Map checkpoint weights to this device (e.g. ``"cpu"``, ``"cuda:0"``).
    cache_dir
        Local directory for caching downloaded checkpoints.
        Defaults to ``~/.cache/enhancerdesigner/model_zoo/``.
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
    BaseModel in eval mode.
    """
    registry = _load_registry(registry_path)

    if name not in registry:
        # If it looks like a HuggingFace repo ID, try loading directly
        if "/" in name:
            logger.info(f"Model '{name}' not in registry, attempting HuggingFace Hub download")
            model = _load_from_hub_repo(
                name,
                hf_token=hf_token,
                cache_dir=Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR,
                device=device,
            )
            model.eval()
            if device is not None:
                model.to(device)
            return model

        available = ", ".join(sorted(registry))
        raise ValueError(f"Unknown model '{name}'. Available models: {available}")

    entry = registry[name]
    source = entry["source"]
    architecture = entry["architecture"]
    path = entry["path"]

    if source == "huggingface":
        model = _load_from_huggingface(architecture, path, hf_token=hf_token)

    elif source == "s3":
        local_path = _download_from_s3(
            path,
            cache_dir=Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR,
            s3_kwargs=s3_kwargs,
        )
        model = _load_from_checkpoint(architecture, local_path, device)

    elif source == "synapse":
        local_path = _download_from_synapse(
            path,
            cache_dir=Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR,
        )
        model = _load_chrombpnet_from_h5(local_path, name)

    else:
        msg = f"Unsupported source '{source}' for model '{name}' in registry."
        logger.error(msg)
        raise ValueError(msg)

    model.eval()
    if device is not None:
        model.to(device)
    return model


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _load_from_huggingface(
    architecture: str,
    model_name: str,
    *,
    hf_token: str | None = None,
) -> BaseModel:
    """Load a model from HuggingFace.

    Parameters
    ----------
    architecture
        Model architecture identifier.
    model_name
        HuggingFace model name or repository ID.
    hf_token
        HuggingFace token for private model access.
        Resolved via :func:`~enhancerdesigner.hub.auth.get_hf_token`.
    """
    from enhancerdesigner.hub.auth import get_hf_token

    token = get_hf_token(hf_token)

    if architecture == "enformer":
        from enhancerdesigner.models.enformer import EnformerWrapper

        return EnformerWrapper.from_pretrained(model_name, token=token)

    elif architecture == "borzoi":
        from enhancerdesigner.models.borzoi import BorzoiWrapper

        return BorzoiWrapper.from_pretrained(model_name, token=token)

    msg = f"HuggingFace loading not supported for architecture '{architecture}'"
    logger.error(msg)
    raise ValueError(msg)


def _load_from_hub_repo(
    repo_id: str,
    *,
    hf_token: str | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    device: str | None = None,
) -> BaseModel:
    """Download a Lightning checkpoint from a HuggingFace Hub repo and load it.

    Auto-detects the architecture from the checkpoint's
    ``hyper_parameters.model_config._target_``.

    Parameters
    ----------
    repo_id
        HuggingFace repository ID (e.g. ``"org/model-name"``).
    hf_token
        Token for private repo access.
    cache_dir
        Local directory for caching downloaded files.
    device
        Map checkpoint weights to this device.

    Returns
    -------
    BaseModel loaded from the checkpoint.

    Raises
    ------
    ValueError
        If no ``.ckpt`` file is found in the repo, or architecture cannot
        be determined from the checkpoint.
    """
    from huggingface_hub import hf_hub_download, list_repo_files

    from enhancerdesigner.hub.auth import get_hf_token
    from enhancerdesigner.hub.model_card import _get_architecture

    token = get_hf_token(hf_token)

    # Find the .ckpt file in the repo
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

    # Use the first .ckpt file found
    ckpt_filename = ckpt_files[0]
    if len(ckpt_files) > 1:
        logger.warning(f"Multiple .ckpt files in '{repo_id}', using: {ckpt_filename}")

    # Download to cache
    logger.info(f"Downloading {ckpt_filename} from {repo_id}")
    local_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=ckpt_filename,
            token=token,
            cache_dir=str(cache_dir / "huggingface"),
        )
    )

    # Auto-detect architecture from checkpoint
    import torch

    checkpoint = torch.load(local_path, map_location="cpu", weights_only=False)
    hparams = checkpoint.get("hyper_parameters", {})
    architecture = _get_architecture(hparams)

    if architecture is None:
        msg = (
            f"Cannot determine architecture from checkpoint in '{repo_id}'. "
            f"hyper_parameters.model_config._target_ not found."
        )
        logger.error(msg)
        raise ValueError(msg)

    logger.info(f"Detected architecture: {architecture}")
    return _load_from_checkpoint(architecture, local_path, device)


def _load_from_checkpoint(
    architecture: str,
    checkpoint_path: Path,
    device: str | None,
) -> BaseModel:
    """Load a model from a local Lightning checkpoint."""
    if architecture == "enformer":
        from enhancerdesigner.models.enformer import load_enformer_from_lightning_checkpoint

        # load_enformer_from_lightning_checkpoint is typed -> nn.Module because it
        # can also return HeadAdapterWrapper; zoo entries are always BaseModel.
        return cast(BaseModel, load_enformer_from_lightning_checkpoint(checkpoint_path, map_location=device))

    if architecture == "borzoi":
        from enhancerdesigner.models.borzoi import load_borzoi_from_lightning_checkpoint

        return cast(BaseModel, load_borzoi_from_lightning_checkpoint(checkpoint_path, map_location=device))

    if architecture == "dilated_cnn":
        from enhancerdesigner.models.dilated_cnn import load_dilated_cnn_from_lightning_checkpoint

        return load_dilated_cnn_from_lightning_checkpoint(checkpoint_path, map_location=device)

    msg = f"Checkpoint loading not supported for architecture '{architecture}'"
    logger.error(msg)
    raise ValueError(msg)


def _load_chrombpnet_from_h5(h5_path: Path, model_name: str) -> BaseModel:
    """Load a ChromBPNet model from a Keras h5 file.

    Derives target_names from the registry model name (e.g. 'chrombpnet-K562-ATAC'
    → ['K562-ATAC']).
    """
    from enhancerdesigner.models.chrombpnet import ChromBPNetModel

    # Derive a single target name from the registry key (strip architecture prefix)
    target_name = model_name.removeprefix("chrombpnet-")
    target_names = [target_name]
    return ChromBPNetModel.from_keras_h5(h5_path, target_names, nobias=True)


def _download_from_synapse(synapse_path: str, cache_dir: Path) -> Path:
    """Download a file from Synapse and return the local path to the h5 file.

    The *synapse_path* format used in the registry is::

        ``<entity_id>:<path_inside_archive>``

    for archive-based models (tar.gz), e.g.::

        ``syn63862585:fold_0/model.chrombpnet_nobias.fold_0.GSE267154.h5``

    The archive is downloaded once and cached under
    *cache_dir/synapse/<entity_id>/<filename>*.  The requested h5 member is
    extracted to *cache_dir/synapse/<entity_id>/<archive_path>* on the first
    call; subsequent calls return the already-extracted file immediately.

    Args:
        synapse_path: Registry path in the form ``syn<ID>:<archive_member>``.
        cache_dir: Local directory for caching downloaded files.

    Returns:
        Path to the locally cached h5 file.

    Raises:
        ImportError: If ``synapseclient`` is not installed.
        ValueError: If the Synapse path format is invalid.
    """
    try:
        import synapseclient
    except ImportError as e:
        msg = (
            "synapseclient is required to download ChromBPNet models from Synapse. "
            "Install with: uv sync --group synapse\n"
            "Then authenticate: synapse login"
        )
        logger.error(msg)
        raise ImportError(msg) from e

    if ":" not in synapse_path:
        msg = (
            f"Invalid synapse_path '{synapse_path}': expected format "
            "'<entity_id>:<path_inside_archive>', e.g. "
            "'syn63862585:fold_0/model.chrombpnet_nobias.fold_0.GSE267154.h5'"
        )
        logger.error(msg)
        raise ValueError(msg)

    entity_id, archive_member = synapse_path.split(":", 1)
    if not entity_id.startswith("syn"):
        msg = f"Invalid Synapse entity ID '{entity_id}': must start with 'syn'"
        logger.error(msg)
        raise ValueError(msg)

    h5_cache_path = cache_dir / "synapse" / entity_id / archive_member
    if h5_cache_path.exists():
        logger.info("Using cached file: %s", h5_cache_path)
        return h5_cache_path

    # Download the archive
    archive_cache_dir = cache_dir / "synapse" / entity_id
    archive_cache_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Authenticating with Synapse...")
    syn = synapseclient.Synapse()
    syn.login(silent=True)

    # Check whether the archive is already cached to avoid re-downloading
    existing = list(archive_cache_dir.glob("*.tar.gz")) + list(archive_cache_dir.glob("*.zip"))
    if existing:
        archive_path = existing[0]
        logger.info("Using cached archive: %s", archive_path)
    else:
        logger.info("Downloading Synapse entity %s to %s ...", entity_id, archive_cache_dir)
        entity = syn.get(entity_id, downloadLocation=str(archive_cache_dir))
        archive_path = Path(entity.path)
        logger.info("Downloaded: %s (%.1f MB)", archive_path.name, archive_path.stat().st_size / 1e6)

    # Extract only the requested member from the archive
    import tarfile

    if not tarfile.is_tarfile(archive_path):
        msg = f"Downloaded file is not a tar archive: {archive_path}"
        logger.error(msg)
        raise ValueError(msg)

    # Normalise the member path — tar members may have leading "./"
    candidates = [archive_member, f"./{archive_member}"]

    with tarfile.open(archive_path, "r:gz") as tf:
        member_names = tf.getnames()
        matched = next((m for m in member_names if m in candidates or m.lstrip("./") == archive_member), None)
        if matched is None:
            logger.error("Available members: %s", member_names[:20])
            msg = f"Member '{archive_member}' not found in {archive_path.name}"
            logger.error(msg)
            raise ValueError(msg)

        member = tf.getmember(matched)
        member.name = archive_member  # strip leading "./" so extract path is predictable
        tf.extract(member, path=str(archive_cache_dir))

    logger.info("Extracted to: %s", h5_cache_path)
    return h5_cache_path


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
        Useful for passing credentials, e.g.
        ``{"aws_access_key_id": "...", "aws_secret_access_key": "..."}``.

    Returns the local ``Path`` to the cached file.

    Raises
    ------
    ValueError
        If *s3_path* is not a valid ``s3://bucket/key`` URI or the derived
        key would escape *cache_dir*.
    """
    import boto3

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
    s3.download_file(bucket, key, str(local_path))

    logger.info(f"Cached checkpoint at {local_path}")
    return local_path
