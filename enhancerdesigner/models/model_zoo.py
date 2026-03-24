"""Unified model zoo for loading pretrained and fine-tuned models.

Provides a single entry point (:func:`load_model`) to fetch any registered
model by name.  The registry lives in ``conf/model_zoo.yaml``; checkpoints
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

from pathlib import Path

import torch
import yaml

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "enhancerdesigner" / "model_zoo"
REGISTRY_PATH = Path(__file__).parent.parent.parent / "conf" / "model_zoo.yaml"


# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------
_REQUIRED_FIELDS = {"description", "architecture", "source", "path"}


def _load_registry(path: Path | None = None) -> dict[str, dict]:
    """Read the YAML model registry and validate entries."""
    path = path or REGISTRY_PATH
    with open(path) as f:
        registry: dict[str, dict] = yaml.safe_load(f)
    for name, entry in registry.items():
        missing = _REQUIRED_FIELDS - set(entry)
        if missing:
            raise ValueError(f"Model '{name}' in {path} is missing fields: {missing}")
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
) -> torch.nn.Module:
    """Load a model from the zoo by name.

    Parameters
    ----------
    name
        Registered model name (see :func:`list_models`).
    device
        Map checkpoint weights to this device (e.g. ``"cpu"``, ``"cuda:0"``).
    cache_dir
        Local directory for caching downloaded checkpoints.
        Defaults to ``~/.cache/enhancerdesigner/model_zoo/``.
    registry_path
        Override the default YAML registry file.
    s3_kwargs
        Extra keyword arguments forwarded to ``s3fs.S3FileSystem``.
        Useful for passing credentials, e.g.
        ``{"key": "...", "secret": "..."}``.

    Returns
    -------
    torch.nn.Module in eval mode.
    """
    registry = _load_registry(registry_path)

    if name not in registry:
        available = ", ".join(sorted(registry))
        raise ValueError(f"Unknown model '{name}'. Available models: {available}")

    entry = registry[name]
    source = entry["source"]
    architecture = entry["architecture"]
    path = entry["path"]

    if source == "huggingface":
        return _load_from_huggingface(architecture, path)

    if source == "s3":
        local_path = _download_from_s3(
            path,
            cache_dir=Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR,
            s3_kwargs=s3_kwargs,
        )
        return _load_from_checkpoint(architecture, local_path, device)

    raise ValueError(f"Unsupported source '{source}' for model '{name}'")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _load_from_huggingface(architecture: str, model_name: str) -> torch.nn.Module:
    """Load a model from HuggingFace."""
    if architecture == "enformer":
        from enhancerdesigner.models.enformer import EnformerWrapper

        return EnformerWrapper.from_pretrained(model_name=model_name)

    msg = f"HuggingFace loading not supported for architecture '{architecture}'"
    logger.error(msg)
    raise ValueError(msg)


def _load_from_checkpoint(
    architecture: str,
    checkpoint_path: Path,
    device: str | None,
) -> torch.nn.Module:
    """Load a model from a local Lightning checkpoint."""
    if architecture == "enformer":
        from enhancerdesigner.models.enformer import load_enformer_from_lightning_checkpoint

        return load_enformer_from_lightning_checkpoint(checkpoint_path, map_location=device)

    if architecture == "dilated_cnn":
        from enhancerdesigner.models.dilated_cnn import load_dilated_cnn_from_lightning_checkpoint

        return load_dilated_cnn_from_lightning_checkpoint(checkpoint_path, map_location=device)

    msg = f"Checkpoint loading not supported for architecture '{architecture}'"
    logger.error(msg)
    raise ValueError(msg)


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
    """
    import boto3

    # Derive bucket and key from the S3 URI.
    # e.g. "s3://bucket/enformer/bg/ckpt.ckpt"
    without_scheme = s3_path.split("//", 1)[1]  # "bucket/path/to/file"
    parts = without_scheme.split("/", 1)
    bucket = parts[0]
    key = parts[1]
    local_path = cache_dir / key

    if local_path.exists():
        logger.info(f"Using cached checkpoint: {local_path}")
        return local_path

    logger.info(f"Downloading checkpoint from {s3_path} …")
    local_path.parent.mkdir(parents=True, exist_ok=True)

    s3 = boto3.client("s3", **(s3_kwargs or {}))
    s3.download_file(bucket, key, str(local_path))

    logger.info(f"Cached checkpoint at {local_path}")
    return local_path
