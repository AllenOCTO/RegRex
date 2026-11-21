"""Load models from checkpoints and pretrained weights.

This module is the one place that turns a stored model artifact into a
:class:`~regrex.models.base.BaseModel`:

- :func:`load_lightning_checkpoint` — a local Lightning ``.ckpt``, with the
  architecture auto-detected from its hyperparameters;
- :func:`load_hf_checkpoint` — a Lightning ``.ckpt`` in a HuggingFace repo;
- :func:`load_pretrained_weights` — native Enformer/Borzoi weights;
- :func:`download_from_s3` — fetch a checkpoint from S3 into a local cache.

:func:`load_model_from_pretrained` exposes these loaders to the finetuning
construction path (a Hydra ``_target_`` in the ``conf/`` finetune configs).

To *load a trained model for inference*, use :func:`regrex.models.load_model`
instead — it resolves zoo names, local checkpoints, S3 URIs, and HuggingFace
repos, then loads them with the functions here.
"""

import os
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, cast

from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "regrex" / "model_zoo"

# Architectures with a dedicated ``load_<arch>_from_lightning_checkpoint`` loader.
# Any other architecture is rebuilt generically from the LightningModule.
_DEDICATED_CHECKPOINT_LOADERS = ("dilated_cnn", "enformer", "borzoi")


def load_model_from_pretrained(
    model_name: str,
    source: str = "huggingface",
    model_type: str | None = None,
    **model_kwargs: Any,
) -> BaseModel:
    """
    Load a pretrained model from an external source.

    Currently supports:

    - ``"huggingface"`` — HuggingFace model hub (Enformer, Borzoi).
      Requires ``model_type`` to be one of ``"enformer"`` or ``"borzoi"``.
    - ``"huggingface_checkpoint"`` — Lightning ``.ckpt`` hosted on HuggingFace Hub,
      loaded with :func:`load_hf_checkpoint`. The architecture is auto-detected
      from the checkpoint.
    - ``"alphagenome"`` — AlphaGenome weights hosted on HuggingFace Hub or local file.

    Args:
        model_name: Model or repository identifier
            (e.g. ``"EleutherAI/enformer-official-rough"``,
            ``"johahi/borzoi-replicate-0"``, ``"your-org/dilated-cnn-human"``).
        source: Source type — ``"huggingface"``, ``"huggingface_checkpoint"``,
            or ``"alphagenome"``.
        model_type: Required for ``source="huggingface"``. Explicitly specifies the model
            architecture: ``"enformer"`` or ``"borzoi"``.
        **model_kwargs: Additional kwargs passed to the underlying loader
            (for ``"huggingface"`` Borzoi, ``revision`` selects the Hub commit).
            For ``"huggingface_checkpoint"``: ``filename`` (optional; by default the
            repo's ``.ckpt`` file is found by listing it), ``architecture`` (optional;
            must match the architecture the checkpoint declares), ``map_location``
            and ``token``.

    Returns:
        Model instance implementing BaseModel interface

    Example:
        >>> # Load Enformer
        >>> model = load_model_from_pretrained(
        ...     "EleutherAI/enformer-official-rough",
        ...     source="huggingface",
        ...     model_type="enformer",
        ... )
        >>> # Load Borzoi
        >>> model = load_model_from_pretrained(
        ...     "johahi/borzoi-replicate-0",
        ...     source="huggingface",
        ...     model_type="borzoi",
        ... )
        >>> # Load DilatedCNN checkpoint from HuggingFace
        >>> model = load_model_from_pretrained(
        ...     "your-org/dilated-cnn-human",
        ...     source="huggingface_checkpoint",
        ...     filename="model.ckpt",
        ...     architecture="dilated_cnn",
        ... )
    """
    if source == "huggingface":
        if model_type is None:
            raise ValueError(
                "model_type is required for source='huggingface'. Pass model_type='enformer' or model_type='borzoi'."
            )

        logger.info(f"Loading pretrained model from HuggingFace: {model_name}")
        model = load_pretrained_weights(model_type, model_name, **model_kwargs)
        logger.info(f"Successfully loaded {type(model).__name__} from HuggingFace")
        return model
    elif source == "huggingface_checkpoint":
        model = load_hf_checkpoint(
            model_name,
            filename=model_kwargs.pop("filename", None),
            architecture=model_kwargs.pop("architecture", None),
            token=model_kwargs.pop("token", None),
            device=model_kwargs.pop("map_location", None),
        )
        logger.info(f"Successfully loaded {type(model).__name__} from HuggingFace checkpoint")
        return model
    elif source == "alphagenome":
        from regrex.models.alphagenome import AlphaGenomeWrapper

        if _alphagenome_weights_are_local(model_name):
            logger.info(f"Loading AlphaGenome from local file: {model_name}")
            model = AlphaGenomeWrapper.from_pretrained(weights_path=model_name, **model_kwargs)
        else:
            logger.info(f"Loading AlphaGenome from HuggingFace Hub: {model_name}")
            model = AlphaGenomeWrapper.from_pretrained(repo_id=model_name, **model_kwargs)

        logger.info(f"Successfully loaded {type(model).__name__}")
        return model
    else:
        raise ValueError(
            f"Unknown source '{source}'. Supported sources: ['huggingface', 'huggingface_checkpoint', 'alphagenome']"
        )


def _alphagenome_weights_are_local(model_name: str) -> bool:
    """Return whether an ``alphagenome`` source names a local weights file rather than a Hub repo."""
    return Path(model_name).exists() or model_name.endswith((".safetensors", ".pt", ".pth"))


def _check_from_pretrained_kwargs(wrapper: Any, kwargs: dict[str, Any]) -> None:
    """Raise unless ``wrapper.from_pretrained`` accepts every key of *kwargs* (named, or via ``**kwargs``).

    A registry entry's options (e.g. ``revision``) reach the wrapper as keyword arguments; an
    option the wrapper does not define would otherwise fail as a bare ``TypeError``.
    """
    import inspect

    parameters = inspect.signature(wrapper.from_pretrained).parameters
    if any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
        return  # the wrapper takes any option itself
    named = {name for name, p in parameters.items() if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    unknown = sorted(set(kwargs) - named)
    if unknown:
        msg = (
            f"{wrapper.__name__}.from_pretrained does not accept {unknown}; its options are "
            f"{sorted(named - {'cls', 'model_name', 'token'})}. Remove them from the registry entry or call."
        )
        logger.error(msg)
        raise ValueError(msg)


def load_pretrained_weights(
    architecture: str,
    repo_id: str,
    *,
    token: str | None = None,
    **from_pretrained_kwargs: Any,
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
    token
        Token for private model access, resolved via
        :func:`~regrex.hub.auth.get_hf_token`.
    **from_pretrained_kwargs
        Forwarded to the wrapper's ``from_pretrained``.
    """
    from regrex.hub.auth import get_hf_token

    resolved_token = get_hf_token(token)

    wrapper: type[BaseModel] | None = None
    if architecture == "enformer":
        from regrex.models.enformer import EnformerWrapper

        wrapper = EnformerWrapper
    elif architecture == "borzoi":
        from regrex.models.borzoi import BorzoiWrapper

        wrapper = BorzoiWrapper
    if wrapper is not None:
        _check_from_pretrained_kwargs(wrapper, from_pretrained_kwargs)
        return wrapper.from_pretrained(repo_id, token=resolved_token, **from_pretrained_kwargs)  # type: ignore[attr-defined]

    msg = (
        f"Pretrained-weight loading not supported for architecture '{architecture}'. "
        "Supported architectures: 'enformer', 'borzoi'."
    )
    logger.error(msg)
    raise ValueError(msg)


def load_hf_checkpoint(
    repo_id: str,
    *,
    filename: str | None = None,
    architecture: str | None = None,
    token: str | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    device: str | None = None,
) -> BaseModel:
    """Download a Lightning ``.ckpt`` from a HuggingFace repo and load it.

    Parameters
    ----------
    repo_id
        HuggingFace repository ID.
    filename
        Checkpoint file in the repo. When ``None``, the repo's ``.ckpt`` file is
        found by listing it (the first one, with a warning, if there are several).
    architecture
        Optional expected architecture; see :func:`load_lightning_checkpoint`.
    token
        Token for private repos, resolved via :func:`~regrex.hub.auth.get_hf_token`.
    cache_dir
        Downloads are cached under ``cache_dir / "huggingface"``.
    device
        Passed to :func:`load_lightning_checkpoint`.

    Raises
    ------
    ValueError
        If *architecture* has no dedicated loader, listing the repo fails, or it
        contains no ``.ckpt`` file.
    """
    from huggingface_hub import hf_hub_download, list_repo_files

    from regrex.hub.auth import get_hf_token

    if architecture is not None:
        _check_dedicated_loader(architecture)
    resolved_token = get_hf_token(token)

    if filename is None:
        try:
            files = list_repo_files(repo_id, token=resolved_token)
        except Exception as exc:
            # Keep the Hub's error type (missing, gated, offline) so callers can tell them apart.
            logger.error("Failed to list files in HuggingFace repo %r (%s: %s).", repo_id, type(exc).__name__, exc)
            raise

        ckpt_files = [f for f in files if f.endswith(".ckpt")]
        if not ckpt_files:
            msg = (
                f"No .ckpt file found in HuggingFace repo '{repo_id}'. Files: {files}. "
                "A bare repo ID loads a Lightning .ckpt only; published weights in other formats "
                "load by their zoo name, listed by regrex.list_models()."
            )
            logger.error(msg)
            raise ValueError(msg)

        filename = ckpt_files[0]
        if len(ckpt_files) > 1:
            logger.warning(f"Multiple .ckpt files in '{repo_id}', using: {filename}")

    logger.info(f"Downloading {filename} from {repo_id}")
    local_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            token=resolved_token,
            cache_dir=str(cache_dir / "huggingface"),
        )
    )
    return load_lightning_checkpoint(local_path, device=device, architecture=architecture)


def load_lightning_checkpoint(
    checkpoint_path: Path,
    *,
    device: str | None = None,
    architecture: str | None = None,
) -> BaseModel:
    """Load a local Lightning ``.ckpt``, auto-detecting its architecture.

    This is the single place that maps a checkpoint file to a model. It reads
    the architecture from ``hyper_parameters.model_config._target_`` and
    dispatches to the matching loader via :func:`_build_from_architecture`.
    Finetuning-format checkpoints store a ``finetuning_config`` and an empty
    ``model_config`` (no ``_target_``), so the architecture is undetectable; for
    those, the model is rebuilt generically from the LightningModule.

    Parameters
    ----------
    checkpoint_path
        Local ``.ckpt`` file.
    device
        Map checkpoint weights to this device.
    architecture
        Optional expected architecture, one of the dedicated loaders
        (``"dilated_cnn"``, ``"enformer"``, ``"borzoi"``). It must match the
        architecture the checkpoint declares. A checkpoint that declares none
        (for example a finetuning checkpoint) cannot be checked, so it is
        rejected; omit *architecture* to rebuild such a checkpoint generically.

    Raises
    ------
    FileNotFoundError
        If *checkpoint_path* does not exist.
    ValueError
        If *architecture* has no dedicated loader, contradicts the checkpoint, or
        cannot be checked because the checkpoint declares none, or the model can be neither identified by architecture nor
        reconstructed from the checkpoint (see :func:`_load_via_lightning_module`).
    """
    import torch

    from regrex.hub.model_card import _get_architecture

    if architecture is not None:
        _check_dedicated_loader(architecture)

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
    detected = _get_architecture(checkpoint.get("hyper_parameters", {}))
    if architecture is not None and detected != architecture:
        if detected is None:
            msg = (
                f"Checkpoint {checkpoint_path} declares no architecture, so the expected '{architecture}' "
                "cannot be checked. Omit 'architecture' to rebuild the model generically from the checkpoint."
            )
        else:
            msg = f"Checkpoint {checkpoint_path} declares architecture '{detected}', not the expected '{architecture}'."
        logger.error(msg)
        raise ValueError(msg)

    if detected is None:
        logger.info("Architecture not declared in checkpoint; using generic LightningModule reconstruction")
        model = _load_via_lightning_module(checkpoint_path)
    else:
        logger.info(f"Detected architecture: {detected}")
        model = _build_from_architecture(detected, checkpoint_path, device)
    from regrex.training.run_metadata import read_run_metadata

    model.run_metadata = read_run_metadata(checkpoint)  # the run that wrote it, when recorded
    clear_pretrained_load(model)
    return model


def clear_pretrained_load(model: Any) -> None:
    """Drop ``pretrained_load`` from every :class:`BaseModel` in a module reloaded from a checkpoint.

    Rebuilding a fine-tuned checkpoint loads its pretrained artifact as a scaffold and then
    overwrites the weights with the checkpoint's, so that load record no longer describes
    them. What the run started from stays in ``run_metadata["provenance"]["pretrained"]``.
    """
    for module in model.modules():
        if isinstance(module, BaseModel):
            module.pretrained_load = None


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
    ID. Unlike :func:`~regrex.models.model_zoo.load_model`, *path* is never looked up as a registered
    name or a local file, so a registered source cannot be replaced by a file
    in the working directory. Checkpoint descriptors in ``conf/checkpoint/``
    target this loader; the architecture is auto-detected from the checkpoint.
    """
    cache = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
    if path.startswith("s3://"):
        return load_lightning_checkpoint(download_from_s3(path, cache_dir=cache, s3_kwargs=s3_kwargs), device=device)
    return load_hf_checkpoint(path, token=hf_token, cache_dir=cache, device=device)


def _check_dedicated_loader(architecture: str) -> None:
    """Reject an explicit *architecture* that has no dedicated checkpoint loader."""
    if architecture not in _DEDICATED_CHECKPOINT_LOADERS:
        msg = (
            f"Unsupported architecture '{architecture}' for checkpoint loading. "
            f"Supported architectures: {list(_DEDICATED_CHECKPOINT_LOADERS)}; "
            "omit 'architecture' to auto-detect it from the checkpoint."
        )
        logger.error(msg)
        raise ValueError(msg)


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


def download_from_s3(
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
