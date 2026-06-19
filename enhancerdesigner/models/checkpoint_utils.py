"""
Unified checkpoint loading utilities for pretrained models.

Provides a single interface for loading pretrained models from various sources:
- PyTorch Lightning checkpoints (.ckpt files)
- HuggingFace model hub
- Local pretrained weights

All loaders return models implementing the BaseModel interface.
"""

from pathlib import Path
from typing import Any

import torch

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def load_model_from_lightning_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | None = None,
    **model_overrides: Any,
) -> BaseModel:
    """
    Load a model from a PyTorch Lightning checkpoint.

    Automatically detects whether the checkpoint contains a finetuned model
    (EnformerFinetuningModule) or a model trained from scratch (BaseLightningModule),
    and loads the appropriate underlying model.

    Args:
        checkpoint_path: Path to the Lightning .ckpt file
        map_location: Device to load checkpoint onto (e.g., 'cpu', 'cuda:0')
        **model_overrides: Override model spec attributes (input_length, bin_size, output_bins)

    Returns:
        Model instance implementing BaseModel interface

    Example:
        >>> model = load_model_from_lightning_checkpoint("path/to/checkpoint.ckpt")
        >>> model.eval()
    """
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info(f"Loading Lightning checkpoint: {checkpoint_path}")

    # Load checkpoint
    checkpoint = torch.load(str(checkpoint_path), map_location=map_location, weights_only=False)

    # Determine checkpoint type from hyperparameters
    hyper_parameters = checkpoint.get("hyper_parameters", {})

    # Check if it's a finetuned checkpoint (has pretrained_model_name)
    is_finetuned = "pretrained_model_name" in hyper_parameters.get("model_config", {})

    if is_finetuned:
        from enhancerdesigner.models.lightning_enformer_finetune import EnformerFinetuningModule

        logger.info("Detected finetuned model checkpoint")
        ft_module = EnformerFinetuningModule(**hyper_parameters)
        ft_module.load_state_dict(checkpoint["state_dict"])
        model = ft_module.model
    else:
        from enhancerdesigner.models.lightning_module import BaseLightningModule

        logger.info("Detected training checkpoint")

        # Ensure model_config has _target_ for Hydra instantiation, OR that
        # finetuning_config is present (new unified finetuning format where
        # BaseLightningModule was saved with a finetuning_config and an empty
        # model_config, so _target_ is absent but the model can still be
        # reconstructed via _build_finetuning_model).
        model_config = hyper_parameters.get("model_config", {})
        has_finetuning_config = bool(hyper_parameters.get("finetuning_config"))
        if "_target_" not in model_config and not has_finetuning_config:
            # Try to infer from model type
            logger.warning("No _target_ in model_config, attempting to infer...")
            raise ValueError(
                "Checkpoint model_config missing _target_. Cannot infer model type. "
                "Use model-specific loading function instead."
            )

        train_module = BaseLightningModule(**hyper_parameters)
        train_module.load_state_dict(checkpoint["state_dict"])
        model = train_module.model

    model.eval()

    # Apply any model spec overrides
    for key, value in model_overrides.items():
        if not hasattr(model, key):
            logger.warning(f"  Skipping override: model has no attribute '{key}'")
            continue
        try:
            setattr(model, key, value)
            logger.info(f"  Overrode model.{key} = {value}")
        except AttributeError:
            # Property has no setter; fall back to the private backing field
            private_key = f"_{key}"
            if hasattr(model, private_key):
                setattr(model, private_key, value)
                logger.info(f"  Overrode model.{private_key} = {value} (via backing field)")
            else:
                logger.warning(f"  Skipping override: model.{key} is read-only and has no backing field '_{key}'")

    # Log model info
    logger.info("Successfully loaded model from Lightning checkpoint")
    logger.info(f"  Model type: {type(model).__name__}")
    if hasattr(model, "target_names"):
        num_tracks = (
            len(model.target_names)
            if isinstance(model.target_names, list)
            else sum(len(v) for v in model.target_names.values())
        )
        logger.info(f"  Tracks: {num_tracks}")

    return model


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
    - ``"huggingface_checkpoint"`` — Lightning ``.ckpt`` hosted on HuggingFace Hub.
      Requires ``filename`` and ``architecture`` kwargs (e.g. ``"dilated_cnn"``).
      The checkpoint is downloaded via :func:`huggingface_hub.hf_hub_download` and
      loaded with the architecture-specific loader.
    - ``"alphagenome"`` — AlphaGenome weights hosted on HuggingFace Hub or local file.

    Args:
        model_name: Model or repository identifier
            (e.g. ``"EleutherAI/enformer-official-rough"``,
            ``"johahi/borzoi-replicate-0"``, ``"your-org/dilated-cnn-human"``).
        source: Source type — ``"huggingface"``, ``"huggingface_checkpoint"``,
            or ``"alphagenome"``.
        model_type: Required for ``source="huggingface"``. Explicitly specifies the model
            architecture: ``"enformer"`` or ``"borzoi"``.
        **model_kwargs: Additional kwargs passed to the underlying loader.
            For ``"huggingface_checkpoint"``: ``filename`` (str, default ``"model.ckpt"``)
            and ``architecture`` (str, e.g. ``"dilated_cnn"``).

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

        if model_type == "borzoi":
            from enhancerdesigner.models.borzoi import BorzoiWrapper

            logger.info("Loading Borzoi model")
            model = BorzoiWrapper.from_pretrained(model_name, **model_kwargs)
        elif model_type == "enformer":
            from enhancerdesigner.models.enformer import EnformerWrapper

            logger.info("Loading Enformer model")
            model = EnformerWrapper.from_pretrained(model_name, **model_kwargs)
        else:
            raise ValueError(
                f"Unknown model_type '{model_type}' for source='huggingface'. Supported types: ['enformer', 'borzoi']."
            )

        logger.info(f"Successfully loaded {type(model).__name__} from HuggingFace")
        return model
    elif source == "huggingface_checkpoint":
        from huggingface_hub import hf_hub_download

        filename = model_kwargs.pop("filename", "model.ckpt")
        architecture = model_kwargs.pop("architecture", None)
        map_location = model_kwargs.pop("map_location", None)

        if architecture is None:
            raise ValueError(
                "source='huggingface_checkpoint' requires an 'architecture' kwarg (e.g. architecture='dilated_cnn')."
            )

        logger.info(f"Downloading checkpoint from HuggingFace Hub: {model_name}/{filename}")
        local_path = hf_hub_download(repo_id=model_name, filename=filename)
        logger.info(f"Downloaded to: {local_path}")

        if architecture == "dilated_cnn":
            from enhancerdesigner.models.dilated_cnn import load_dilated_cnn_from_lightning_checkpoint

            model = load_dilated_cnn_from_lightning_checkpoint(local_path, map_location=map_location)
        elif architecture == "enformer":
            from enhancerdesigner.models.enformer import load_enformer_from_lightning_checkpoint

            model = load_enformer_from_lightning_checkpoint(local_path, map_location=map_location)
        elif architecture == "borzoi":
            from enhancerdesigner.models.borzoi import load_borzoi_from_lightning_checkpoint

            model = load_borzoi_from_lightning_checkpoint(local_path, map_location=map_location)
        elif architecture == "decima":
            from enhancerdesigner.models.decima import DecimaWrapper

            # Pass the already-downloaded local_path as the filename so
            # from_pretrained skips the HuggingFace download step.
            model = DecimaWrapper.from_pretrained(model_name, filename=local_path)
        else:
            raise ValueError(
                f"Unsupported architecture '{architecture}' for source='huggingface_checkpoint'. "
                f"Supported architectures: ['dilated_cnn', 'enformer', 'borzoi', 'decima']."
            )

        logger.info(f"Successfully loaded {type(model).__name__} from HuggingFace checkpoint")
        return model
    elif source == "alphagenome":
        from pathlib import Path as _Path

        from enhancerdesigner.models.alphagenome import AlphaGenomeWrapper

        # model_name may be a local file path or a HuggingFace repo ID
        is_local = _Path(model_name).exists() or model_name.endswith((".safetensors", ".pt", ".pth"))
        if is_local:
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


def load_model_from_checkpoint(
    checkpoint_path: str | Path | None = None,
    model_name: str | None = None,
    source: str = "lightning",
    map_location: str | None = None,
    model_type: str | None = None,
    **kwargs: Any,
) -> BaseModel:
    """
    Universal model loading function.

    Loads a pretrained model from various sources based on arguments provided.

    Args:
        checkpoint_path: Path to checkpoint file (for lightning/local sources)
        model_name: Model identifier (for huggingface source)
        source: Source type:
            - "lightning": PyTorch Lightning checkpoint
            - "huggingface": HuggingFace model hub
        map_location: Device mapping for loading
        model_type: Required for ``source="huggingface"``. Architecture type:
            ``"enformer"`` or ``"borzoi"``.
        **kwargs: Additional arguments passed to specific loader

    Returns:
        Model instance implementing BaseModel interface

    Examples:
        >>> # Load from Lightning checkpoint
        >>> model = load_model_from_checkpoint(
        ...     checkpoint_path="path/to/checkpoint.ckpt",
        ...     source="lightning"
        ... )

        >>> # Load from HuggingFace
        >>> model = load_model_from_checkpoint(
        ...     model_name="EleutherAI/enformer-official-rough",
        ...     source="huggingface",
        ...     model_type="enformer",
        ... )
    """
    if source == "lightning":
        if checkpoint_path is None:
            raise ValueError("checkpoint_path required for source='lightning'")
        return load_model_from_lightning_checkpoint(checkpoint_path, map_location=map_location, **kwargs)
    elif source == "huggingface":
        if model_name is None:
            raise ValueError("model_name required for source='huggingface'")
        return load_model_from_pretrained(model_name, source="huggingface", model_type=model_type, **kwargs)
    else:
        raise ValueError(f"Unknown source '{source}'. Supported sources: ['lightning', 'huggingface']")
