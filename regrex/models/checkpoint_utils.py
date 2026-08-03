"""Construction helpers for building models from pretrained foundation weights.

:func:`load_model_from_pretrained` builds a model from an external source
(HuggingFace native weights, a Lightning ``.ckpt`` hosted on the Hub, or
AlphaGenome weights). It is used by the finetuning construction path (referenced
as a Hydra ``_target_`` in the ``conf/`` finetune configs).

To *load a trained model for inference*, use
:func:`regrex.models.load_model` instead — it resolves zoo names,
local checkpoints, S3 URIs, and HuggingFace repos through a single entry point.
"""

from typing import Any

from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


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
    - ``"local_checkpoint"`` — Lightning ``.ckpt`` on the local filesystem. ``model_name``
      is the path to the ``.ckpt`` file; requires an ``architecture`` kwarg
      (e.g. ``"dilated_cnn"``). Loaded with the architecture-specific loader.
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
            from regrex.models.borzoi import BorzoiWrapper

            logger.info("Loading Borzoi model")
            model = BorzoiWrapper.from_pretrained(model_name, **model_kwargs)
        elif model_type == "enformer":
            from regrex.models.enformer import EnformerWrapper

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
            from regrex.models.dilated_cnn import load_dilated_cnn_from_lightning_checkpoint

            model = load_dilated_cnn_from_lightning_checkpoint(local_path, map_location=map_location)
        elif architecture == "enformer":
            from regrex.models.enformer import load_enformer_from_lightning_checkpoint

            model = load_enformer_from_lightning_checkpoint(local_path, map_location=map_location)
        elif architecture == "borzoi":
            from regrex.models.borzoi import load_borzoi_from_lightning_checkpoint

            model = load_borzoi_from_lightning_checkpoint(local_path, map_location=map_location)
        else:
            raise ValueError(
                f"Unsupported architecture '{architecture}' for source='huggingface_checkpoint'. "
                f"Supported architectures: ['dilated_cnn', 'enformer', 'borzoi']."
            )

        logger.info(f"Successfully loaded {type(model).__name__} from HuggingFace checkpoint")
        return model
    elif source == "local_checkpoint":
        architecture = model_kwargs.pop("architecture", None)
        map_location = model_kwargs.pop("map_location", None)

        if architecture is None:
            raise ValueError(
                "source='local_checkpoint' requires an 'architecture' kwarg (e.g. architecture='dilated_cnn')."
            )

        logger.info(f"Loading {architecture} from local Lightning checkpoint: {model_name}")

        if architecture == "dilated_cnn":
            from regrex.models.dilated_cnn import load_dilated_cnn_from_lightning_checkpoint

            model = load_dilated_cnn_from_lightning_checkpoint(model_name, map_location=map_location)
        elif architecture == "enformer":
            from regrex.models.enformer import load_enformer_from_lightning_checkpoint

            model = load_enformer_from_lightning_checkpoint(model_name, map_location=map_location)
        elif architecture == "borzoi":
            from regrex.models.borzoi import load_borzoi_from_lightning_checkpoint

            model = load_borzoi_from_lightning_checkpoint(model_name, map_location=map_location)
        else:
            raise ValueError(
                f"Unsupported architecture '{architecture}' for source='local_checkpoint'. "
                f"Supported architectures: ['dilated_cnn', 'enformer', 'borzoi']."
            )

        logger.info(f"Successfully loaded {type(model).__name__} from local checkpoint")
        return model
    elif source == "alphagenome":
        from pathlib import Path as _Path

        from regrex.models.alphagenome import AlphaGenomeWrapper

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
            f"Unknown source '{source}'. Supported sources: "
            "['huggingface', 'huggingface_checkpoint', 'local_checkpoint', 'alphagenome']"
        )
