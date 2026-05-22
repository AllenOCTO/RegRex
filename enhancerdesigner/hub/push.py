"""Push Lightning checkpoints to HuggingFace Hub."""

import logging
from pathlib import Path

from enhancerdesigner.hub.auth import get_hf_token
from enhancerdesigner.hub.model_card import generate_model_card

logger = logging.getLogger(__name__)


def push_to_hub(
    checkpoint_path: str | Path,
    repo_id: str,
    *,
    private: bool = True,
    token: str | None = None,
    description: str | None = None,
    tags: list[str] | None = None,
    metrics: dict[str, float] | None = None,
    wandb_run_dir: str | Path | None = None,
    create_model_card: bool = True,
) -> str:
    """Upload a Lightning checkpoint to HuggingFace Hub.

    Uploads the ``.ckpt`` file directly without format conversion.
    Optionally generates and uploads a model card (README.md).

    Parameters
    ----------
    checkpoint_path : str or Path
        Path to the Lightning ``.ckpt`` file to upload.
    repo_id : str
        HuggingFace repository ID (e.g. ``"org/model-name"``).
    private : bool
        Whether to create a private repository.
    token : str or None
        HuggingFace token. Resolved via :func:`~enhancerdesigner.hub.auth.get_hf_token`
        if not provided.
    description : str or None
        Optional description for the model card.
    tags : list of str or None
        Additional tags for the model card.
    metrics : dict of str to float or None
        Training/validation metrics to include in the model card. If None,
        attempts to auto-discover from W&B summary relative to the checkpoint.
    wandb_run_dir : str or Path or None
        Explicit path to a W&B run directory for metrics discovery.
        Only used if ``metrics`` is None.
    create_model_card : bool
        Whether to generate and upload a model card.

    Returns
    -------
    str
        URL of the HuggingFace repository.

    Raises
    ------
    FileNotFoundError
        If the checkpoint file does not exist.
    AuthenticationError
        If no token is available (token is required for pushing).
    """
    from huggingface_hub import HfApi

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    resolved_token = get_hf_token(token, required=True)

    api = HfApi(token=resolved_token)

    # Create or get repo
    logger.info(f"Creating/accessing repository: {repo_id}")
    api.create_repo(
        repo_id=repo_id,
        private=private,
        exist_ok=True,
    )

    # Upload checkpoint
    logger.info(f"Uploading checkpoint: {checkpoint_path.name}")
    api.upload_file(
        path_or_fileobj=str(checkpoint_path),
        path_in_repo=checkpoint_path.name,
        repo_id=repo_id,
    )

    # Generate and upload model card
    if create_model_card:
        # Auto-discover metrics from W&B if not explicitly provided
        resolved_metrics = metrics
        if resolved_metrics is None:
            from enhancerdesigner.hub.metrics import load_metrics_from_wandb

            resolved_metrics = load_metrics_from_wandb(checkpoint_path, wandb_run_dir=wandb_run_dir)

        logger.info("Generating model card")
        card_content = generate_model_card(
            checkpoint_path,
            repo_id,
            description=description,
            tags=tags,
            metrics=resolved_metrics,
        )
        api.upload_file(
            path_or_fileobj=card_content.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
        )

    repo_url_str = f"https://huggingface.co/{repo_id}"
    logger.info(f"Model pushed successfully: {repo_url_str}")
    return repo_url_str
