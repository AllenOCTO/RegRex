"""Push Lightning checkpoints to HuggingFace Hub."""

import logging
from pathlib import Path

from regrex.hub.auth import get_hf_token
from regrex.hub.model_card import generate_model_card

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
    license: str | None = None,  # noqa: A002 — matches the HuggingFace card-metadata field name
    license_name: str | None = None,
    license_link: str | None = None,
    license_file: str | Path | None = None,
) -> str:
    """Upload a Lightning checkpoint to HuggingFace Hub.

    Uploads the `.ckpt` file directly without format conversion.
    Optionally generates and uploads a model card (README.md).

    Parameters
    ----------
    checkpoint_path : str or Path
        Path to the Lightning `.ckpt` file to upload.
    repo_id : str
        HuggingFace repository ID (e.g. `"org/model-name"`).
    private : bool
        Whether the repository must be private. A new repository is created private; an
        existing public repository is refused rather than uploaded to.
    token : str or None
        HuggingFace token. Resolved via `get_hf_token()`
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
        Only used if `metrics` is None.
    create_model_card : bool
        Whether to generate and upload a model card.
    license : str or None
        License identifier for the model card metadata (e.g. an SPDX id, or
        `"other"` for a custom license). Forwarded to
        `generate_model_card()`.
    license_name : str or None
        Human-readable license name, required by HuggingFace when
        `license="other"`.
    license_link : str or None
        Link to the license text. If not provided and `license_file` is given,
        it defaults to the uploaded file's name (e.g. `"LICENSE"`).
    license_file : str or Path or None
        Path to a license text file to upload to the repo (as its basename,
        e.g. `LICENSE`).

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
    ValueError
        If ``private`` is true but ``repo_id`` already exists as a public repository.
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
    # create_repo leaves an existing repository's visibility unchanged; never publish a private upload.
    if private and not api.repo_info(repo_id=repo_id).private:
        message = (
            f"Repository {repo_id} is public, so uploading would publish the checkpoint despite private=True. "
            "Make the repository private on the Hub, choose another repo_id, or pass private=False to publish."
        )
        logger.error(message)
        raise ValueError(message)

    # Upload checkpoint
    logger.info(f"Uploading checkpoint: {checkpoint_path.name}")
    api.upload_file(
        path_or_fileobj=str(checkpoint_path),
        path_in_repo=checkpoint_path.name,
        repo_id=repo_id,
    )

    # Upload the license file, if given, and link the card to it by default.
    resolved_license_link = license_link
    if license_file is not None:
        license_file = Path(license_file)
        if not license_file.exists():
            raise FileNotFoundError(f"License file not found: {license_file}")
        logger.info(f"Uploading license file: {license_file.name}")
        api.upload_file(
            path_or_fileobj=str(license_file),
            path_in_repo=license_file.name,
            repo_id=repo_id,
        )
        if resolved_license_link is None:
            resolved_license_link = license_file.name

    # Generate and upload model card
    if create_model_card:
        # Auto-discover metrics from W&B if not explicitly provided
        resolved_metrics = metrics
        if resolved_metrics is None:
            from regrex.hub.metrics import load_metrics_from_wandb

            resolved_metrics = load_metrics_from_wandb(checkpoint_path, wandb_run_dir=wandb_run_dir)

        logger.info("Generating model card")
        card_content = generate_model_card(
            checkpoint_path,
            repo_id,
            description=description,
            tags=tags,
            metrics=resolved_metrics,
            license=license,
            license_name=license_name,
            license_link=resolved_license_link,
        )
        api.upload_file(
            path_or_fileobj=card_content.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
        )

    repo_url_str = f"https://huggingface.co/{repo_id}"
    logger.info(f"Model pushed successfully: {repo_url_str}")
    return repo_url_str
