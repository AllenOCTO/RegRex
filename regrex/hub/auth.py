"""HuggingFace token authentication helpers."""

import logging
import os

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


class AuthenticationError(Exception):
    """Raised when a required HuggingFace token cannot be resolved."""


def get_hf_token(token: str | None = None, *, required: bool = False) -> str | None:
    """Resolve a HuggingFace Hub token.

    Resolution order:
    1. Explicit ``token`` argument
    2. ``HF_TOKEN`` environment variable (includes ``.env`` file)
    3. ``None`` (anonymous access)

    Parameters
    ----------
    token : str or None
        Explicit token value. If provided, returned directly.
    required : bool
        If True, raise :class:`AuthenticationError` when no token is found.

    Returns
    -------
    str or None
        The resolved token, or None for anonymous access.

    Raises
    ------
    AuthenticationError
        If ``required=True`` and no token could be resolved.
    """
    if token:
        logger.debug("Using explicitly provided HF token")
        return token

    # Load .env so HF_TOKEN is available regardless of entry point
    load_dotenv()

    env_token = os.environ.get("HF_TOKEN")
    if env_token:
        logger.debug("Using HF token from HF_TOKEN environment variable")
        return env_token

    if required:
        raise AuthenticationError(
            "HuggingFace token is required but not found. "
            "Provide it via the `hf_token` parameter, set the HF_TOKEN environment variable, "
            "or add HF_TOKEN to your .env file."
        )

    logger.debug("No HF token found, proceeding with anonymous access")
    return None
