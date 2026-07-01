"""Internal config helpers for the evaluation module."""

from pathlib import Path


def get_config_dir() -> Path:
    """Return the absolute path to the project's ``conf/`` directory.

    Returns:
        Absolute path to the Hydra config directory.
    """
    # Walk up from this file to find the project root (where conf/ lives)
    current = Path(__file__).resolve().parent
    for _ in range(5):
        candidate = current / "conf"
        if candidate.is_dir():
            return candidate.resolve()
        current = current.parent

    # Fallback: assume CWD has conf/
    fallback = Path.cwd() / "conf"
    if fallback.is_dir():
        return fallback.resolve()

    raise FileNotFoundError("Cannot locate 'conf/' directory from evaluation module")
