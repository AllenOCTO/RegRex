"""Locate the existing Hydra config tree in wheels and source checkouts."""

import tomllib
from importlib.resources import files
from pathlib import Path

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _config_path() -> str:
    """Return Hydra's package URI, or an absolute path in a verified checkout."""
    if files("regrex").joinpath("conf", "config_train.yaml").is_file():
        return "pkg://regrex.conf"

    source_root = Path(__file__).resolve().parent.parent
    manifest = source_root / "pyproject.toml"
    source_conf = source_root / "conf"
    if manifest.is_file() and (source_conf / "config_train.yaml").is_file():
        with manifest.open("rb") as stream:
            project_name = tomllib.load(stream).get("project", {}).get("name")
        if project_name == "regrex-bio":
            return str(source_conf)

    message = (
        "RegRex Hydra configs were not found in pkg://regrex.conf or a RegRex "
        f"source checkout at {source_root}. Reinstall regrex-bio or use a complete checkout."
    )
    logger.error(message)
    raise FileNotFoundError(message)
