"""Internal Hydra config discovery and isolated composition."""

import tomllib
from collections.abc import Sequence
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path

from hydra._internal.config_loader_impl import ConfigLoaderImpl
from hydra._internal.utils import create_config_search_path
from hydra.errors import HydraException
from hydra.types import RunMode
from omegaconf import DictConfig, open_dict

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _config_path() -> str:
    """Return the ``config_path`` for ``hydra.main``: a package URI, or an absolute path in a verified checkout.

    Only ``hydra.main`` accepts both forms. Python code composes with ``_compose_config`` and reads
    preset files through ``_config_root``.
    """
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


def _config_root() -> Traversable:
    """Return the config tree behind ``_config_path`` for reading preset files directly."""
    config_path = _config_path()
    if config_path.startswith("pkg://"):
        return files(config_path.removeprefix("pkg://"))
    return Path(config_path)


def _group_options(group: str) -> list[str]:
    """Return the config options of *group* on the search path :func:`_compose_config` uses.

    Only the group's own options are listed; configs in its subgroups (such as
    ``checkpoint/zoo/aliases``) are not options of *group*.
    """
    loader = ConfigLoaderImpl(config_search_path=create_config_search_path(_config_path()))
    return loader.get_group_options(group)


def _compose_config(config_name: str | None = None, overrides: Sequence[str] = ()) -> DictConfig:
    """Compose a job config with lazy interpolations, without changing Hydra application state."""
    # Public hydra.compose uses GlobalHydra; this loader belongs only to this call.
    loader = ConfigLoaderImpl(config_search_path=create_config_search_path(_config_path()))
    try:
        cfg = loader.load_configuration(
            config_name=config_name,
            overrides=list(overrides),
            run_mode=RunMode.RUN,
            from_shell=False,
        )
    except HydraException as exc:
        logger.error("Cannot compose Hydra config %r: %s", config_name, exc)
        raise
    with open_dict(cfg):
        del cfg["hydra"]
    return cfg
