"""Internal Hydra config discovery and isolated composition.

Helpers take an optional explicit :class:`_ConfigContext` of captured external
config directories; they never consult the public API's global defaults.
"""

import os
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path

from hydra._internal.config_loader_impl import ConfigLoaderImpl
from hydra._internal.defaults_list import create_defaults_list
from hydra._internal.utils import create_config_search_path
from hydra.core.config_search_path import ConfigSearchPath
from hydra.core.object_type import ObjectType
from hydra.core.override_parser.overrides_parser import OverridesParser
from hydra.core.override_parser.types import Override
from hydra.errors import HydraException
from hydra.types import RunMode
from omegaconf import DictConfig, OmegaConf, open_dict

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _config_path() -> str:
    """Return the ``config_path`` for ``hydra.main``: a package URI, or an absolute path in a verified checkout.

    Only ``hydra.main`` accepts both forms. Python code composes with ``_compose_config`` and reads
    preset files through ``_config_root``.
    """
    if files("regrex").joinpath("conf", "config_train.yaml").is_file():
        return "pkg://regrex.conf"

    source_root = Path(__file__).resolve().parents[2]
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


_FILE_SCHEME = "file://"


def _config_error(error: type[Exception], message: str) -> Exception:
    logger.error(message)
    return error(message)


def _normalize_config_dirs(config_dirs: Sequence[str | Path]) -> tuple[str, ...]:
    """Return *config_dirs* as absolute, normalized directory strings in the given order.

    Relative entries resolve against the current working directory once, here;
    ``~`` is expanded. Every entry must name an existing directory.
    """
    if isinstance(config_dirs, (str, bytes, os.PathLike)) or not isinstance(config_dirs, Sequence):
        raise _config_error(
            TypeError,
            f"config_dirs must be a list or tuple of directory paths, got {config_dirs!r}; "
            "wrap one directory as [path], or pass [] for packaged configs only.",
        )
    normalized = []
    for entry in config_dirs:
        if not isinstance(entry, (str, os.PathLike)):
            raise _config_error(TypeError, f"Config directory entries must be str or Path, got {entry!r}.")
        text = os.fspath(entry)
        if not isinstance(text, str) or not text:
            raise _config_error(ValueError, f"Config directory entries must be non-empty paths, got {entry!r}.")
        if "://" in text:
            raise _config_error(
                ValueError,
                f"Config directory {text!r} is a URI; pass a local directory path instead.",
            )
        path = os.path.abspath(os.path.expanduser(text))
        if not os.path.isdir(path):
            raise _config_error(
                NotADirectoryError,
                f"Config directory {text!r} does not exist or is not a directory (resolved to {path}).",
            )
        normalized.append(path)
    return tuple(normalized)


@dataclass(frozen=True)
class _ConfigContext:
    """Captured external config directories, searched in order after packaged configs.

    ``dirs`` holds absolute directory strings from :func:`_normalize_config_dirs`;
    an empty tuple selects packaged configs only. Instances are immutable and do not
    follow later global defaults or working-directory changes.
    """

    dirs: tuple[str, ...] = ()

    def searchpath(self) -> list[str]:
        """Return the lossless ``hydra.searchpath`` representation of :attr:`dirs`."""
        return [f"{_FILE_SCHEME}{directory}" for directory in self.dirs]

    @classmethod
    def from_searchpath(cls, searchpath: Sequence[str]) -> "_ConfigContext":
        """Rebuild the context recorded by :meth:`searchpath`."""
        if isinstance(searchpath, str) or not isinstance(searchpath, Sequence):
            raise _config_error(TypeError, f"hydra.searchpath must be a list of strings, got {searchpath!r}.")
        dirs = []
        for entry in searchpath:
            if not isinstance(entry, str) or not entry.startswith(_FILE_SCHEME):
                raise _config_error(
                    ValueError,
                    f"Captured hydra.searchpath entries must be {_FILE_SCHEME}<absolute directory>, got {entry!r}.",
                )
            directory = entry.removeprefix(_FILE_SCHEME)
            if not os.path.isabs(directory):
                raise _config_error(
                    ValueError, f"Captured hydra.searchpath entry {entry!r} is not an absolute directory."
                )
            dirs.append(directory)
        context = cls(_normalize_config_dirs(dirs))
        if context.dirs != tuple(dirs):
            raise _config_error(ValueError, f"hydra.searchpath {list(searchpath)!r} is not a normalized capture.")
        return context


def _search_path(context: _ConfigContext | None) -> ConfigSearchPath:
    """Return the packaged search path with *context* directories where ``hydra.searchpath`` goes."""
    search_path = create_config_search_path(_config_path())
    if context is None or not context.dirs:
        return search_path
    # Mirror Hydra's own hydra.searchpath handling: append before the trailing schema source.
    schema = search_path.get_path().pop()
    if schema.provider != "schema":
        raise _config_error(RuntimeError, f"Unexpected last Hydra search-path entry {schema}.")
    for entry in context.searchpath():
        search_path.append(provider="regrex.config_dirs", path=entry)
    search_path.append(schema.provider, schema.path)
    return search_path


def _group_options(group: str, context: _ConfigContext | None = None, *, nested: bool = False) -> list[str]:
    """Return the config options of *group* on the search path :func:`_compose_config` uses.

    By default only the group's own options are listed; configs in its subgroups
    (such as ``checkpoint/zoo/aliases``) are not options of *group*. With
    ``nested=True``, subgroup configs are included under the slash-separated option
    names Hydra accepts for the group (``lab/custom`` for ``task/lab/custom.yaml``),
    sorted together with the direct options. *context* adds captured directories
    exactly as :func:`_compose_config` does for the same context.
    """
    loader = ConfigLoaderImpl(config_search_path=_search_path(context))
    if not nested:
        return loader.get_group_options(group)
    options: list[str] = []
    pending = [""]
    while pending:
        prefix = pending.pop()
        subgroup = f"{group}/{prefix}" if prefix else group
        options.extend(f"{prefix}/{name}" if prefix else name for name in loader.get_group_options(subgroup))
        pending.extend(
            f"{prefix}/{child}" if prefix else child for child in loader.get_group_options(subgroup, ObjectType.GROUP)
        )
    return sorted(options)


def _reject_searchpath_inputs(
    loader: ConfigLoaderImpl, config_name: str | None, overrides: Sequence[str], context: _ConfigContext
) -> None:
    """Fail if an override or the primary config would add to *context*'s search path.

    Hydra builds sources from the first ``hydra.searchpath`` override, or else from the
    primary config, before composition; the composed value can differ, so check inputs.
    """
    sources = [
        f"override {override.input_line!r}"
        for override in OverridesParser.create().parse_overrides(list(overrides))
        if override.key_or_group == "hydra.searchpath"
    ]
    primary = loader.repository.load_config(config_name) if config_name is not None else None
    if primary is not None and OmegaConf.select(primary.config, "hydra.searchpath") is not None:
        sources.append(f"primary config {config_name!r}")
    if sources:
        raise _config_error(
            ValueError,
            f"hydra.searchpath from {', '.join(sources)} conflicts with the captured config directories "
            f"{list(context.dirs)!r}; pass directories only through config_dirs.",
        )


def _compose_config(
    config_name: str | None = None, overrides: Sequence[str] = (), context: _ConfigContext | None = None
) -> DictConfig:
    """Compose a job config with lazy interpolations, without changing Hydra application state.

    Without *context*, a ``hydra.searchpath`` override or primary-config entry behaves
    as in Hydra. With an explicit *context*, the context is the only external search
    path: a ``hydra.searchpath`` override (any spelling) or primary-config entry, even
    ``[]``, raises ``ValueError`` before composition.
    """
    # Public hydra.compose uses GlobalHydra; this loader belongs only to this call.
    loader = ConfigLoaderImpl(config_search_path=_search_path(context))
    try:
        if context is not None:
            _reject_searchpath_inputs(loader, config_name, overrides, context)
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


def _split_overrides(
    config_name: str | None, overrides: Sequence[str], context: _ConfigContext | None = None
) -> tuple[list[str], list[Override]]:
    """Split Hydra *overrides* into defaults-list (group) overrides and config value overrides.

    Hydra applies group overrides while building the defaults list and value overrides to the
    composed config; this returns the group overrides as strings for :func:`_compose_config`
    and the parsed value overrides for :func:`_apply_value_overrides`, in their given order.
    """
    loader = ConfigLoaderImpl(config_search_path=_search_path(context))
    try:
        parsed, repo = loader._parse_overrides_and_create_caching_repo(  # pylint: disable=protected-access
            config_name, list(overrides)
        )
        values = create_defaults_list(
            repo=repo, config_name=config_name, overrides_list=parsed, prepend_hydra=True, skip_missing=False
        ).config_overrides
    except HydraException as exc:
        logger.error("Cannot apply overrides %s to Hydra config %r: %s", list(overrides), config_name, exc)
        raise
    except ValueError as exc:  # Hydra's message for `<group>=null` names neither the override nor the fix
        if "Config group override" not in str(exc):
            raise
        nulls = [
            override.input_line
            for override in parsed
            if not override.is_delete() and override.value() is None and repo.group_exists(override.key_or_group)
        ]
        msg = f"Config groups cannot be set to null: {nulls}. Remove a group with '~<group>', for example '~scheduler'."
        logger.error(msg)
        raise ValueError(msg) from exc
    value_ids = {id(override) for override in values}
    return [override.input_line for override in parsed if id(override) not in value_ids], list(values)


def _apply_value_overrides(cfg: DictConfig, overrides: Sequence[Override]) -> None:
    """Apply parsed config value overrides to *cfg* in place, with Hydra's own semantics."""
    try:
        ConfigLoaderImpl._apply_overrides_to_config(list(overrides), cfg)  # pylint: disable=protected-access
    except HydraException as exc:
        logger.error("Cannot apply overrides %s: %s", [override.input_line for override in overrides], exc)
        raise
