"""Internal composition of ``data`` group presets for metadata-only Data views.

Composes one ``data/<name>`` option under an explicit config context, applies explicit
parameter values as Python values (never as override strings) and checks the shape of the
keys a Data view takes. Store-dependent checks belong to :mod:`regrex.data.data_view`.
"""

from __future__ import annotations

import difflib
import os
import re
from collections.abc import Mapping
from typing import Any, cast

from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict
from omegaconf.errors import OmegaConfBaseException

from regrex.data.data_view import MULTI_SPECIES, SINGLE_SPECIES

from .hydra import _compose_config, _config_error, _ConfigContext, _group_options

_DATA_GROUP = "data"
# Keys a Data view takes. Loading, batching and trainer settings belong to operations.
_DATA_KEYS = ("zarr_root", "mode", "species", "split_config", "selection")
_REQUIRED_KEYS = ("zarr_root", "mode", "species")
# ``split_config: null`` explicitly declares no split; other keys are omitted instead.
_NULLABLE_KEYS = frozenset({"split_config"})
_INTERPOLATION = re.compile(r"(\\*)\$\{")


def _compose_data_node(config: object, context: _ConfigContext) -> DictConfig:
    if not isinstance(config, str):
        raise _config_error(TypeError, f"Data config must be a data config name (str), got {config!r}.")
    options = _group_options(_DATA_GROUP, context)
    if config not in options:
        close = difflib.get_close_matches(config, options, n=3)
        hint = f" Did you mean {close}?" if close else ""
        raise _config_error(
            ValueError,
            f"Unknown data config {config!r}.{hint} Available data configs: {options}. "
            "Open a store path directly with Data(path).",
        )
    return cast(DictConfig, _compose_config(overrides=[f"+{_DATA_GROUP}={config}"], context=context)[_DATA_GROUP])


def _plain(value: object, key: str, source: str) -> object:
    """Return *value* as fresh plain config values taken literally, rejecting live objects."""
    if isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    try:
        return cast(dict[str, object], OmegaConf.to_container(OmegaConf.create({key: value}), resolve=False))[key]
    except (OmegaConfBaseException, ValueError) as exc:
        raise _config_error(
            TypeError, f"{source}: {key} must hold plain config values, got {type(value).__name__}: {exc}"
        ) from exc


def _escaped(value: object) -> object:
    """Return plain *value* with every string escaped so OmegaConf reads it literally."""
    if isinstance(value, str):
        # ``\${`` is a literal ``${``; backslashes before it are doubled to stay literal too.
        return _INTERPOLATION.sub(lambda match: match.group(1) * 2 + "\\${", value)
    if isinstance(value, dict):
        return {key: _escaped(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_escaped(item) for item in value]
    return value


def _resolved(node: DictConfig, key: str, source: str) -> object:
    """Return ``node[key]`` with interpolations resolved, as plain values."""
    try:
        value = OmegaConf.select(node, key, throw_on_missing=True)
        return OmegaConf.to_container(value, resolve=True) if isinstance(value, DictConfig | ListConfig) else value
    except OmegaConfBaseException as exc:
        reason = str(exc).splitlines()[0]
        raise _config_error(
            ValueError,
            f"{source} cannot resolve {key}: {reason}. Pass {key} or the value it depends on as a Data parameter.",
        ) from exc


def _check_types(settings: dict[str, Any], source: str) -> None:
    zarr_root = settings["zarr_root"]
    if not isinstance(zarr_root, str) or not zarr_root:
        raise _config_error(TypeError, f"{source}: zarr_root must be a non-empty store path, got {zarr_root!r}.")
    mode, species = settings["mode"], settings["species"]
    if mode == SINGLE_SPECIES:
        if not isinstance(species, str) or not species:
            raise _config_error(
                TypeError,
                f"{source}: mode 'single-species' takes one species name, got {species!r}; use mode "
                "'multi-species' for a list.",
            )
    elif mode == MULTI_SPECIES:
        if not isinstance(species, list) or not species or not all(isinstance(name, str) for name in species):
            raise _config_error(
                TypeError, f"{source}: mode 'multi-species' takes a non-empty list of species names, got {species!r}."
            )
        if len(set(species)) != len(species):
            raise _config_error(ValueError, f"{source}: species repeats a name: {species}.")
    else:
        raise _config_error(
            ValueError, f"{source}: mode must be {SINGLE_SPECIES!r} or {MULTI_SPECIES!r}, got {mode!r}."
        )


def _compose_data_config(config: str, params: Mapping[str, object], context: _ConfigContext) -> dict[str, Any]:
    """Compose ``data/<config>`` with explicit *params* into a new plain mapping of Data keys.

    Explicit parameters replace the preset's values. The result always holds ``zarr_root``,
    ``mode`` and ``species``, and ``split_config``/``selection`` when declared; a
    ``split_config`` of ``None`` means no split. Interpolations resolve after the parameters
    are applied, so preset fields that depend on a parameter follow it; parameter strings are
    taken literally. ``???`` values must be supplied.

    Raises:
        TypeError: *config* is not a str, a key is not a Data parameter, or a value is ``None``
            where only omission is allowed, of the wrong type, or a live object.
        ValueError: *config* is not a data option, a required value is missing or cannot be
            resolved, or ``mode`` is unknown.
    """
    node = _compose_data_node(config, context)
    source = f"Data(config={config!r})"
    unknown = sorted(set(node) - set(_DATA_KEYS))
    if unknown:
        raise _config_error(
            TypeError,
            f"Data config {config!r} declares {unknown}, which a Data view does not take; Data takes "
            f"{list(_DATA_KEYS)}. Loading, batching and trainer settings belong to the operation, and "
            "Data(config=...) opens stored datasets declared by zarr_root.",
        )
    unknown_params = sorted(set(params) - set(_DATA_KEYS))
    if unknown_params:
        hints = "".join(
            f" Did you mean {match[0]!r} for {key!r}?"
            for key in unknown_params
            if (match := difflib.get_close_matches(key, _DATA_KEYS, n=1))
        )
        raise _config_error(
            TypeError,
            f"Unknown Data parameter(s) {unknown_params}; Data takes {list(_DATA_KEYS)}. Loading, batching "
            f"and trainer settings belong to the operation.{hints}",
        )

    # Explicit values replace preset values before anything resolves, so dependent fields such as
    # ``zarr_root: /data/${.species}.zarr`` follow them. Escaping keeps Python strings literal.
    with open_dict(node):
        for key, value in params.items():
            if value is None and key not in _NULLABLE_KEYS:
                raise _config_error(
                    TypeError, f"{source}: {key} cannot be None; omit it to keep the data config's value."
                )
            node[key] = None if value is None else _escaped(_plain(value, key, source))

    settings: dict[str, Any] = {}
    for key in _DATA_KEYS:
        if key in node:  # OmegaConf reports ``???`` values as absent
            value = _resolved(node, key, source)
            if value is None and key not in _NULLABLE_KEYS:
                raise _config_error(TypeError, f"{source}: {key} is null in the data config; omit or set it.")
            settings[key] = value
        elif key in _REQUIRED_KEYS:
            raise _config_error(
                ValueError,
                f"{source} has no value for {key}; pass it explicitly, for example Data(config=..., {key}=...).",
            )
    _check_types(settings, source)
    return settings
