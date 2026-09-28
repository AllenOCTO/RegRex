"""Global config-directory defaults and immutable per-call capture for the Python API.

Low-level config helpers in :mod:`regrex._config` never read these defaults;
API callers capture a :class:`~regrex._config._ConfigContext` and pass it explicitly.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from regrex._config import _config_error, _ConfigContext, _normalize_config_dirs

from ._contracts import _OMITTED, _Omitted

_default_context = _ConfigContext()


def set_config_dirs(config_dirs: Sequence[str | Path]) -> None:
    """Replace the global default directories for future named-config lookup calls.

    Each entry must be an existing local directory; relative paths resolve against
    the current working directory now. Directories are searched in order after the
    packaged configs, as Hydra searches ``hydra.searchpath``, so packaged configs win
    same-named collisions. Omitting a per-call ``config_dirs`` snapshots these
    defaults; an explicit sequence replaces them, with ``[]`` selecting packaged
    configs only. Changing defaults does not alter existing captures.

    Raises
    ------
    TypeError
        If *config_dirs* is ``None``, a single path rather than a sequence, or
        contains a non-path entry.
    ValueError, NotADirectoryError
        If an entry is empty, a URI, or not an existing directory.
    """
    global _default_context  # pylint: disable=global-statement
    if config_dirs is None:
        raise _config_error(TypeError, "config_dirs cannot be None; pass [] to use packaged configs only.")
    _default_context = _ConfigContext(_normalize_config_dirs(config_dirs))


def _capture_config_context(config_dirs: Sequence[str | Path] | _Omitted = _OMITTED) -> _ConfigContext:
    """Snapshot the defaults when *config_dirs* is omitted; otherwise capture it in their place."""
    if isinstance(config_dirs, _Omitted):
        return _default_context
    if config_dirs is None:
        raise _config_error(
            TypeError, "config_dirs cannot be None; omit it to use the defaults, or pass [] for packaged configs only."
        )
    return _ConfigContext(_normalize_config_dirs(config_dirs))
