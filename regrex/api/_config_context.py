"""Global config-directory defaults and immutable per-call capture for the Python API.

Low-level config helpers in :mod:`regrex._config` never read these defaults;
API callers capture a :class:`~regrex._config._ConfigContext` and pass it explicitly.
"""

from collections.abc import Sequence
from pathlib import Path

from regrex._config import _config_error, _ConfigContext, _normalize_config_dirs

from ._contracts import _OMITTED, _Omitted

_default_context = _ConfigContext()


def _set_default_config_dirs(config_dirs: Sequence[str | Path]) -> None:
    """Replace the defaults used by future omitted-``config_dirs`` captures."""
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
