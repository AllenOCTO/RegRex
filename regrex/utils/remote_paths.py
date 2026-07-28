"""Path helpers that work for both local filesystem paths and fsspec URLs (e.g. ``gs://``).

``pathlib.Path`` mangles URLs (``gs://b/x`` -> ``gs:/b/x``), so any code that must accept a
remote store URL -- the zarr converter output and the zarr reader input -- uses these helpers
instead of ``Path`` arithmetic. Local paths are handled via ``Path`` so behavior is unchanged.
"""

from __future__ import annotations

import glob
from pathlib import Path


def is_remote(path: str | Path) -> bool:
    """True for fsspec URLs (``gs://``, ``s3://``, ...), False for local paths."""
    return "://" in str(path)


def rjoin(base: str | Path, *parts: str) -> str:
    """Join path parts, keeping fsspec URLs intact."""
    if is_remote(base):
        return "/".join([str(base).rstrip("/"), *parts])
    return str(Path(base, *parts))


def rparent(path: str | Path) -> str:
    """Parent directory, keeping fsspec URLs intact.

    Preserves the ``scheme://`` prefix (naive ``rsplit`` would turn ``gs://bucket`` into
    ``gs:/``); a bucket-root URL with no sub-path is returned unchanged (no parent above it).
    """
    s = str(path)
    if is_remote(s):
        scheme, _, rest = s.partition("://")
        rest = rest.rstrip("/")
        if "/" not in rest:
            return f"{scheme}://{rest}"  # bucket root: no parent above it
        return f"{scheme}://{rest.rsplit('/', 1)[0]}"
    return str(Path(s).parent)


def rglob(pattern: str) -> list[str]:
    """Glob local or remote (fsspec) paths, returning fully-qualified paths."""
    if is_remote(pattern):
        import fsspec

        fs, _, _ = fsspec.get_fs_token_paths(pattern)
        proto = str(pattern).split("://", 1)[0]
        return [f"{proto}://{p}" for p in fs.glob(pattern)]
    return glob.glob(pattern)
