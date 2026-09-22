"""Path helpers that work for both local filesystem paths and fsspec URLs (e.g. ``gs://``).

``pathlib.Path`` mangles URLs (``gs://b/x`` -> ``gs:/b/x``), so any code that must accept a
remote store URL -- the zarr converter output and the zarr reader input -- uses these helpers
instead of ``Path`` arithmetic. Local paths are handled via ``Path`` so behavior is unchanged.
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import BinaryIO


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


def path_exists(path: str | Path) -> bool:
    """Existence check that works for local paths and fsspec URLs (``gs://``)."""
    if is_remote(path):
        import fsspec

        fs, _, _ = fsspec.get_fs_token_paths(str(path))
        return bool(fs.exists(str(path)))
    return Path(path).exists()


def open_binary(path: str | Path) -> BinaryIO:
    """Open a path for binary reading, transparently handling fsspec URLs."""
    if is_remote(path):
        import fsspec

        return fsspec.open(str(path), "rb").open()
    return Path(path).open("rb")


def open_binary_write(path: str | Path) -> BinaryIO:
    """Open a path for binary writing, transparently handling fsspec URLs.

    Writing through the returned handle (e.g. with ``pyarrow.parquet.write_table``) works for any
    fsspec scheme, including ones PyArrow has no built-in filesystem for (``memory://``, and any
    other scheme without a corresponding ``pyarrow.fs`` implementation): PyArrow given a bare
    remote path/URL string resolves the filesystem itself and only recognizes a few schemes.
    Local parent directories are created; remote ones are created implicitly by the write.
    """
    if is_remote(path):
        import fsspec

        return fsspec.open(str(path), "wb").open()
    local = Path(path)
    local.parent.mkdir(parents=True, exist_ok=True)
    return local.open("wb")


def rglob(pattern: str) -> list[str]:
    """Glob local or remote (fsspec) paths, returning fully-qualified paths."""
    if is_remote(pattern):
        import fsspec

        fs, _, _ = fsspec.get_fs_token_paths(pattern)
        proto = str(pattern).split("://", 1)[0]
        return [f"{proto}://{p}" for p in fs.glob(pattern)]
    return glob.glob(pattern)


def rrelative(base: str | Path, path: str | Path) -> str | None:
    """Return ``path`` expressed relative to ``base``, or ``None`` when it is not under it.

    Local paths are compared after resolution so symlinks and ``..`` segments do not
    produce spurious "outside the tree" answers. A local/remote mix is never nested.

    Args:
        base: Directory the result is relative to.
        path: Path or URL to express relative to ``base``.

    Returns:
        A POSIX-style relative path, or ``None`` if ``path`` lies outside ``base``.
    """
    if is_remote(base) != is_remote(path):
        return None
    if is_remote(base):
        base_s = str(base).rstrip("/") + "/"
        path_s = str(path)
        return path_s[len(base_s) :] if path_s.startswith(base_s) else None
    base_resolved = Path(base).expanduser().resolve()
    path_resolved = Path(path).expanduser().resolve()
    try:
        return path_resolved.relative_to(base_resolved).as_posix()
    except ValueError:
        return None


def rsame(left: str | Path, right: str | Path) -> bool:
    """True when two paths designate the same location (local paths compared after resolution)."""
    if is_remote(left) or is_remote(right):
        return str(left).rstrip("/") == str(right).rstrip("/")
    return Path(left).expanduser().resolve() == Path(right).expanduser().resolve()
