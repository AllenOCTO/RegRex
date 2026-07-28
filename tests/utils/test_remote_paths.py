"""Unit tests for local/remote path helpers (regrex.utils.remote_paths)."""

from pathlib import Path

from regrex.utils.remote_paths import is_remote, rjoin, rparent


def test_is_remote():
    assert is_remote("gs://bucket/x")
    assert is_remote("s3://bucket/x")
    assert not is_remote("/local/x")
    assert not is_remote(Path("/local/x"))


def test_rjoin_keeps_gs_url_intact():
    assert rjoin("gs://bucket/data", "tables", "x.parquet") == "gs://bucket/data/tables/x.parquet"
    assert rjoin("gs://bucket/data/", "tables") == "gs://bucket/data/tables"


def test_rjoin_local_uses_pathlib():
    assert rjoin("/a/b", "c", "d.txt") == str(Path("/a/b/c/d.txt"))


def test_rparent():
    assert rparent("gs://bucket/data/dataset.zarr") == "gs://bucket/data"
    assert rparent("gs://bucket/data/dataset.zarr/") == "gs://bucket/data"
    assert rparent("/a/b/c.zarr") == str(Path("/a/b"))
