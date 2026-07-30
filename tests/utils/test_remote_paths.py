"""Unit tests for local/remote path helpers (regrex.utils.remote_paths)."""

from pathlib import Path

from regrex.utils.remote_paths import is_remote, rglob, rjoin, rparent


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


def test_rparent_bucket_root_keeps_scheme():
    # A bucket-root URL has no parent above it; must not degrade to "gs:/".
    assert rparent("gs://bucket") == "gs://bucket"
    assert rparent("gs://bucket/") == "gs://bucket"


def test_rglob_local(tmp_path):
    (tmp_path / "a-0.tfr").write_text("")
    (tmp_path / "a-1.tfr").write_text("")
    (tmp_path / "b.txt").write_text("")
    hits = sorted(rglob(str(tmp_path / "a-*.tfr")))
    assert [Path(h).name for h in hits] == ["a-0.tfr", "a-1.tfr"]
