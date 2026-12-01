"""Tests for the pinned, checksum-verified lentiMPRA download in ``scripts/mpra/prepare_lentimpra.py``.

The network is replaced by a fake ``urllib.request.urlopen`` and the pinned table of each test by
a small fixture, so these tests prove the verification and provenance mechanics only. They do
not establish the real upstream checksums; those were checked against the served files.
"""

from __future__ import annotations

import hashlib
import http.client
import importlib.util
import io
import json
import re
import urllib.error
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "mpra" / "prepare_lentimpra.py"


@pytest.fixture
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_lentimpra", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tsv_bytes(columns: tuple[str, ...] = ("seq_id", "seq", "mean_value", "fold", "rev")) -> bytes:
    rng = np.random.default_rng(3)
    folds = [1, 10, 2, 3, 10, 4]
    frame = pd.DataFrame(
        {
            "seq_id": [f"cre{i}" for i in range(len(folds))],
            "seq": ["".join(rng.choice(list("ACGT"), 230)) for _ in folds],
            "mean_value": [0.5, -1.25, 2.0, 0.0, -0.3, 1.1],
            "fold": folds,
            "rev": [0, 0, 0, 1, 1, 0],
        }
    )
    return frame[list(columns)].to_csv(sep="\t", index=False).encode()


def _pin(script: ModuleType, monkeypatch: pytest.MonkeyPatch, payload: bytes) -> Any:
    pinned = script.PinnedTable("datasets/original/HepG2.tsv", hashlib.sha256(payload).hexdigest(), len(payload))
    monkeypatch.setitem(script.PINNED_TABLES, "HepG2", pinned)
    return pinned


class _Transport:
    """Records requested URLs and serves ``payload``, or raises ``error``."""

    def __init__(self, payload: bytes = b"", error: BaseException | None = None) -> None:
        self.payload = payload
        self.error = error
        self.urls: list[str] = []

    def __call__(self, url: str, timeout: float) -> io.BytesIO:
        self.urls.append(url)
        if self.error is not None:
            raise self.error
        return io.BytesIO(self.payload)


def _serve(script: ModuleType, monkeypatch: pytest.MonkeyPatch, transport: Callable[..., Any]) -> None:
    monkeypatch.setattr(script.urllib.request, "urlopen", transport)


def _listing(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir()) if directory.exists() else []


def test_pinned_sources_name_an_immutable_revision_and_checksums(script: ModuleType) -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", script.SOURCE_REVISION)
    assert set(script.PINNED_TABLES) == {"HepG2", "K562", "WTC11"}
    for cell_type, pinned in script.PINNED_TABLES.items():
        assert pinned.path == f"datasets/original/{cell_type}.tsv"
        assert re.fullmatch(r"[0-9a-f]{64}", pinned.sha256)
        assert pinned.n_bytes > 0
        assert f"/{script.SOURCE_REVISION}/{pinned.path}" in pinned.url
        assert "/main/" not in pinned.url


def test_valid_pinned_input_is_downloaded_verified_and_recorded(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = _tsv_bytes()
    pinned = _pin(script, monkeypatch, payload)
    transport = _Transport(payload)
    _serve(script, monkeypatch, transport)
    data_dir, out = tmp_path / "cache", tmp_path / "out" / "HepG2_all.csv"

    record = script.prepare("HepG2", data_dir, out)

    assert transport.urls == [pinned.url]
    assert (data_dir / "HepG2.tsv").read_bytes() == payload
    assert _listing(data_dir) == ["HepG2.tsv"]  # no partial download left behind
    table = pd.read_csv(out)
    assert table["seq"].str.len().unique().tolist() == [281]
    assert table["split"].tolist() == ["val", "test", "train", "train", "test", "train"]
    on_disk = json.loads(script.provenance_path(out).read_text())
    assert on_disk == record
    assert record["source"] == pinned.record()
    assert record["source"]["revision"] == script.SOURCE_REVISION
    assert record["source"]["license"] == "MIT"
    assert record["output"] == {
        "name": "HepG2_all.csv",
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "bytes": out.stat().st_size,
        "rows": 6,
        "splits": {"test": 2, "train": 3, "val": 1},
    }

    # A second run verifies the cached bytes and never touches the network.
    _serve(script, monkeypatch, _Transport(error=AssertionError("network used for a verified cache")))
    first_output = out.read_bytes()
    assert script.prepare("HepG2", data_dir, out) == record
    assert out.read_bytes() == first_output


def test_downloaded_bytes_with_a_wrong_checksum_are_rejected_and_not_kept(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = _tsv_bytes()
    _pin(script, monkeypatch, payload)
    changed = payload.replace(b"-1.25", b"-1.26")
    assert len(changed) == len(payload)  # same size: only the checksum can tell
    _serve(script, monkeypatch, _Transport(changed))
    dest = tmp_path / "HepG2.tsv"

    with pytest.raises(ValueError, match=r"does not match the pinned source: sha256 .* expected .*Nothing was kept"):
        script.download_table("HepG2", dest)

    assert _listing(tmp_path) == []


def test_corrupted_cache_is_reported_and_never_parsed(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = _tsv_bytes()
    _pin(script, monkeypatch, payload)
    transport = _Transport(payload)
    _serve(script, monkeypatch, transport)
    data_dir, out = tmp_path / "cache", tmp_path / "HepG2_all.csv"
    data_dir.mkdir()
    corrupt = payload[: len(payload) // 2]
    (data_dir / "HepG2.tsv").write_bytes(corrupt)

    with pytest.raises(ValueError, match=r"Cached table .*HepG2.tsv does not match the pinned source.*delete it"):
        script.prepare("HepG2", data_dir, out)

    assert transport.urls == []  # neither silently replaced nor trusted
    assert (data_dir / "HepG2.tsv").read_bytes() == corrupt
    assert not out.exists()
    assert not script.provenance_path(out).exists()


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError("name resolution failed"),
        urllib.error.HTTPError("https://example.invalid", 404, "Not Found", http.client.HTTPMessage(), None),
        http.client.IncompleteRead(b"partial", 100),
    ],
    ids=["unreachable", "http-404", "truncated"],
)
def test_download_failure_is_actionable_and_leaves_nothing(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: BaseException
) -> None:
    pinned = _pin(script, monkeypatch, _tsv_bytes())
    _serve(script, monkeypatch, _Transport(error=error))
    dest = tmp_path / "HepG2.tsv"

    with pytest.raises(OSError, match=rf"Could not download {re.escape(pinned.url)} to .*Check network access"):
        script.download_table("HepG2", dest)

    assert _listing(tmp_path) == []


def test_truncated_body_after_partial_write_leaves_no_partial_file(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = _tsv_bytes()
    _pin(script, monkeypatch, payload)

    class _Truncated(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            if self.tell() > 0:
                raise http.client.IncompleteRead(b"", len(payload))
            return super().read(16)

    _serve(script, monkeypatch, lambda url, timeout: _Truncated(payload))

    with pytest.raises(OSError, match="Could not download"):
        script.download_table("HepG2", tmp_path / "HepG2.tsv")

    assert _listing(tmp_path) == []


def test_cell_type_without_pinned_metadata_is_rejected(script: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"No pinned human_legnet table for cell type 'A549'.*HepG2"):
        script.prepare("A549", tmp_path, tmp_path / "A549_all.csv")
    assert _listing(tmp_path) == []


def test_verified_table_with_invalid_columns_writes_no_provenance(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = _tsv_bytes(columns=("seq_id", "seq", "mean_value", "rev"))  # no fold
    _pin(script, monkeypatch, payload)
    _serve(script, monkeypatch, _Transport(payload))
    out = tmp_path / "HepG2_all.csv"
    stale = script.provenance_path(out)
    stale.write_text('{"output": {"name": "HepG2_all.csv"}}')

    with pytest.raises(ValueError, match=r"Missing required column\(s\) \['fold'\]"):
        script.prepare("HepG2", tmp_path / "cache", out)

    assert not stale.exists()  # an earlier record never survives beside a failed preparation
    assert not out.exists()
