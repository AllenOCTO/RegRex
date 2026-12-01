"""Tests for the lentiMPRA tutorial bundle built by ``scripts/mpra/prepare_lentimpra_tutorial_data.py``.

The network is replaced by a fake ``urlopen`` serving a small synthetic table and licence, pinned
in place of the real ones, so these tests cover the bundle mechanics only.
"""

from __future__ import annotations

import errno
import gzip
import hashlib
import importlib.util
import io
import os
import zipfile
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

import regrex as rr

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "mpra"
LICENSE = b"MIT License\nCopyright 2024 Example Author\n"
COMPLEMENT = str.maketrans("ACGT", "TGCA")


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _table() -> pd.DataFrame:
    """Four elements as measured (``rev == 0``) and as their reverse complements (``rev == 1``)."""
    rng = np.random.default_rng(7)
    measured = pd.DataFrame(
        {
            "seq_id": ["cre0", "cre1", "cre1_Reversed:", "cre2"],
            "seq": ["".join(rng.choice(list("ACGT"), 230)) for _ in range(4)],
            "mean_value": [0.5, -1.25, 2.0, 0.0],
            "fold": [1, 10, 2, 3],
            "rev": 0,
        }
    )
    reverse = measured.assign(seq=measured["seq"].map(lambda s: s.translate(COMPLEMENT)[::-1]), rev=1)
    return pd.concat([measured, reverse]).sort_index(kind="stable").reset_index(drop=True)


@pytest.fixture
def bundle(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The bundle script, wired to a prepare script whose HepG2 pin and licence serve local fixtures."""
    prepare = _load("prepare_lentimpra")
    module = _load("prepare_lentimpra_tutorial_data")
    payload = _table().to_csv(sep="\t", index=False).encode()
    pinned = prepare.PinnedTable("datasets/original/HepG2.tsv", hashlib.sha256(payload).hexdigest(), len(payload))
    monkeypatch.setitem(prepare.PINNED_TABLES, "HepG2", pinned)
    served = {pinned.url: payload, prepare.RAW_URL.format(path=module.LICENSE_PATH): LICENSE}
    monkeypatch.setattr(prepare.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(served[url]))
    monkeypatch.setattr(module, "LICENSE_SHA256", hashlib.sha256(LICENSE).hexdigest())
    monkeypatch.setattr(module, "_load_prepare_script", lambda: prepare)
    return module


def test_bundle_holds_measured_constructs_as_table_and_store(bundle: ModuleType, tmp_path: Path) -> None:
    out = tmp_path / "v1"
    bundle.build_bundle(out, ["HepG2"])

    names = ["HepG2.csv.gz", "HepG2.zarr.zip", "LICENSE.human_legnet", "README.md", "SHA256SUMS"]
    assert sorted(p.name for p in out.iterdir()) == names
    sums = dict(reversed(line.split("  ")) for line in (out / "SHA256SUMS").read_text().splitlines())
    assert sums == {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in names[:3]}
    assert (out / "LICENSE.human_legnet").read_bytes() == LICENSE

    table = pd.read_csv(out / "HepG2.csv.gz")
    measured = _table().query("rev == 0").reset_index(drop=True)
    assert table.columns.tolist() == ["seq_id", "seq", "mean_value", "fold", "split"]
    assert table["seq_id"].tolist() == measured["seq_id"].tolist()
    prepare = bundle._load_prepare_script()
    assert table["seq"].tolist() == [s + prepare.PROMOTER_SEQ + prepare.BARCODE_SEQ for s in measured["seq"]]
    assert table["split"].tolist() == ["val", "test", "train", "train"]

    with zipfile.ZipFile(out / "HepG2.zarr.zip") as archive:
        assert {Path(name).parts[0] for name in archive.namelist()} == {"HepG2.zarr"}
        assert {info.date_time for info in archive.infolist()} == {(1980, 1, 1, 0, 0, 0)}
        archive.extractall(tmp_path / "unzipped")
    data = rr.Data(tmp_path / "unzipped" / "HepG2.zarr").split("split")
    assert data.input_length == 281
    assert data.sequences["id"].tolist() == measured["seq_id"].tolist()
    np.testing.assert_allclose(data.target()[:, 0, 0], measured["mean_value"].to_numpy())

    readme = (out / "README.md").read_text()
    assert "https://doi.org/10.1038/s41586-024-08430-9" in readme
    assert "| HepG2 | 8 | 4 | 2 | 1 | 1 |" in readme


def test_gzip_table_does_not_depend_on_build_time(bundle: ModuleType, tmp_path: Path) -> None:
    bundle.build_bundle(tmp_path / "a", ["HepG2"])
    bundle.build_bundle(tmp_path / "b", ["HepG2"])
    assert (tmp_path / "a" / "HepG2.csv.gz").read_bytes() == (tmp_path / "b" / "HepG2.csv.gz").read_bytes()
    assert gzip.decompress((tmp_path / "a" / "HepG2.csv.gz").read_bytes()).startswith(b"seq_id,seq,")


def test_published_version_is_never_overwritten(bundle: ModuleType, tmp_path: Path) -> None:
    out = tmp_path / "v1"
    out.mkdir()
    (out / "README.md").write_text("published")
    with pytest.raises(FileExistsError, match="not empty"):
        bundle.build_bundle(out, ["HepG2"])
    assert (out / "README.md").read_text() == "published"


def test_failed_build_leaves_output_reusable(
    bundle: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pinned = bundle.LICENSE_SHA256
    monkeypatch.setattr(bundle, "LICENSE_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="pinned licence"):
        bundle.build_bundle(tmp_path / "v1", ["HepG2"])
    assert not (tmp_path / "v1").exists()

    monkeypatch.setattr(bundle, "LICENSE_SHA256", pinned)
    bundle.build_bundle(tmp_path / "v1", ["HepG2"])
    assert (tmp_path / "v1" / "LICENSE.human_legnet").exists()


def test_failed_publication_leaves_output_reusable(
    bundle: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_dir = tmp_path / "v1"
    output_dir.mkdir()
    rename = os.rename

    def full_destination(src: str | Path, dst: str | Path) -> None:
        if Path(dst) == output_dir or Path(dst).parent == output_dir:
            raise OSError(errno.ENOSPC, "No space left on device", str(dst))
        rename(src, dst)

    monkeypatch.setattr(os, "rename", full_destination)
    with pytest.raises(OSError, match="No space left"):
        bundle.build_bundle(output_dir, ["HepG2"])
    assert not output_dir.exists() or not any(output_dir.iterdir())
    assert [path.name for path in tmp_path.iterdir() if path != output_dir] == []

    monkeypatch.setattr(os, "rename", rename)
    bundle.build_bundle(output_dir, ["HepG2"])
    assert (output_dir / "SHA256SUMS").exists()


def test_duplicate_measured_ids_are_refused(bundle: ModuleType) -> None:
    table = _table().assign(split="train")
    table.loc[2, "seq_id"] = "cre0"
    with pytest.raises(ValueError, match="Duplicate seq_id"):
        bundle.forward_constructs(table)
