"""Core view rules: source paths, persistence, positions and replayable encoding."""

import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

from regrex.data.storage.data_view import SplitChoice, check_positions, is_persistent, local_source, view_config


def test_local_sources_resolve_now_and_uris_keep_their_scheme(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    assert local_source("data/x.zarr") == str(tmp_path / "data" / "x.zarr")
    assert local_source(Path("a/../x.zarr")) == str(tmp_path / "x.zarr")
    assert local_source("~/x.zarr") == os.path.join(str(tmp_path / "home"), "x.zarr")
    assert local_source("gs://bucket/x.zarr") == "gs://bucket/x.zarr"
    for invalid in ("", 3, b"x.zarr"):
        with pytest.raises(TypeError, match="non-empty str or Path"):
            local_source(invalid)  # type: ignore[arg-type]


def test_memory_stores_are_not_persistent() -> None:
    assert not is_persistent("memory://regrex-1.zarr")
    assert is_persistent("/data/x.zarr") and is_persistent("s3://bucket/x.zarr")


def test_positions_keep_order_and_reject_invalid_values() -> None:
    kwargs = {"axis": "tracks", "label": "test", "within": "3 tracks", "hint": "Use IDs."}

    assert check_positions(np.array([2, 0]), 3, **kwargs) == [2, 0]  # type: ignore[arg-type]
    assert check_positions([], 3, **kwargs) == []  # type: ignore[arg-type]
    with pytest.raises(IndexError, match=r"within 3 tracks; out of range: \[3\]"):
        check_positions([3], 3, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"got dict\. Use IDs\."):
        check_positions({0: 1}, 3, **kwargs)  # type: ignore[arg-type]


def test_view_config_encodes_species_split_and_selection_as_new_plain_values() -> None:
    positions = np.array([1, 0], dtype=np.intp)
    split = SplitChoice(method="chromosome", chromosomes=(("train_chroms", ("chr1",)), ("val_chroms", ())))

    single = view_config("/s.zarr", ("human",), {"sequences": positions}, split, label="test")
    assert single == {
        "zarr_root": "/s.zarr",
        "mode": "single-species",
        "species": "human",
        "split_config": {"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": []},
        "selection": {"zarr_root": "/s.zarr", "species": "human", "sequences": [1, 0]},
    }
    assert type(single["selection"]["sequences"][0]) is int  # type: ignore[index]
    multi = view_config("/s.zarr", ("mouse", "human"), {}, None, label="test")
    assert multi == {"zarr_root": "/s.zarr", "mode": "multi-species", "species": ["mouse", "human"]}
    with pytest.raises(ValueError, match="persistent store"):
        view_config("memory://x.zarr", ("human",), {}, None, label="test")


@pytest.mark.parametrize(
    "literal",
    ["${.species}", r"\${.species}", r"\\${.species}", "${missing}", "${oc.env:REGREX_UNSET}", "${"],
)
@pytest.mark.parametrize("method", ["annotation", "chromosome"])
def test_view_config_yaml_replay_preserves_nested_literal_strings(literal: str, method: str) -> None:
    store_path, species = f"/lit{literal}.zarr", f"mouse{literal}"
    split = (
        SplitChoice(method=method, column=f"fold{literal}")
        if method == "annotation"
        else SplitChoice(method=method, chromosomes=(("train_chroms", (f"chr{literal}",)),))
    )
    config = view_config(store_path, (species,), {"sequences": np.array([1, 0])}, split, label="test")

    resolved = OmegaConf.to_container(OmegaConf.create(yaml.safe_dump(config)), resolve=True)

    assert resolved == {
        "zarr_root": store_path,
        "mode": "single-species",
        "species": species,
        "split_config": split.to_config(),
        "selection": {"zarr_root": store_path, "species": species, "sequences": [1, 0]},
    }
    multi = view_config(store_path, (species, "human"), {}, None, label="test")
    assert OmegaConf.to_container(OmegaConf.create(yaml.safe_dump(multi)), resolve=True) == {
        "zarr_root": store_path,
        "mode": "multi-species",
        "species": [species, "human"],
    }
