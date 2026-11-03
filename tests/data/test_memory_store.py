"""Data-layer construction, ownership and failed-publication cleanup for memory stores."""

from typing import cast

import fsspec
import numpy as np
import pandas as pd
import pytest
import zarr

from regrex.data.storage import memory_store, store_assembly
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.dataset import open_dataset
from regrex.data.storage.store_arrays import read_seq, read_target
from regrex.utils import memory
from regrex.utils.sequence_encoding import N_INDEX, NUC_TO_IDX, NUM_BASES, PADDING_INDEX


def _inputs() -> dict[str, object]:
    return {
        "seq": np.array([[NUC_TO_IDX["A"], N_INDEX], [PADDING_INDEX, NUC_TO_IDX["T"]]], dtype=np.int8),
        "targets": {"target": np.arange(12, dtype=np.float32).reshape(2, 3, 2)},
        "tracks": pd.DataFrame({"track_id": ["t0", "t1"]}),
        "sequences": pd.DataFrame({"id": ["s0", "s1"]}),
        "species": "human",
        "target_metadata": {"target": {"kind": "continuous"}},
    }


def test_build_memory_store_publishes_owned_arrays_and_annotations() -> None:
    inputs = _inputs()
    seq = cast(np.ndarray, inputs["seq"])
    targets = cast(dict[str, np.ndarray], inputs["targets"])
    tracks = cast(pd.DataFrame, inputs["tracks"])
    expected_seq, expected_target = seq.copy(), targets["target"].copy()
    owner = memory_store.build_memory_store(**inputs)  # type: ignore[arg-type]
    try:
        seq[:] = N_INDEX
        targets["target"][:] = -100
        tracks.loc[0, "track_id"] = "changed"
        group = zarr.open_group(owner.url, mode="r")["human"]
        np.testing.assert_array_equal(read_seq(group, slice(None), label="test"), expected_seq)
        np.testing.assert_array_equal(
            read_target(group, "target", slice(None), slice(None), label="test"), expected_target
        )
        assert resolve(owner.url, "human", "tracks").read()["track_id"].tolist() == ["t0", "t1"]
        assert resolve(owner.url, "human", "sequences").read()["id"].tolist() == ["s0", "s1"]
    finally:
        owner.close()
    assert not fsspec.filesystem("memory").exists(owner.url)


@pytest.mark.parametrize("operation", ["write_species_arrays", "publish_frame", "publish_target_metadata"])
def test_build_memory_store_removes_partial_writes_immediately(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    original = getattr(store_assembly, operation)
    written: list[str] = []
    filesystem = fsspec.filesystem("memory")

    def fail_after_write(*args: object, **kwargs: object) -> None:
        original(*args, **kwargs)
        url = cast(str, args[0])
        assert filesystem.exists(url)
        written.append(url)
        raise OSError("injected publication failure")

    monkeypatch.setattr(store_assembly, operation, fail_after_write)
    with pytest.raises(OSError, match="injected publication failure") as error:
        memory_store.build_memory_store(**_inputs())  # type: ignore[arg-type]
    # Retain the exception/traceback: cleanup must not depend on garbage collection.
    assert error.value.__traceback__ is not None
    assert len(written) == 1
    assert not filesystem.exists(written[0])


def test_build_memory_store_checks_memory_before_creating_a_store(monkeypatch: pytest.MonkeyPatch) -> None:
    filesystem = fsspec.filesystem("memory")
    before = set(filesystem.store)
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: 0)
    with pytest.raises(MemoryError, match="pass fewer rows"):
        memory_store.build_memory_store(**_inputs())  # type: ignore[arg-type]
    assert set(filesystem.store) == before


@pytest.mark.parametrize("invalid_input", ["one_hot_dna", "primary_target", "secondary_target"])
def test_invalid_arrays_are_rejected_before_memory_check(
    monkeypatch: pytest.MonkeyPatch,
    invalid_input: str,
) -> None:
    inputs = _inputs()
    error: type[Exception]
    if invalid_input == "one_hot_dna":
        inputs["seq"] = np.zeros((2, 2, NUM_BASES), dtype=np.float32)
        error, match = TypeError, "seq must hold canonical integer DNA"
    elif invalid_input == "primary_target":
        inputs["targets"] = {"target": np.zeros((2, 2), dtype=np.float32)}
        error, match = ValueError, "target 'target' has shape"
    else:
        targets = cast(dict[str, np.ndarray], inputs["targets"])
        targets["target__extra"] = np.zeros((2, 1, 3), dtype=np.float32)
        inputs["target_metadata"] = {"target": {"kind": "continuous"}, "target__extra": {"kind": "continuous"}}
        error, match = ValueError, "target 'target__extra' has shape"
    filesystem = fsspec.filesystem("memory")
    before = set(filesystem.store)
    monkeypatch.setattr(memory, "available_memory_bytes", lambda: 1)

    with pytest.raises(error, match=match):
        memory_store.build_memory_store(**inputs)  # type: ignore[arg-type]

    assert set(filesystem.store) == before


def test_build_memory_store_publishes_declared_roles() -> None:
    inputs = _inputs()
    cast(pd.DataFrame, inputs["tracks"])["strand"] = ["+", "."]
    cast(pd.DataFrame, inputs["sequences"])["fold"] = ["train", "test"]
    owner = memory_store.build_memory_store(  # type: ignore[arg-type]
        **inputs, sequence_roles={"fold": "split"}, track_roles={"strand": "strand"}
    )
    try:
        (info,) = open_dataset(owner.url).species
        assert info.strand_variable == "strand"
        assert info.split_variables == ("fold",)
    finally:
        owner.close()


@pytest.mark.parametrize(
    "overrides, error, match",
    [
        ({"sequence_roles": None}, TypeError, "sequence_roles must map sequences column names to 'split'"),
        ({"sequence_roles": {"missing": "split"}}, ValueError, "sequence_roles names 'missing'"),
        ({"track_roles": {"track_id": "strand"}}, ValueError, "track_roles cannot declare 'track_id'"),
        ({"track_roles": {"strand": "split"}}, ValueError, r"track_roles\['strand'\] must be 'strand'"),
        ({"sequences": pd.DataFrame({"id": ["s0", "s1"], "left_pad": [0, 0]})}, ValueError, "reserved for stored"),
    ],
)
def test_invalid_declarations_create_no_store(overrides: dict[str, object], error: type[Exception], match: str) -> None:
    inputs = _inputs()
    cast(pd.DataFrame, inputs["tracks"])["strand"] = ["+", "."]
    inputs.update(overrides)
    filesystem = fsspec.filesystem("memory")
    before = set(filesystem.store)

    with pytest.raises(error, match=match):
        memory_store.build_memory_store(**inputs)  # type: ignore[arg-type]

    assert set(filesystem.store) == before
