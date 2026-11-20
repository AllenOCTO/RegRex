"""Python genomic construction shares the stored builder's values and geometry."""

import gc
import pickle
import weakref
from copy import deepcopy

import numpy as np
import pandas as pd
import pybigtools
import pyBigWig
import pytest
import torch
import xarray as xr
import zarr
from pyfaidx import Fasta

from regrex import Data
from regrex.data.loading.zarr_dataset import SingleSpecieDataset
from regrex.data.preparation import zarr_build
from regrex.data.preparation.bigwig_signal import bigwig_bins_intervals
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import PROVENANCE_ATTR
from regrex.data.storage.dataset_store import open_store, read_inventory
from regrex.data.storage.specificity import compute_specificity
from regrex.utils.sequence_encoding import NUC_TO_IDX, NUM_BASES


def test_fit_peak_normalization_from_saved_specificity(tmp_path):
    values = np.array([[10, 5], [9, 4.5], [20, 0], [0, 10], [50, 50]], dtype=np.float32)[:, None, :]
    path = tmp_path / "peaks.zarr"
    data = Data.from_arrays(
        seq=np.zeros((len(values), 8), dtype=np.int8),
        targets=values,
        tracks=pd.DataFrame({"track_id": ["a", "b"]}),
        sequences=pd.DataFrame({"id": [f"peak{i}" for i in range(len(values))]}),
        species="human",
        target_metadata={"target": {"kind": "continuous"}},
        duplicate_sequence_policy="allow",
    ).to_zarr(path)
    options = {
        "input_space": "cpm",
        "output_space": "normalized_cpm",
        "fit_scope": "train",
        "fit_population": "train rows",
        "gini_std_threshold": 0,
        "top_k_percent": 1,
        "chunk_size": 2,
    }
    with pytest.raises(ValueError, match="No saved specificity"):
        data.isel(sequences=[3, 0, 2, 1]).fit_peak_normalization(**options)
    with pytest.raises(ValueError, match="persist=False"):
        data.isel(sequences=[0]).specificity()

    scores, _ = data.specificity(method="gini", chunk_size=3)
    reopened = Data(path)
    np.testing.assert_array_equal(reopened.sequences["specificity_score"], scores["specificity"])
    with pytest.raises(ValueError, match="No fitted peak normalization"):
        reopened.normalized_target()
    with pytest.raises(ValueError, match="explicitly selecting"):
        reopened.fit_peak_normalization(**options)
    train = reopened.isel(sequences=[3, 0, 2, 1])
    assert train.fit_peak_normalization(**options) is None
    heldout = Data(path).isel(sequences=[4])
    np.testing.assert_array_equal(heldout.normalized_target(), np.array([[[50, 100]]], dtype=np.float32))
    np.testing.assert_array_equal(reopened.target(), values)
    with pytest.raises(FileExistsError, match="overwrite=True"):
        train.fit_peak_normalization(**options)
    assert train.fit_peak_normalization(**options, overwrite=True, return_weights=True) == {"a": 1.0, "b": 2.0}

    # A different saved score method must actually be reused, not replaced by internal Gini.
    reopened.specificity(method="proportion", persist=True, overwrite=True)
    before = zarr.open_group(str(path), mode="r")["human"].attrs["regrex_peak_normalization"]["parameters"]
    train.fit_peak_normalization(**options, overwrite=True)
    after = zarr.open_group(str(path), mode="r")["human"].attrs["regrex_peak_normalization"]["parameters"]
    assert after["specificity_method"] == "proportion"
    assert after["gini_threshold"] != before["gini_threshold"]

    zarr.open_group(str(path), mode="a")["human"]["target"][0, 0, 0] = 11
    with pytest.raises(ValueError, match="specificity scores are stale"):
        train.fit_peak_normalization(**options, overwrite=True)


@pytest.fixture
def inputs(tmp_path):
    rng = np.random.default_rng(42)
    bases = np.array([base for base, index in NUC_TO_IDX.items() if index < NUM_BASES])
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\n" + "".join(rng.choice(bases, 128)) + "\n>short\nACGTACGT\n")
    with Fasta(fasta):
        pass
    regions = pd.DataFrame(
        {"chromosome": ["chr1", "chr1", "chr1", "short"], "start": [0, 40, 118, 0], "end": [4, 52, 128, 8]}
    )
    bed = tmp_path / "regions.bed"
    regions.to_csv(bed, sep="\t", index=False, header=False)
    bigwigs = {}
    for track, scale in (("b", 2.0), ("a", 1.0), ("c", 0.0)):
        path = tmp_path / f"{track}.bw"
        with pyBigWig.open(str(path), "w") as bw:
            bw.addHeader([("chr1", 128), ("short", 8)])
            bw.addEntries(
                ["chr1"] * 4, [0, 32, 64, 96], ends=[32, 64, 96, 128], values=[scale, 4.0 - scale, scale * 3, scale]
            )
            bw.addEntries(["short"], [0], ends=[8], values=[scale])
        bigwigs[track] = path
    return {
        "regions": bed,
        "genome": fasta,
        "bigwigs": bigwigs,
        "species": "human",
        "sequence_length": 32,
        "target_length": 12,
        "bin_size": 12,
        "target_alignment": "bp_centered",
        "shift_pad": 3,
        "batch_size": 2,
    }, regions


@pytest.mark.parametrize("as_frame", [False, True])
@pytest.mark.parametrize("mode", ["scalar", "profile", "bed"])
@pytest.mark.parametrize("n_workers", [1, 2])
def test_memory_disk_and_cfg_builds_preserve_values_geometry_and_export(tmp_path, inputs, as_frame, mode, n_workers):
    kwargs, frame = inputs
    kwargs["n_workers"] = n_workers
    kwargs["target_metadata"] = {"target": {"kind": "continuous"}}
    if mode == "profile":
        kwargs.update(bin_size=4, target_alignment="bin_grid")
    elif mode == "bed":
        kwargs.update(bin_size=None, target_length=None)
    memory = Data.from_bigwigs(**{**kwargs, "regions": frame if as_frame else kwargs["regions"]})
    disk = Data.from_bigwigs(**kwargs, output=tmp_path / "disk.zarr")
    config = {
        key: value
        for key, value in kwargs.items()
        if key not in ("regions", "genome", "bigwigs", "species", "target_metadata")
    }
    config.update(
        out_zarr=str(tmp_path / "cfg.zarr"),
        species={
            "human": {
                "fasta": str(kwargs["genome"]),
                "bed": str(kwargs["regions"]),
                "bigwigs": {key: str(path) for key, path in kwargs["bigwigs"].items()},
                "target_metadata": kwargs["target_metadata"],
            }
        },
    )
    zarr_build.build_from_cfg(config)
    exported = memory.to_zarr(tmp_path / "export.zarr")
    for actual in (disk, Data(config["out_zarr"]), exported):
        np.testing.assert_array_equal(actual.seq(), memory.seq())
        np.testing.assert_array_equal(actual.target(), memory.target())
        pd.testing.assert_frame_equal(actual.sequences, memory.sequences)
        pd.testing.assert_frame_equal(actual.tracks, memory.tracks)
        assert (
            actual.preview()["species"]["human"]["target_metadata"]
            == memory.preview()["species"]["human"]["target_metadata"]
        )
        assert actual.input_length == 32
        for name in ("seq", "target"):
            left, right = actual._species_group()[name], memory._species_group()[name]
            np.testing.assert_array_equal(left[:], right[:])
            assert dict(left.attrs) == dict(right.attrs)
        assert {e.axis: e.sha256 for e in read_inventory(open_store(actual._dataset.store_path)).entries} == {
            e.axis: e.sha256 for e in read_inventory(open_store(memory._dataset.store_path)).entries
        }
    assert memory.preview()["source"] == "memory"
    assert disk.preview()["source"] == "store"
    assert memory.tracks.track_id.tolist() == ["b", "a", "c"]
    assert memory._species_group()["seq"].shape == (4, 38)
    assert memory.sequences.left_pad.iloc[0] > 0
    assert memory.sequences.right_pad.iloc[2] > 0
    assert memory.has_target_mask
    assert memory.preview()["species"]["human"]["split"] is None
    assert "split" not in memory.sequences
    assert set(memory._species_group()["seq"][-1]).issubset({*NUC_TO_IDX.values()})
    disk_dataset = SingleSpecieDataset(
        tmp_path / "disk.zarr",
        "train",
        "human",
        {"method": "chromosome", "train_chroms": ["chr1", "short"], "val_chroms": [], "test_chroms": []},
    )
    exported_dataset = SingleSpecieDataset(
        tmp_path / "export.zarr",
        "train",
        "human",
        {"method": "chromosome", "train_chroms": ["chr1", "short"], "val_chroms": [], "test_chroms": []},
    )
    for index in range(len(disk_dataset)):
        for key in ("seq", "target", "content_mask", "target_mask"):
            torch.testing.assert_close(disk_dataset[index][key], exported_dataset[index][key])


@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize("bin_size", [12, 4])
def test_construction_with_header_only_track(tmp_path, inputs, disk, bin_size):
    kwargs, _ = inputs
    kwargs.update(bin_size=bin_size, n_workers=2)
    reference = Data.from_bigwigs(**kwargs)
    empty = tmp_path / "empty.bw"
    with pyBigWig.open(str(empty), "w") as bw:
        bw.addHeader([("chr1", 128), ("short", 8)])
    kwargs["bigwigs"] = {**kwargs["bigwigs"], "empty": empty}
    actual = Data.from_bigwigs(**kwargs, output=tmp_path / "with-empty.zarr" if disk else None)
    np.testing.assert_array_equal(actual.target()[..., :-1], reference.target())
    np.testing.assert_array_equal(actual.target()[..., -1], 0)
    pd.testing.assert_frame_equal(actual.sequences, reference.sequences)
    resolve(actual._dataset.store_path, "human", "sequences", verify=True)


@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize("mode", ["scalar", "profile", "bed"])
def test_construction_publishes_after_filtering_unsigned_outlier(tmp_path, inputs, disk, mode):
    kwargs, frame = inputs
    if mode == "profile":
        kwargs.update(bin_size=4)
    elif mode == "bed":
        kwargs.update(bin_size=None, target_length=None)
    reference = Data.from_bigwigs(**kwargs)
    frame = pd.concat(
        [
            frame.astype({"start": "uint64", "end": "uint64"}),
            pd.DataFrame(
                {
                    "chromosome": ["chr1"],
                    "start": np.array([2**64 - 20], dtype=np.uint64),
                    "end": np.array([2**64 - 17], dtype=np.uint64),
                }
            ),
        ],
        ignore_index=True,
    )
    assert frame.start.dtype == np.uint64
    kwargs["regions"] = frame
    actual = Data.from_bigwigs(**kwargs, output=tmp_path / "filtered.zarr" if disk else None)
    np.testing.assert_array_equal(actual.seq(), reference.seq())
    np.testing.assert_array_equal(actual.target(), reference.target())
    pd.testing.assert_frame_equal(actual.sequences, reference.sequences)
    resolve(actual._dataset.store_path, "human", "sequences", verify=True)


@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize("mode", ["scalar", "profile", "bed"])
@pytest.mark.parametrize("aggregation", ["mean", "sum"])
@pytest.mark.parametrize("invalid_signal", ["nan", "inf", "-inf", "bigbed"])
def test_construction_rejects_invalid_signal_without_publication(
    tmp_path, inputs, disk, mode, aggregation, invalid_signal
):
    kwargs, _ = inputs
    path = tmp_path / ("invalid.bb" if invalid_signal == "bigbed" else "invalid.bw")
    if invalid_signal == "bigbed":
        writer = pybigtools.open(str(path), "w")
        writer.write({"chr1": 128}, iter([("chr1", 0, 128, "feature\t2\t+")]))
    else:
        with pyBigWig.open(str(path), "w") as bw:
            bw.addHeader([("chr1", 128)])
            bw.addEntries(["chr1"], [0], ends=[128], values=[float(invalid_signal)])
    kwargs.update(bigwigs={"invalid_track": path}, aggregation_method=aggregation, n_workers=2)
    kwargs["regions"] = pd.DataFrame({"chromosome": ["chr1"], "start": [40], "end": [52]})
    if mode == "profile":
        kwargs.update(bin_size=4)
    elif mode == "bed":
        kwargs.update(bin_size=None, target_length=None)
    output = tmp_path / "invalid.zarr"
    match = "Expected a BigWig" if invalid_signal == "bigbed" else "Nonfinite stored signal"
    with pytest.raises(RuntimeError, match=match) as caught:
        Data.from_bigwigs(**kwargs, output=output if disk else None)
    assert str(path) in str(caught.value)
    if invalid_signal != "bigbed":
        # records() reports the overlap clipped to the selected query.
        assert "chr1:40-52" in str(caught.value)
    assert not output.exists()
    assert not list(tmp_path.glob(".invalid.zarr.partial-*"))


@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize("declared", [False, True])
def test_construction_preserves_optional_scientific_declarations(tmp_path, inputs, disk, declared):
    kwargs, _ = inputs
    if declared:
        kwargs.update(
            target_metadata={"target": {"kind": "continuous"}},
            track_strands=dict.fromkeys(kwargs["bigwigs"], "."),
        )
    data = Data.from_bigwigs(**kwargs, output=tmp_path / "declared.zarr" if disk else None)
    info = data.preview()["species"]["human"]
    assert info["target_metadata"]["target"]["kind"] == ("continuous" if declared else None)
    assert info["stranded"] == (False if declared else None)


def test_memory_build_has_no_dataset_disk_writes_and_views_own_store(tmp_path, inputs, monkeypatch):
    kwargs, _ = inputs
    before = set(tmp_path.rglob("*"))
    data = Data.from_bigwigs(**kwargs, n_workers=2)
    assert set(tmp_path.rglob("*")) == before
    owner = weakref.ref(data._owner)
    view = data.isel(sequences=[1], tracks=[1])
    expected = view.target()
    del data
    gc.collect()
    assert owner() is not None
    np.testing.assert_array_equal(view.target(), expected)
    with pytest.raises(TypeError, match="cannot be pickled"):
        pickle.dumps(view)
    del view
    gc.collect()
    assert owner() is None


def test_direct_disk_writes_are_batched_and_do_not_allocate_memory_store(tmp_path, inputs, monkeypatch):
    from regrex.api import data as api_data

    kwargs, _ = inputs
    writes = []
    original = zarr.Array.__setitem__

    def written(array, selection, value):
        if array.name in ("/human/seq", "/human/target"):
            writes.append(len(value))
        return original(array, selection, value)

    def forbidden():
        raise AssertionError("Disk build allocated an in-memory dataset")

    monkeypatch.setattr(api_data, "MemoryStore", forbidden)
    monkeypatch.setattr(zarr.Array, "__setitem__", written)
    data = Data.from_bigwigs(**kwargs, output=tmp_path / "direct.zarr")
    assert data.preview()["source"] == "store"
    assert writes and max(writes) == kwargs["batch_size"]
    assert sum(writes) == 2 * 4


@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize("failure", ["duplicate", "coordinates", "read", "memory"])
def test_failed_build_removes_private_destination(tmp_path, inputs, monkeypatch, disk, failure):
    from regrex.data.storage.memory_store import MemoryStore

    kwargs, frame = inputs
    closed = []
    close = MemoryStore.close

    def closed_store(owner):
        closed.append(owner.url)
        close(owner)

    monkeypatch.setattr(MemoryStore, "close", closed_store)
    if failure == "duplicate":
        kwargs["regions"] = pd.concat([frame, frame.iloc[:1]])
    elif failure == "coordinates":
        kwargs["regions"] = frame.assign(start=0.5)
    elif failure == "read":
        kwargs["bigwigs"] = {"missing": tmp_path / "absent.bw"}
    else:

        def insufficient(*args, **kwargs):
            raise MemoryError("test memory budget")

        monkeypatch.setattr(zarr_build, "require_memory", insufficient)
    output = tmp_path / "failed.zarr"
    with pytest.raises((ValueError, RuntimeError, MemoryError)):
        Data.from_bigwigs(**kwargs, output=output if disk else None)
    assert not output.exists()
    assert not list(tmp_path.glob(".failed.zarr.partial-*"))
    assert bool(closed) is not disk


def test_existing_destination_is_not_changed(tmp_path, inputs):
    kwargs, _ = inputs
    output = tmp_path / "occupied"
    output.mkdir()
    marker = output / "keep"
    marker.write_text("unchanged")
    with pytest.raises(FileExistsError):
        Data.from_bigwigs(**kwargs, output=output)
    assert marker.read_text() == "unchanged"


@pytest.mark.parametrize("method", ["gini", "proportion"])
@pytest.mark.parametrize("aggregator", ["mean_all", "max"])
@pytest.mark.parametrize("disk", [False, True])
def test_specificity_respects_selection_and_matches_stored_scorer(tmp_path, inputs, method, aggregator, disk):
    kwargs, _ = inputs
    kwargs.update(bin_size=4, target_metadata={"target": {"kind": "continuous"}})
    data = Data.from_bigwigs(**kwargs, output=tmp_path / "source.zarr" if disk else None)
    source = data._dataset.store_path
    # Three bins, tracks ordered b/a/c. Track b and the fourth row are excluded below.
    # For selected tracks c/a, rows 0 and 2 have equal means but unequal maxima.
    targets = np.array(
        [
            [[100, 2, 0], [100, 2, 0], [100, 2, 6]],
            [[100, 3, 0], [100, 0, 0], [100, 0, 0]],
            [[100, 1, 2], [100, 1, 2], [100, 4, 2]],
            [[100, 0, 0], [100, 0, 0], [100, 0, 0]],
        ],
        dtype=np.float32,
    )
    open_store(source, mode="a")["human"]["target"][:] = targets
    view = data.isel(sequences=[2, 0, 1], tracks=[2, 1])
    view.to_zarr(tmp_path / "selected.zarr")
    stored, meta = compute_specificity(
        tmp_path / "selected.zarr", "human", method=method, aggregator=aggregator, chunk_size=2
    )

    def source_snapshot():
        # Fresh handles bypass any Data/view or previous AnnotationRef caches.
        root = open_store(source)
        inventory = read_inventory(root)
        annotations = {
            axis: resolve(source, "human", axis, root=root, inventory=inventory).dataset().copy(deep=True)
            for axis in ("sequences", "tracks")
        }
        return deepcopy(dict(root.attrs)), inventory, annotations

    before_attrs, before_inventory, before_annotations = source_snapshot()
    actual, info = view.specificity(method=method, aggregator=aggregator, chunk_size=1, persist=False)
    after_attrs, after_inventory, after_annotations = source_snapshot()
    assert after_attrs == before_attrs
    assert after_inventory == before_inventory
    for axis in before_annotations:
        xr.testing.assert_identical(after_annotations[axis], before_annotations[axis])

    # Independent two-track formulas: proportion=max/(a+c), Gini=|a-c|/(2*(a+c+2e-7)).
    # Selected row order is 2/0/1: means c/a = (2,2)/(2,2)/(0,1),
    # maxima c/a = (2,4)/(6,2)/(0,3). No production scoring helpers form this oracle.
    expected_scores = np.array(
        {
            ("mean_all", "proportion"): [1 / 2, 1 / 2, 1],
            ("max", "proportion"): [2 / 3, 3 / 4, 1],
            ("mean_all", "gini"): [0, 0, 1 / (2 + 4e-7)],
            ("max", "gini"): [2 / (12 + 4e-7), 4 / (16 + 4e-7), 3 / (6 + 4e-7)],
        }[aggregator, method],
        dtype=np.float32,
    )
    expected_threshold = float(expected_scores.mean()) + float(expected_scores.std())
    np.testing.assert_allclose(actual.specificity, expected_scores)
    np.testing.assert_array_equal(actual.is_specific, expected_scores > expected_threshold)
    assert actual.method.tolist() == [method] * 3
    assert info["score_threshold"] == pytest.approx(expected_threshold)
    pd.testing.assert_frame_equal(actual, stored)
    assert actual.id.tolist() == view.sequences.id.tolist()
    assert info["track_ids"] == ["c", "a"]
    assert info["n_total"] == 3 and info["score_threshold"] == meta["score_threshold"]


@pytest.mark.parametrize("axis", ["sequences", "tracks"])
def test_specificity_rejects_empty_selection(inputs, axis):
    kwargs, _ = inputs
    data = Data.from_bigwigs(**kwargs).isel(**{axis: []})
    with pytest.raises(ValueError, match="nonempty|at least one"):
        data.specificity(persist=False)


def test_specificity_uses_selected_population_and_bounded_target_reads(inputs, monkeypatch):
    kwargs, _ = inputs
    view = Data.from_bigwigs(**kwargs).isel(sequences=[2, 1, 0], tracks=[2, 1])
    values = view.target().mean(axis=1)
    expected = np.divide(values.max(axis=1), values.sum(axis=1), out=np.zeros(3), where=values.sum(axis=1) != 0)
    from regrex.api import data as api_data

    original_target = api_data.read_target
    sizes = []

    def read_target(group, name, rows, tracks, **options):
        result = original_target(group, name, rows, tracks, **options)
        sizes.append(result.shape)
        return result

    monkeypatch.setattr(api_data, "read_target", read_target)
    result, meta = view.specificity(method="proportion", chunk_size=2, persist=False)
    np.testing.assert_allclose(result.specificity, expected)
    threshold = expected.astype(np.float32).mean() + expected.astype(np.float32).std()
    assert meta["score_threshold"] == pytest.approx(threshold)
    np.testing.assert_array_equal(result.is_specific, expected > threshold)
    assert sizes == [(2, 1, 2), (1, 1, 2)]


def test_memory_estimate_includes_destination_not_just_batch(inputs, tmp_path, monkeypatch):
    kwargs, _ = inputs
    estimates = []
    monkeypatch.setattr(zarr_build, "require_memory", lambda amount, **options: estimates.append(amount))
    Data.from_bigwigs(**kwargs)
    memory = estimates.pop()
    Data.from_bigwigs(**kwargs, output=tmp_path / "disk.zarr")
    disk = estimates.pop()
    stored_values = 4 * (38 + 3 * np.dtype("float32").itemsize)
    assert memory >= disk + stored_values


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("batch_size", 0),
        ("n_workers", 0),
        ("sequence_length", 0),
        ("shift_pad", -1),
        ("bin_size", 0),
        ("target_length", 33),
        ("aggregation_method", "median"),
    ],
)
def test_invalid_build_parameters_are_explicit(inputs, parameter, value):
    kwargs, _ = inputs
    with pytest.raises(ValueError, match=parameter):
        Data.from_bigwigs(**{**kwargs, parameter: value})


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_specificity_rejects_nonfinite_targets(inputs, value):
    kwargs, _ = inputs
    data = Data.from_bigwigs(**kwargs)
    open_store(data._dataset.store_path, mode="a")["human"]["target"][0, 0, 0] = value
    with pytest.raises(ValueError, match="finite"):
        data.specificity(persist=False)


@pytest.mark.parametrize("mode", ["scalar", "profile", "bed", "bp_profile"])
@pytest.mark.parametrize("n_workers", [1, 2])
@pytest.mark.parametrize("aggregation_method", ["mean", "sum"])
def test_default_rust_reader_matches_interval_reference_and_reaps_one_pool(
    tmp_path,
    inputs,
    monkeypatch,
    mode,
    n_workers,
    aggregation_method,
):
    kwargs, frame = inputs
    kwargs.update(regions=frame.iloc[[2, 0, 3, 1]], n_workers=n_workers, aggregation_method=aggregation_method)
    if mode == "profile":
        kwargs.update(bin_size=4, target_alignment="bin_grid")
    elif mode == "bp_profile":
        kwargs.update(sequence_length=31, bin_size=4)
    elif mode == "bed":
        kwargs.update(bin_size=None, target_length=None)
    sparse = tmp_path / "alias.bw"
    with pyBigWig.open(str(sparse), "w") as bw:
        bw.addHeader([("1", 128)])  # Alias plus missing short contig.
        bw.addEntries(["1"] * 3, [0, 45, 122], ends=[2, 49, 126], values=[1.25, 2.5, 0.5])
    kwargs["bigwigs"]["a"] = sparse
    pools = []
    original_pool = zarr_build.mp.Pool

    def observed_pool(*args, **options):
        pool = original_pool(*args, **options)
        pools.append(pool)
        return pool

    monkeypatch.setattr(zarr_build.mp, "Pool", observed_pool)
    data = Data.from_bigwigs(**kwargs)
    actual = data.target()
    expected = np.zeros_like(actual)
    expected_mask = np.zeros(actual.shape[:2], dtype=bool)
    # Derive each bin from stored input coordinates, independently of the reader adapter.
    for track_index, path in enumerate(kwargs["bigwigs"].values()):
        with pyBigWig.open(str(path)) as bw:
            for row, (coords, region) in enumerate(
                zip(
                    data.sequences.itertuples(),
                    kwargs["regions"].itertuples(),
                    strict=True,
                )
            ):
                if mode == "bed":
                    origin, width = region.start, region.end - region.start
                else:
                    width = kwargs["bin_size"]
                    if kwargs["target_alignment"] == "bin_grid":
                        offset = ((kwargs["sequence_length"] // width - actual.shape[1]) // 2) * width
                    else:
                        offset = (kwargs["sequence_length"] - kwargs["target_length"]) // 2
                    origin = coords.start - coords.left_pad + offset
                for index in range(actual.shape[1]):
                    start, end = origin + index * width, origin + (index + 1) * width
                    if mode == "bed" or (start >= coords.start and end <= coords.end):
                        expected_mask[row, index] = True
                        expected[row, index, track_index] = bigwig_bins_intervals(
                            bw,
                            coords.chromosome,
                            start,
                            end,
                            1,
                            aggregation_method,
                            require_chrom=False,
                        )[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    for coords, mask in zip(data.sequences.itertuples(), expected_mask, strict=True):
        valid = np.flatnonzero(mask)
        assert coords.tgt_n_left_invalid == (int(valid[0]) if valid.size else len(mask))
        assert coords.tgt_n_right_invalid == (len(mask) - int(valid[-1]) - 1 if valid.size else 0)
    assert data.tracks.track_id.tolist() == list(kwargs["bigwigs"])
    assert data.sequences.chromosome.tolist() == kwargs["regions"].chromosome.tolist()
    assert data._species_group()["seq"].shape == (4, kwargs["sequence_length"] + 2 * kwargs["shift_pad"])
    annotation = resolve(data._dataset.store_path, "human", "sequences").dataset()
    assert annotation.attrs[PROVENANCE_ATTR]["bigwig_backend"] == "pybigtools"
    assert actual.dtype == np.float32
    assert len(pools) == (1 if n_workers > 1 else 0)  # Two batches share one pool.
    assert all(not worker.is_alive() for pool in pools for worker in pool._pool)


@pytest.mark.parametrize("profile", [False, True])
def test_default_construction_executes_rust_reads_and_closes_handles(inputs, monkeypatch, profile):
    kwargs, _ = inputs
    if profile:
        kwargs.update(bin_size=4, target_alignment="bin_grid")
    opened = pybigtools.open
    readers, calls, closed = [], [], []

    class ObservedReader:
        def __init__(self, path):
            self.reader = opened(path)
            readers.append(self)

        @property
        def is_bigwig(self):
            return self.reader.is_bigwig

        def records(self, *args):
            return self.reader.records(*args)

        def chroms(self):
            return self.reader.chroms()

        def info(self):
            return self.reader.info()

        def average_over_bed(self, path, **options):
            assert options == {"names": None, "stats": "mean0"}
            calls.append("scalar")
            return self.reader.average_over_bed(path, **options)

        def values(self, chrom, start, end, **options):
            assert options == {"missing": 0.0}
            calls.append("profile")
            return self.reader.values(chrom, start, end, **options)

        def close(self):
            self.reader.close()
            closed.append(self)

    def forbidden(*args, **options):
        raise AssertionError("Construction must use the Rust reader")

    monkeypatch.setattr(pybigtools, "open", ObservedReader)
    monkeypatch.setattr(pyBigWig, "open", forbidden)
    data = Data.from_bigwigs(**kwargs)
    assert len(readers) == 6  # Three tracks in each of two batches.
    assert closed == readers
    assert calls and set(calls) == {"profile" if profile else "scalar"}
    np.testing.assert_array_equal(data.target()[1], np.tile([2.0, 3.0, 4.0], (3 if profile else 1, 1)))


def test_cfg_forwards_parameters_to_each_species(tmp_path, inputs, monkeypatch):
    kwargs, _ = inputs
    config = {
        "out_zarr": str(tmp_path / "configured.zarr"),
        "sequence_length": kwargs["sequence_length"],
        "target_length": kwargs["target_length"],
        "bin_size": 4,
        "batch_size": 2,
        "n_workers": 1,
        "aggregation_method": "sum",
        "target_alignment": "bp_centered",
        "shift_pad": 3,
        "species": {
            species: {
                "fasta": str(kwargs["genome"]),
                "bed": str(kwargs["regions"]),
                "bigwigs": kwargs["bigwigs"],
            }
            for species in ("human", "mouse")
        },
    }
    written_species = []
    reads = []
    original = zarr_build.write_species
    original_read = zarr_build.read_pybigtools_queries

    def observed_read(*args, **options):
        reads.append((args[3], args[4]))
        return original_read(*args, **options)

    def observed_write(**options):
        assert options["L"] == config["sequence_length"]
        assert options["B"] == config["batch_size"]
        assert options["agg_name"] == config["aggregation_method"]
        for key in ("bin_size", "target_length", "n_workers", "target_alignment", "shift_pad"):
            assert options[key] == config[key]
        original(**options)
        written_species.append(options["name"])

    monkeypatch.setattr(zarr_build, "write_species", observed_write)
    monkeypatch.setattr(zarr_build, "read_pybigtools_queries", observed_read)
    zarr_build.build_from_cfg(config)
    assert reads == [(3, "sum")] * 12  # Two species, two batches, three tracks.
    assert written_species == list(config["species"])
    for species in config["species"]:
        annotation = resolve(config["out_zarr"], species, "sequences").dataset()
        assert annotation.attrs[PROVENANCE_ATTR]["bigwig_backend"] == "pybigtools"


def test_pool_failure_reaps_workers_and_removes_private_destination(tmp_path, inputs, monkeypatch):
    kwargs, _ = inputs
    kwargs.update(bigwigs={"missing": str(tmp_path / "absent.bw")}, n_workers=2)
    pools = []
    original_pool = zarr_build.mp.Pool

    def observed_pool(*args, **options):
        pool = original_pool(*args, **options)
        pools.append(pool)
        return pool

    monkeypatch.setattr(zarr_build.mp, "Pool", observed_pool)
    output = tmp_path / "failed-pool.zarr"
    with pytest.raises(RuntimeError):
        Data.from_bigwigs(**kwargs, output=output)
    assert len(pools) == 1
    assert all(not worker.is_alive() for worker in pools[0]._pool)
    assert not output.exists()
    assert not list(tmp_path.glob(".failed-pool.zarr.partial-*"))
