"""Small real genomic builds and store comparisons; no production data or timing thresholds."""

import copy
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig
import pytest
import yaml
import zarr

from regrex.data.preparation import zarr_build
from regrex.data.storage import annotation_storage
from scripts import benchmark_genomic_construction as benchmark
from tests.data.store_helpers import make_store


@pytest.fixture
def genomic_config(tmp_path):
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\n" + "ACGT" * 25 + "\n")
    bed = tmp_path / "regions.bed"
    bed.write_text("".join(f"chr1\t{start}\t{start + 4}\tignored\n" for start in (0, 12, 24, 40, 58, 88)))
    bw_path = tmp_path / "signal.bw"
    with pyBigWig.open(str(bw_path), "w") as bw:
        bw.addHeader([("chr1", 100)])
        bw.addEntries(["chr1", "chr1"], [0, 50], ends=[40, 100], values=[1.5, 3.0])
    production = tmp_path / "production.zarr"
    production.mkdir()
    (production / "sentinel").write_bytes(b"never touch production")
    cfg = {
        "out_zarr": str(production),
        "sequence_length": 16,
        "bin_size": 4,
        "shift_pad": 2,
        "batch_size": 2,
        "n_workers": 1,
        "species": {
            "human": {
                "fasta": str(fasta),
                "bed": str(bed),
                "bigwigs": {"signal": str(bw_path)},
                "target_metadata": {"target": {"kind": "continuous"}},
                "track_strands": {"signal": "."},
            }
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"preprocess": cfg}))
    return path, cfg


def arguments(path, output, *extra):
    return benchmark.parser().parse_args(
        [
            "--config",
            str(path),
            "--output-dir",
            str(output),
            "--workers",
            "1",
            "--repeats",
            "1",
            "--chunk-sizes",
            "2",
            *extra,
        ]
    )


@pytest.mark.parametrize("wrapped", [False, True])
def test_plain_and_wrapped_yaml(genomic_config, wrapped):
    path, cfg = genomic_config
    path.write_text(yaml.safe_dump({"preprocess": cfg} if wrapped else cfg))
    assert benchmark.load_config(path) == cfg


def test_cli_defaults_and_required_output():
    with pytest.raises(SystemExit):
        benchmark.parser().parse_args(["--config", "config.yaml"])
    args = benchmark.parser().parse_args(["--config", "config.yaml", "--output-dir", "new-benchmark"])
    assert args.repeats == 3
    assert args.chunk_sizes == [8, 64, 256, 1024]
    assert args.workers == 16
    assert args.loader_batches == 10
    assert args.loader_workers == 0
    for flag in ("--rows", "--repeats", "--workers", "--batch-size", "--compare-rows", "--loader-batches"):
        with pytest.raises(SystemExit):
            benchmark.parser().parse_args(["--config", "c", "--output-dir", "o", flag, "0"])


def test_output_safety_including_symlink_aliases(tmp_path):
    production = tmp_path / "production.zarr"
    production.mkdir()
    sentinel = production / "sentinel"
    sentinel.write_bytes(b"protected")
    alias = tmp_path / "alias"
    alias.symlink_to(production, target_is_directory=True)
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "chunk-2-repeat-1").mkdir()
    plain_file = tmp_path / "file"
    plain_file.write_text("protected")
    for output in (production, production / "child", tmp_path, alias, alias / "child", nonempty, plain_file):
        with pytest.raises(ValueError):
            benchmark.prepare_workspace(output, production)
    assert sentinel.read_bytes() == b"protected"
    assert not (production / "child").exists()
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    assert benchmark.prepare_workspace(fresh, production) == fresh
    missing_production = tmp_path / "missing-production.zarr"
    with pytest.raises(ValueError, match="overlaps"):
        benchmark.prepare_workspace(missing_production, missing_production)
    assert not missing_production.exists()


def test_rows_are_read_bounded_as_dataframe(genomic_config):
    _, cfg = genomic_config
    original = copy.deepcopy(cfg)
    bed = Path(cfg["species"]["human"]["bed"])
    # Parsing the full file would fail; the malformed tail must not be read.
    bed.write_text('chr1\t0\t4\nchr1\t12\t16\n"unterminated\n')
    prepared = benchmark.subset_config(cfg, 2)
    frame = prepared["species"]["human"]["bed"]
    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == ["chromosome", "start", "end"]
    assert frame["start"].tolist() == [0, 12]
    assert cfg == original


def test_real_repeats_override_output_and_record_verification(genomic_config, tmp_path):
    path, cfg = genomic_config
    output = tmp_path / "benchmark"
    args = arguments(
        path,
        output,
        "--rows",
        "5",
        "--repeats",
        "2",
        "--chunk-sizes",
        "2",
        "3",
        "--batch-size",
        "3",
        "--compare-rows",
        "2",
    )
    report_path = benchmark.run(args)
    report = json.loads(report_path.read_text())
    assert report["status"] == "passed"
    assert len(report["runs"]) == 4
    assert report["subset_rows_read"] == {"human": 5}
    assert report["config"] == cfg
    assert report["input_paths"]["human"]["bed"] == cfg["species"]["human"]["bed"]
    assert "git_revision" in report["environment"]
    assert "numpy" in report["environment"]["installed_versions"]
    assert "NOT correctness against old code" in report["notes"][0]
    stages = {
        "total",
        "window_preparation",
        "storage_setup",
        "sequence_extraction",
        "bigwig_read",
        "array_writes",
        "id_writing",
        "annotation_publication",
    }
    stores = []
    for record in report["runs"]:
        store = Path(record["out_zarr"])
        stores.append(store)
        assert store.is_relative_to(output)
        assert record["status"] == "passed"
        assert stages <= record["stage_seconds"].keys()
        assert all(value >= 0 for value in record["stage_seconds"].values())
        assert record["build_peak_process_tree_rss_bytes"] > 0
        assert record["rss_samples"] >= 2
        assert set(record["validation_axis_seconds"]) == {"human/sequences", "human/tracks"}
        assert record["comparison"]["rows_by_species"] == {"human": 5}
        assert record["comparison"]["max_target_abs_difference"] == 0
        assert record["comparison"]["reference"] == str(stores[0])
        assert record["batch_size"] == 3
        group = zarr.open_group(str(store), mode="r")["human"]
        assert group["seq"].shape[0] == 5
        assert group["seq"].chunks[0] == record["chunk_size"]
    assert len(set(stores)) == 4
    production = Path(cfg["out_zarr"])
    assert [item.name for item in production.iterdir()] == ["sentinel"]
    assert (production / "sentinel").read_bytes() == b"never touch production"
    before = report_path.read_bytes()
    with pytest.raises(ValueError, match="new or empty"):
        benchmark.run(args)
    assert report_path.read_bytes() == before


@pytest.fixture
def paired_stores(tmp_path):
    sequences = pd.DataFrame(
        {
            "id": [f"row-{i}" for i in range(7)],
            "chromosome": ["chr1"] * 7,
            "start": np.arange(7) * 10,
            "end": np.arange(7) * 10 + 8,
            "left_pad": [0] * 7,
            "right_pad": [0] * 7,
            "wide_left_pad": [0] * 7,
            "wide_right_pad": [0] * 7,
            "tgt_n_left_invalid": [0] * 7,
            "tgt_n_right_invalid": [0] * 7,
        }
    )
    left, right = tmp_path / "left.zarr", tmp_path / "right.zarr"
    make_store(left, sequences=sequences)
    shutil.copytree(left, right)
    return left, right


@pytest.mark.parametrize("column", ["seq", "id", "target", "start", "left_pad", "tgt_n_right_invalid"])
def test_corruption_fails_comparison_including_final_partial_chunk(paired_stores, column):
    left, right = paired_stores
    root = zarr.open_group(str(right), mode="a")
    if column in ("seq", "id", "target"):
        array = root["human"][column]
    else:
        ref = annotation_storage.resolve(right, "human", "sequences", verify=False)
        array = root[ref.entry.path][column]
    if column == "id":
        array[6] = "corrupt"
    else:
        array[6] = array[6] + 1
    with pytest.raises(ValueError, match="Mismatch"):
        benchmark.compare_stores(left, right, rows=2)


def test_target_tolerance_and_streaming_maximum(paired_stores):
    left, right = paired_stores
    target = zarr.open_group(str(right), mode="a")["human"]["target"]
    before = target[6].copy()
    target[6] = before + np.float32(5e-7)
    expected = float(np.max(np.abs(target[6].astype(np.float64) - before.astype(np.float64))))
    result = benchmark.compare_stores(left, right, rows=2)
    assert result["max_target_abs_difference"] == expected
    assert expected > 0
    target[6] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        benchmark.compare_stores(right, right, rows=2)


def test_all_comparison_reads_are_bounded(paired_stores, monkeypatch):
    left, right = paired_stores
    original = zarr.Array.__getitem__
    reads = []

    def bounded(self, selection):
        assert isinstance(selection, slice)
        assert selection.start is not None and selection.stop is not None
        assert 0 < selection.stop - selection.start <= 2
        reads.append((self.path, selection.start, selection.stop))
        return original(self, selection)

    # Spy on real reads, not fake arrays/dependencies; catches full annotation reads too.
    monkeypatch.setattr(zarr.Array, "__getitem__", bounded)
    benchmark.compare_stores(left, right, rows=2)
    assert any(path.endswith("seq") and start == 6 and stop == 7 for path, start, stop in reads)
    assert any(path.endswith("left_pad") for path, _, _ in reads)
    assert any(path.endswith("track") for path, _, _ in reads)


def test_mismatch_propagates_and_writes_failed_report(genomic_config, tmp_path, monkeypatch):
    path, _ = genomic_config
    original = zarr_build.build_from_cfg
    builds = 0

    def corrupt_second(cfg, *, timings):
        nonlocal builds
        original(cfg, timings=timings)
        builds += 1
        if builds == 2:
            target = zarr.open_group(cfg["out_zarr"], mode="a")["human"]["target"]
            target[-1] = target[-1] + 1

    monkeypatch.setattr(zarr_build, "build_from_cfg", corrupt_second)
    output = tmp_path / "failed-benchmark"
    with pytest.raises(ValueError, match="Mismatch.*target"):
        benchmark.run(arguments(path, output, "--rows", "2", "--repeats", "2"))
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "failed"
    assert [run["status"] for run in report["runs"]] == ["passed", "failed"]


def test_explicit_verification_rejects_corrupted_sequence(paired_stores):
    _, right = paired_stores
    seq = zarr.open_group(str(right), mode="a")["human"]["seq"]
    seq[0, 0] = (int(seq[0, 0]) + 1) % 4
    with pytest.raises(ValueError):
        benchmark.verify_store(right, ["human"])


def test_real_loader_is_seeded_and_batch_bounded(paired_stores):
    left, _ = paired_stores
    args = arguments(
        Path("unused.yaml"), Path("unused-output"), "--loader-batches", "2", "--loader-batch-size", "2", "--seed", "17"
    )
    first = benchmark.loader_throughput(left, "human", args)
    second = benchmark.loader_throughput(left, "human", args)
    assert first["samples"] == 4
    assert first["batches"] == 2
    assert first["num_workers"] == 0
    assert first["samples_per_second"] > 0
    assert first["measurement"] == "loader_only_not_training"
    assert first["sample_indices_sha256"] == second["sample_indices_sha256"]
    args.seed = 18
    assert random.Random(17).sample(range(7), 4) != random.Random(18).sample(range(7), 4)
    assert benchmark.loader_throughput(left, "human", args)["sample_indices_sha256"] != first["sample_indices_sha256"]
