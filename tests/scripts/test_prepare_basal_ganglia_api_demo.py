"""Tests for scripts/prepare_basal_ganglia_api_demo.py.

Synthetic FASTA/BED/BigWig inputs under a fake mount use the recipe's real geometry (2114-bp input
windows, 501-bp scored peaks). Expected targets and sequences are recomputed from dense in-test
arrays, independently of the builder and pyBigWig interval parsing.
"""

import copy
import importlib.util
import json
import os
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyBigWig
import pytest
from pyfaidx import Fasta

from regrex.api import Data, TargetMetadata
from regrex.utils.sequence_encoding import N_INDEX, NUC_TO_IDX, PADDING_INDEX

REPO_ROOT = Path(__file__).resolve().parents[2]
L, WIDTH = 2114, 501
TRACKS = ("Astrocyte", "STRd_D1_Matrix_MSN", "STRd_D2_Matrix_MSN", "VIP_GABA")
NAMED = {"D1": "STRd_D1_Matrix_MSN", "D2": "STRd_D2_Matrix_MSN"}


def _load_script():
    name = "prepare_basal_ganglia_api_demo"
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


prep = _load_script()


# --------------------------------------------------------------------------- synthetic inputs

SPECIES: dict[str, dict[str, Any]] = {
    "human": {
        "contigs": {"chr1": 30_000, "chr2": 12_000, "chr3": 8_000, "chrX": 8_000},
        # (contig, start): chr1/chrX train, chr2 val, chr3 reserved, GL000009.2 absent from FASTA.
        "peaks": [("GL000009.2", 500)]
        + [("chr1", s) for s in (100, 3_000, 6_000, 9_000, 12_000, 15_000, 18_000, 21_000, 29_400)]
        + [("chr2", s) for s in (1_000, 4_000, 7_000, 10_000)]
        + [("chr3", s) for s in (1_000, 4_000)]
        + [("chrX", s) for s in (2_000, 5_000)],
        "val": ["chr2"],
        "reserved": ["chr3"],
        "n_train": 6,
        "n_val": 2,
    },
    "marmoset": {
        "contigs": {"chr1": 20_000, "chr9": 12_000, "chrX": 8_000, "chrX_NW_1v1_random": 3_000, "chrUn_NW_2v1": 1_500},
        "peaks": [("chr1", s) for s in (2_000, 6_000, 10_000, 14_000)]
        + [("chr9", s) for s in (1_000, 5_000, 9_000)]
        + [("chrX", 3_000), ("chrX_NW_1v1_random", 1_000), ("chrUn_NW_2v1", 400)],
        "val": ["chr9"],
        "reserved": ["chrX"],
        "n_train": 5,
        "n_val": 2,
    },
}
# Track lacking a contig: its rows there are measured zero.
ABSENT_CONTIG = {"human": ("VIP_GABA", "chr2"), "marmoset": ("Astrocyte", "chrUn_NW_2v1")}


def _dense_signal(species: str, track: str, contig: str, length: int) -> np.ndarray:
    """Sparse piecewise-constant signal: 40% of bases uncovered (zero)."""
    rng = np.random.default_rng(zlib.crc32(f"{species}/{track}/{contig}".encode()))
    n_segments = -(-length // 50)
    segments = rng.uniform(0.1, 5.0, size=n_segments) * (rng.random(n_segments) >= 0.4)
    return segments.repeat(50)[:length].astype(np.float32)


def _write_inputs(mount: Path) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, np.ndarray]]], dict]:
    """Write FASTA/.fai, region BED and BigWigs; return the recipe, dense signal and sequences."""
    rng = np.random.default_rng(0)
    signal: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    sequences: dict[str, dict[str, str]] = {}
    recipe_species = {}
    for species, spec in SPECIES.items():
        root = mount / species
        root.mkdir(parents=True)
        contigs = {
            c: "".join(rng.choice(list("ACGTacgtN"), p=[0.22] * 4 + [0.02] * 4 + [0.04], size=n))
            for c, n in spec["contigs"].items()
        }
        sequences[species] = contigs
        with (root / "genome.fa").open("w") as handle:
            for name, seq in contigs.items():
                handle.write(f">{name}\n" + "\n".join(seq[i : i + 60] for i in range(0, len(seq), 60)) + "\n")
        Fasta(str(root / "genome.fa")).close()  # writes genome.fa.fai after the FASTA
        pd.DataFrame(
            [(c, s, s + WIDTH) for c, s in spec["peaks"]],
        ).to_csv(root / "peaks.bed", sep="\t", header=False, index=False)

        signal[species] = {}
        for track in TRACKS:
            absent_track, absent_contig = ABSENT_CONTIG[species]
            header = [(c, n) for c, n in spec["contigs"].items() if not (track == absent_track and c == absent_contig)]
            bw = pyBigWig.open(str(root / f"{track}.bw"), "w")
            bw.addHeader(header)
            signal[species][track] = {}
            for contig, length in header:
                dense = _dense_signal(species, track, contig, length)
                signal[species][track][contig] = dense
                starts = np.arange(0, length, 50)
                keep = dense[starts] > 0
                bw.addEntries(
                    [contig] * int(keep.sum()),
                    starts[keep].tolist(),
                    ends=np.minimum(starts[keep] + 50, length).tolist(),
                    values=dense[starts[keep]].astype(float).tolist(),
                )
            bw.close()

        def ident(key: str) -> dict[str, Any]:
            return {"key": key, "version_id": f"v-{key}", "crc64nvme": f"c-{key}", "size": (mount / key).stat().st_size}

        recipe_species[species] = {
            "fasta": ident(f"{species}/genome.fa"),
            "fasta_index": ident(f"{species}/genome.fa.fai"),
            "regions": ident(f"{species}/peaks.bed"),
            "bigwig_prefix": species,
            "val_chromosomes": spec["val"],
            "reserved_chromosomes": spec["reserved"],
            "n_train": spec["n_train"],
            "n_val": spec["n_val"],
            "n_tracks": len(TRACKS),
            "named_tracks": dict(NAMED),
            "excluded_tracks": {},
            "tracks": {t: {k: v for k, v in ident(f"{species}/{t}.bw").items() if k != "key"} for t in TRACKS},
        }
    cfg = {
        "sequence_length": L,
        "aggregation_method": "mean",
        "store_seq_onehot": False,
        "shift_pad": 0,
        "alignment_dir": None,
        "batch_size": 4,
        "chunk_size": 2,
        "n_workers": 1,
        "recipe": {
            "seed": 42,
            "region_width": WIDTH,
            "split_variable": "cohort_split",
            "assign_unlocalized_scaffolds": True,
            "source": {"bucket": "synthetic", "mount": str(mount)},
            "declarations": {"target_kind": "continuous", "strand": "."},
            "provenance_notes": {"normalization": "per-TSS", "uncovered_signal": "measured_zero"},
            "species": recipe_species,
        },
    }
    return cfg, signal, sequences


def _pinned_head(cfg: dict[str, Any]):
    pinned = prep.pinned_inputs(cfg)
    return lambda key: dict(pinned[key])


@pytest.fixture
def synthetic(tmp_path):
    cfg, signal, sequences = _write_inputs(tmp_path / "mount")
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(json.dumps(cfg))  # JSON is valid YAML
    return cfg, recipe_path, signal, sequences


@pytest.fixture
def clean_revision(monkeypatch):
    monkeypatch.setattr(prep, "source_revision", lambda: {"commit": "0123456789abcdef", "dirty": False})


def _select(cfg: dict[str, Any], species: str, bed: bytes | None = None, **overrides: Any):
    spec = {**cfg["recipe"]["species"][species], **overrides}
    mount = Path(cfg["recipe"]["source"]["mount"])
    lengths = prep.read_fasta_lengths(mount / spec["fasta_index"]["key"])
    return prep.select_cohort(
        bed if bed is not None else (mount / spec["regions"]["key"]).read_bytes(),
        species,
        spec,
        lengths,
        seed=cfg["recipe"]["seed"],
        region_width=WIDTH,
        assign_unlocalized=True,
    )


# --------------------------------------------------------------------------- recipe


def test_repository_recipe_is_the_accepted_demo_recipe():
    cfg = prep.load_recipe(prep.DEFAULT_RECIPE)
    recipe = cfg["recipe"]
    assert {k: cfg[k] for k in ("sequence_length", "aggregation_method", "store_seq_onehot", "shift_pad")} == {
        "sequence_length": 2114,
        "aggregation_method": "mean",
        "store_seq_onehot": False,
        "shift_pad": 0,
    }
    assert "bin_size" not in cfg and "target_length" not in cfg
    assert cfg["n_workers"] <= 2
    assert (recipe["seed"], recipe["region_width"]) == (42, 501)
    human, marmoset = recipe["species"]["Homo_sapiens"], recipe["species"]["Callithrix_jacchus"]
    assert (len(human["tracks"]), len(marmoset["tracks"])) == (60, 55)
    assert "SMC" not in marmoset["tracks"] and "SMC" in marmoset["excluded_tracks"]
    for spec in (human, marmoset):
        assert (spec["n_train"], spec["n_val"]) == (45_000, 5_000)
        assert list(spec["tracks"]) == sorted(spec["tracks"])
        assert spec["named_tracks"] == NAMED
    assert (human["val_chromosomes"], human["reserved_chromosomes"]) == (["chr12"], ["chr19"])
    assert (marmoset["val_chromosomes"], marmoset["reserved_chromosomes"]) == (["chr9"], ["chr22", "chrX", "chrY"])
    assert human["fasta"]["key"] == "genomes/fasta/hg38.fa"
    assert marmoset["fasta"]["key"] == "genomes/fasta/calJac4.fa"
    assert len(prep.pinned_inputs(cfg)) == 60 + 55 + 6


def test_repository_declarations_are_unstranded_and_keep_provenance_apart():
    cfg = prep.load_recipe(prep.DEFAULT_RECIPE)
    declarations = prep.metadata_declarations(cfg)
    target_fields = TargetMetadata.__required_keys__ | TargetMetadata.__optional_keys__
    for species, spec in cfg["recipe"]["species"].items():
        declared = declarations["species"][species]
        assert declared["target_metadata"] == {"target": {"kind": "continuous"}}
        assert set(declared["target_metadata"]["target"]) <= target_fields
        assert declared["track_strand"] == dict.fromkeys(spec["tracks"], ".")
    notes = declarations["provenance_notes"]
    assert (notes["normalization"], notes["uncovered_signal"]) == ("per-TSS", "measured_zero")
    assert notes["status"].startswith("provenance only")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c.update(bin_size=2114), "BED-region mode"),
        (lambda c: c["recipe"]["species"]["human"].update(n_tracks=5), "n_tracks"),
        (lambda c: c["recipe"]["species"]["human"]["named_tracks"].update(D1="missing"), "named tracks"),
        (lambda c: c["recipe"]["species"]["human"].update(excluded_tracks={"VIP_GABA": "x"}), "excluded"),
        (lambda c: c["recipe"]["species"]["human"].update(reserved_chromosomes=["chr2"]), "both validation"),
    ],
)
def test_validate_recipe_rejects_inconsistent_recipes(synthetic, change, message):
    cfg = copy.deepcopy(synthetic[0])
    change(cfg)
    with pytest.raises(prep.PreparationError, match=message):
        prep.validate_recipe(cfg)


# --------------------------------------------------------------------------- identity


def test_input_identities_must_equal_the_pinned_snapshot(synthetic):
    cfg = synthetic[0]
    head = _pinned_head(cfg)
    assert set(prep.check_input_identities(cfg, head, stage="before")) == set(prep.pinned_inputs(cfg))

    def replaced(key):
        current = head(key)
        return {**current, "version_id": "newer"} if key.endswith("STRd_D1_Matrix_MSN.bw") else current

    with pytest.raises(prep.PreparationError, match="identity mismatch"):
        prep.check_input_identities(cfg, replaced, stage="after")


def test_mounted_inputs_reject_size_changes_and_stale_fasta_index(synthetic):
    cfg = synthetic[0]
    prep.check_mounted_inputs(cfg)
    mount = Path(cfg["recipe"]["source"]["mount"])
    fasta = mount / "human" / "genome.fa"
    index_mtime = (mount / "human" / "genome.fa.fai").stat().st_mtime
    os.utime(fasta, (index_mtime + 10, index_mtime + 10))
    with pytest.raises(prep.PreparationError, match="pyfaidx would rebuild"):
        prep.check_mounted_inputs(cfg)
    bad = copy.deepcopy(cfg)
    bad["recipe"]["species"]["marmoset"]["regions"]["size"] += 1
    with pytest.raises(prep.PreparationError, match="size"):
        prep.check_mounted_inputs(bad)


# --------------------------------------------------------------------------- selection


def test_selection_is_deterministic_partitioned_and_excludes_reserved_groups(synthetic):
    cfg = synthetic[0]
    cohort, report = _select(cfg, "human")
    again, _ = _select(cfg, "human")
    pd.testing.assert_frame_equal(cohort, again)

    assert report["cohort_rows"] == {"train": 6, "val": 2}
    assert report["excluded_contigs_absent_from_fasta"] == {"GL000009.2": 1}
    assert report["partition_rows"] == {"train": 11, "val": 4, "reserved": 2}
    assert set(cohort.loc[cohort.cohort_split == "val", "chromosome"]) == {"chr2"}
    assert set(cohort.loc[cohort.cohort_split == "train", "chromosome"]) <= {"chr1", "chrX"}
    assert list(cohort["source_bed_row"]) == sorted(cohort["source_bed_row"])
    assert (cohort["peak_end"] - cohort["peak_start"] == WIDTH).all()

    marmoset, marmoset_report = _select(cfg, "marmoset")
    # The unlocalized chrX scaffold is reserved with chrX; chrUn trains.
    assert marmoset_report["reserved_contigs"] == ["chrX", "chrX_NW_1v1_random"]
    assert not {"chrX", "chrX_NW_1v1_random"} & set(marmoset["chromosome"])
    assert marmoset_report["partition_rows"]["train"] == 5  # chr1 x4 + chrUn


def test_selection_depends_on_seed_and_species_only(synthetic):
    cfg = copy.deepcopy(synthetic[0])
    base, _ = _select(cfg, "human")
    cfg["recipe"]["seed"] = 7
    other_seed, _ = _select(cfg, "human")
    assert not base["source_bed_row"].equals(other_seed["source_bed_row"])
    # Recipe order of species does not change a species' stream.
    cfg = copy.deepcopy(synthetic[0])
    cfg["recipe"]["species"] = dict(reversed(list(cfg["recipe"]["species"].items())))
    reordered, _ = _select(cfg, "human")
    pd.testing.assert_frame_equal(base, reordered)


@pytest.mark.parametrize(
    ("bed", "overrides", "message"),
    [
        (b"chr1\t0\t500\n", {}, "not 501 bp"),
        (b"chr1\t0\t501\nchr1\t0\t501\n", {}, "duplicated"),
        (b"chr1\t29600\t30101\n", {}, "exceed their FASTA contig"),
        (b"chr1\t0\t501\tname\n", {}, "exactly 3 columns"),
        (None, {"n_val": 5}, "val partition has 4"),
        (None, {"val_chromosomes": ["chr12"]}, "not contigs of the FASTA"),
    ],
)
def test_selection_rejects_contract_violations(synthetic, bed, overrides, message):
    with pytest.raises(prep.PreparationError, match=message):
        _select(synthetic[0], "human", bed=bed, **overrides)


def test_pilot_subset_is_evenly_spaced_across_splits(synthetic):
    cohort, _ = _select(synthetic[0], "human")
    pilot = prep.pilot_subset(cohort, 4)
    assert len(pilot) == 4 and set(pilot["cohort_split"]) == {"train", "val"}
    pd.testing.assert_frame_equal(prep.pilot_subset(cohort, 4), pilot)
    assert set(pilot["source_bed_row"]) <= set(cohort["source_bed_row"])


def test_pilot_subset_covers_every_split_even_when_splits_are_clustered(synthetic):
    cohort, _ = _select(synthetic[0], "human")
    # Cohort order is chr1 train, chr2 val, chrX train: global spacing of 2 rows would pick train only.
    assert prep.pilot_subset(cohort, 2)["cohort_split"].tolist() == ["train", "val"]
    assert prep.pilot_subset(cohort, 4)["cohort_split"].value_counts().to_dict() == {"train": 3, "val": 1}
    with pytest.raises(prep.PreparationError, match="cannot cover"):
        prep.pilot_subset(cohort, 1)


def test_plan_is_repeatable_without_building(synthetic, tmp_path):
    cfg, recipe_path, *_ = synthetic
    first = prep.plan(cfg, tmp_path / "a", recipe_path, _pinned_head(cfg))
    second = prep.plan(cfg, tmp_path / "b", recipe_path, _pinned_head(cfg))
    assert first["selection"] == second["selection"]
    assert first["full_cohort_bed_sha256"] == second["full_cohort_bed_sha256"]
    assert not (tmp_path / "a" / prep.STORE_NAME).exists()
    written = json.loads((tmp_path / "a" / "plan.json").read_text())["full_cohort_builder_config"]
    assert written["species"]["human"]["bed"] == str(tmp_path / "a" / "cohort" / "human.full.bed")
    assert list(written["species"]["human"]["bigwigs"]) == list(TRACKS)
    assert "bin_size" not in written and "target_length" not in written


# --------------------------------------------------------------------------- end to end


def _expected_indices(contig_seq: str, start: int, end: int, left: int, right: int) -> np.ndarray:
    body = [NUC_TO_IDX.get(base, N_INDEX) for base in contig_seq[start:end].upper()]
    # A contig shorter than the window is filled with N; otherwise contig edges use padding.
    fill = N_INDEX if start == 0 and end == len(contig_seq) and (left or right) else PADDING_INDEX
    return np.array([fill] * left + body + [fill] * right)


def test_build_publish_and_verify_end_to_end(synthetic, tmp_path, clean_revision):
    cfg, recipe_path, signal, sequences = synthetic
    publish_root = tmp_path / "published"
    run_dir = prep.build(
        cfg, recipe_path, tmp_path / "work", _pinned_head(cfg), publish_root=publish_root, run_id="run-1"
    )
    assert run_dir == publish_root / "run-1"
    assert not (run_dir / prep.INCOMPLETE_MARKER).exists()
    manifest = prep.verify(run_dir)
    assert manifest["input_identities_before"] == manifest["input_identities_after"]
    assert manifest["rows_on_contigs_absent_from_track"]["human"] == {"VIP_GABA": {"chr2": 2}}
    declarations = json.loads((run_dir / "metadata_declarations.json").read_text())
    assert declarations["species"]["human"]["target_metadata"] == {"target": {"kind": "continuous"}}
    assert set(declarations["species"]["human"]["track_strand"].values()) == {"."}
    assert declarations["provenance_notes"]["uncovered_signal"] == "measured_zero"

    data = Data(run_dir / prep.STORE_NAME)
    for species, spec in SPECIES.items():
        view = data.select(species=species)
        rows = view.sequences
        assert len(rows) == spec["n_train"] + spec["n_val"]
        assert "cohort_split" in view.split_options
        assert rows["cohort_split"].value_counts().to_dict() == {"train": spec["n_train"], "val": spec["n_val"]}
        assert list(view.tracks["track_id"]) == list(TRACKS)
        assert list(view.tracks["source_version_id"]) == [f"v-{species}/{t}.bw" for t in TRACKS]

        target = view.target()
        assert target.shape == (len(rows), 1, len(TRACKS))
        named = view.select(tracks=[NAMED["D2"], NAMED["D1"]]).target()
        np.testing.assert_array_equal(named[:, :, 0], target[:, :, TRACKS.index(NAMED["D2"])])

        seq = view.seq()
        assert seq.shape == (len(rows), L)
        for i, row in rows.reset_index(drop=True).iterrows():
            contig, peak_start, peak_end = row["chromosome"], int(row["peak_start"]), int(row["peak_end"])
            # Input window: 2114 bp centered on the peak midpoint, clamped with padding at contig edges.
            centre = (peak_start + peak_end) // 2
            want_start = max(centre - L // 2, 0)
            assert int(row["start"]) == want_start and int(row["left_pad"]) == want_start - (centre - L // 2)
            assert int(row["end"]) - int(row["start"]) + int(row["left_pad"]) + int(row["right_pad"]) == L
            np.testing.assert_array_equal(
                seq[i],
                _expected_indices(
                    sequences[species][contig],
                    int(row["start"]),
                    int(row["end"]),
                    int(row["left_pad"]),
                    int(row["right_pad"]),
                ),
            )
            # Target: mean over the original 501-bp peak only; uncovered bases and absent contigs are zero.
            for t, track in enumerate(TRACKS):
                dense = signal[species][track].get(contig)
                want = 0.0 if dense is None else float(dense[peak_start:peak_end].astype(np.float64).mean())
                np.testing.assert_allclose(target[i, 0, t], want, rtol=1e-5, atol=1e-7)

    human_rows = data.select(species="human").sequences
    assert (human_rows["left_pad"] > 0).any()  # chr1:100 peak exercises edge padding
    assert not human_rows["chromosome"].isin(["chr3", "GL000009.2"]).any()
    absent = human_rows["chromosome"] == "chr2"
    np.testing.assert_array_equal(data.select(species="human", tracks=["VIP_GABA"]).target()[absent.to_numpy()], 0.0)


def test_published_runs_are_never_overwritten_and_tampering_fails_verify(synthetic, tmp_path, clean_revision):
    cfg, recipe_path, *_ = synthetic
    root = tmp_path / "published"
    run_dir = prep.build(cfg, recipe_path, tmp_path / "w1", _pinned_head(cfg), publish_root=root, run_id="run")
    with pytest.raises(prep.PreparationError, match="never overwritten"):
        prep.build(cfg, recipe_path, tmp_path / "w2", _pinned_head(cfg), publish_root=root, run_id="run")
    bed = run_dir / "cohort" / "human.bed"
    bed.write_text(bed.read_text() + "chr1\t0\t501\n")
    with pytest.raises(prep.PreparationError, match="differ from the completion manifest"):
        prep.verify(run_dir)


def test_publish_requires_clean_tree_full_cohort_and_identity(synthetic, tmp_path, monkeypatch):
    cfg, recipe_path, *_ = synthetic
    head = _pinned_head(cfg)
    with pytest.raises(prep.PreparationError, match="needs the full cohort"):
        prep.build(cfg, recipe_path, tmp_path / "w", head, pilot_rows=2, publish_root=tmp_path / "p")
    with pytest.raises(prep.PreparationError, match="needs the full cohort"):
        prep.build(cfg, recipe_path, tmp_path / "w", None, publish_root=tmp_path / "p")
    monkeypatch.setattr(prep, "source_revision", lambda: {"commit": "abc", "dirty": True})
    with pytest.raises(prep.PreparationError, match="dirty"):
        prep.build(cfg, recipe_path, tmp_path / "w", head, publish_root=tmp_path / "p")
    assert not (tmp_path / "p").exists()


def test_identity_change_during_build_stops_before_publication(synthetic, tmp_path, clean_revision):
    cfg, recipe_path, *_ = synthetic
    pinned = _pinned_head(cfg)
    calls = {"n": 0}

    def head(key):
        calls["n"] += 1
        current = pinned(key)
        after_first_pass = calls["n"] > len(prep.pinned_inputs(cfg))
        return {**current, "crc64nvme": "changed"} if after_first_pass and key.endswith(".bed") else current

    with pytest.raises(prep.PreparationError, match="after the run"):
        prep.build(cfg, recipe_path, tmp_path / "w", head, publish_root=tmp_path / "p", run_id="r")
    assert not (tmp_path / "p" / "r").exists()


def test_local_pilot_builds_subset_without_publishing(synthetic, tmp_path):
    cfg, recipe_path, *_ = synthetic
    work = prep.build(cfg, recipe_path, tmp_path / "pilot", None, pilot_rows=3)
    manifest = json.loads((work / "local_manifest.json").read_text())
    assert manifest["pilot_rows_per_species"] == 3
    assert {species: v["rows"] for species, v in manifest["validation"].items()} == {"human": 3, "marmoset": 3}
    with pytest.raises(prep.PreparationError, match="already exists"):
        prep.build(cfg, recipe_path, tmp_path / "pilot", None, pilot_rows=3)


@pytest.mark.parametrize("run_id", ["../escape", "/tmp/absolute", "nested/run", "..", "."])
def test_run_id_must_be_one_directory_name(synthetic, tmp_path, clean_revision, run_id):
    cfg, recipe_path, *_ = synthetic
    with pytest.raises(prep.PreparationError, match="single directory name"):
        prep.build(cfg, recipe_path, tmp_path / "w", _pinned_head(cfg), publish_root=tmp_path / "p", run_id=run_id)
    assert not (tmp_path / "w").exists() and not (tmp_path / "escape").exists()


def test_failed_final_check_leaves_run_incomplete(synthetic, tmp_path, clean_revision, monkeypatch):
    cfg, recipe_path, *_ = synthetic
    original = prep.check_run

    def failing_check(run_dir, manifest, *, exclude):
        original(run_dir, manifest, exclude=exclude)
        prep._fail("simulated failure in the final read check")

    monkeypatch.setattr(prep, "check_run", failing_check)
    with pytest.raises(prep.PreparationError, match="simulated failure"):
        prep.build(cfg, recipe_path, tmp_path / "w", _pinned_head(cfg), publish_root=tmp_path / "p", run_id="r")
    run_dir = tmp_path / "p" / "r"
    assert (run_dir / prep.INCOMPLETE_MARKER).exists()
    assert not (run_dir / prep.COMPLETION_MANIFEST).exists()
    monkeypatch.setattr(prep, "check_run", original)
    with pytest.raises(prep.PreparationError, match="INCOMPLETE"):
        prep.verify(run_dir)
