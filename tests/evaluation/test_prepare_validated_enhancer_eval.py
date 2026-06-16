"""Tests for prepare_validated_enhancer_eval helper."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from enhancerdesigner.evaluation.prepare_validated_enhancer_eval import (
    _parse_fasta_arg,
    prepare_validated_enhancer_eval,
)


def _write_csv(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "enhancers.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _make_fasta(tmp_path: Path, name: str = "genome") -> Path:
    """Touch a placeholder FASTA file (path only; contents not parsed here)."""
    path = tmp_path / f"{name}.fa"
    path.write_text(">chr1\nACGT\n")
    return path


@pytest.fixture()
def fasta(tmp_path: Path) -> Path:
    return _make_fasta(tmp_path, "hg38")


@pytest.fixture(autouse=True)
def _isolate_default_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect the default manifest output into ``tmp_path`` so unit tests do
    not write into the real ``conf/eval/`` directory.

    Tests that explicitly verify the default location (or pass ``output_yaml``
    themselves) are unaffected because the wrapper only kicks in when
    ``output_yaml`` is ``None``.
    """
    import importlib

    mod = importlib.import_module("enhancerdesigner.evaluation.prepare_validated_enhancer_eval")

    original = mod.prepare_validated_enhancer_eval

    def wrapper(*args, output_yaml=None, **kwargs):
        if output_yaml is None:
            output_yaml = tmp_path / "default.manifest.yaml"
        return original(*args, output_yaml=output_yaml, **kwargs)

    import tests.evaluation.test_prepare_validated_enhancer_eval as test_mod

    monkeypatch.setattr(test_mod, "prepare_validated_enhancer_eval", wrapper)


class TestManifestGeneration:
    def test_labels_sorted_alphabetically(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "Sst"},
                {"Enhancer ID": "e2", "Primary TCP": "Pvalb"},
                {"Enhancer ID": "e3", "Primary TCP": "Lamp5"},
            ],
        )
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
        )

        track_lines = [
            line.strip()
            for line in manifest.splitlines()
            if line.strip().endswith(": null") and "target_to_track" not in line
        ]
        assert track_lines == ["Lamp5: null", "Pvalb: null", "Sst: null"]

    def test_default_output_path_is_conf_eval(self, tmp_path: Path, fasta: Path) -> None:
        import importlib

        ppe_module = importlib.import_module("enhancerdesigner.evaluation.prepare_validated_enhancer_eval")

        csv = _write_csv(tmp_path, [{"Primary TCP": "Sst"}])
        manifest = ppe_module.prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
        )

        repo_root = Path(__file__).resolve().parents[2]
        yaml_path = repo_root / "conf" / "eval" / "enhancers.manifest.yaml"
        try:
            assert yaml_path.exists()
            assert yaml_path.read_text().strip() == manifest.strip()
        finally:
            yaml_path.unlink(missing_ok=True)

    def test_custom_output_path(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "L5_ET"}])
        out_yaml = tmp_path / "custom" / "mapping.yaml"
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
            output_yaml=out_yaml,
        )

        assert out_yaml.exists()
        assert out_yaml.read_text().strip() == manifest.strip()

    def test_manifest_contains_full_structure(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "L5_ET"}, {"Primary TCP": "L6_IT"}])
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
        )

        assert "manifest:" in manifest
        assert "entries:" in manifest
        assert "entry_type: validated_enhancer_eval" in manifest
        assert f"enhancer_table: {csv}" in manifest
        assert "coord_column: Coordinates" in manifest
        assert "species_column: Species" in manifest
        assert "target_column: Primary TCP" in manifest
        assert "fasta:" in manifest
        assert f"_default: {fasta}" in manifest
        assert "L5_ET: null" in manifest
        assert "L6_IT: null" in manifest
        assert "validated_enhancer_top1_accuracy" in manifest

    def test_multi_assembly_fasta(self, tmp_path: Path) -> None:
        hg38 = _make_fasta(tmp_path, "hg38")
        mm10 = _make_fasta(tmp_path, "mm10")
        csv = _write_csv(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "Sst", "Species": "hg38"},
                {"Enhancer ID": "e2", "Primary TCP": "Pvalb", "Species": "mm10"},
            ],
        )
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"hg38": hg38, "mm10": mm10},
        )

        assert f"hg38: {hg38}" in manifest
        assert f"mm10: {mm10}" in manifest

    def test_ignores_na_labels(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Primary TCP": "Sst"}, {"Primary TCP": None}],
        )
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
        )

        assert "Sst: null" in manifest
        assert "nan" not in manifest

    def test_deduplicates_labels(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Primary TCP": "Sst"}, {"Primary TCP": "Sst"}, {"Primary TCP": "Pvalb"}],
        )
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
        )

        assert manifest.count("Sst: null") == 1


class TestSpeciesFilter:
    def test_filter_restricts_labels(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "L5_ET", "Species": "hg38"},
                {"Enhancer ID": "e2", "Primary TCP": "L6_IT", "Species": "mm10"},
            ],
        )
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
            species_filter=["hg38"],
        )

        assert "L5_ET" in manifest
        assert "L6_IT" not in manifest
        assert "species_filter:" in manifest
        assert "- hg38" in manifest

    def test_filter_no_match_returns_empty_target_to_track(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Primary TCP": "L5_ET", "Species": "hg38"}],
        )
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
            species_filter=["mm10"],
        )

        assert "target_to_track:" in manifest
        assert "L5_ET" not in manifest


class TestFastaMapValidation:
    def test_empty_fasta_map_raises(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "Sst"}])
        with pytest.raises(ValueError, match="fasta_map"):
            prepare_validated_enhancer_eval(
                csv_path=csv,
                target_column="Primary TCP",
                fasta_map={},
                output_yaml=tmp_path / "out.yaml",
            )


class TestSequenceColumn:
    def test_sequence_column_written_into_manifest(self, tmp_path: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT"}],
        )
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            sequence_column="Sequence",
            output_yaml=tmp_path / "out.yaml",
        )

        assert "sequence_column: Sequence" in manifest
        assert "fasta:" not in manifest

    def test_sequence_column_missing_in_csv_raises(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "Sst"}])
        with pytest.raises(ValueError, match="sequence_column 'Sequence' not found"):
            prepare_validated_enhancer_eval(
                csv_path=csv,
                target_column="Primary TCP",
                sequence_column="Sequence",
                output_yaml=tmp_path / "out.yaml",
            )

    def test_neither_fasta_nor_sequence_column_raises(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "Sst"}])
        with pytest.raises(ValueError, match="either"):
            prepare_validated_enhancer_eval(
                csv_path=csv,
                target_column="Primary TCP",
                output_yaml=tmp_path / "out.yaml",
            )


class TestParseFastaArg:
    def test_keyed_entries(self) -> None:
        result = _parse_fasta_arg(["hg38=/path/hg38.fa", "mm10=/path/mm10.fa"])
        assert result == {"hg38": "/path/hg38.fa", "mm10": "/path/mm10.fa"}

    def test_bare_path_stored_as_default(self) -> None:
        result = _parse_fasta_arg(["/path/to/genome.fa"])
        assert result == {"_default": "/path/to/genome.fa"}

    def test_mixing_bare_and_keyed_raises(self) -> None:
        with pytest.raises(ValueError, match="Cannot mix"):
            _parse_fasta_arg(["/bare/path.fa", "hg38=/keyed.fa"])

    def test_mixing_keyed_then_bare_raises(self) -> None:
        with pytest.raises(ValueError, match="Cannot mix"):
            _parse_fasta_arg(["hg38=/keyed.fa", "/bare/path.fa"])
