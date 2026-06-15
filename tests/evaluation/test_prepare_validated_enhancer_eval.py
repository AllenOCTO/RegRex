"""Tests for prepare_validated_enhancer_eval helper."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from enhancerdesigner.evaluation.prepare_validated_enhancer_eval import (
    _parse_fasta_arg,
    prepare_validated_enhancer_eval,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_csv(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "enhancers.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _write_fasta(tmp_path: Path, name: str, sequences: dict[str, str]) -> Path:
    """Write a minimal FASTA file and return its path."""
    path = tmp_path / f"{name}.fa"
    lines: list[str] = []
    for chrom, seq in sequences.items():
        lines.append(f">{chrom}")
        lines.append(seq)
    path.write_text("\n".join(lines) + "\n")
    return path


# ---------------------------------------------------------------------------
# Stub-only mode
# ---------------------------------------------------------------------------


class TestManifestMode:
    def test_manifest_labels_sorted_alphabetically(self, tmp_path: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "Sst", "Species": "hg38"},
                {"Enhancer ID": "e2", "Primary TCP": "Pvalb", "Species": "hg38"},
                {"Enhancer ID": "e3", "Primary TCP": "Lamp5", "Species": "mm10"},
            ],
        )
        manifest, table = prepare_validated_enhancer_eval(csv_path=csv, target_column="Primary TCP")

        assert table is None
        assert "manifest:" in manifest
        assert "entry_type: validated_enhancer_eval" in manifest
        assert "target_to_track:" in manifest
        # Labels should be alphabetically sorted in manifest
        track_lines = [
            line.strip() for line in manifest.splitlines()
            if line.strip().endswith(": null") and "target_to_track" not in line
        ]
        assert track_lines == ["Lamp5: null", "Pvalb: null", "Sst: null"]

    def test_manifest_file_written_alongside_csv(self, tmp_path: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Primary TCP": "Sst"}, {"Primary TCP": "Pvalb"}],
        )
        manifest, _ = prepare_validated_enhancer_eval(csv_path=csv, target_column="Primary TCP")

        yaml_path = tmp_path / "enhancers.manifest.yaml"
        assert yaml_path.exists()
        content = yaml_path.read_text()
        assert content.strip() == manifest.strip()

    def test_manifest_file_custom_path(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "L5_ET"}])
        out_yaml = tmp_path / "custom" / "mapping.yaml"
        manifest, _ = prepare_validated_enhancer_eval(
            csv_path=csv, target_column="Primary TCP", output_yaml=out_yaml
        )

        assert out_yaml.exists()
        assert out_yaml.read_text().strip() == manifest.strip()

    def test_manifest_contains_full_structure(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "L5_ET"}, {"Primary TCP": "L6_IT"}])
        manifest, _ = prepare_validated_enhancer_eval(csv_path=csv, target_column="Primary TCP")

        assert "manifest:" in manifest
        assert "entries:" in manifest
        assert "entry_type: validated_enhancer_eval" in manifest
        assert "enhancer_table:" in manifest
        assert "target_column: Primary TCP" in manifest
        assert "batch_size: 16" in manifest
        assert "topk: 5" in manifest
        assert "metrics:" in manifest
        assert "validated_enhancer_top1_accuracy" in manifest
        assert "L5_ET: null" in manifest
        assert "L6_IT: null" in manifest

    def test_manifest_ignores_na_labels(self, tmp_path: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Primary TCP": "Sst", "Species": "hg38"},
                {"Primary TCP": None, "Species": "mm10"},
            ],
        )
        manifest, _ = prepare_validated_enhancer_eval(csv_path=csv, target_column="Primary TCP")

        assert "Sst: null" in manifest
        assert "nan" not in manifest

    def test_manifest_deduplicates_labels(self, tmp_path: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Primary TCP": "Sst"},
                {"Primary TCP": "Sst"},
                {"Primary TCP": "Pvalb"},
            ],
        )
        manifest, _ = prepare_validated_enhancer_eval(csv_path=csv, target_column="Primary TCP")

        assert manifest.count("Sst: null") == 1


# ---------------------------------------------------------------------------
# Species filter
# ---------------------------------------------------------------------------


class TestSpeciesFilter:
    def test_filter_restricts_labels(self, tmp_path: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "L5_ET", "Species": "hg38"},
                {"Enhancer ID": "e2", "Primary TCP": "L6_IT", "Species": "mm10"},
            ],
        )
        manifest, _ = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            species_filter=["hg38"],
        )

        assert "L5_ET" in manifest
        assert "L6_IT" not in manifest

    def test_filter_no_match_returns_empty_target_to_track(self, tmp_path: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Primary TCP": "L5_ET", "Species": "hg38"}],
        )
        manifest, _ = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            species_filter=["mm10"],
        )

        # No labels remain — target_to_track has no entries below it
        assert "target_to_track:" in manifest
        assert "L5_ET" not in manifest


# ---------------------------------------------------------------------------
# FASTA-based sequence derivation
# ---------------------------------------------------------------------------


@pytest.fixture()
def hg38_fasta(tmp_path: Path) -> Path:
    return _write_fasta(tmp_path, "hg38", {"chr1": "ACGTACGTACGTACGTACGT"})


@pytest.fixture()
def mm10_fasta(tmp_path: Path) -> Path:
    return _write_fasta(tmp_path, "mm10", {"chr2": "TTTTGGGGCCCCAAAAGGGG"})


class TestFastaSequenceDerivation:
    def test_sequences_fetched_correctly(self, tmp_path: Path, hg38_fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Species": "hg38", "Coordinates": "chr1:0-10", "Primary TCP": "L5_ET"},
            ],
        )
        stub, out_df = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"hg38": hg38_fasta},
            output_table=tmp_path / "out.parquet",
        )

        assert out_df is not None
        assert "enhancer_sequence" in out_df.columns
        assert out_df["enhancer_sequence"].iloc[0] == "ACGTACGTAC"

    def test_multi_species_fasta(self, tmp_path: Path, hg38_fasta: Path, mm10_fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Species": "hg38", "Coordinates": "chr1:0-4", "Primary TCP": "L5_ET"},
                {"Enhancer ID": "e2", "Species": "mm10", "Coordinates": "chr2:0-4", "Primary TCP": "L6_IT"},
            ],
        )
        _, out_df = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"hg38": hg38_fasta, "mm10": mm10_fasta},
            output_table=tmp_path / "out.parquet",
        )

        assert out_df is not None
        seqs = out_df.set_index("Enhancer ID")["enhancer_sequence"]
        assert seqs["e1"] == "ACGT"
        assert seqs["e2"] == "TTTT"

    def test_output_table_written_to_disk(self, tmp_path: Path, hg38_fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Enhancer ID": "e1", "Species": "hg38", "Coordinates": "chr1:0-4", "Primary TCP": "L5_ET"}],
        )
        out_path = tmp_path / "result.parquet"
        prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"hg38": hg38_fasta},
            output_table=out_path,
        )

        assert out_path.exists()
        loaded = pd.read_parquet(out_path)
        assert "enhancer_sequence" in loaded.columns

    def test_default_output_path_alongside_csv(self, tmp_path: Path, hg38_fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Enhancer ID": "e1", "Species": "hg38", "Coordinates": "chr1:0-4", "Primary TCP": "L5_ET"}],
        )
        prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"hg38": hg38_fasta},
        )

        expected = tmp_path / "enhancers.with_seq.parquet"
        assert expected.exists()

    def test_manifest_also_produced_in_derived_table_mode(self, tmp_path: Path, hg38_fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Enhancer ID": "e1", "Species": "hg38", "Coordinates": "chr1:0-4", "Primary TCP": "L5_ET"}],
        )
        manifest, out_df = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"hg38": hg38_fasta},
            output_table=tmp_path / "out.parquet",
        )

        assert out_df is not None
        assert "manifest:" in manifest
        assert "target_to_track:" in manifest
        assert "L5_ET" in manifest

    def test_missing_species_in_fasta_map_raises(self, tmp_path: Path, hg38_fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Species": "hg38", "Coordinates": "chr1:0-4", "Primary TCP": "L5_ET"},
                {"Enhancer ID": "e2", "Species": "mm10", "Coordinates": "chr2:0-4", "Primary TCP": "L6_IT"},
            ],
        )
        with pytest.raises(ValueError, match="mm10"):
            prepare_validated_enhancer_eval(
                csv_path=csv,
                target_column="Primary TCP",
                fasta_map={"hg38": hg38_fasta},
                output_table=tmp_path / "out.parquet",
            )

    def test_csv_output_format(self, tmp_path: Path, hg38_fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Enhancer ID": "e1", "Species": "hg38", "Coordinates": "chr1:0-4", "Primary TCP": "L5_ET"}],
        )
        out_path = tmp_path / "result.csv"
        prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"hg38": hg38_fasta},
            output_table=out_path,
        )

        assert out_path.exists()
        loaded = pd.read_csv(out_path)
        assert "enhancer_sequence" in loaded.columns


# ---------------------------------------------------------------------------
# _parse_fasta_arg helper
# ---------------------------------------------------------------------------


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
