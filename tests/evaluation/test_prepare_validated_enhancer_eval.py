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


class TestTargetStubMode:
    def test_stub_sorted_alphabetically(self, tmp_path: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "Sst", "Species": "hg38"},
                {"Enhancer ID": "e2", "Primary TCP": "Pvalb", "Species": "hg38"},
                {"Enhancer ID": "e3", "Primary TCP": "Lamp5", "Species": "mm10"},
            ],
        )
        stub, table = prepare_validated_enhancer_eval(csv_path=csv, target_column="Primary TCP")

        assert table is None
        assert stub.startswith("target_to_track:")
        # Labels should be alphabetically sorted
        indented_lines = [line for line in stub.splitlines() if line.startswith("  ")]
        # Labels already in format "  LABEL: null"
        assert indented_lines == ["  Lamp5: null", "  Pvalb: null", "  Sst: null"]

    def test_stub_null_values(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "L5_ET"}, {"Primary TCP": "L6_IT"}])
        stub, _ = prepare_validated_enhancer_eval(csv_path=csv, target_column="Primary TCP")

        assert "  L5_ET: null" in stub
        assert "  L6_IT: null" in stub

    def test_stub_ignores_na_labels(self, tmp_path: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Primary TCP": "Sst", "Species": "hg38"},
                {"Primary TCP": None, "Species": "mm10"},
            ],
        )
        stub, _ = prepare_validated_enhancer_eval(csv_path=csv, target_column="Primary TCP")

        assert "  Sst: null" in stub
        assert "nan" not in stub

    def test_stub_deduplicates_labels(self, tmp_path: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Primary TCP": "Sst"},
                {"Primary TCP": "Sst"},
                {"Primary TCP": "Pvalb"},
            ],
        )
        stub, _ = prepare_validated_enhancer_eval(csv_path=csv, target_column="Primary TCP")

        assert stub.count("Sst") == 1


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
        stub, _ = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            species_filter=["hg38"],
        )

        assert "L5_ET" in stub
        assert "L6_IT" not in stub

    def test_filter_no_match_returns_empty_stub(self, tmp_path: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Primary TCP": "L5_ET", "Species": "hg38"}],
        )
        stub, _ = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            species_filter=["mm10"],
        )

        # No labels remain, stub has only the header
        assert stub.strip() == "target_to_track:"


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

    def test_stub_also_printed_in_derived_table_mode(self, tmp_path: Path, hg38_fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Enhancer ID": "e1", "Species": "hg38", "Coordinates": "chr1:0-4", "Primary TCP": "L5_ET"}],
        )
        stub, out_df = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"hg38": hg38_fasta},
            output_table=tmp_path / "out.parquet",
        )

        assert out_df is not None
        assert "target_to_track:" in stub
        assert "L5_ET" in stub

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
