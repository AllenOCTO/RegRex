"""Tests for :mod:`regrex.utils.generation_output_utils`."""

from pathlib import Path

import pytest

from regrex.utils.generation_output_utils import (
    DesignRecord,
    _parse_optimized_predictions,
    parse_design_fasta,
    parse_design_header,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

MINIMAL_FASTA = """\
>target names: DNASE:muscle, DNASE:prostate, H3K27ac:liver
>original sequence
ACGTACGTACGT
>designed seq 1 | targeted tracks: DNASE:muscle: 4.0, DNASE:prostate: 2.0 & sparsity otherwise
>optimized_predictions: DNASE:muscle: 3.81, DNASE:prostate: 1.92
>all_predictions: 0.12, 3.81, 1.92
>edits: 15 (3.2% of 470 bp)
ACGTACGTAAAA
"""

FASTA_NO_SPARSITY = """\
>target names: H3K4me1:liver
>original sequence
AAAA
>designed seq 1 | targeted tracks: H3K4me1:liver: 2.5
>optimized_predictions: H3K4me1:liver: 2.3
>all_predictions: 2.3
>edits: 1 (25.0% of 4 bp)
AAAT
"""

FASTA_TWO_DESIGNS = """\
>target names: DNASE:muscle
>original sequence
AAAA
>designed seq 1 | targeted tracks: DNASE:muscle: 4.0 & sparsity otherwise
>optimized_predictions: DNASE:muscle: 3.8
>all_predictions: 3.8
>edits: 2 (50.0% of 4 bp)
TTAA
>designed seq 2 | targeted tracks: DNASE:muscle: 4.0 & sparsity otherwise
>optimized_predictions: DNASE:muscle: 3.9
>all_predictions: 3.9
>edits: 1 (25.0% of 4 bp)
TAAA
"""


@pytest.fixture()
def minimal_fasta(tmp_path: Path) -> Path:
    """Write the minimal FASTA fixture to a temp file."""
    p = tmp_path / "sequences.fasta"
    p.write_text(MINIMAL_FASTA)
    return p


@pytest.fixture()
def two_designs_fasta(tmp_path: Path) -> Path:
    p = tmp_path / "sequences.fasta"
    p.write_text(FASTA_TWO_DESIGNS)
    return p


@pytest.fixture()
def no_sparsity_fasta(tmp_path: Path) -> Path:
    p = tmp_path / "sequences.fasta"
    p.write_text(FASTA_NO_SPARSITY)
    return p


# ---------------------------------------------------------------------------
# parse_design_header
# ---------------------------------------------------------------------------


class TestParseDesignHeader:
    """Tests for parse_design_header."""

    def test_basic_with_sparsity(self):
        """Colon-containing track names are split on the *last* colon."""
        header = ">designed seq 1 | targeted tracks: DNASE:muscle: 4.0, DNASE:prostate: 2.0 & sparsity otherwise"
        result = parse_design_header(header)
        assert result["design_id"] == 1
        assert result["target_tracks"] == {"DNASE:muscle": 4.0, "DNASE:prostate": 2.0}
        assert result["sparsity_mode"] == "zero"

    def test_without_sparsity(self):
        """Headers without 'sparsity otherwise' default to ignore mode."""
        header = ">designed seq 3 | targeted tracks: H3K4me1:liver: 2.5"
        result = parse_design_header(header)
        assert result["design_id"] == 3
        assert result["target_tracks"] == {"H3K4me1:liver": 2.5}
        assert result["sparsity_mode"] == "ignore"

    def test_multiple_colons_in_track_name(self):
        """Track name with two colons: rfind picks the last one for the value."""
        header = ">designed seq 1 | targeted tracks: FOO:BAR:BAZ: 1.5 & sparsity otherwise"
        result = parse_design_header(header)
        assert result["target_tracks"] == {"FOO:BAR:BAZ": 1.5}

    def test_many_tracks(self):
        """Multiple tracks are all parsed correctly."""
        header = ">designed seq 2 | targeted tracks: A: 1.0, B:C: 2.0, D:E:F: 3.0"
        result = parse_design_header(header)
        assert result["target_tracks"] == {"A": 1.0, "B:C": 2.0, "D:E:F": 3.0}
        assert result["design_id"] == 2

    def test_selected_tracks_without_target_values(self):
        header = ">designed seq 2 | selected tracks: DNASE:muscle, H3K27ac:liver & sparsity otherwise"
        result = parse_design_header(header)

        assert result["target_tracks"] == {}
        assert result["selected_tracks"] == ["DNASE:muscle", "H3K27ac:liver"]
        assert result["sparsity_mode"] == "zero"

    def test_bad_header_raises(self):
        """Unrecognized header format raises ValueError."""
        with pytest.raises(ValueError, match="Header format unexpected"):
            parse_design_header(">some garbage line")

    def test_entry_missing_colon_raises(self):
        """A track entry without any colon raises ValueError."""
        header = ">designed seq 1 | targeted tracks: trackwithoutcolon"
        with pytest.raises(ValueError, match="Malformed track entry"):
            parse_design_header(header)


# ---------------------------------------------------------------------------
# _parse_optimized_predictions
# ---------------------------------------------------------------------------


class TestParseOptimizedPredictions:
    """Tests for _parse_optimized_predictions."""

    def test_single_track(self):
        line = ">optimized_predictions: H3K4me1:liver: 2.3"
        assert _parse_optimized_predictions(line) == {"H3K4me1:liver": 2.3}

    def test_multiple_tracks(self):
        line = ">optimized_predictions: DNASE:muscle: 3.81, DNASE:prostate: 1.92"
        result = _parse_optimized_predictions(line)
        assert result == {"DNASE:muscle": 3.81, "DNASE:prostate": 1.92}

    def test_colon_heavy_track_name(self):
        """Track name with multiple colons — value is after the last colon."""
        line = ">optimized_predictions: A:B:C: 9.99"
        assert _parse_optimized_predictions(line) == {"A:B:C": 9.99}

    def test_entry_missing_colon_raises(self):
        line = ">optimized_predictions: nocolon"
        with pytest.raises(ValueError, match="Malformed optimized prediction entry"):
            _parse_optimized_predictions(line)


# ---------------------------------------------------------------------------
# parse_design_fasta
# ---------------------------------------------------------------------------


class TestParseFasta:
    """Tests for parse_design_fasta end-to-end parsing."""

    def test_minimal(self, minimal_fasta: Path):
        """Basic round-trip: one design block."""
        df = parse_design_fasta(str(minimal_fasta))
        assert len(df) == 1
        row = df.iloc[0]
        assert row["design_id"] == 1
        assert row["original_sequence"] == "ACGTACGTACGT"
        assert row["designed_sequence"] == "ACGTACGTAAAA"
        assert row["sparsity_mode"] == "zero"
        assert row["edits"] == "15 (3.2% of 470 bp)"
        # target_names is a list by default
        assert row["target_names"] == ["DNASE:muscle", "DNASE:prostate", "H3K27ac:liver"]

    def test_threshold_free_selected_tracks_round_trip(self, tmp_path: Path):
        fasta = tmp_path / "threshold_free.fasta"
        fasta.write_text(
            ">track names: DNASE:muscle, H3K27ac:liver, CTCF:K562\n"
            ">original sequence\n"
            "AAAA\n"
            ">designed seq 1 | selected tracks: DNASE:muscle, H3K27ac:liver & sparsity otherwise\n"
            ">optimized_predictions: DNASE:muscle: 3.8, H3K27ac:liver: 1.9\n"
            ">edits: 1 (25.0% of 4 bp)\n"
            "AAAT\n"
        )

        row = parse_design_fasta(str(fasta)).iloc[0]
        assert row["target_names"] == ["DNASE:muscle", "H3K27ac:liver", "CTCF:K562"]
        assert row["target_tracks"] == {}
        assert row["selected_tracks"] == ["DNASE:muscle", "H3K27ac:liver"]
        assert row["sparsity_mode"] == "zero"

    def test_target_names_as_string(self, minimal_fasta: Path):
        df = parse_design_fasta(str(minimal_fasta), target_names_as_string=True)
        assert df.iloc[0]["target_names"] == "DNASE:muscle, DNASE:prostate, H3K27ac:liver"

    def test_flatten_optimized_predictions(self, minimal_fasta: Path):
        """Optimized predictions are flattened to opt_<track> columns."""
        df = parse_design_fasta(str(minimal_fasta), flatten_optimized_predictions=True)
        assert "opt_DNASE:muscle" in df.columns
        assert "opt_DNASE:prostate" in df.columns
        assert df.iloc[0]["opt_DNASE:muscle"] == pytest.approx(3.81)
        assert df.iloc[0]["opt_DNASE:prostate"] == pytest.approx(1.92)

    def test_no_flatten(self, minimal_fasta: Path):
        """When flatten is off, optimized_predictions remains a dict."""
        df = parse_design_fasta(str(minimal_fasta), flatten_optimized_predictions=False)
        assert "optimized_predictions" in df.columns
        d = df.iloc[0]["optimized_predictions"]
        assert d == {"DNASE:muscle": pytest.approx(3.81), "DNASE:prostate": pytest.approx(1.92)}

    def test_expand_all_predictions(self, minimal_fasta: Path):
        df = parse_design_fasta(str(minimal_fasta), expand_all_predictions=True)
        assert "pred_0" in df.columns
        assert "pred_1" in df.columns
        assert "pred_2" in df.columns
        assert df.iloc[0]["pred_0"] == pytest.approx(0.12)
        assert df.iloc[0]["pred_1"] == pytest.approx(3.81)
        assert df.iloc[0]["pred_2"] == pytest.approx(1.92)

    def test_all_predictions_as_list(self, minimal_fasta: Path):
        """By default, all_predictions is a list column."""
        df = parse_design_fasta(str(minimal_fasta), expand_all_predictions=False)
        preds = df.iloc[0]["all_predictions"]
        assert preds == [pytest.approx(0.12), pytest.approx(3.81), pytest.approx(1.92)]

    def test_two_designs(self, two_designs_fasta: Path):
        """Multiple design blocks are parsed as separate rows."""
        df = parse_design_fasta(str(two_designs_fasta))
        assert len(df) == 2
        assert list(df["design_id"]) == [1, 2]
        assert df.iloc[0]["designed_sequence"] == "TTAA"
        assert df.iloc[1]["designed_sequence"] == "TAAA"

    def test_no_sparsity_mode(self, no_sparsity_fasta: Path):
        df = parse_design_fasta(str(no_sparsity_fasta))
        assert df.iloc[0]["sparsity_mode"] == "ignore"

    def test_custom_prefixes(self, minimal_fasta: Path):
        """Custom opt_ and pred_ prefixes are respected."""
        df = parse_design_fasta(
            str(minimal_fasta),
            flatten_optimized_predictions=True,
            expand_all_predictions=True,
            opt_prefix="optimized_",
            pred_prefix="prediction_",
        )
        assert "optimized_DNASE:muscle" in df.columns
        assert "prediction_0" in df.columns

    def test_metadata_outside_block_raises(self, tmp_path: Path):
        """Optimized predictions before any design block should raise."""
        bad_fasta = tmp_path / "bad.fasta"
        bad_fasta.write_text(">target names: A\n>original sequence\nAAAA\n>optimized_predictions: A: 1.0\n")
        with pytest.raises(ValueError, match="before any '>designed seq' block"):
            parse_design_fasta(str(bad_fasta))

    def test_missing_sequence_after_original(self, tmp_path: Path):
        """File ending right after '>original sequence' line should raise."""
        bad_fasta = tmp_path / "bad.fasta"
        bad_fasta.write_text(">target names: A\n>original sequence\n")
        with pytest.raises(ValueError, match="Expected a sequence line"):
            parse_design_fasta(str(bad_fasta))

    def test_empty_file(self, tmp_path: Path):
        """An empty FASTA produces an empty DataFrame."""
        p = tmp_path / "empty.fasta"
        p.write_text("")
        df = parse_design_fasta(str(p))
        assert len(df) == 0

    def test_blank_lines_ignored(self, tmp_path: Path):
        """Blank lines between sections do not break parsing."""
        fasta_with_blanks = (
            ">target names: DNASE:muscle\n"
            "\n"
            ">original sequence\n"
            "AAAA\n"
            "\n"
            ">designed seq 1 | targeted tracks: DNASE:muscle: 4.0\n"
            "\n"
            ">optimized_predictions: DNASE:muscle: 3.8\n"
            ">all_predictions: 3.8\n"
            ">edits: 1 (25.0% of 4 bp)\n"
            "\n"
            "AAAT\n"
        )
        p = tmp_path / "blanks.fasta"
        p.write_text(fasta_with_blanks)
        df = parse_design_fasta(str(p))
        assert len(df) == 1
        assert df.iloc[0]["designed_sequence"] == "AAAT"

    def test_blank_line_between_original_header_and_sequence(self, tmp_path: Path):
        """Blank lines between '>original sequence' and the nucleotide line are skipped."""
        fasta = (
            ">target names: DNASE:muscle\n"
            ">original sequence\n"
            "\n"
            "\n"
            "GGGG\n"
            ">designed seq 1 | targeted tracks: DNASE:muscle: 4.0\n"
            ">optimized_predictions: DNASE:muscle: 3.8\n"
            ">all_predictions: 3.8\n"
            ">edits: 1 (25.0% of 4 bp)\n"
            "GGGT\n"
        )
        p = tmp_path / "blank_after_orig.fasta"
        p.write_text(fasta)
        df = parse_design_fasta(str(p))
        assert df.iloc[0]["original_sequence"] == "GGGG"

    def test_multiline_designed_sequence(self, tmp_path: Path):
        """Designed sequence wrapped across multiple lines is concatenated."""
        fasta = (
            ">target names: DNASE:muscle\n"
            ">original sequence\n"
            "AAAAGGGG\n"
            ">designed seq 1 | targeted tracks: DNASE:muscle: 4.0\n"
            ">optimized_predictions: DNASE:muscle: 3.8\n"
            ">all_predictions: 3.8\n"
            ">edits: 2 (25.0% of 8 bp)\n"
            "AAAA\n"
            "TTTT\n"
        )
        p = tmp_path / "multiline.fasta"
        p.write_text(fasta)
        df = parse_design_fasta(str(p))
        assert df.iloc[0]["designed_sequence"] == "AAAATTTT"

    def test_multiline_with_blank_lines(self, tmp_path: Path):
        """Multi-line sequence with interspersed blank lines still concatenates correctly."""
        fasta = (
            ">target names: X\n"
            ">original sequence\n"
            "ACGTACGT\n"
            ">designed seq 1 | targeted tracks: X: 1.0\n"
            ">edits: 1 (12.5% of 8 bp)\n"
            "ACGT\n"
            "\n"
            "ACTT\n"
        )
        p = tmp_path / "multiline_blanks.fasta"
        p.write_text(fasta)
        df = parse_design_fasta(str(p))
        assert df.iloc[0]["designed_sequence"] == "ACGTACTT"


# ---------------------------------------------------------------------------
# DesignRecord dataclass
# ---------------------------------------------------------------------------


class TestDesignRecord:
    """Smoke tests for the DesignRecord dataclass defaults."""

    def test_defaults(self):
        r = DesignRecord(header=">designed seq 1 | targeted tracks: X: 1.0")
        assert r.optimized_predictions == {}
        assert r.all_predictions == []
        assert r.edits is None
        assert r.sequence is None
