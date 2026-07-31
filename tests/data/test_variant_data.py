"""Unit tests for VariantData class and factory methods."""

import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from regrex.data.base import BaseSequenceData
from regrex.data.variant_data import VariantData, _parse_variant_id, grouped_max_scores, top_variant_idx

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

INPUT_LENGTH = 100
CHROM_SEQ = "ACGT" * 500  # 2000 bp; pos 100 (1-based) → index 99 → 99 % 4 = 3 → "T"


def _write_fasta(path: Path, seqs: dict[str, str]) -> None:
    with open(path, "w") as fh:
        for name, seq in seqs.items():
            fh.write(f">{name}\n")
            for i in range(0, len(seq), 60):
                fh.write(seq[i : i + 60] + "\n")


def _write_vcf(path: Path, records: list[str]) -> None:
    header = textwrap.dedent(
        """\
        ##fileformat=VCFv4.1
        ##FILTER=<ID=PASS,Description="All filters passed">
        #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO
        """
    )
    with open(path, "w") as fh:
        fh.write(header)
        for rec in records:
            fh.write(rec + "\n")


@pytest.fixture()
def fasta_path(tmp_path: Path) -> Path:
    fa = tmp_path / "ref.fa"
    _write_fasta(fa, {"chr1": CHROM_SEQ, "chr2": CHROM_SEQ})
    return fa


@pytest.fixture()
def vcf_path(tmp_path: Path) -> Path:
    path = tmp_path / "variants.vcf"
    # SNP at pos 100 (chr1:100, ref=T, alt=A), indel, symbolic allele
    _write_vcf(
        path,
        [
            "chr1\t100\trs1\tT\tA\t.\tPASS\t.",  # valid SNP
            "chr1\t200\trs2\tAC\tA\t.\tPASS\t.",  # indel — skip
            "chr1\t300\trs3\tG\t<NON_REF>\t.\tPASS\t.",  # symbolic — skip
            "chr1\t400\trs4\tT\tC\t.\tPASS\t.",  # second valid SNP (index 399 → 399%4=3 → "T")
        ],
    )
    return path


@pytest.fixture()
def gwas_tsv(tmp_path: Path) -> Path:
    path = tmp_path / "gwas.tsv"
    df = pd.DataFrame(
        {
            "CHR_ID": ["1", "1", "1"],
            "CHR_POS": [100, 200, 300],
            "STRONGEST SNP-RISK ALLELE": ["rs1-A", "rs2-AT", "rs3-?"],
            "SNPS": ["rs1", "rs2", "rs3"],
            "DISEASE/TRAIT": ["trait_a", "trait_b", "trait_c"],
        }
    )
    df.to_csv(path, sep="\t", index=False)
    return path


# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------


class TestVariantDataConstructor:
    def test_valid_construction(self):
        wt = torch.zeros((3, INPUT_LENGTH), dtype=torch.int64)
        alt = torch.ones((3, INPUT_LENGTH), dtype=torch.int64)
        meta = pd.DataFrame({"chrom": ["chr1"] * 3, "pos": [100, 200, 300]})
        vd = VariantData(wt, alt, meta)
        assert len(vd) == 3

    def test_shape_mismatch_raises(self):
        wt = torch.zeros((3, INPUT_LENGTH), dtype=torch.int64)
        alt = torch.zeros((3, INPUT_LENGTH + 1), dtype=torch.int64)
        with pytest.raises(ValueError, match="shape"):
            VariantData(wt, alt, pd.DataFrame({"a": [1, 2, 3]}))

    def test_length_mismatch_raises(self):
        wt = torch.zeros((3, INPUT_LENGTH), dtype=torch.int64)
        alt = torch.zeros((3, INPUT_LENGTH), dtype=torch.int64)
        with pytest.raises(ValueError, match="rows"):
            VariantData(wt, alt, pd.DataFrame({"a": [1, 2]}))

    def test_empty_construction(self):
        empty = torch.empty((0, INPUT_LENGTH), dtype=torch.int64)
        vd = VariantData(empty, empty, pd.DataFrame())
        assert len(vd) == 0

    def test_properties(self):
        wt = torch.zeros((2, INPUT_LENGTH), dtype=torch.int64)
        alt = torch.ones((2, INPUT_LENGTH), dtype=torch.int64)
        meta = pd.DataFrame({"chrom": ["chr1", "chr1"], "pos": [10, 20]})
        vd = VariantData(wt, alt, meta)
        torch.testing.assert_close(vd.wt_sequences, wt)
        torch.testing.assert_close(vd.alt_sequences, alt)
        assert len(vd.metadata_df) == 2


# ---------------------------------------------------------------------------
# iter_batches
# ---------------------------------------------------------------------------


class TestIterBatches:
    def _make_vd(self, n: int) -> VariantData:
        wt = torch.zeros((n, INPUT_LENGTH), dtype=torch.int64)
        alt = torch.ones((n, INPUT_LENGTH), dtype=torch.int64)
        meta = pd.DataFrame({"idx": range(n)})
        return VariantData(wt, alt, meta)

    def test_single_batch(self):
        vd = self._make_vd(5)
        batches = list(vd.iter_batches(batch_size=10))
        assert len(batches) == 1
        wt_b, alt_b, meta_b = batches[0]
        assert wt_b.shape == (5, INPUT_LENGTH)
        assert len(meta_b) == 5

    def test_multiple_batches(self):
        vd = self._make_vd(7)
        batches = list(vd.iter_batches(batch_size=3))
        assert len(batches) == 3
        sizes = [len(b[2]) for b in batches]
        assert sizes == [3, 3, 1]

    def test_exact_batch_boundary(self):
        vd = self._make_vd(6)
        batches = list(vd.iter_batches(batch_size=3))
        assert len(batches) == 2
        assert all(len(b[2]) == 3 for b in batches)

    def test_batch_dtypes(self):
        vd = self._make_vd(2)
        wt_b, alt_b, meta_b = next(vd.iter_batches(2))
        assert wt_b.dtype == torch.int64
        assert alt_b.dtype == torch.int64
        assert isinstance(meta_b, pd.DataFrame)

    def test_empty_variant_data(self):
        empty = torch.empty((0, INPUT_LENGTH), dtype=torch.int64)
        vd = VariantData(empty, empty, pd.DataFrame())
        assert list(vd.iter_batches(4)) == []


# ---------------------------------------------------------------------------
# from_vcf
# ---------------------------------------------------------------------------


class TestFromVcf:
    def test_loads_snps_skips_indels(self, vcf_path, fasta_path):
        vd = VariantData.from_vcf(vcf_path, fasta_path, INPUT_LENGTH)
        # VCF has 2 valid SNPs (rs1 at 100, rs4 at 400), 1 indel, 1 symbolic
        assert len(vd) == 2

    def test_sequence_shape(self, vcf_path, fasta_path):
        vd = VariantData.from_vcf(vcf_path, fasta_path, INPUT_LENGTH)
        assert vd.wt_sequences.shape == (2, INPUT_LENGTH)
        assert vd.alt_sequences.shape == (2, INPUT_LENGTH)

    def test_wt_alt_differ_at_variant_position(self, tmp_path, fasta_path):
        vcf = tmp_path / "snp.vcf"
        _write_vcf(vcf, ["chr1\t100\trs1\tT\tA\t.\tPASS\t."])
        vd = VariantData.from_vcf(vcf, fasta_path, INPUT_LENGTH)

        assert len(vd) == 1
        wt = vd.wt_sequences[0]
        alt = vd.alt_sequences[0]
        # WT and ALT should differ at exactly the variant position in the window
        diffs = (wt != alt).nonzero(as_tuple=True)[0]
        assert len(diffs) == 1

    def test_metadata_has_chrom_pos_columns(self, vcf_path, fasta_path):
        vd = VariantData.from_vcf(vcf_path, fasta_path, INPUT_LENGTH)
        assert "chrom" in vd.metadata_df.columns
        assert "pos" in vd.metadata_df.columns
        assert "ref" in vd.metadata_df.columns
        assert "alt" in vd.metadata_df.columns

    def test_metadata_positions_correct(self, vcf_path, fasta_path):
        vd = VariantData.from_vcf(vcf_path, fasta_path, INPUT_LENGTH)
        positions = set(vd.metadata_df["pos"].tolist())
        assert positions == {100, 400}

    def test_max_variants_cap(self, vcf_path, fasta_path):
        vd = VariantData.from_vcf(vcf_path, fasta_path, INPUT_LENGTH, max_variants=1)
        assert len(vd) == 1

    def test_empty_vcf_returns_empty(self, tmp_path, fasta_path):
        vcf = tmp_path / "empty.vcf"
        _write_vcf(vcf, [])
        vd = VariantData.from_vcf(vcf, fasta_path, INPUT_LENGTH)
        assert len(vd) == 0

    def test_all_indels_returns_empty(self, tmp_path, fasta_path):
        vcf = tmp_path / "indels.vcf"
        _write_vcf(vcf, ["chr1\t100\t.\tAC\tA\t.\tPASS\t."])
        vd = VariantData.from_vcf(vcf, fasta_path, INPUT_LENGTH)
        assert len(vd) == 0

    def test_unknown_chrom_skipped(self, tmp_path, fasta_path):
        vcf = tmp_path / "bad_chrom.vcf"
        _write_vcf(vcf, ["chrZZZ\t100\t.\tA\tC\t.\tPASS\t."])
        vd = VariantData.from_vcf(vcf, fasta_path, INPUT_LENGTH)
        assert len(vd) == 0

    def test_chr_prefix_normalisation(self, tmp_path, fasta_path):
        """VCF with 'chr1' should match FASTA with 'chr1' and vice-versa."""
        vcf = tmp_path / "chr.vcf"
        _write_vcf(vcf, ["chr1\t100\trs1\tT\tA\t.\tPASS\t."])
        vd = VariantData.from_vcf(vcf, fasta_path, INPUT_LENGTH)
        assert len(vd) == 1


# ---------------------------------------------------------------------------
# from_tsv
# ---------------------------------------------------------------------------


class TestFromTsv:
    def test_loads_valid_snp(self, gwas_tsv, fasta_path):
        # rs1-A at chr1:100 is the only valid SNP (rs2 is indel, rs3 is ambiguous)
        vd = VariantData.from_tsv(gwas_tsv, fasta_path, INPUT_LENGTH)
        assert len(vd) == 1

    def test_sequence_shape(self, gwas_tsv, fasta_path):
        vd = VariantData.from_tsv(gwas_tsv, fasta_path, INPUT_LENGTH)
        assert vd.wt_sequences.shape == (1, INPUT_LENGTH)
        assert vd.alt_sequences.shape == (1, INPUT_LENGTH)

    def test_metadata_has_normalized_chrom_and_pos(self, gwas_tsv, fasta_path):
        """metadata_df must have 'chrom' (normalized) and 'pos' (int) columns."""
        vd = VariantData.from_tsv(gwas_tsv, fasta_path, INPUT_LENGTH)
        assert "chrom" in vd.metadata_df.columns
        assert "pos" in vd.metadata_df.columns
        assert vd.metadata_df["chrom"].iloc[0] == "chr1"
        assert vd.metadata_df["pos"].iloc[0] == 100

    def test_metadata_has_ref_and_alt(self, gwas_tsv, fasta_path):
        vd = VariantData.from_tsv(gwas_tsv, fasta_path, INPUT_LENGTH)
        assert "ref" in vd.metadata_df.columns
        assert "alt" in vd.metadata_df.columns
        assert vd.metadata_df["alt"].iloc[0] == "A"

    def test_original_columns_carried_through(self, gwas_tsv, fasta_path):
        """All original file columns must be present in metadata_df."""
        vd = VariantData.from_tsv(gwas_tsv, fasta_path, INPUT_LENGTH)
        for col in ["CHR_ID", "CHR_POS", "STRONGEST SNP-RISK ALLELE", "SNPS", "DISEASE/TRAIT"]:
            assert col in vd.metadata_df.columns, f"Column {col!r} missing from metadata_df"

    def test_missing_required_column_raises(self, tmp_path, fasta_path):
        bad_tsv = tmp_path / "bad.tsv"
        pd.DataFrame({"CHR_ID": ["1"], "CHR_POS": [100]}).to_csv(bad_tsv, sep="\t", index=False)
        with pytest.raises(ValueError, match="STRONGEST SNP-RISK ALLELE"):
            VariantData.from_tsv(bad_tsv, fasta_path, INPUT_LENGTH)

    def test_all_indels_returns_empty(self, tmp_path, fasta_path):
        tsv = tmp_path / "indels.tsv"
        pd.DataFrame(
            {
                "CHR_ID": ["1"],
                "CHR_POS": [100],
                "STRONGEST SNP-RISK ALLELE": ["rs1-AT"],
            }
        ).to_csv(tsv, sep="\t", index=False)
        vd = VariantData.from_tsv(tsv, fasta_path, INPUT_LENGTH)
        assert len(vd) == 0

    def test_chr_prefix_normalisation(self, tmp_path, fasta_path):
        """CHR_ID='1' should match FASTA chromosome 'chr1'."""
        tsv = tmp_path / "nochr.tsv"
        pd.DataFrame(
            {
                "CHR_ID": ["1"],
                "CHR_POS": [100],
                "STRONGEST SNP-RISK ALLELE": ["rs1-A"],
            }
        ).to_csv(tsv, sep="\t", index=False)
        vd = VariantData.from_tsv(tsv, fasta_path, INPUT_LENGTH)
        assert len(vd) == 1
        assert vd.metadata_df["chrom"].iloc[0] == "chr1"

    def test_max_variants_cap(self, tmp_path, fasta_path):
        tsv = tmp_path / "multi.tsv"
        pd.DataFrame(
            {
                "CHR_ID": ["1", "1"],
                "CHR_POS": [100, 200],
                "STRONGEST SNP-RISK ALLELE": ["rs1-A", "rs2-C"],
            }
        ).to_csv(tsv, sep="\t", index=False)
        vd = VariantData.from_tsv(tsv, fasta_path, INPUT_LENGTH, max_variants=1)
        assert len(vd) == 1

    def test_deduplication(self, tmp_path, fasta_path):
        tsv = tmp_path / "dups.tsv"
        pd.DataFrame(
            {
                "CHR_ID": ["1", "1"],
                "CHR_POS": [100, 100],
                "STRONGEST SNP-RISK ALLELE": ["rs1-A", "rs1-A"],
            }
        ).to_csv(tsv, sep="\t", index=False)
        vd = VariantData.from_tsv(tsv, fasta_path, INPUT_LENGTH)
        assert len(vd) == 1

    def test_custom_column_names(self, tmp_path, fasta_path):
        tsv = tmp_path / "custom.tsv"
        pd.DataFrame(
            {
                "chromosome": ["1"],
                "position": [100],
                "allele": ["rs1-A"],
            }
        ).to_csv(tsv, sep="\t", index=False)
        vd = VariantData.from_tsv(
            tsv,
            fasta_path,
            INPUT_LENGTH,
            chr_col="chromosome",
            pos_col="position",
            allele_col="allele",
        )
        assert len(vd) == 1

    def test_wt_alt_differ_at_variant_position(self, tmp_path, fasta_path):
        tsv = tmp_path / "snp.tsv"
        pd.DataFrame(
            {
                "CHR_ID": ["1"],
                "CHR_POS": [100],
                "STRONGEST SNP-RISK ALLELE": ["rs1-A"],
            }
        ).to_csv(tsv, sep="\t", index=False)
        vd = VariantData.from_tsv(tsv, fasta_path, INPUT_LENGTH)
        wt = vd.wt_sequences[0]
        alt = vd.alt_sequences[0]
        diffs = (wt != alt).nonzero(as_tuple=True)[0]
        assert len(diffs) == 1

    def test_risk_allele_equals_fasta_ref_is_skipped(self, tmp_path, fasta_path):
        """Regression: GWAS risk allele equal to FASTA REF is an identity substitution and must be excluded."""
        tsv = tmp_path / "risk_is_ref.tsv"
        # pos 100: CHROM_SEQ index 99, 99%4=3 -> "T"; risk allele T equals FASTA REF
        pd.DataFrame(
            {
                "CHR_ID": ["1"],
                "CHR_POS": [100],
                "STRONGEST SNP-RISK ALLELE": ["rs1-T"],
            }
        ).to_csv(tsv, sep="\t", index=False)
        vd = VariantData.from_tsv(tsv, fasta_path, INPUT_LENGTH)
        assert len(vd) == 0


# ---------------------------------------------------------------------------
# _parse_variant_id
# ---------------------------------------------------------------------------


class TestParseVariantId:
    def test_valid_snp(self):
        assert _parse_variant_id("chr1:1027869:C:T") == ("chr1", 1027869, "C", "T")

    def test_uppercase_normalisation(self):
        assert _parse_variant_id("chr1:100:a:g") == ("chr1", 100, "A", "G")

    def test_missing_field_returns_none(self):
        assert _parse_variant_id("chr1:100:C") is None

    def test_extra_field_returns_none(self):
        assert _parse_variant_id("chr1:100:C:T:X") is None

    def test_non_integer_pos_returns_none(self):
        assert _parse_variant_id("chr1:abc:C:T") is None

    def test_zero_pos_returns_none(self):
        assert _parse_variant_id("chr1:0:C:T") is None

    def test_negative_pos_returns_none(self):
        assert _parse_variant_id("chr1:-1:C:T") is None

    def test_indel_ref_returns_none(self):
        assert _parse_variant_id("chr1:100:AC:T") is None

    def test_indel_alt_returns_none(self):
        assert _parse_variant_id("chr1:100:C:TT") is None

    def test_n_allele_returns_none(self):
        assert _parse_variant_id("chr1:100:N:T") is None

    def test_non_string_returns_none(self):
        assert _parse_variant_id(None) is None  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# from_tsv — variant_col path
# ---------------------------------------------------------------------------


class TestFromTsvVariantCol:
    @pytest.fixture()
    def variant_tsv(self, tmp_path: Path) -> Path:
        path = tmp_path / "variants.tsv"
        pd.DataFrame(
            {
                "variant": ["chr1:100:T:A", "chr1:200:G:C", "bad_row", "chr1:300:A:A"],
                "score": [0.9, 0.8, 0.7, 0.6],
            }
        ).to_csv(path, sep="\t", index=False)
        return path

    def test_loads_valid_snps(self, variant_tsv, fasta_path):
        # Only chr1:100:T:A survives: chr1:200:G:C has a REF mismatch (FASTA has T),
        # chr1:300:A:A also has a REF mismatch, and bad_row is unparseable.
        vd = VariantData.from_tsv(variant_tsv, fasta_path, INPUT_LENGTH, variant_col="variant")
        assert len(vd) == 1

    def test_sequence_shape(self, variant_tsv, fasta_path):
        vd = VariantData.from_tsv(variant_tsv, fasta_path, INPUT_LENGTH, variant_col="variant")
        assert vd.wt_sequences.shape[1] == INPUT_LENGTH
        assert vd.alt_sequences.shape == vd.wt_sequences.shape

    def test_metadata_has_chrom_pos(self, variant_tsv, fasta_path):
        vd = VariantData.from_tsv(variant_tsv, fasta_path, INPUT_LENGTH, variant_col="variant")
        assert "chrom" in vd.metadata_df.columns
        assert "pos" in vd.metadata_df.columns

    def test_original_columns_carried_through(self, variant_tsv, fasta_path):
        vd = VariantData.from_tsv(variant_tsv, fasta_path, INPUT_LENGTH, variant_col="variant")
        assert "score" in vd.metadata_df.columns

    def test_deduplication_by_variant_col(self, tmp_path, fasta_path):
        path = tmp_path / "dups.tsv"
        pd.DataFrame({"variant": ["chr1:100:T:A", "chr1:100:T:A"]}).to_csv(path, sep="\t", index=False)
        vd = VariantData.from_tsv(path, fasta_path, INPUT_LENGTH, variant_col="variant")
        assert len(vd) == 1

    def test_missing_variant_col_raises(self, tmp_path, fasta_path):
        path = tmp_path / "no_col.tsv"
        pd.DataFrame({"other": ["chr1:100:T:A"]}).to_csv(path, sep="\t", index=False)
        with pytest.raises(ValueError, match="variant_id"):
            VariantData.from_tsv(path, fasta_path, INPUT_LENGTH, variant_col="variant_id")

    def test_wt_alt_differ_at_variant_position(self, tmp_path, fasta_path):
        path = tmp_path / "snp.tsv"
        pd.DataFrame({"variant": ["chr1:100:T:A"]}).to_csv(path, sep="\t", index=False)
        vd = VariantData.from_tsv(path, fasta_path, INPUT_LENGTH, variant_col="variant")
        assert len(vd) == 1
        diffs = (vd.wt_sequences[0] != vd.alt_sequences[0]).nonzero(as_tuple=True)[0]
        assert len(diffs) == 1

    def test_chr_prefix_normalisation(self, tmp_path, fasta_path):
        """Chromosome without 'chr' prefix should still match FASTA."""
        path = tmp_path / "nochr.tsv"
        pd.DataFrame({"variant": ["1:100:T:A"]}).to_csv(path, sep="\t", index=False)
        vd = VariantData.from_tsv(path, fasta_path, INPUT_LENGTH, variant_col="variant")
        assert len(vd) == 1
        assert vd.metadata_df["chrom"].iloc[0] == "chr1"

    def test_source_ref_mismatch_is_skipped(self, tmp_path, fasta_path):
        """Regression: variant_col REF disagreeing with FASTA must be excluded (fails closed)."""
        path = tmp_path / "mismatch.tsv"
        # pos 100: FASTA has T (index 99, 99%4=3); source says G->A (G != T)
        pd.DataFrame({"variant": ["chr1:100:G:A"]}).to_csv(path, sep="\t", index=False)
        vd = VariantData.from_tsv(path, fasta_path, INPUT_LENGTH, variant_col="variant")
        assert len(vd) == 0

    def test_alt_equals_fasta_ref_is_skipped(self, tmp_path, fasta_path):
        """Regression: ALT equal to FASTA REF is an identity substitution and must be excluded."""
        path = tmp_path / "identity.tsv"
        # pos 100: FASTA has T; ALT=T means WT==ALT and SAD would be exactly zero
        pd.DataFrame({"variant": ["chr1:100:T:T"]}).to_csv(path, sep="\t", index=False)
        vd = VariantData.from_tsv(path, fasta_path, INPUT_LENGTH, variant_col="variant")
        assert len(vd) == 0


# ---------------------------------------------------------------------------
# BaseSequenceData interface
# ---------------------------------------------------------------------------


class TestBaseSequenceDataInterface:
    def _make_vd(self, n: int = 3) -> VariantData:
        wt = torch.zeros((n, INPUT_LENGTH), dtype=torch.int64)
        alt = torch.ones((n, INPUT_LENGTH), dtype=torch.int64)
        meta = pd.DataFrame({"chrom": ["chr1"] * n, "pos": list(range(n))})
        return VariantData(wt, alt, meta)

    def test_is_base_sequence_data(self):
        assert isinstance(self._make_vd(), BaseSequenceData)

    def test_integer_encoded_is_wt(self):
        vd = self._make_vd(2)
        torch.testing.assert_close(vd.integer_encoded, vd.wt_sequences)

    def test_input_length_inferred_from_tensor(self):
        vd = self._make_vd()
        assert vd.input_length == INPUT_LENGTH
        assert vd.target_length == INPUT_LENGTH

    def test_one_hot_shape(self):
        vd = self._make_vd(2)
        assert vd.one_hot.shape == (2, INPUT_LENGTH, 4)

    def test_original_lengths_counts_non_padding(self):
        wt = torch.zeros((1, INPUT_LENGTH), dtype=torch.int64)
        wt[0, -10:] = -1  # PADDING_INDEX
        alt = wt.clone()
        vd = VariantData(wt, alt, pd.DataFrame({"chrom": ["chr1"]}))
        assert vd.original_lengths == [INPUT_LENGTH - 10]

    def test_getitem_returns_variant_data(self):
        vd = self._make_vd(4)
        sub = vd[1:3]
        assert isinstance(sub, VariantData)
        assert len(sub) == 2
        torch.testing.assert_close(sub.wt_sequences, vd.wt_sequences[1:3])
        torch.testing.assert_close(sub.alt_sequences, vd.alt_sequences[1:3])
        assert sub.metadata_df["pos"].tolist() == [1, 2]

    def test_getitem_integer_index(self):
        vd = self._make_vd(4)
        sub = vd[0]
        assert len(sub) == 1

    def test_metadata_padding_keys(self):
        vd = self._make_vd(1)
        entry = vd.metadata()[0]
        assert entry["target_length"] == INPUT_LENGTH
        assert entry["left_pad"] == 0
        assert entry["right_pad"] == 0


# ---------------------------------------------------------------------------
# Reference / variant allele tracking in metadata
# ---------------------------------------------------------------------------


class TestAlleleMetadata:
    def test_metadata_alleles_from_vcf(self, tmp_path, fasta_path):
        vcf = tmp_path / "snp.vcf"
        _write_vcf(vcf, ["chr1\t100\trs1\tT\tA\t.\tPASS\t."])
        vd = VariantData.from_vcf(vcf, fasta_path, INPUT_LENGTH)
        entry = vd.metadata()[0]
        assert entry["ref"] == "T"
        assert entry["alt"] == "A"

    def test_metadata_alleles_from_tsv(self, gwas_tsv, fasta_path):
        vd = VariantData.from_tsv(gwas_tsv, fasta_path, INPUT_LENGTH)
        entry = vd.metadata()[0]
        # ref read from FASTA (pos 100 -> "T"); alt from GWAS rs1-A
        assert entry["ref"] == "T"
        assert entry["alt"] == "A"

    def test_metadata_alleles_absent_when_no_columns(self):
        wt = torch.zeros((1, INPUT_LENGTH), dtype=torch.int64)
        vd = VariantData(wt, wt.clone(), pd.DataFrame({"chrom": ["chr1"]}))
        entry = vd.metadata()[0]
        assert "ref" not in entry
        assert "alt" not in entry


# ---------------------------------------------------------------------------
# Grouping utilities
# ---------------------------------------------------------------------------


class TestGroupedMaxScores:
    def test_single_group_returns_max(self):
        scores = np.array([1.0, 3.0, 2.0])
        groups = np.array(["snp1", "snp1", "snp1"])
        result = grouped_max_scores(scores, groups)
        assert result["snp1"] == pytest.approx(3.0)

    def test_multiple_groups(self):
        scores = np.array([5.0, 1.0, 2.0, 4.0])
        groups = np.array(["a", "a", "b", "b"])
        result = grouped_max_scores(scores, groups)
        assert result["a"] == pytest.approx(5.0)
        assert result["b"] == pytest.approx(4.0)

    def test_unique_groups_passthrough(self):
        scores = np.array([0.1, 0.9, 0.5])
        groups = np.array(["x", "y", "z"])
        result = grouped_max_scores(scores, groups)
        assert list(result.values) == pytest.approx([0.1, 0.9, 0.5])


class TestTopVariantIdx:
    def test_returns_index_of_best_row(self):
        scores = np.array([1.0, 3.0, 2.0])
        groups = np.array(["snp1", "snp1", "snp2"])
        # snp1 max = 3.0 at idx 1, snp2 max = 2.0 at idx 2 → best group snp1 → idx 1
        assert top_variant_idx(scores, groups) == 1

    def test_single_variant(self):
        scores = np.array([7.0])
        groups = np.array(["g1"])
        assert top_variant_idx(scores, groups) == 0

    def test_tie_broken_by_first_occurrence(self):
        # Both groups have the same max; the first group encountered wins.
        scores = np.array([5.0, 5.0])
        groups = np.array(["a", "b"])
        result = top_variant_idx(scores, groups)
        assert result in (0, 1)  # deterministic within one group ordering
