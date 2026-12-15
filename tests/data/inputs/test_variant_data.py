"""VariantData built from paired DNA strings."""

import pandas as pd
import pytest
import torch

from regrex.data.inputs.variant_data import VariantData, variant_window
from regrex.utils.sequence_encoding import PADDING_INDEX, seq_to_indices


def test_from_sequences_right_pads_short_windows_and_records_geometry():
    variants = VariantData.from_sequences(["ACGT", "ACGTAC"], ["ACTT", "ACGTAG"], input_length=8)
    expected_wt = torch.tensor([[0, 1, 2, 3, -1, -1, -1, -1], [0, 1, 2, 3, 0, 1, -1, -1]], dtype=torch.int64)
    torch.testing.assert_close(variants.wt_sequences, expected_wt)
    assert variants.alt_sequences[0, 2].item() == 3
    assert variants.alt_sequences[1, 5].item() == 2
    assert torch.all(variants.alt_sequences[:, 6:] == PADDING_INDEX)
    assert variants.original_lengths == [4, 6]
    assert [row["right_pad"] for row in variants.metadata()] == [4, 2]


def test_from_sequences_defaults_input_length_to_longest_window_and_lowercase():
    variants = VariantData.from_sequences(["acgt"], ["acgg"])
    assert variants.input_length == 4
    torch.testing.assert_close(variants.alt_sequences, torch.tensor([[0, 1, 2, 2]], dtype=torch.int64))
    assert len(variants.metadata_df) == 1


@pytest.mark.parametrize(
    ("wt", "alt", "input_length", "match"),
    [
        (["ACGT"], ["ACGT", "ACGT"], None, "wt_sequences but"),
        (["ACGT"], ["ACG"], None, "wt length 4 != alt length 3"),
        (["ACGT"], ["ACGX"], None, "only A, C, G, T or N"),
        (["ACGTACGT"], ["ACGTACGA"], 4, "exceeds input_length"),
        ([], [], None, "input_length is required"),
    ],
)
def test_from_sequences_rejects_invalid_pairs(wt, alt, input_length, match):
    with pytest.raises(ValueError, match=match):
        VariantData.from_sequences(wt, alt, input_length=input_length)


@pytest.mark.parametrize(("wt", "alt"), [("ACGT", "ACGA"), (["ACGT"], "ACGA"), ("ACGT", ["ACGA"])])
def test_from_sequences_rejects_a_bare_string(wt, alt):
    with pytest.raises(TypeError, match=r"from_sequences\(\[wt\], \[alt\]\)"):
        VariantData.from_sequences(wt, alt)


@pytest.mark.parametrize(
    ("pos_1based", "chrom_length", "expected"),
    [
        (33, 64, (16, 48)),  # centred: the variant is input_length // 2 into the window
        (2, 64, (0, 32)),  # shifted to start at the chromosome start
        (63, 64, (32, 64)),  # shifted to end at the chromosome end
        (5, 20, (0, 20)),  # a chromosome shorter than the window
    ],
)
def test_variant_window_is_centred_and_stays_inside_the_chromosome(pos_1based, chrom_length, expected):
    assert variant_window(pos_1based, chrom_length, input_length=32) == expected


def test_variant_window_is_the_window_the_vcf_loader_builds(tmp_path):
    fasta = tmp_path / "toy.fa"
    sequence = "ACGGTCATTGCAACGTTAGCCGATATCGGATTACAGCTTGCAAGGCTTAACCGGTTAATCGGCA"
    fasta.write_text(f">chrToy\n{sequence}\n")
    vcf = tmp_path / "toy.vcf"
    rows = "".join(
        f"chrToy\t{pos}\tv{pos}\t{sequence[pos - 1]}\t{'A' if sequence[pos - 1] != 'A' else 'C'}\t.\tPASS\t.\n"
        for pos in (2, 33, 63)
    )
    vcf.write_text(
        "##fileformat=VCFv4.2\n##contig=<ID=chrToy,length=64>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n" + rows
    )

    variants = VariantData.from_vcf(vcf, fasta, input_length=32)

    for row, pos in enumerate((2, 33, 63)):
        start, end = variant_window(pos, len(sequence), 32)
        assert variants.wt_sequences[row].tolist() == seq_to_indices(sequence[start:end]).tolist()


def test_from_tsv_counts_skipped_rows_by_reason(tmp_path):
    fasta = tmp_path / "toy.fa"
    fasta.write_text(">chrToy\n" + "ACGT" * 16 + "\n")
    table = tmp_path / "gwas.tsv"
    rows = [
        ("chrToy", "32", "rs1-A"),  # kept
        ("chrToy", "32", "rs1-A"),  # repeats the row above
        ("chrOther", "10", "rs2-A"),  # chromosome absent from the FASTA
        ("chrToy", "not_a_number", "rs3-A"),  # no usable position
        ("chrToy", "20", "rs4-?"),  # no usable allele
    ]
    table.write_text("CHR_ID\tCHR_POS\tSTRONGEST SNP-RISK ALLELE\n" + "".join("\t".join(row) + "\n" for row in rows))

    variants = VariantData.from_tsv(table, fasta, input_length=8)

    assert len(variants) == 1
    assert variants.skipped == {"duplicate": 1, "unknown_chromosome": 1, "unparsed": 1, "not_a_snp": 1}


def test_variant_data_built_in_memory_has_nothing_skipped():
    assert VariantData.from_sequences(["ACGT"], ["ACGA"]).skipped == {}


def test_variant_id_indel_is_counted_as_not_a_snp(tmp_path):
    fasta = tmp_path / "toy.fa"
    fasta.write_text(">chrToy\n" + "ACGT" * 16 + "\n")
    table = tmp_path / "variants.tsv"
    table.write_text("variant\nchrToy:20:T:A\nchrToy:20:T:AT\ninvalid\n")

    variants = VariantData.from_tsv(table, fasta, input_length=8, variant_col="variant")

    assert len(variants) == 1
    assert variants.skipped == {"not_a_snp": 1, "unparsed": 1}


def test_variant_offsets_come_from_the_loader_and_follow_a_selection(tmp_path):
    fasta = tmp_path / "toy.fa"
    fasta.write_text(">chrToy\n" + "ACGT" * 16 + "\n")
    vcf = tmp_path / "toy.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chrToy,length=64>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chrToy\t2\tstart\tC\tA\t.\tPASS\t.\n"  # the window is shifted to start at the chromosome start
        "chrToy\t32\tmiddle\tT\tA\t.\tPASS\t.\n"
        "chrToy\t63\tend\tG\tA\t.\tPASS\t.\n"  # the window is shifted to end at the chromosome end
    )
    variants = VariantData.from_vcf(vcf, fasta, input_length=32)

    offsets = variants.variant_offsets()
    assert offsets.tolist() == [1, 16, 30]
    for row, offset in enumerate(offsets):
        assert variants.wt_sequences[row, offset] != variants.alt_sequences[row, offset]
    assert variants[[2, 0]].variant_offsets().tolist() == [30, 1]


def test_variant_offsets_of_paired_windows_are_where_the_alleles_differ():
    variants = VariantData.from_sequences(["ACGTACGT", "ACGTACGT"], ["ACGAACGT", "ACCCCCGT"])
    assert variants.variant_offsets().tolist() == [3, 3]  # one base at 3; a block spanning 2..5

    with pytest.raises(ValueError, match="one index in \\[0, 8\\) per variant"):
        VariantData(variants.wt_sequences, variants.alt_sequences, pd.DataFrame(index=range(2)), variant_offsets=[3, 8])
