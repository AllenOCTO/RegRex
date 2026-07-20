"""Regression tests for load_genes_from_gtf, load_enhancers_from_tsv, load_ccres_from_bed.

These verify correct behaviour after the pyranges1 refactor.  The public API and
output shapes are identical to the original hand-parsed implementations.
"""

import gzip
import textwrap

import numpy as np
import pytest

from regrex.interpretation.genomic.annotations import (
    load_enhancers_from_tsv,
    load_genes_from_gtf,
)
from regrex.interpretation.genomic.visualization import load_ccres_from_bed, rescale_variant_effect_axes

# ---------------------------------------------------------------------------
# Shared test data
# ---------------------------------------------------------------------------

# GTF is 1-based inclusive.
# pyranges converts: Start_pr = Start_gtf - 1, End_pr = End_gtf (0-based, half-open).
# GENE1 at GTF 1001-3000  →  pr [1000, 3000)   on chr1+
# GENE2 at GTF 8001-9000  →  pr [8000, 9000)   on chr1-
# GENE3 at GTF 1001-2000  →  pr [1000, 2000)   on chr2+
# GENE1 exons (GTF):
#   1001-1500 → [1000, 1500)  |  1301-2000 → [1300, 2000)  →  merged: [1000, 2000)
#   2501-3000 → [2500, 3000)  →  no overlap with above      →  kept separate
_GTF = textwrap.dedent("""\
    ##format: gtf
    chr1\thavana\tgene\t1001\t3000\t.\t+\t.\tgene_id "ENSG001"; gene_name "GENE1"; gene_biotype "protein_coding";
    chr1\thavana\ttranscript\t1001\t3000\t.\t+\t.\tgene_id "ENSG001"; transcript_id "ENST001"; gene_name "GENE1";
    chr1\thavana\texon\t1001\t1500\t.\t+\t.\tgene_id "ENSG001"; transcript_id "ENST001"; gene_name "GENE1";
    chr1\thavana\texon\t1301\t2000\t.\t+\t.\tgene_id "ENSG001"; transcript_id "ENST001A"; gene_name "GENE1";
    chr1\thavana\texon\t2501\t3000\t.\t+\t.\tgene_id "ENSG001"; transcript_id "ENST001"; gene_name "GENE1";
    chr1\thavana\tgene\t8001\t9000\t.\t-\t.\tgene_id "ENSG002"; gene_name "GENE2"; gene_biotype "protein_coding";
    chr1\thavana\texon\t8001\t9000\t.\t-\t.\tgene_id "ENSG002"; transcript_id "ENST002"; gene_name "GENE2";
    chr2\thavana\tgene\t1001\t2000\t.\t+\t.\tgene_id "ENSG003"; gene_name "GENE3"; gene_biotype "protein_coding";
""")

_TSV = textwrap.dedent("""\
    seqnames_oe\tstart_oe\tend_oe\tGene\tcelltypes
    chr1\t1000\t2000\tGENE1\tCD8,NK
    chr1\t5000\t6000\tGENE2\tCD4
    chr2\t1000\t2000\tGENE3\tB
""")

_BED = textwrap.dedent("""\
    # ENCODE cCREs
    chr1\t1000\t2000\tENC001\t0\tPLS,CTCF-bound
    chr1\t5000\t6000\tENC002\t0\tdELS
    chr1\t7000\t8000\tENC003\t0\tCTCF-only
    chr2\t1000\t2000\tENC004\t0\tpELS
""")


@pytest.fixture()
def gtf_file(tmp_path):
    p = tmp_path / "test.gtf"
    p.write_text(_GTF)
    return str(p)


@pytest.fixture()
def gtf_gz_file(tmp_path):
    p = tmp_path / "test.gtf.gz"
    p.write_bytes(gzip.compress(_GTF.encode()))
    return str(p)


@pytest.fixture()
def tsv_file(tmp_path):
    p = tmp_path / "enhancers.tsv"
    p.write_text(_TSV)
    return str(p)


@pytest.fixture()
def bed_file(tmp_path):
    p = tmp_path / "ccres.bed"
    p.write_text(_BED)
    return str(p)


# ---------------------------------------------------------------------------
# load_genes_from_gtf
# ---------------------------------------------------------------------------


class TestLoadGenesFromGtf:
    def test_returns_genes_overlapping_region(self, gtf_file):
        genes = load_genes_from_gtf(gtf_file, "chr1", 0, 5000)
        assert {g["gene_name"] for g in genes} == {"GENE1"}

    def test_excludes_genes_outside_region(self, gtf_file):
        genes = load_genes_from_gtf(gtf_file, "chr1", 0, 5000)
        assert "GENE2" not in {g["gene_name"] for g in genes}

    def test_excludes_wrong_chromosome(self, gtf_file):
        genes = load_genes_from_gtf(gtf_file, "chr2", 0, 5000)
        assert {g["gene_name"] for g in genes} == {"GENE3"}

    def test_gene_boundaries(self, gtf_file):
        # GTF 1001-3000 (1-based) → pyranges 1000-3000 (0-based half-open)
        genes = load_genes_from_gtf(gtf_file, "chr1", 0, 5000)
        gene1 = next(g for g in genes if g["gene_name"] == "GENE1")
        assert gene1["start"] == 1000
        assert gene1["end"] == 3000

    def test_strand_preserved(self, gtf_file):
        genes = load_genes_from_gtf(gtf_file, "chr1", 0, 5000)
        gene1 = next(g for g in genes if g["gene_name"] == "GENE1")
        assert gene1["strand"] == "+"

    def test_overlapping_exons_merged(self, gtf_file):
        # Exons [1000,1500) and [1300,2000) overlap → merged to [1000,2000).
        # Exon [2500,3000) is non-overlapping → kept separate.
        genes = load_genes_from_gtf(gtf_file, "chr1", 0, 5000)
        gene1 = next(g for g in genes if g["gene_name"] == "GENE1")
        assert gene1["exons"] == [(1000, 2000), (2500, 3000)]

    def test_empty_result_for_no_overlap(self, gtf_file):
        assert load_genes_from_gtf(gtf_file, "chr1", 100_000, 200_000) == []

    def test_gzipped_file(self, gtf_gz_file):
        genes = load_genes_from_gtf(gtf_gz_file, "chr1", 0, 5000)
        assert len(genes) == 1
        assert genes[0]["gene_name"] == "GENE1"

    def test_returns_list_of_dicts(self, gtf_file):
        genes = load_genes_from_gtf(gtf_file, "chr1", 0, 5000)
        assert isinstance(genes, list)
        assert all(isinstance(g, dict) for g in genes)
        assert all({"gene_name", "start", "end", "strand", "exons"} <= g.keys() for g in genes)


# ---------------------------------------------------------------------------
# load_enhancers_from_tsv
# ---------------------------------------------------------------------------


class TestLoadEnhancersFromTsv:
    def test_returns_enhancers_overlapping_region(self, tsv_file):
        enhancers = load_enhancers_from_tsv(tsv_file, "chr1", 0, 3000)
        assert len(enhancers) == 1
        assert enhancers[0]["gene"] == "GENE1"

    def test_excludes_wrong_chromosome(self, tsv_file):
        enhancers = load_enhancers_from_tsv(tsv_file, "chr2", 0, 5000)
        assert len(enhancers) == 1
        assert enhancers[0]["gene"] == "GENE3"

    def test_no_cell_type_filter_returns_all_on_chrom(self, tsv_file):
        enhancers = load_enhancers_from_tsv(tsv_file, "chr1", 0, 10000)
        assert len(enhancers) == 2

    def test_cell_type_filter_cd8_matches(self, tsv_file):
        enhancers = load_enhancers_from_tsv(tsv_file, "chr1", 0, 10000, cell_type="CD8 T cell")
        assert {e["gene"] for e in enhancers} == {"GENE1"}

    def test_cell_type_filter_excludes_non_matching(self, tsv_file):
        enhancers = load_enhancers_from_tsv(tsv_file, "chr1", 0, 10000, cell_type="B cell")
        assert enhancers == []

    def test_enhancer_fields(self, tsv_file):
        enhancers = load_enhancers_from_tsv(tsv_file, "chr1", 0, 3000)
        e = enhancers[0]
        assert e["start"] == 1000
        assert e["end"] == 2000
        assert "CD8" in e["celltypes"]

    def test_empty_result_for_no_overlap(self, tsv_file):
        assert load_enhancers_from_tsv(tsv_file, "chr1", 100_000, 200_000) == []

    def test_rows_with_na_coordinates_are_skipped(self, tmp_path):
        content = "seqnames_oe\tstart_oe\tend_oe\tGene\tcelltypes\nchr1\t1000\t2000\tG1\tCD8\nchr1\tNA\tNA\tG2\tCD4\n"
        p = tmp_path / "enhancers_na.tsv"
        p.write_text(content)
        # Should not raise; NA row is silently skipped
        enhancers = load_enhancers_from_tsv(str(p), "chr1", 0, 3000)
        assert len(enhancers) == 1
        assert enhancers[0]["gene"] == "G1"


# ---------------------------------------------------------------------------
# load_ccres_from_bed
# ---------------------------------------------------------------------------


class TestLoadCcresFromBed:
    def test_returns_ccres_overlapping_region(self, bed_file):
        ccres = load_ccres_from_bed(bed_file, "chr1", 0, 3000)
        assert len(ccres) == 1
        assert ccres[0]["id"] == "ENC001"

    def test_excludes_wrong_chromosome(self, bed_file):
        ccres = load_ccres_from_bed(bed_file, "chr2", 0, 5000)
        assert len(ccres) == 1
        assert ccres[0]["id"] == "ENC004"

    def test_primary_type_skips_ctcf_bound(self, bed_file):
        # ENC001: PLS,CTCF-bound → primary should be PLS (first non-CTCF-bound)
        ccres = load_ccres_from_bed(bed_file, "chr1", 0, 3000)
        assert ccres[0]["primary_type"] == "PLS"
        assert "CTCF-bound" in ccres[0]["types"]

    def test_primary_type_ctcf_only(self, bed_file):
        # ENC003: CTCF-only → primary is CTCF-only (it's not "CTCF-bound")
        ccres = load_ccres_from_bed(bed_file, "chr1", 6000, 9000)
        assert len(ccres) == 1
        assert ccres[0]["primary_type"] == "CTCF-only"

    def test_ccre_coordinate_fields(self, bed_file):
        ccres = load_ccres_from_bed(bed_file, "chr1", 4000, 7000)
        e = ccres[0]
        assert e["start"] == 5000
        assert e["end"] == 6000
        assert e["primary_type"] == "dELS"

    def test_empty_result_for_no_overlap(self, bed_file):
        assert load_ccres_from_bed(bed_file, "chr1", 100_000, 200_000) == []

    def test_comment_lines_ignored(self, tmp_path):
        bed = "# header line\nchr1\t1000\t2000\tENC001\t0\tPLS\n"
        p = tmp_path / "ccres.bed"
        p.write_text(bed)
        ccres = load_ccres_from_bed(str(p), "chr1", 0, 3000)
        assert len(ccres) == 1

    def test_returns_list_of_dicts(self, bed_file):
        ccres = load_ccres_from_bed(bed_file, "chr1", 0, 10000)
        assert isinstance(ccres, list)
        assert all({"start", "end", "id", "types", "primary_type"} <= c.keys() for c in ccres)


# ---------------------------------------------------------------------------
# rescale_variant_effect_axes
# ---------------------------------------------------------------------------


def _make_fig_with_axes(n: int):
    """Return a mock Figure with n mock Axes."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(n, 1, figsize=(4, n * 2))
    if n == 1:
        axes = [axes]
    plt.close(fig)
    return fig, list(axes)


class TestRescaleVariantEffectAxes:
    def test_sets_ylims_on_three_axes(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1)
        plt.close(fig)

        wt = np.array([0.0, 2.0, 1.0, 0.5])
        alt = np.array([0.0, 2.5, 1.0, 0.5])
        rescale_variant_effect_axes(
            fig,
            wt,
            alt,
            window_start=0,
            window_end=4,
            plot_start=0,
            plot_end=4,
            bin_size=1,
        )
        ylo, yhi = axes[0].get_ylim()
        assert ylo == pytest.approx(0.0)
        assert yhi > 0.0

        dlo, dhi = axes[2].get_ylim()
        assert dlo < 0.0
        assert dhi > 0.0

    def test_fewer_than_three_axes_is_no_op(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 1)
        plt.close(fig)
        wt = np.ones(4)
        alt = np.ones(4)
        # Must not raise
        rescale_variant_effect_axes(fig, wt, alt, window_start=0, window_end=4, plot_start=0, plot_end=4, bin_size=1)
