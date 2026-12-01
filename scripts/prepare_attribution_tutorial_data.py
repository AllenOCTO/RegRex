"""Prepare the input bundle of the Enformer attribution tutorials and the Python quick start.

The tutorials read the bundle from ``s3://regrex-data/tutorial/attribution/<version>/``
(public, also served at https://regrex-data.s3.amazonaws.com/tutorial/attribution/<version>/)
and pin each file's SHA-256. This script builds version 2 from pinned public sources, checks
every input, and writes the files with a README and SHA-256 sums:

    uv run python scripts/prepare_attribution_tutorial_data.py data/attribution
    aws s3 sync data/attribution s3://regrex-data/tutorial/attribution/v2/

A published version never changes. A rebuild with different contents goes to the next
version prefix, and the tutorials' base URL and checksums move with it. Version 2 adds the
ACTB row to version 1's HBE1, ALB and LDLR rows; version 1 stays published for released
docs that pin it.
"""

import argparse
import gzip
import hashlib
import io
import json
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from memelite.io import read_meme

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

INPUT_LENGTH = 196_608  # Enformer input
TSS_CHECK_LENGTH = 40  # 5' bases of each transcript checked against the genome

UCSC_SEQUENCE_URL = "https://api.genome.ucsc.edu/getData/sequence?genome=hg38;chrom={chrom};start={start};end={end}"
NCBI_FASTA_URL = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id={accession}&rettype=fasta&retmode=text"
)
JASPAR_URL = "https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt"
JASPAR_SHA256 = "dd494278d356a4e170908c74d6d8eb746a2c7504d6210cd51017141f21a65b18"
# Kircher et al. 2019 variant table, the one their portal serves, at release v0.1.18.
MPRA_URL = (
    "https://raw.githubusercontent.com/kircherlab/MPRA_SaturationMutagenesis/"
    "beb4e110664699b95713825d29e4ed2d6fa18069/data/elements.tsv.gz"
)
MPRA_SHA256 = "fec2eed91fe27af3aae07ebce2eca65e9bad4bb6abba5d8c27f478887dd7b134"
# Basenji2/Enformer human train/valid/test regions.
SPLIT_URL = "https://storage.googleapis.com/basenji_barnyard2/sequences_human.bed"
SPLIT_SHA256 = "42a81b3240ad9e7868053101f166b71f1da8db6c757abb8bb407b9d7cb2024c2"

FACTOR_SETS = {
    "erythroid": ["MA0035.5 GATA1", "MA0493.3 KLF1", "MA0060.4 NFYA"],
    "liver": ["MA0046.3 HNF1A", "MA0047.4 FOXA2", "MA0466.4 CEBPB", "MA0114.5 HNF4A"],
}


@dataclass(frozen=True)
class Locus:
    """A promoter: its Enformer input window (0-based start), 0-based TSS and checksums."""

    name: str
    chrom: str
    window_start: int
    tss: int
    strand: int  # +1 or -1
    transcript: str
    cell_type: str
    sequence_sha256: str
    transcript_sha256: str


LOCI = [
    Locus(
        "HBE1",
        "chr11",
        5_269_944 - INPUT_LENGTH // 2,
        5_269_944,
        -1,
        "NM_005330.4",
        "K562",
        "d60c921fb6488e65ea574f8a7274c45e5dd04c345f277c39f8484dc7117606a6",
        "8eaadeef062f4fb6442f64ed66ce310842034ba25decc74916e155d5aa7636b2",
    ),
    Locus(
        "ALB",
        "chr4",
        73_404_286 - INPUT_LENGTH // 2,
        73_404_286,
        1,
        "NM_000477.7",
        "HepG2",
        "706e45458a04211361fd6e1f668bdd86d35447d7ff28a8d67e5e9b6e672da5e4",
        "7f056d548bc32f8ab89a70aa6e4a032fe96a0cbf62ec23016c39dec6c9d50491",
    ),
    # A housekeeping promoter active in both cell types, for the quick start's second figure.
    Locus(
        "ACTB",
        "chr7",
        5_530_600 - INPUT_LENGTH // 2,
        5_530_600,
        -1,
        "NM_001101.5",
        "K562,HepG2",
        "fee7679f0c4eaae4b23ade11bb2636ca35fcbf507bae327f16c9832271708e02",
        "f0b97a3e13dbfab10737c0d8ff56874ff0a3e2d8a48c1f985449701a4fbf9f4e",
    ),
    # The Karollus et al. 2023 window: the TSS is 64 bp right of the input centre, in bin 448.
    Locus(
        "LDLR",
        "chr19",
        10_991_094,
        11_089_462,
        1,
        "NM_000527.5",
        "HepG2",
        "2736cd85407eda45a336df80248565689f80c8a4a82a114f7ce8a7226d328792",
        "8ac6e8ab5951d0c0809d6cf1bd5b0db460f41c7ed5f93dc5e2a0e8ed7354f8cf",
    ),
]


def fail(message: str) -> None:
    logger.error(message)
    raise ValueError(message)


def fetch(url: str, sha256: str, extract=None) -> bytes:
    """Return the payload at *url*, optionally extracted, after checking its SHA-256."""
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 (fixed HTTPS URLs)
        payload = response.read()
    if extract is not None:
        payload = extract(payload)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != sha256:
        fail(f"{url} has SHA-256 {digest}, expected {sha256}; the source changed.")
    return payload


def reverse_complement(dna: str) -> str:
    return dna[::-1].translate(str.maketrans("ACGT", "TGCA"))


def prepare_loci(split: pd.DataFrame) -> pd.DataFrame:
    """Fetch each window, check the transcript starts at the TSS, and record the Enformer split."""
    rows = []
    for locus in LOCI:
        end = locus.window_start + INPUT_LENGTH
        url = UCSC_SEQUENCE_URL.format(chrom=locus.chrom, start=locus.window_start, end=end)
        sequence = fetch(url, locus.sequence_sha256, lambda p: json.loads(p)["dna"].upper().encode()).decode()
        transcript = fetch(
            NCBI_FASTA_URL.format(accession=locus.transcript),
            locus.transcript_sha256,
            lambda p: b"".join(p.split(b"\n")[1:]).upper(),
        ).decode()
        tss = locus.tss - locus.window_start
        if locus.strand == 1:
            genomic_start = sequence[tss : tss + TSS_CHECK_LENGTH]
        else:
            genomic_start = reverse_complement(sequence[tss - TSS_CHECK_LENGTH + 1 : tss + 1])
        if genomic_start != transcript[:TSS_CHECK_LENGTH]:
            fail(f"{locus.name}: the first {TSS_CHECK_LENGTH} bases of {locus.transcript} do not start at the TSS.")
        on_chrom = split[split["chrom"] == locus.chrom]
        overlapping = on_chrom[(on_chrom["start"] < end) & (on_chrom["end"] > locus.window_start)]
        rows.append(
            {
                "name": locus.name,
                "chrom": locus.chrom,
                "window_start": locus.window_start,
                "tss": locus.tss,
                "strand": "+" if locus.strand == 1 else "-",
                "transcript": locus.transcript,
                "cell_type": locus.cell_type,
                "enformer_split": ",".join(sorted(set(overlapping["split"]))),
                "sequence": sequence,
            }
        )
        logger.info(f"{locus.name}: {locus.transcript} starts at the TSS; Enformer split {rows[-1]['enformer_split']}")
    return pd.DataFrame(rows)


def prepare_motifs() -> pd.DataFrame:
    """Return the factor-set JASPAR matrices in long form, one row per motif position."""
    payload = fetch(JASPAR_URL, JASPAR_SHA256)
    with tempfile.NamedTemporaryFile(suffix=".meme") as handle:
        handle.write(payload)
        handle.flush()
        jaspar = read_meme(handle.name)
    frames = []
    for factor_set, motifs in FACTOR_SETS.items():
        for motif in motifs:
            pwm = jaspar[motif]  # (4, motif length)
            frame = pd.DataFrame(pwm.T, columns=list("ACGT"))
            frames.append(frame.assign(motif=motif, factor_set=factor_set, position=range(len(frame))))
    return pd.concat(frames, ignore_index=True)[["motif", "factor_set", "position", *"ACGT"]]


def prepare_mpra(ldlr: pd.Series) -> pd.DataFrame:
    """Return both LDLR libraries' substitutions on GRCh38, checked against the genome."""
    table = pd.read_csv(io.BytesIO(gzip.decompress(fetch(MPRA_URL, MPRA_SHA256))), sep="\t", dtype={"Chrom": str})
    kept = table[
        table["Element"].isin(["LDLR", "LDLR.2"]) & (table["Release"] == "GRCh38") & table["Alt"].isin(list("ACGT"))
    ]
    mpra = pd.DataFrame(
        {
            "library": kept["Element"],
            "position": kept["Pos"].astype(int),
            "input_position": kept["Pos"].astype(int) - 1 - ldlr["window_start"],
            "ref": kept["Ref"],
            "alt": kept["Alt"],
            "tags": kept["Barcodes"].astype(int),
            "log2_effect": kept["Coefficient"],
            "p_value": kept["pValue"],
        }
    ).reset_index(drop=True)
    genome = [ldlr["sequence"][i] for i in mpra["input_position"]]
    if not (mpra["ref"] == genome).all():
        fail("MPRA reference alleles differ from GRCh38; check the coordinate convention.")
    logger.info(f"MPRA: {len(mpra)} substitutions in libraries {sorted(set(mpra['library']))}, all refs match GRCh38")
    return mpra


README = """# Enformer attribution tutorial inputs

Inputs of the RegRex tutorials *Python quick start: from DNA to a plot*
(`tutorials/start_here/api_quick_start.py`), *Enformer attribution at a promoter, by cell type*
(`tutorials/interpretation/gradient_attribution.py`) and *Enformer attribution against experiment:
LDLR saturation mutagenesis* (`tutorials/interpretation/attribution_validation_ldlr.py`). This is
version 2, at `https://regrex-data.s3.amazonaws.com/tutorial/attribution/v2/`; no
credentials are needed. It adds the ACTB row to version 1, whose other rows and files are
unchanged and which stays published at `.../attribution/v1/`. The tutorials download these
files, check them against the SHA-256 pinned in their source and cache them. A published
version never changes; a rebuild with different contents is published as the next version.

The bundle was built by `scripts/prepare_attribution_tutorial_data.py` in the RegRex
repository, which downloads every source below, checks its SHA-256 and the checks
listed, and writes these files. Rerun it to reproduce or update the bundle.

## Files

| File | Contents |
|---|---|
| `loci.tsv` | One row per promoter: `name`, `chrom`, `window_start` (0-based start of the 196,608 bp Enformer input), `tss` (0-based), `strand`, RefSeq `transcript`, the `cell_type` where the gene is active (comma-separated when it is active in both), `enformer_split` (the Enformer train/valid/test regions the window overlaps) and the upper-case hg38 `sequence` of the window |
| `motifs.tsv` | JASPAR 2024 position frequency matrices of the two factor sets, one row per motif position: `motif`, `factor_set` (`erythroid` or `liver`), `position` and the `A`, `C`, `G`, `T` frequencies |
| `ldlr_mpra.tsv` | Kircher et al. 2019 single-nucleotide substitutions of the LDLR promoter, both libraries (`LDLR`, `LDLR.2`): `library`, `position` (1-based, GRCh38), `input_position` (0-based, in the LDLR window of `loci.tsv`), `ref`, `alt`, `tags` (barcodes), `log2_effect` (log2 expression of alt relative to ref) and `p_value` |
| `SHA256SUMS` | SHA-256 of each file above |

## Sources

| Data | Source | Version |
|---|---|---|
| Sequences | UCSC REST API, `hg38` (GRCh38) | SHA-256 of each window, in the script |
| Transcripts (TSS check only) | NCBI RefSeq {transcripts} | versioned accessions |
| Motifs | JASPAR 2024 CORE vertebrates non-redundant, MEME format | file SHA-256 `{jaspar}` |
| MPRA | `kircherlab/MPRA_SaturationMutagenesis` `data/elements.tsv.gz`, the table of the satMutMPRA portal | release v0.1.18, commit `beb4e110`, SHA-256 `{mpra}` |
| Enformer split | Basenji2/Enformer `sequences_human.bed` | SHA-256 `{split}` |

## Checks

- Each RefSeq transcript's first {tss_check} bases equal the genome at the TSS, read in the gene's direction.
- Every MPRA reference allele equals the GRCh38 base at its position (only GRCh38 rows and
  A/C/G/T alternatives are kept; deletions are dropped).
- {split_note}

## Licences and citation

- JASPAR: CC BY 4.0; cite Rauluseviciute et al. 2024, *Nucleic Acids Res.* 52:D174-D182.
- MPRA: from a GPL-3.0 repository; the data portal asks users to cite Kircher et al. 2019,
  *Nat. Commun.* 10:3583, https://doi.org/10.1038/s41467-019-11526-w.
- Sequences: UCSC Genome Browser `hg38` (GRCh38, Genome Reference Consortium).
- Enformer split: from the Basenji repository (Apache 2.0); Avsec et al. 2021, *Nat. Methods* 18:1196-1203.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output_dir", type=Path)
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    split = pd.read_csv(io.BytesIO(fetch(SPLIT_URL, SPLIT_SHA256)), sep="\t", names=["chrom", "start", "end", "split"])
    loci = prepare_loci(split)
    files = {
        "loci.tsv": loci,
        "motifs.tsv": prepare_motifs(),
        "ldlr_mpra.tsv": prepare_mpra(loci.set_index("name").loc["LDLR"]),
    }
    for name, frame in files.items():
        frame.to_csv(output_dir / name, sep="\t", index=False)
    sums = "".join(f"{hashlib.sha256((output_dir / n).read_bytes()).hexdigest()}  {n}\n" for n in files)
    (output_dir / "SHA256SUMS").write_text(sums)

    splits = ", ".join(f"{row.name}: {row.enformer_split}" for row in loci.itertuples())
    readme = README.format(
        transcripts=", ".join(f"`{locus.transcript}`" for locus in LOCI),
        jaspar=JASPAR_SHA256,
        mpra=MPRA_SHA256,
        split=SPLIT_SHA256,
        tss_check=TSS_CHECK_LENGTH,
        split_note=f"`enformer_split` lists the split of every Enformer region overlapping each window ({splits}).",
    )
    (output_dir / "README.md").write_text(readme)
    logger.info(f"Wrote {', '.join([*files, 'SHA256SUMS', 'README.md'])} to {output_dir}")


if __name__ == "__main__":
    main()
