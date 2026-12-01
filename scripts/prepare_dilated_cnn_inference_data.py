"""Prepare the input bundle of the Dilated CNN inference tutorial.

The tutorial reads one table from ``s3://regrex-data/tutorial/basal-ganglia/<version>/``
(public, also served at https://regrex-data.s3.amazonaws.com/tutorial/basal-ganglia/<version>/)
and pins its SHA-256. The table holds held-out (test-split) regions of the human basal ganglia
accessibility atlas with their hg38 sequence and measured accessibility per cell type, so the
tutorial needs neither the atlas nor a genome FASTA:

    uv run python scripts/prepare_dilated_cnn_inference_data.py \\
        --atlas human_basalganglia_hmba_pre-print_crested.h5ad --genome hg38.fa data/basal-ganglia
    aws s3 sync data/basal-ganglia s3://regrex-data/tutorial/basal-ganglia/v1/

A published version never changes. A rebuild with different contents goes to the next version
prefix, and the tutorial's URL and checksum move with it.
"""

import argparse
import hashlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pyfaidx

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

ATLAS_SHA256 = "091dfa33b453ce44a96ff2580f4ba51aed4bc40894e8eb4af31b6cd3d54389f9"
TABLE_NAME = "bg_human_test_regions.tsv.gz"
SPLIT = "test"
NUM_REGIONS = 1000
SEED = 0
REGION_LENGTH = 2114  # BG-human-dilatedCNN input length
VALUE_DIGITS = 6  # significant digits written for measured values


def fail(message: str) -> None:
    logger.error(message)
    raise SystemExit(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_regions(
    atlas: ad.AnnData, genome: pyfaidx.Fasta, num_regions: int = NUM_REGIONS, seed: int = SEED
) -> pd.DataFrame:
    """Sample test-split regions, attach their sequence and measured accessibility per cell type."""
    var = atlas.var
    test = np.flatnonzero(var["split"].to_numpy() == SPLIT)
    rng = np.random.default_rng(seed)
    picked = np.sort(rng.choice(test, size=num_regions, replace=False))  # genome order within the atlas
    regions = var.iloc[picked][["chr", "start", "end"]].astype({"chr": str, "start": int, "end": int})
    regions = regions.rename(columns={"chr": "chrom"})
    regions.index = regions.index.astype(str).rename("region")
    if not (regions["end"] - regions["start"]).eq(REGION_LENGTH).all():
        fail(f"Expected every region to span {REGION_LENGTH} bp.")

    sequences = [genome[row.chrom][row.start : row.end].seq.upper() for row in regions.itertuples()]
    if any(len(seq) != REGION_LENGTH or set(seq) - set("ACGTN") for seq in sequences):
        fail("A region sequence has the wrong length or a base outside ACGTN.")
    regions["sequence"] = sequences

    measured = np.asarray(atlas.X[:, picked], dtype=np.float32).T  # (num_regions, C)
    if not np.isfinite(measured).all():
        fail("Measured accessibility contains non-finite values.")
    cell_types = atlas.obs_names.astype(str).tolist()
    return pd.concat([regions, pd.DataFrame(measured, index=regions.index, columns=cell_types)], axis=1)


README = """# Basal ganglia accessibility: held-out regions

Input of the RegRex tutorial *Dilated CNN inference* (`tutorials/dilated_cnn/dilated_cnn_inference.py`).
This is version 1, at `https://regrex-data.s3.amazonaws.com/tutorial/basal-ganglia/v1/`; no credentials
are needed. The tutorial downloads the table, checks it against the SHA-256 pinned in its source and
caches it. A published version never changes; a rebuild with different contents is published as the
next version.

The bundle was built by `scripts/prepare_dilated_cnn_inference_data.py` in the RegRex repository.

## Files

| File | Contents |
|---|---|
| `{table}` | {num_regions} regions, one per row: `region` (`chrom:start-end`), `chrom`, `start` (0-based), `end`, the upper-case hg38 `sequence` ({length} bp, the input length of `BG-human-dilatedCNN`) and one column of measured accessibility per cell type ({num_cell_types} columns, named and ordered as the model's tracks) |
| `SHA256SUMS` | SHA-256 of the file above |

## Selection

The regions are a uniform random sample (NumPy `default_rng({seed})`, without replacement) of the
{num_split} `{split}`-split regions of the atlas, all on {chroms}, sorted in genome order. The
`BG-human-dilatedCNN` model was not trained on this split.

## Sources

| Data | Source | SHA-256 |
|---|---|---|
| Regions and measured accessibility | Human basal ganglia snATAC-seq atlas, CREsted-format AnnData `human_basalganglia_hmba_pre-print_crested.h5ad` | `{atlas_sha}` |
| Sequences | UCSC `hg38` (GRCh38) FASTA | `{genome_sha}` |

## Licences and citation

- Measured accessibility: Allen Institute, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); cite
  Johansen, Fu et al. 2025, https://doi.org/10.64898/2025.12.15.694496, which also describes the model.
- Sequences: UCSC Genome Browser `hg38` (GRCh38, Genome Reference Consortium), built from GenBank data, on which
  NCBI places no restrictions of use or distribution
  (https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/README.txt, "GenBank Data Usage").
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--atlas", type=Path, required=True, help="CREsted-format AnnData of the atlas")
    parser.add_argument("--genome", type=Path, required=True, help="hg38 FASTA with a .fai index")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    atlas_sha = sha256(args.atlas)
    if atlas_sha != ATLAS_SHA256:
        fail(f"{args.atlas} has SHA-256 {atlas_sha}, expected {ATLAS_SHA256}; pass the published atlas.")
    atlas = ad.read_h5ad(args.atlas, backed="r")
    regions = prepare_regions(atlas, pyfaidx.Fasta(str(args.genome), sequence_always_upper=True))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    table = args.output_dir / TABLE_NAME
    # mtime=0 keeps the gzip header, and so the checksum, identical across rebuilds.
    regions.to_csv(
        table,
        sep="\t",
        float_format=f"%.{VALUE_DIGITS}g",
        compression={"method": "gzip", "mtime": 0},
    )
    (args.output_dir / "SHA256SUMS").write_text(f"{sha256(table)}  {TABLE_NAME}\n")
    split_regions = atlas.var[atlas.var["split"] == SPLIT]
    readme = README.format(
        table=TABLE_NAME,
        num_regions=len(regions),
        length=REGION_LENGTH,
        num_cell_types=atlas.n_obs,
        seed=SEED,
        num_split=len(split_regions),
        split=SPLIT,
        chroms=", ".join(sorted(regions["chrom"].unique())),
        atlas_sha=atlas_sha,
        genome_sha=sha256(args.genome),
    )
    (args.output_dir / "README.md").write_text(readme)
    logger.info(f"Wrote {TABLE_NAME}, SHA256SUMS and README.md to {args.output_dir}")


if __name__ == "__main__":
    main()
