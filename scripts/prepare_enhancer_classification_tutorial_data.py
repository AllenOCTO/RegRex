"""Prepare the input bundle of the enhancer classification tutorial.

The bundle at ``s3://regrex-data/tutorial/cortical-enhancers/<version>/`` (public, also served at
https://regrex-data.s3.amazonaws.com/tutorial/cortical-enhancers/<version>/) holds two files. The
table is ``data/enhancers/motor_cortex_enhancers.csv`` (Table S2 of the cortical enhancer AAV suite)
with each genomic enhancer's tested sequence, its broad target cell class and a locus-grouped
train/val/test split. The dataset store holds the validated enhancers of that table as a
three-class classification dataset for ``BG-human-dilatedCNN``, which the tutorial trains on
directly from S3. Neither needs a genome FASTA:

    uv run python scripts/prepare_enhancer_classification_tutorial_data.py \\
        --hg38 hg38.fa --mm10 mm10.fa data/cortical-enhancers
    aws s3 sync data/cortical-enhancers s3://regrex-data/tutorial/cortical-enhancers/v1/

A published version never changes. A rebuild with different contents goes to the next version
prefix, and the tutorial's URL and checksum move with it.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyfaidx
from sklearn.model_selection import StratifiedGroupKFold

import regrex as rr
from regrex.data import SequenceData
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_utils import parse_region

logger = setup_logger(__name__)

SOURCE = Path(__file__).resolve().parents[1] / "data" / "enhancers" / "motor_cortex_enhancers.csv"
TABLE_NAME = "cortical_enhancers.tsv.gz"
STORE_NAME = "cortical_enhancers.zarr"
CLASSES = ("Glutamatergic", "GABAergic", "Non-neuronal")  # class order of the store's target tracks
INPUT_LENGTH = 2114  # BG-human-dilatedCNN input length
STORE_COLUMNS = ["genome", "primary_tcp", "labeling", "cell_class", "split"]
GENOMIC_TYPES = ("Enhancer", "Promoter")  # "Bashed enhancer" inserts are synthetic concatemers
N_FOLDS = 5  # fold 0 is the test split, fold 1 validation, the rest training
SEED = 0

# Broad class of each primary target cell population (TCP) in the source table.
CELL_CLASS = {
    **dict.fromkeys(
        ["L2-3_IT", "L4_IT", "L5_IT", "L6_IT", "L6_IT_Car3", "L5_ET", "L5-6_NP", "L6_CT", "L6b"], "Glutamatergic"
    ),
    **dict.fromkeys(
        ["Lamp5", "Lamp5_Lhx6", "Sncg", "Vip", "Pax6", "Sst", "Sst_Chodl", "Pvalb", "Pvalb_ChC", "GABAergic"],
        "GABAergic",
    ),
    **dict.fromkeys(["Astro", "Oligo", "OPC", "Endo", "VLMC", "Micro_PVM"], "Non-neuronal"),
}
COLUMNS = {
    "Enhancer ID": "enhancer_id",
    "Species": "genome",
    "Type": "type",
    "Primary TCP": "primary_tcp",
    "Secondary TCP/s": "secondary_tcp",
    "Class": "labeling",
    "Original publication": "publication",
}


def fail(message: str) -> None:
    logger.error(message)
    raise SystemExit(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


OVERLAP_COLUMNS = ("Coordinates", "mm10 coordinates", "hg38 coordinates")


def overlap_groups(table: pd.DataFrame) -> np.ndarray:
    """Group rows whose tested, mm10 or hg38 intervals overlap (orthologs, nested designs).

    Each column is swept in genome order against the running maximum end of the current
    cluster, so an interval nested in a long one joins it even when a shorter interval lies
    between them. Coordinates are compared as written in each column; values that are not
    `chrom:start-end` are skipped. Returns one group label per row of `table`.
    """
    parent = list(range(len(table)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for column in OVERLAP_COLUMNS:
        intervals = sorted(
            (*parse_region(value), row)
            for row, value in enumerate(table[column])
            if isinstance(value, str) and value.startswith("chr")
        )
        cluster_chrom, cluster_end, cluster_row = None, -1, -1
        for chrom, start, end, row in intervals:
            if chrom == cluster_chrom and start <= cluster_end:
                parent[find(row)] = find(cluster_row)
                cluster_end = max(cluster_end, end)
            else:
                cluster_chrom, cluster_end, cluster_row = chrom, end, row
    return np.array([find(i) for i in range(len(table))])


def prepare_table(source: pd.DataFrame, genomes: dict[str, pyfaidx.Fasta]) -> pd.DataFrame:
    """Keep genomic inserts, attach sequence, broad cell class and a locus-grouped split."""
    genomic = source["Type"].isin(GENOMIC_TYPES) & source["Coordinates"].str.startswith("chr", na=False)
    logger.info(f"Keeping {genomic.sum()} of {len(source)} rows with a genomic interval")
    table = source[genomic].reset_index(drop=True)
    unknown = set(table["Primary TCP"].dropna()) - set(CELL_CLASS) - {"Neuron"}
    if unknown:
        fail(f"No broad cell class for primary TCP {sorted(unknown)}; extend CELL_CLASS.")

    regions = [parse_region(value) for value in table["Coordinates"]]
    # Table S2 coordinates are 1-based and inclusive; store them 0-based, end-exclusive.
    chrom = [region[0] for region in regions]
    start = [region[1] - 1 for region in regions]
    end = [region[2] for region in regions]
    sequences = [
        genomes[genome][c][s:e].seq.upper() for genome, c, s, e in zip(table["Species"], chrom, start, end, strict=True)
    ]
    if any(len(seq) != e - s or set(seq) - set("ACGTN") for seq, s, e in zip(sequences, start, end, strict=True)):
        fail("A sequence has the wrong length or a base outside ACGTN.")

    out = table[list(COLUMNS)].rename(columns=COLUMNS)
    out.insert(3, "chrom", chrom)
    out.insert(4, "start", start)
    out.insert(5, "end", end)
    out["cell_class"] = out["primary_tcp"].map(CELL_CLASS)

    strata = (
        out["cell_class"].fillna("none") + "|" + out["labeling"].fillna("none").str.startswith("On_Target").astype(str)
    )
    folds = np.empty(len(out), dtype=np.int64)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, rows) in enumerate(splitter.split(out, strata, groups=overlap_groups(table))):
        folds[rows] = fold
    out["fold"] = folds
    out["split"] = np.select([folds == 0, folds == 1], ["test", "val"], "train")
    out["sequence"] = sequences
    return out


def validated_enhancers(table: pd.DataFrame) -> pd.DataFrame:
    """Rows that labelled their target and have a broad class, one per tested sequence."""
    validated = table["labeling"].str.startswith("On_Target", na=False) & table["cell_class"].notna()
    # A few inserts were tested under several IDs; keep the first ID of each sequence.
    return table[validated].drop_duplicates("sequence").reset_index(drop=True)


def write_store(table: pd.DataFrame, path: Path) -> rr.Data:
    """Write the validated enhancers as a categorical store: one-hot `(N, 1, 3)` targets over `CLASSES`.

    Sequences are centred and filled to `INPUT_LENGTH` with the canonical padding value
    (longer ones are centre-cropped).
    """
    rows = validated_enhancers(table)
    seq = SequenceData(rows["sequence"].tolist(), INPUT_LENGTH).integer_encoded.numpy()
    labels = rows["cell_class"].map(CLASSES.index).to_numpy()
    data = rr.Data.from_arrays(
        seq,
        np.eye(len(CLASSES), dtype=np.float32)[labels][:, None, :],
        tracks=pd.DataFrame({"track_id": list(CLASSES)}),
        sequences=rows[["enhancer_id", *STORE_COLUMNS]].rename(columns={"enhancer_id": "id"}),
        species="mouse_and_human",  # a label for this group of rows, which mixes both genomes
        target_metadata={"target": {"kind": "categorical", "class_order": list(CLASSES)}},
        sequence_roles={"split": "split"},
    )
    return data.to_zarr(path)


README = """# Cortical enhancer AAVs: tested sequences and target cell classes

Input of the RegRex tutorials *Classifying enhancers by target cell class* and
*Enhancer cell types across Enformer layers*.
This is version 1, at `s3://regrex-data/tutorial/cortical-enhancers/v1/` (also
`https://regrex-data.s3.amazonaws.com/tutorial/cortical-enhancers/v1/`); no credentials are needed. A
tutorial that downloads the table checks it against the SHA-256 pinned in its source. A published version
never changes; a rebuild with different contents is published as the next version.

The bundle was built by `scripts/prepare_enhancer_classification_tutorial_data.py` in the RegRex repository
from `data/enhancers/motor_cortex_enhancers.csv` (Table S2 of the paper below).

## Files

| File | Contents |
|---|---|
| `{table}` | {num_rows} enhancers and promoters, one per row (see columns below) |
| `{store}` | RegRex dataset store of the {num_store} validated enhancers, for training classifiers (see below) |
| `SHA256SUMS` | SHA-256 of `{table}` |

| Column | Contents |
|---|---|
| `enhancer_id`, `type`, `primary_tcp`, `secondary_tcp`, `publication` | `Enhancer ID`, `Type`, `Primary TCP`, `Secondary TCP/s` and `Original publication` of Table S2 |
| `genome` | Genome of the tested sequence, `mm10` or `hg38` (`Species` in Table S2) |
| `chrom`, `start`, `end` | Tested interval, 0-based and end-exclusive (`Coordinates` in Table S2, which is 1-based and inclusive) |
| `labeling` | Labeling outcome in the target population (`Class` in Table S2), for example `On_Target_strong` |
| `cell_class` | Broad class of `primary_tcp`: `Glutamatergic`, `GABAergic` or `Non-neuronal`; empty for `Neuron` |
| `fold` | Grouped cross-validation fold, 0 to {last_fold}, see below |
| `split` | `train`, `val` or `test`, from `fold`, see below |
| `sequence` | Upper-case genomic sequence of the tested interval |

Rows without a genomic interval are left out: the "Bashed enhancer" rows of Table S2, whose inserts
are synthetic concatemers of core fragments, and the two promoters without coordinates.

## Split

Rows whose tested, `mm10` or `hg38` intervals overlap (orthologous human and mouse versions of one
enhancer, or nested designs) form one group and always share a split. scikit-learn
`StratifiedGroupKFold(n_splits={n_folds}, shuffle=True, random_state={seed})`, stratified by
`cell_class` and whether `labeling` starts with `On_Target`, assigns each row its `fold`. Fold 0 is
the `test` split, fold 1 `val` and the rest `train`; for cross-validation use `fold` directly.

| | train | val | test |
|---|---|---|---|
| All rows | {all_train} | {all_val} | {all_test} |
| `On_Target_*` with a `cell_class` | {on_train} | {on_val} | {on_test} |

## Classification store

`{store}` holds the rows of `{table}` whose `labeling` starts with `On_Target` and that have a
`cell_class`, one row per tested sequence (a few inserts were tested under several IDs; the first ID
is kept). Its target is categorical: one-hot over the tracks {classes}, in that `class_order`,
shaped `(enhancers, 1, 3)`. Sequences are centred in {length} bp, the input length of
`BG-human-dilatedCNN`, with the canonical padding value on both sides; longer sequences are
centre-cropped. The sequences annotation keeps `id` (`enhancer_id`), {store_columns}, with `split`
declared as the split. Open it with `regrex.Data("s3://regrex-data/tutorial/cortical-enhancers/v1/{store}")`.

## Sources

| Data | Source | SHA-256 |
|---|---|---|
| Enhancer table | Table S2, `data/enhancers/motor_cortex_enhancers.csv` | `{source_sha}` |
| Mouse sequences | UCSC `mm10` (GRCm38) FASTA | `{mm10_sha}` |
| Human sequences | UCSC `hg38` (GRCh38) FASTA | `{hg38_sha}` |

## Licences and citation

- Enhancer table: {table_licence}
- Sequences: UCSC Genome Browser `mm10` and `hg38` (Genome Reference Consortium), built from GenBank data, on
  which NCBI places no restrictions of use or distribution
  (https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/README.txt, "GenBank Data Usage").
"""
TABLE_LICENCE = (
    "Ben-Simon, Hooper, Narayan et al. 2025, *A suite of enhancer AAVs and transgenic mouse lines for genetic "
    "access to cortical cell types*, Cell, https://doi.org/10.1016/j.cell.2025.05.002 (Cell 188, 3045-3064). Europe PMC records the article "
    "(PMC13660791, https://europepmc.org/article/PMC/PMC13660791) under a CC BY-NC licence; cite the paper "
    "when you use the table."
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hg38", type=Path, required=True, help="UCSC hg38 FASTA with a .fai index")
    parser.add_argument("--mm10", type=Path, required=True, help="UCSC mm10 FASTA with a .fai index")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    source_sha = sha256(SOURCE)
    genome_sha = {"hg38": sha256(args.hg38), "mm10": sha256(args.mm10)}
    logger.info(f"SHA-256: table {source_sha}, hg38 {genome_sha['hg38']}, mm10 {genome_sha['mm10']}")
    genomes = {name: pyfaidx.Fasta(str(path)) for name, path in (("hg38", args.hg38), ("mm10", args.mm10))}
    table = prepare_table(pd.read_csv(SOURCE), genomes)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / TABLE_NAME
    # mtime=0 keeps the gzip header, and so the checksum, identical across rebuilds.
    table.to_csv(path, sep="\t", index=False, compression={"method": "gzip", "mtime": 0})
    (args.output_dir / "SHA256SUMS").write_text(f"{sha256(path)}  {TABLE_NAME}\n")
    store = write_store(table, args.output_dir / STORE_NAME)

    validated = table[table["labeling"].str.startswith("On_Target", na=False) & table["cell_class"].notna()]
    counts = {name: frame["split"].value_counts() for name, frame in (("all", table), ("on", validated))}
    readme = README.format(
        table=TABLE_NAME,
        num_rows=len(table),
        store=STORE_NAME,
        num_store=len(store.sequences),
        classes=", ".join(f"`{name}`" for name in CLASSES),
        length=INPUT_LENGTH,
        store_columns=", ".join(f"`{name}`" for name in STORE_COLUMNS),
        n_folds=N_FOLDS,
        last_fold=N_FOLDS - 1,
        seed=SEED,
        **{f"{name}_{split}": int(c.get(split, 0)) for name, c in counts.items() for split in ("train", "val", "test")},
        source_sha=source_sha,
        mm10_sha=genome_sha["mm10"],
        hg38_sha=genome_sha["hg38"],
        table_licence=TABLE_LICENCE,
    )
    (args.output_dir / "README.md").write_text(readme)
    logger.info(f"Wrote {TABLE_NAME} ({len(table)} rows), {STORE_NAME}, SHA256SUMS and README.md to {args.output_dir}")


if __name__ == "__main__":
    main()
