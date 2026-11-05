"""Download a lentiMPRA cell-type table and build the sequence-regression CSV.

Downloads the original lentiMPRA tables from autosome-ru/human_legnet, rebuilds the
reporter construct fed to the model (CRE + minimal promoter + barcode = 281 bp), and
writes a comma-separated file with a train/val/test ``split`` column derived from the
cross-validation ``fold`` (fold 10 -> test, fold 1 -> val, else train). The output feeds
``regrex.data.loading.sequence_regression.SequenceRegressionDataModule`` (columns: ``seq`` +
``mean_value`` + ``split``). ``scripts/mpra/prepare_lentimpra_store.py`` then writes this CSV to a
persistent dataset store for ``regrex.Data``.

Example:
    uv run python scripts/mpra/prepare_lentimpra.py --cell-type HepG2 --out HepG2_train.csv
"""

import argparse
import urllib.request
from pathlib import Path

import pandas as pd

from regrex.data.preparation.mpra_preparation import LENTIMPRA_TEST_FOLDS, LENTIMPRA_VAL_FOLDS
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

RAW_URL = "https://raw.githubusercontent.com/autosome-ru/human_legnet/main/datasets/original/{cell_type}.tsv"

# lentiMPRA reporter construct appended to each CRE (matches the assay). The 230 bp CRE
# plus these two segments gives the 281 bp sequence the encoder actually scores.
PROMOTER_SEQ = "TCCATTATATACCCTCTAGTGTCGGTTCACGCAATG"  # 36 bp minimal promoter
BARCODE_SEQ = "AGAGACTGAGGCCAC"  # 15 bp barcode


def download_table(cell_type: str, dest: Path) -> Path:
    """Download ``<cell_type>.tsv`` from human_legnet if not already present."""
    if dest.exists():
        logger.info("Using cached table: %s", dest)
        return dest
    url = RAW_URL.format(cell_type=cell_type)
    logger.info("Downloading %s -> %s", url, dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)  # noqa: S310 (trusted GitHub raw URL)
    return dest


def build_training_csv(tsv_path: Path, out_path: Path, add_construct: bool = True) -> None:
    """Add the construct padding + split column and write a CSV for the regression datamodule."""
    df = pd.read_csv(tsv_path, sep="\t")
    if df.empty:
        msg = f"Input table is empty: {tsv_path}"
        logger.error(msg)
        raise ValueError(msg)

    required_cols = {"seq", "fold", "mean_value"}
    missing = required_cols - set(df.columns)
    if missing:
        msg = f"Missing required column(s) {sorted(missing)} in {tsv_path}; have {list(df.columns)}"
        logger.error(msg)
        raise ValueError(msg)

    if add_construct:
        df["seq"] = df["seq"] + PROMOTER_SEQ + BARCODE_SEQ  # 230 -> 281 bp
    df["split"] = "train"
    df.loc[df["fold"].isin(LENTIMPRA_VAL_FOLDS), "split"] = "val"
    df.loc[df["fold"].isin(LENTIMPRA_TEST_FOLDS), "split"] = "test"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info(
        "Wrote %s: %d rows, seq_len=%d, splits=%s",
        out_path,
        len(df),
        int(df["seq"].str.len().iloc[0]),
        df["split"].value_counts().to_dict(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-type", default="HepG2", help="HepG2 | K562 | WTC11")
    parser.add_argument("--data-dir", type=Path, default=Path("data/lentimpra"), help="Download dir for the raw TSV")
    parser.add_argument("--out", type=Path, default=None, help="Output CSV (default: <data-dir>/<cell>_train.csv)")
    parser.add_argument(
        "--no-construct",
        action="store_true",
        help="Do NOT append the promoter+barcode construct (train on the bare 230 bp CRE)",
    )
    args = parser.parse_args()

    out = args.out or args.data_dir / f"{args.cell_type}_train.csv"
    tsv = download_table(args.cell_type, args.data_dir / f"{args.cell_type}.tsv")
    build_training_csv(tsv, out, add_construct=not args.no_construct)


if __name__ == "__main__":
    main()
