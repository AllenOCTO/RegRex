"""Download a lentiMPRA cell-type table and build the sequence-regression CSV.

Downloads the original lentiMPRA table of one cell type from autosome-ru/human_legnet at a
pinned commit, checks its SHA-256 before parsing, rebuilds the reporter construct fed to the
model (CRE + minimal promoter + barcode = 281 bp), and writes a comma-separated file with a
train/val/test ``split`` column derived from the cross-validation ``fold`` (fold 10 -> test,
fold 1 -> val, else train). The output feeds
``regrex.data.loading.sequence_regression.SequenceRegressionDataModule`` (columns: ``seq`` +
``mean_value`` + ``split``). ``scripts/mpra/prepare_lentimpra_store.py`` then writes this CSV to a
persistent dataset store for ``regrex.Data``.

A downloaded table is kept in ``--data-dir`` and checked against the pinned checksum on every
run; a cached file that does not match is reported, never used. Next to the output CSV the
script writes ``<out>.provenance.json``: the source repository, commit, path, license,
checksum and size, and the output's checksum, size, rows and split sizes.

Source: the tables in ``datasets/original/`` of https://github.com/autosome-ru/human_legnet
(MIT license) hold the lentiMPRA measurements of Agarwal et al. (Nature 2025,
https://doi.org/10.1038/s41586-024-08430-9); cite that work when using the data.

Example:
    uv run python scripts/mpra/prepare_lentimpra.py --cell-type HepG2 --out HepG2_train.csv
"""

import argparse
import hashlib
import http.client
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import pandas as pd

from regrex.data.preparation.mpra_preparation import LENTIMPRA_TEST_FOLDS, LENTIMPRA_VAL_FOLDS
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

SOURCE_REPOSITORY = "https://github.com/autosome-ru/human_legnet"
# The head of ``main`` on 2026-11-06 (committed 2024-10-21). The tables are unchanged since commit
# 6d94283696007586ea078dfc05646db2b611ac49 added them.
SOURCE_REVISION = "a20dbc7d0b08daae3af1aebcfb8a71d9f198ab5d"
SOURCE_LICENSE = "MIT"
SOURCE_LICENSE_URL = f"{SOURCE_REPOSITORY}/blob/{SOURCE_REVISION}/LICENSE"
DATA_CITATION = "Agarwal et al., Nature 639, 411-420 (2025), https://doi.org/10.1038/s41586-024-08430-9"
RAW_URL = f"https://raw.githubusercontent.com/autosome-ru/human_legnet/{SOURCE_REVISION}/{{path}}"
DOWNLOAD_TIMEOUT_S = 120
_CHUNK_BYTES = 1 << 20

# lentiMPRA reporter construct appended to each CRE (matches the assay). The 230 bp CRE
# plus these two segments gives the 281 bp sequence the encoder actually scores.
PROMOTER_SEQ = "TCCATTATATACCCTCTAGTGTCGGTTCACGCAATG"  # 36 bp minimal promoter
BARCODE_SEQ = "AGAGACTGAGGCCAC"  # 15 bp barcode


@dataclass(frozen=True)
class PinnedTable:
    """One upstream table at ``SOURCE_REVISION``: its repository path, SHA-256 and size in bytes."""

    path: str
    sha256: str
    n_bytes: int

    @property
    def url(self) -> str:
        return RAW_URL.format(path=self.path)

    def record(self) -> dict[str, Any]:
        """The source identity written to the provenance file."""
        return {
            "repository": SOURCE_REPOSITORY,
            "revision": SOURCE_REVISION,
            "path": self.path,
            "url": self.url,
            "sha256": self.sha256,
            "bytes": self.n_bytes,
            "license": SOURCE_LICENSE,
            "license_url": SOURCE_LICENSE_URL,
            "data_citation": DATA_CITATION,
        }


# Checked against the files served at SOURCE_REVISION on 2026-11-06.
PINNED_TABLES: dict[str, PinnedTable] = {
    "HepG2": PinnedTable(
        "datasets/original/HepG2.tsv", "45633dd7053cc0b1c75513fce811e34e78e14ba0c751750d051eb08c584c0243", 66_485_561
    ),
    "K562": PinnedTable(
        "datasets/original/K562.tsv", "2bdcc9e4aef6df3f633e263f728347a29a4ea5f47d693e25828ed7f260c83372", 101_249_217
    ),
    "WTC11": PinnedTable(
        "datasets/original/WTC11.tsv", "91e38163c7754c11591ef7a26acdbab42ea1824c5e4fe1eee0a25e55ab2a975e", 23_460_179
    ),
}


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


def pinned_table(cell_type: str) -> PinnedTable:
    """Return the pinned source of ``cell_type``; an unknown cell type has no verified source."""
    if cell_type not in PINNED_TABLES:
        _fail(
            ValueError,
            f"No pinned human_legnet table for cell type {cell_type!r}; choose one of {sorted(PINNED_TABLES)}.",
        )
    return PINNED_TABLES[cell_type]


def file_digest(path: Path) -> tuple[str, int]:
    """Return the SHA-256 and size in bytes of ``path``, read in chunks."""
    hasher = hashlib.sha256()
    n_bytes = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            hasher.update(chunk)
            n_bytes += len(chunk)
    return hasher.hexdigest(), n_bytes


def _mismatch(pinned: PinnedTable, sha256: str, n_bytes: int) -> str | None:
    if sha256 == pinned.sha256 and n_bytes == pinned.n_bytes:
        return None
    return (
        f"sha256 {sha256} ({n_bytes} bytes), expected {pinned.sha256} ({pinned.n_bytes} bytes) "
        f"for {pinned.path} at {SOURCE_REVISION}"
    )


def download_table(cell_type: str, dest: Path) -> Path:
    """Return ``dest`` holding the pinned ``<cell_type>.tsv``, downloading it when absent.

    An existing ``dest`` is verified, not trusted: a file that does not match the pinned
    checksum and size raises. A download is written to a temporary file in ``dest``'s directory
    and moved into place only after it matches, so a failed or mismatched download leaves
    nothing at ``dest``.

    Raises:
        ValueError: Unknown cell type, or the cached or downloaded bytes do not match.
        OSError: The download failed.
    """
    pinned = pinned_table(cell_type)
    if dest.exists():
        if not dest.is_file():
            _fail(ValueError, f"Cached table {dest} is not a file; remove it and rerun.")
        problem = _mismatch(pinned, *file_digest(dest))
        if problem is not None:
            _fail(
                ValueError,
                f"Cached table {dest} does not match the pinned source: {problem}. It is corrupt or comes "
                "from another revision; move or delete it and rerun to download the pinned file.",
            )
        logger.info("Using cached table %s (sha256 %s verified)", dest, pinned.sha256)
        return dest

    logger.info("Downloading %s -> %s", pinned.url, dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    try:
        hasher = hashlib.sha256()
        n_bytes = 0
        try:
            with (
                urllib.request.urlopen(pinned.url, timeout=DOWNLOAD_TIMEOUT_S) as response,  # noqa: S310 (fixed HTTPS URL, checked below)
                partial.open("xb") as out,
            ):
                while chunk := response.read(_CHUNK_BYTES):
                    hasher.update(chunk)
                    n_bytes += len(chunk)
                    out.write(chunk)
        except (OSError, http.client.HTTPException) as exc:
            _fail(OSError, f"Could not download {pinned.url} to {dest}: {exc!r}. Check network access and rerun.")
        problem = _mismatch(pinned, hasher.hexdigest(), n_bytes)
        if problem is not None:
            _fail(ValueError, f"Downloaded {pinned.url} does not match the pinned source: {problem}. Nothing was kept.")
        os.replace(partial, dest)
    finally:
        partial.unlink(missing_ok=True)
    return dest


def provenance_path(out_path: Path) -> Path:
    """Return the provenance file written next to ``out_path``."""
    return out_path.with_name(f"{out_path.stem}.provenance.json")


def build_training_csv(tsv_path: Path, out_path: Path, add_construct: bool = True) -> pd.DataFrame:
    """Add the construct padding + split column, write a CSV for the regression datamodule and return it."""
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
    return df


def prepare(cell_type: str, data_dir: Path, out_path: Path, *, add_construct: bool = True) -> dict[str, Any]:
    """Download (or verify) the pinned table, write the CSV and its provenance file; return the record."""
    record_path = provenance_path(out_path)
    record_path.unlink(missing_ok=True)  # never leave an earlier record beside a new output
    pinned = pinned_table(cell_type)
    tsv = download_table(cell_type, data_dir / f"{cell_type}.tsv")
    df = build_training_csv(tsv, out_path, add_construct=add_construct)
    sha256, n_bytes = file_digest(out_path)
    record = {
        "source": pinned.record(),
        "preparation": {
            "script": "scripts/mpra/prepare_lentimpra.py",
            "cell_type": cell_type,
            "construct": {"promoter": PROMOTER_SEQ, "barcode": BARCODE_SEQ} if add_construct else None,
            "fold_mapping": {"test": list(LENTIMPRA_TEST_FOLDS), "val": list(LENTIMPRA_VAL_FOLDS)},
        },
        "output": {
            "name": out_path.name,
            "sha256": sha256,
            "bytes": n_bytes,
            "rows": len(df),
            "splits": {str(k): int(v) for k, v in df["split"].value_counts().sort_index().items()},
        },
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    logger.info("Wrote %s", record_path)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-type", default="HepG2", choices=sorted(PINNED_TABLES))
    parser.add_argument("--data-dir", type=Path, default=Path("data/lentimpra"), help="Download dir for the raw TSV")
    parser.add_argument("--out", type=Path, default=None, help="Output CSV (default: <data-dir>/<cell>_train.csv)")
    parser.add_argument(
        "--no-construct",
        action="store_true",
        help="Do NOT append the promoter+barcode construct (train on the bare 230 bp CRE)",
    )
    args = parser.parse_args()

    out = args.out or args.data_dir / f"{args.cell_type}_train.csv"
    prepare(args.cell_type, args.data_dir, out, add_construct=not args.no_construct)


if __name__ == "__main__":
    main()
