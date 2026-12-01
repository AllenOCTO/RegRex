"""Build the lentiMPRA tutorial bundle published at ``regrex-data/tutorial/mpra/lentimpra/v1/``.

For each pinned cell type, downloads the human_legnet table at its pinned commit through
``prepare_lentimpra.py`` (SHA-256 checked before parsing), assembles the 281 bp reporter
constructs and the train/val/test split, keeps the measured orientation only, and writes:

* ``<cell>.csv.gz``: the prepared table, one row per construct;
* ``<cell>.zarr.zip``: the same rows as a RegRex dataset store for ``regrex.Data``;
* ``LICENSE.human_legnet``: the upstream licence at the pinned commit (SHA-256 checked);
* ``SHA256SUMS`` and ``README.md``.

Archive entries are sorted and carry a fixed timestamp. The store's internal annotation
directory has a random name, so a rebuild holds the same data but not the same bytes. A
published version never changes; a rebuild is published as the next version.

Example:
    uv run python scripts/mpra/prepare_lentimpra_tutorial_data.py /path/to/tutorial/mpra/lentimpra/v1
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd

from regrex.data.preparation.mpra_preparation import prepare_mpra_store
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

BUNDLE_URL = "https://regrex-data.s3.amazonaws.com/tutorial/mpra/lentimpra/v1/"
SPECIES = "Homo_sapiens"
COLUMNS = ["seq_id", "seq", "mean_value", "fold", "split"]
# The upstream MIT licence must travel with the derived files; checked like the tables.
LICENSE_PATH = "LICENSE"
LICENSE_SHA256 = "a43c0517b34d46afbb75b48bee74c0e52ae3612f9b860a81d566320ea49c0f15"
LICENSE_NAME = "LICENSE.human_legnet"
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)  # earliest ZIP timestamp, so the archive bytes do not depend on build time


def _load_prepare_script() -> ModuleType:
    """Import the sibling ``prepare_lentimpra.py``, which owns the pinned download."""
    path = Path(__file__).resolve().with_name("prepare_lentimpra.py")
    spec = importlib.util.spec_from_file_location("prepare_lentimpra", path)
    if spec is None or spec.loader is None:
        msg = f"Cannot import {path}"
        logger.error(msg)
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def forward_constructs(table: pd.DataFrame) -> pd.DataFrame:
    """Keep the measured orientation (``rev == 0``) and the bundle columns, in source order.

    The upstream table lists every element twice: as measured (``rev == 0``) and as its computed
    reverse complement (``rev == 1``) with the same activity and fold, added for augmentation.
    The reporter has a fixed orientation, so only the measured rows are kept.
    """
    missing = sorted({*COLUMNS, "rev"} - set(table.columns))
    if missing:
        msg = f"Prepared table lacks column(s) {missing}; have {list(table.columns)}"
        logger.error(msg)
        raise ValueError(msg)
    forward = table.loc[table["rev"] == 0, COLUMNS].reset_index(drop=True)
    if forward["seq_id"].duplicated().any():
        msg = (
            f"Duplicate seq_id among measured rows: {forward['seq_id'][forward['seq_id'].duplicated()].head().tolist()}"
        )
        logger.error(msg)
        raise ValueError(msg)
    return forward


def write_license(prepare: ModuleType, output_dir: Path) -> None:
    """Write the upstream licence at the pinned commit to ``output_dir`` after checking its SHA-256."""
    url = prepare.RAW_URL.format(path=LICENSE_PATH)
    with urllib.request.urlopen(url, timeout=prepare.DOWNLOAD_TIMEOUT_S) as response:  # noqa: S310 - pinned https URL
        payload = response.read()
    sha256 = hashlib.sha256(payload).hexdigest()
    if sha256 != LICENSE_SHA256:
        msg = f"{url} has sha256 {sha256}, expected {LICENSE_SHA256}; the pinned licence is not what is served"
        logger.error(msg)
        raise ValueError(msg)
    (output_dir / LICENSE_NAME).write_bytes(payload)


def zip_directory(directory: Path, archive: Path) -> None:
    """Write ``directory`` to ``archive`` under its own name, with sorted entries and fixed timestamps."""
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as bundle:
        for path in sorted(p for p in directory.rglob("*") if p.is_file()):
            info = zipfile.ZipInfo(str(path.relative_to(directory.parent)), date_time=_ZIP_TIME)
            info.external_attr = 0o644 << 16
            bundle.writestr(info, path.read_bytes())


def build_cell_type(prepare: ModuleType, cell_type: str, work_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Write ``<cell>.csv.gz`` and ``<cell>.zarr.zip`` to ``output_dir``; return the facts the README states."""
    record = prepare.prepare(cell_type, work_dir / "download", work_dir / f"{cell_type}_all.csv")
    table = pd.read_csv(work_dir / f"{cell_type}_all.csv")
    forward = forward_constructs(table)
    csv_path = work_dir / f"{cell_type}.csv"
    forward.to_csv(csv_path, index=False)
    with csv_path.open("rb") as source, gzip.GzipFile(output_dir / f"{cell_type}.csv.gz", "wb", mtime=0) as target:
        shutil.copyfileobj(source, target)

    store = work_dir / f"{cell_type}.zarr"
    prepare_mpra_store(csv_path, store, species=SPECIES, id_column="seq_id")
    zip_directory(store, output_dir / f"{cell_type}.zarr.zip")
    splits = forward["split"].value_counts()
    logger.info("%s: %d of %d rows kept, splits %s", cell_type, len(forward), len(table), splits.to_dict())
    return {
        "cell_type": cell_type,
        "source": record["source"],
        "rows": len(forward),
        "source_rows": len(table),
        "train": int(splits.get("train", 0)),
        "val": int(splits.get("val", 0)),
        "test": int(splits.get("test", 0)),
    }


README = """# lentiMPRA tutorial inputs

Inputs of the RegRex tutorial *Fine-tuning the AlphaGenome encoder on lentiMPRA activity*
(`tutorials/alphagenome/alphagenome_mpra_finetuning.py`). This is version 1, at
`{bundle_url}`; no credentials are needed. The tutorial
downloads one cell type's store, checks it against the SHA-256 pinned in its source and
caches it. A published version never
changes; a rebuild with different contents is published as the next version.

The bundle was built by `scripts/mpra/prepare_lentimpra_tutorial_data.py` in the RegRex
repository. Rerun it to reproduce or update the bundle.

## Credit

- **Data authors.** The lentiMPRA measurements are from Agarwal V., Inoue F., Schubach M.,
  et al. *Massively parallel characterization of transcriptional regulatory elements.*
  Nature 639, 411-420 (2025), https://doi.org/10.1038/s41586-024-08430-9 (preprint:
  https://doi.org/10.1101/2023.03.05.531189); corresponding authors Vikram Agarwal, Jay
  Shendure and Nadav Ahituv. **Cite this paper when you use the data.** The paper's raw and
  processed data are in the ENCODE portal; its large-scale libraries are ENCSR022GQD (HepG2),
  ENCSR382BVV (K562) and ENCSR244FWB (WTC11).
- **Cleaned tables.** Dmitry Penzar (an author of the paper, who trained its MPRALegNet model)
  made the per-cell-type tables with cross-validation folds available in the paper's code
  repository, [autosome-ru/human_legnet](https://github.com/autosome-ru/human_legnet), under
  the MIT licence (Copyright 2024 Dmitry Penzar). The files here are derived from its
  `datasets/original/` tables and are redistributed under that licence, whose full text is
  `LICENSE.human_legnet`.
- **Construct recipe.** Appending the reporter's promoter and barcode, and the fold-to-split
  mapping, follow the AlphaGenome lentiMPRA fine-tuning reference by Alan Murphy, Alejandra
  Durán and Peter K. Koo (https://genomicsxai.github.io/blogs/2026-002/).

## Files

| File | Contents |
|---|---|
{file_rows}
| `LICENSE.human_legnet` | The human_legnet MIT licence at commit `{revision_short}` |
| `SHA256SUMS` | SHA-256 of each file above |

Each `.csv.gz` has the columns `seq_id` (upstream element name), `seq` (281 bp construct,
upper-case A/C/G/T), `mean_value`, `fold` and `split`. Each `.zarr.zip` holds one directory,
`<cell>.zarr`, a RegRex dataset store with the same rows in the same order: species
`{species}`, one continuous track `mean_value` (target shape `(N, 1, 1)`, `float32`) and the
sequence annotations `id` (the `seq_id`), `fold`, `split`, `source_row` (the row in the
`.csv.gz`) and `seq_sha256`, among others. Unzip it and open it with
`regrex.Data("<cell>.zarr").split("split")`.

## What was done to the data

1. **Download.** `datasets/original/<cell>.tsv` at commit
   `{revision}`, each file checked against its pinned SHA-256
   (below) and size before it is read.
2. **Orientation.** The upstream tables list every element twice: as measured (`rev == 0`) and
   as its computed reverse complement (`rev == 1`, same activity and fold), added there for
   training augmentation. The reporter has a fixed orientation, so only the measured rows are
   kept and the `rev` column is dropped. Row order is the upstream order. Elements whose
   `seq_id` ends in `_Reversed:` are separate library members designed in the opposite
   orientation, with their own measurements; they are kept.
3. **Construct.** Each 230 bp element is extended with the 36 bp minimal promoter
   `{promoter}` and the 15 bp barcode `{barcode}`, giving the
   281 bp sequence the assay measures.
4. **Split.** From the upstream cross-validation `fold`: fold 10 is `test`, fold 1 is `val`,
   folds 2-9 are `train`.
5. **Activity.** `mean_value` is unchanged: the published log2 RNA/DNA ratio averaged over the
   element's barcodes, a signed value around zero.
6. **Store.** `regrex.data.preparation.mpra_preparation.prepare_mpra_store` in strict mode:
   every construct must be exactly 281 bp (nothing is padded or cropped) and every split must
   agree with the fold mapping.

| Cell type | Upstream rows | Kept | train | val | test | Upstream SHA-256 |
|---|---|---|---|---|---|---|
{count_rows}
"""


def write_readme(output_dir: Path, facts: list[dict[str, Any]], prepare: ModuleType) -> None:
    file_rows = "\n".join(
        f"| `{f['cell_type']}.csv.gz` | {f['cell_type']} prepared table, {f['rows']:,} constructs |\n"
        f"| `{f['cell_type']}.zarr.zip` | {f['cell_type']} dataset store, the same rows |"
        for f in facts
    )
    count_rows = "\n".join(
        f"| {f['cell_type']} | {f['source_rows']:,} | {f['rows']:,} | {f['train']:,} | {f['val']:,} | "
        f"{f['test']:,} | `{f['source']['sha256']}` |"
        for f in facts
    )
    readme = README.format(
        bundle_url=BUNDLE_URL,
        file_rows=file_rows,
        species=SPECIES,
        revision=prepare.SOURCE_REVISION,
        revision_short=prepare.SOURCE_REVISION[:12],
        promoter=prepare.PROMOTER_SEQ,
        barcode=prepare.BARCODE_SEQ,
        count_rows=count_rows,
    )
    (output_dir / "README.md").write_text(readme)


def build_bundle(output_dir: Path, cell_types: list[str]) -> list[dict[str, Any]]:
    """Write the bundle for ``cell_types`` into the new or empty ``output_dir``; return per-cell facts.

    The bundle is built in a temporary directory beside ``output_dir`` and published with one
    directory rename once every file succeeds, so a failed build or publication leaves
    ``output_dir`` reusable.
    """
    if output_dir.exists() and any(output_dir.iterdir()):
        msg = f"{output_dir} is not empty; a published version never changes, write the next version elsewhere"
        logger.error(msg)
        raise FileExistsError(msg)
    prepare = _load_prepare_script()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=f".{output_dir.name}.") as tmp:
        staging = Path(tmp) / "bundle"
        staging.mkdir()
        write_license(prepare, staging)
        facts = [build_cell_type(prepare, cell, Path(tmp), staging) for cell in cell_types]
        names = sorted(path.name for path in staging.iterdir())
        (staging / "SHA256SUMS").write_text("".join(f"{_sha256(staging / name)}  {name}\n" for name in names))
        write_readme(staging, facts, prepare)
        if output_dir.exists():
            output_dir.rmdir()
        staging.rename(output_dir)
    logger.info("Wrote %s, SHA256SUMS and README.md to %s", ", ".join(names), output_dir)
    return facts


def main() -> None:
    prepare = _load_prepare_script()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output_dir", type=Path, help="New or empty directory, e.g. .../tutorial/mpra/lentimpra/v1")
    parser.add_argument("--cell-type", action="append", choices=sorted(prepare.PINNED_TABLES), dest="cell_types")
    args = parser.parse_args()
    build_bundle(args.output_dir, args.cell_types or sorted(prepare.PINNED_TABLES))


if __name__ == "__main__":
    main()
