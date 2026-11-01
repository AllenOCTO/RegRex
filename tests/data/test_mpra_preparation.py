"""Tests for preparing a prepared MPRA table as a persistent dataset store."""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import zarr

import regrex
from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.data.preparation.mpra_preparation import prepare_mpra_store
from regrex.data.preparation.table_export import SOURCE_ROW_VARIABLE
from regrex.data.storage import store_assembly
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import PROVENANCE_ATTR
from regrex.data.storage.dataset_store import read_inventory
from tests.data.mpra_fixtures import write_lentimpra_table

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMAND = REPO_ROOT / "scripts" / "mpra" / "prepare_lentimpra_store.py"
SPECIES = "Homo_sapiens"


@pytest.fixture
def table_path(tmp_path: Path) -> Path:
    path = tmp_path / "HepG2_train.csv"
    write_lentimpra_table(path)
    return path


def _leftovers(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir() if path.name.startswith("."))


def test_prepared_store_keeps_order_constructs_targets_and_folds(table_path: Path, tmp_path: Path) -> None:
    table = pd.read_csv(table_path)
    out = tmp_path / "HepG2.zarr"

    report = prepare_mpra_store(table_path, out, species=SPECIES)

    data = regrex.Data(out)
    digest = hashlib.sha256(table_path.read_bytes()).hexdigest()
    assert report.source_sha256 == digest
    assert report.split_counts == {"train": 6, "val": 2, "test": 2}
    assert data.species == (SPECIES,)
    assert data.input_length == len(table["seq"].iloc[0]) == 281
    assert data.seq(as_str=True) == table["seq"].tolist()
    target = torch.as_tensor(data.target())
    assert target.shape == (len(table), 1, 1)
    torch.testing.assert_close(target[:, 0, 0], torch.tensor(table["mean_value"].to_numpy(), dtype=torch.float32))
    assert (target < 0).any()
    assert data.tracks["track_id"].tolist() == ["mean_value"]
    assert data.target_metadata == {"target": {"kind": "continuous", "output_bins": 1, "num_tracks": 1}}

    sequences = data.sequences
    assert sequences["id"].tolist() == [f"{digest[:12]}-{row}" for row in range(len(table))]
    assert sequences["split"].tolist() == table["split"].tolist()
    assert sequences["fold"].tolist() == table["fold"].tolist()
    assert sequences[SOURCE_ROW_VARIABLE].tolist() == list(range(len(table)))
    assert not {"chromosome", "start", "end"} & set(sequences.columns)
    assert data.split_options == ("split",)
    assert data.has_target_mask


def test_table_from_prepare_lentimpra_is_stored_without_a_second_construct(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("prepare_lentimpra", COMMAND.with_name("prepare_lentimpra.py"))
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    rng = np.random.default_rng(1)
    cres = ["".join(rng.choice(list("ACGT"), 230)) for _ in range(4)]
    tsv = tmp_path / "HepG2.tsv"
    pd.DataFrame({"seq": cres, "mean_value": [0.5, -1.25, 2.0, 0.0], "fold": [1, 10, 3, 7]}).to_csv(
        tsv, sep="\t", index=False
    )
    csv_path = tmp_path / "HepG2_train.csv"
    script.build_training_csv(tsv, csv_path)

    prepare_mpra_store(csv_path, tmp_path / "HepG2.zarr", species=SPECIES)

    data = regrex.Data(tmp_path / "HepG2.zarr")
    assert data.seq(as_str=True) == [cre + script.PROMOTER_SEQ + script.BARCODE_SEQ for cre in cres]
    assert data.sequences["split"].tolist() == ["val", "test", "train", "train"]


def test_provenance_records_source_and_policies(table_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "HepG2.zarr"
    prepare_mpra_store(table_path, out, species=SPECIES)

    provenance = resolve(out, SPECIES, "sequences").dataset().attrs[PROVENANCE_ATTR]

    assert provenance["source"] == {
        "name": table_path.name,
        "sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
        "bytes": table_path.stat().st_size,
        "delimiter": ",",
    }
    assert provenance["columns"] == {
        "sequence": "seq",
        "target[0]": "mean_value",
        "id": None,
        "split": "split",
        "annotation[fold]": "fold",
    }
    assert provenance["sequence"] == {"policy": "as_supplied", "length": 281}
    assert provenance["target"] == {"kind": "continuous", "columns": ["mean_value"]}
    assert provenance["split"] == {
        "column": "split",
        "policy": "supplied",
        "strategy": "ColumnSplitter",
        "parameters": {"split_column": "split", "split_labels": ["train", "val", "test"], "strict": True},
        "describe": "column split_column='split' strict",
    }
    assert provenance["recipe"] == {
        "assay": "lentiMPRA",
        "construct": {"policy": "as_supplied", "length": 281},
        "fold_mapping": {"test": [10], "val": [1], "train": "other folds"},
    }
    assert provenance["ids"]["policy"] == "generated_source_row"
    assert provenance["duplicates"] == {"policy": "allow", "duplicate_rows": 0, "cross_split_sequences": 0}


def test_supplied_ids_are_kept_without_folds(tmp_path: Path) -> None:
    table_path = tmp_path / "table.csv"
    table = write_lentimpra_table(table_path).drop(columns="fold")
    table.insert(0, "name", [f"CRE_{row:03d}" for row in range(len(table))][::-1])
    table.to_csv(table_path, index=False)
    out = tmp_path / "named.zarr"

    prepare_mpra_store(table_path, out, species=SPECIES, fold_column=None, id_column="name")

    data = regrex.Data(out)
    assert data.sequences["id"].tolist() == table["name"].tolist()
    assert "fold" not in data.sequences.columns
    provenance = resolve(out, SPECIES, "sequences").dataset().attrs[PROVENANCE_ATTR]
    assert provenance["ids"] == {"policy": "supplied", "column": "name"}
    assert provenance["recipe"]["fold_mapping"] is None


def test_duplicate_constructs_stay_distinct_and_cross_split_ones_are_reported(tmp_path: Path) -> None:
    table_path = tmp_path / "table.csv"
    table = write_lentimpra_table(table_path)
    test_row = int(np.flatnonzero(table["split"] == "test")[0])
    train_rows = np.flatnonzero(table["split"] == "train")
    table.loc[test_row, "seq"] = table.loc[train_rows[0], "seq"]
    table.loc[train_rows[2], "seq"] = table.loc[train_rows[1], "seq"]
    table.to_csv(table_path, index=False)

    report = prepare_mpra_store(table_path, tmp_path / "dup.zarr", species=SPECIES)

    data = regrex.Data(tmp_path / "dup.zarr")
    assert data.seq(as_str=True) == table["seq"].tolist()
    assert data.sequences["split"].tolist() == table["split"].tolist()
    assert report.duplicate_sequence_rows == 4
    assert report.cross_split_sequences == 1


def test_split_view_config_replays_and_feeds_the_stored_loader(table_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "HepG2.zarr"
    prepare_mpra_store(table_path, out, species=SPECIES)
    view = regrex.Data(out).split("split")

    config = dict(view.config)
    assert config == {
        "zarr_root": str(out.resolve()),
        "mode": "single-species",
        "species": SPECIES,
        "split_config": {"method": "annotation", "column": "split"},
    }
    replayed = regrex.Data(config="single_species", config_dirs=[], **config)
    assert replayed.sequences["id"].tolist() == view.sequences["id"].tolist()

    datamodule = ZarrDataModule(**config, batch_size=2, num_workers=0, pin_memory=False)
    datamodule.setup("train")
    assert len(datamodule.train_dataset) == 6
    assert len(datamodule.val_dataset) == 2
    batch = next(iter(datamodule.val_dataloader()))
    assert batch["seq"].shape == (2, 281)
    assert batch["target"].shape == (2, 1, 1)
    assert batch["content_mask"].shape == (2, 281)
    assert bool(batch["content_mask"].all())
    assert batch["target_mask"].shape == (2, 1)
    assert bool(batch["target_mask"].all())


@pytest.mark.slow
def test_command_in_a_fresh_process_matches_in_process_preparation(table_path: Path, tmp_path: Path) -> None:
    outs = [tmp_path / "in_process.zarr", tmp_path / "command.zarr"]
    prepare_mpra_store(table_path, outs[0], species=SPECIES)
    subprocess.run(
        [sys.executable, str(COMMAND), "--table", str(table_path), "--out", str(outs[1])],
        check=True,
        cwd=REPO_ROOT,
        capture_output=True,
    )

    roots = [zarr.open_group(str(out), mode="r") for out in outs]
    digests = [{(e.species, e.axis): e.sha256 for e in read_inventory(root).entries} for root in roots]
    assert digests[0] == digests[1]
    assert len(digests[0]) == 2
    for name in ("seq", "target", "id"):
        np.testing.assert_array_equal(roots[0][f"{SPECIES}/{name}"][:], roots[1][f"{SPECIES}/{name}"][:])


def _corrupt(table: pd.DataFrame, column: str, row: int, value: object) -> pd.DataFrame:
    table = table.astype({column: object})
    table.loc[row, column] = value
    return table


@pytest.mark.parametrize(
    ("column", "row", "value", "match"),
    [
        ("seq", 3, lambda seq: seq.lower(), r"row 3 \(line 5\) column 'seq' has character\(s\)"),
        ("seq", 2, lambda seq: seq[:-1] + "X", r"row 2 \(line 4\) column 'seq' has character\(s\) \['X'\]"),
        ("seq", 1, lambda seq: seq + "AGAGACTGAGGCCAC", r"row 1 \(line 3\) column 'seq' is 296 bp"),
        ("seq", 4, lambda seq: "", r"row 4 \(line 6\) column 'seq' is empty"),
        ("mean_value", 5, lambda _: "", r"row 5 \(line 7\) column 'mean_value' = '' is not a finite"),
        ("mean_value", 0, lambda _: "nan", r"row 0 \(line 2\) column 'mean_value' = 'nan'"),
        ("mean_value", 6, lambda _: "inf", r"row 6 \(line 8\) column 'mean_value' = 'inf'"),
        ("mean_value", 7, lambda _: "1e39", r"row 7 \(line 9\) column 'mean_value' = '1e39'"),
        ("split", 2, lambda _: "valid", r"row 2 \(line 4\) has 'fold' = \d+ but 'split' = 'valid'"),
        ("fold", 1, lambda _: "1.5", r"row 1 \(line 3\) column 'fold' = '1.5' is not an integer"),
    ],
)
def test_invalid_rows_fail_with_row_and_column_and_write_nothing(
    tmp_path: Path, column: str, row: int, value, match: str
) -> None:
    table_path = tmp_path / "table.csv"
    table = write_lentimpra_table(table_path)
    _corrupt(table, column, row, value(table.loc[row, column])).to_csv(table_path, index=False)
    out = tmp_path / "bad.zarr"

    with pytest.raises(ValueError, match=match):
        prepare_mpra_store(table_path, out, species=SPECIES)

    assert not out.exists()
    assert _leftovers(tmp_path) == []


def test_invalid_split_value_without_folds_is_rejected_exactly(tmp_path: Path) -> None:
    table_path = tmp_path / "table.csv"
    table = write_lentimpra_table(table_path).drop(columns="fold")
    table.loc[2, "split"] = "Train"  # case is never normalized in stored preparation
    table.to_csv(table_path, index=False)

    with pytest.raises(
        ValueError, match=r"row 2 \(line 4\) column 'split' = 'Train' is not exactly one of \['train', 'val', 'test'\]"
    ):
        prepare_mpra_store(table_path, tmp_path / "bad.zarr", species=SPECIES, fold_column=None)
    assert not (tmp_path / "bad.zarr").exists()


def test_fold_that_disagrees_with_its_split_is_rejected(tmp_path: Path) -> None:
    table_path = tmp_path / "table.csv"
    table = write_lentimpra_table(table_path)
    row = int(np.flatnonzero(table["split"] == "train")[0])
    table.loc[row, "fold"] = 10
    table.to_csv(table_path, index=False)

    with pytest.raises(ValueError, match=rf"row {row} .* 'fold' = 10 but 'split' = 'train'.* gives 'test'"):
        prepare_mpra_store(table_path, tmp_path / "bad.zarr", species=SPECIES)


@pytest.mark.parametrize(
    ("names", "match"),
    [
        (["a", "b", "a", "c", "d", "e", "f", "g", "h", "i"], r"repeats ID 'a' at rows \[0, 2\]"),
        (["a", " ", "c", "d", "e", "f", "g", "h", "i", "j"], r"row 1 \(line 3\) column 'name' is empty"),
    ],
)
def test_invalid_supplied_ids_are_rejected(tmp_path: Path, names: list[str], match: str) -> None:
    table_path = tmp_path / "table.csv"
    table = write_lentimpra_table(table_path)
    table["name"] = names
    table.to_csv(table_path, index=False)

    with pytest.raises(ValueError, match=match):
        prepare_mpra_store(table_path, tmp_path / "bad.zarr", species=SPECIES, id_column="name")


def test_missing_fold_column_must_be_declared_absent(tmp_path: Path) -> None:
    table_path = tmp_path / "table.csv"
    write_lentimpra_table(table_path).drop(columns="fold").to_csv(table_path, index=False)

    with pytest.raises(ValueError, match=r"fold column 'fold' not found.*fold_column=None"):
        prepare_mpra_store(table_path, tmp_path / "bad.zarr", species=SPECIES)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("seq", lambda seq: seq + "\x00INVALID"),
        ("mean_value", lambda _: "-1.5\x00not-a-number"),
        ("name", lambda _: "construct\x00suffix"),
    ],
)
def test_nul_bytes_are_rejected_instead_of_truncating_the_field(tmp_path: Path, column: str, value) -> None:
    table_path = tmp_path / "table.csv"
    table = write_lentimpra_table(table_path)
    table["name"] = [f"construct_{row}" for row in range(len(table))]
    _corrupt(table, column, 3, value(str(table.loc[3, column]))).to_csv(table_path, index=False)
    out = tmp_path / "bad.zarr"

    with pytest.raises(ValueError, match=rf"row 3 \(line 5\) column '{column}' contains a NUL byte"):
        prepare_mpra_store(table_path, out, species=SPECIES, id_column="name")

    assert not out.exists()
    assert _leftovers(tmp_path) == []


def test_repeated_header_names_are_rejected(tmp_path: Path) -> None:
    table_path = tmp_path / "table.csv"
    table = write_lentimpra_table(table_path)
    table.to_csv(table_path, index=False, header=["seq", "mean_value", "fold", "seq"])

    with pytest.raises(ValueError, match=r"header repeats column name\(s\) \['seq'\]"):
        prepare_mpra_store(table_path, tmp_path / "bad.zarr", species=SPECIES)


def test_existing_output_is_never_overwritten(table_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "HepG2.zarr"
    prepare_mpra_store(table_path, out, species=SPECIES)
    before = regrex.Data(out).sequences["id"].tolist()

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        prepare_mpra_store(table_path, out, species=SPECIES)
    assert regrex.Data(out).sequences["id"].tolist() == before

    occupied = tmp_path / "occupied.zarr"
    occupied.mkdir()
    (occupied / "keep.txt").write_text("user data")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        prepare_mpra_store(table_path, occupied, species=SPECIES)
    assert (occupied / "keep.txt").read_text() == "user data"


def test_failed_write_leaves_no_store_or_partial_directory(
    table_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated failure after annotations")

    monkeypatch.setattr(store_assembly, "publish_target_metadata", fail)
    out = tmp_path / "HepG2.zarr"

    with pytest.raises(RuntimeError, match="simulated failure"):
        prepare_mpra_store(table_path, out, species=SPECIES)

    assert not out.exists()
    assert _leftovers(tmp_path) == []
