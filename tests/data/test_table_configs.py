"""The packaged table ``data`` configs still build and run their in-memory datamodules after the refactor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from regrex.data.loading.sequence_classification import SequenceClassificationDataModule
from regrex.data.loading.sequence_regression import SequenceRegressionDataModule
from regrex.data.preparation.splitters import ColumnSplitter, KFoldSplitter
from regrex.utils.sequence_encoding import IDX_TO_NUC
from tests.data.mpra_fixtures import write_lentimpra_table

CONF = Path(__file__).resolve().parents[2] / "conf"
CLASSES = ["high", "low", "mid"]


def _compose_data(dataset: str, overrides: list[str]):
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = compose(config_name="config_train", overrides=[f"data={dataset}", "~datamodule", "seed=37", *overrides])
    return cfg.data


def _decode(seq: torch.Tensor) -> str:
    return "".join(IDX_TO_NUC[int(i)] for i in seq)


def test_lentimpra_config_builds_the_regression_datamodule_from_the_csv(tmp_path: Path) -> None:
    table = write_lentimpra_table(tmp_path / "HepG2_train.csv", n_train=8, n_val=4, n_test=2)
    cfg = _compose_data(
        "lentimpra",
        [
            f"data.table_path={tmp_path / 'HepG2_train.csv'}",
            "data.num_workers=0",
            "data.pin_memory=false",
            "data.batch_size=4",
            "data.drop_last=false",
        ],
    )
    datamodule = instantiate(cfg)

    assert isinstance(datamodule, SequenceRegressionDataModule)
    assert isinstance(datamodule.splitter, ColumnSplitter) and datamodule.splitter.split_column == "split"
    assert datamodule.target_columns == ["mean_value"] and datamodule.input_length == 281 and datamodule.seed == 37
    datamodule.setup()
    assert (len(datamodule.train_dataset), len(datamodule.val_dataset), len(datamodule.test_dataset)) == (8, 4, 2)
    assert datamodule.train_dataset.celltype_names == ["mean_value"]
    batch = next(iter(datamodule.val_dataloader()))
    assert batch["seq"].shape == (4, 281) and batch["target"].shape == (4, 1, 1) and bool(batch["content_mask"].all())
    # Values stay associated with their rows: the val rows, in table order.
    val_rows = table[table["split"] == "val"].reset_index(drop=True)
    torch.testing.assert_close(
        batch["target"][:, 0, 0], torch.tensor(val_rows["mean_value"].to_numpy(), dtype=torch.float32)
    )
    assert [_decode(seq) for seq in batch["seq"]] == val_rows["seq"].tolist()


def test_sequence_classification_config_keeps_supplied_class_order_and_stratifies(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    labels = [CLASSES[i % 3] for i in range(12)]
    frame = pd.DataFrame({"enhancer": ["".join(rng.choice(list("ACGT"), 40)) for _ in labels], "strength": labels})
    frame.loc[0, "enhancer"] = (
        frame.loc[0, "enhancer"][:20] + "\n" + frame.loc[0, "enhancer"][20:]
    )  # legacy: whitespace removed
    frame.to_csv(tmp_path / "enhancers.csv", index=False)
    cfg = _compose_data(
        "sequence_classification",
        [
            f"data.table_path={tmp_path / 'enhancers.csv'}",
            "data.sequence_column=enhancer",
            "data.label_column=strength",
            "data.input_length=48",
            f"data.class_names=[{','.join(CLASSES)}]",
            "data.splitter.n_splits=4",
            "data.splitter.fold=2",
            "data.num_workers=0",
            "data.pin_memory=false",
            "data.batch_size=3",
            "data.drop_last=false",
        ],
    )
    datamodule = instantiate(cfg)

    assert isinstance(datamodule, SequenceClassificationDataModule)
    assert isinstance(datamodule.splitter, KFoldSplitter) and (
        datamodule.splitter.n_splits,
        datamodule.splitter.fold,
    ) == (4, 2)
    datamodule.setup()
    assert datamodule.train_dataset.celltype_names == CLASSES  # supplied, non-alphabetical order survives
    assert (len(datamodule.train_dataset), len(datamodule.val_dataset)) == (9, 3)
    val = next(iter(datamodule.val_dataloader()))
    assert val["target"].shape == (3, 1, 3) and val["target"].sum(-1).tolist() == [[1.0]] * 3
    assert val["target"][:, 0, :].sum(0).tolist() == [1.0, 1.0, 1.0]  # stratified: one row per class held out
    assert val["seq"].shape == (3, 48)
    # 40 bp centred in 48: 4 fill positions on each side are outside the content mask.
    assert val["content_mask"][0].tolist() == [False] * 4 + [True] * 40 + [False] * 4


def test_sequence_classification_config_default_resolves_sorted_labels(tmp_path: Path) -> None:
    frame = pd.DataFrame({"enhancer": ["ACGT" * 10] * 8, "strength": ["mid", "high"] * 4})
    frame.to_csv(tmp_path / "enhancers.csv", index=False)
    cfg = _compose_data(
        "sequence_classification",
        [
            f"data.table_path={tmp_path / 'enhancers.csv'}",
            "data.sequence_column=enhancer",
            "data.label_column=strength",
            "data.input_length=40",
            "data.splitter.n_splits=4",
            "data.num_workers=0",
        ],
    )
    datamodule = instantiate(cfg)
    assert datamodule.class_names is None
    datamodule.setup()
    assert datamodule.train_dataset.celltype_names == ["high", "mid"]


def test_table_configs_reject_nul_fields_through_the_shared_reader(tmp_path: Path) -> None:
    (tmp_path / "bad.csv").write_text("seq,mean_value,split\n" + "A" * 281 + "\x00X,1.0,train\n")
    cfg = _compose_data("lentimpra", [f"data.table_path={tmp_path / 'bad.csv'}", "data.num_workers=0"])
    with pytest.raises(ValueError, match="contains a NUL byte"):
        instantiate(cfg).setup()
