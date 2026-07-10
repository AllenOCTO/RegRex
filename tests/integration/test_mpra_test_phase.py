"""
Regression test: the MPRA training path must run the test phase and log
``test__corr__{track}``.

The launcher previously called ``datamodule.setup(stage="train")``, which by
convention builds only the train/val splits — leaving ``test_dataset=None`` so
the ``trainer.test`` gate in ``regrex/mpra_train.py`` was silently skipped and no
test correlation was ever produced. The launcher now calls ``datamodule.setup()``
(all splits). This drives the real ``MPRADataModule`` and the real
``MPRALightningModule.test_step`` through ``trainer.test`` with a stubbed backbone.
"""

import pandas as pd
import torch
import torch.nn as nn
from lightning import Trainer

import regrex.mpra.mpra_model as mpra_model_mod
from regrex.mpra.lightning_datamodule import MPRADataModule
from regrex.mpra.lightning_mpra import MPRALightningModule
from regrex.mpra.mpra_model import MPRABaseModel

OUTPUT_DIM = 16


class _StubExtractor(nn.Module):
    """Lightweight stand-in for a real backbone: (B, L, 4) → (B, output_dim)."""

    def __init__(self, output_dim: int = OUTPUT_DIM):
        super().__init__()
        self.output_dim = output_dim
        self.conv = nn.Conv1d(4, output_dim, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x.permute(0, 2, 1))
        return self.pool(x).squeeze(-1)


def test_setup_builds_test_split_and_test_step_logs_corr(tmp_path, monkeypatch):
    rows = (
        [{"sequence": "ACGT" * 10, "y": float(i), "split": "train"} for i in range(16)]
        + [{"sequence": "ACGT" * 10, "y": float(i), "split": "val"} for i in range(4)]
        + [{"sequence": "ACGT" * 10, "y": float(i), "split": "test"} for i in range(4)]
    )
    csv = tmp_path / "mpra.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)

    # setup() (stage=None) builds every split, as the entrypoint now does;
    # setup(stage="train") would leave test_dataset=None and skip the test phase.
    dm = MPRADataModule(
        str(csv), sequence_col="sequence", target_cols=["y"], split_col="split", batch_size=4, num_workers=0
    )
    dm.setup()
    assert dm.test_dataset is not None

    # Stub the heavy backbone so the real MPRALightningModule builds instantly.
    def _stub_create(target_names, input_length=40, **_):
        return MPRABaseModel(
            feature_extractor=_StubExtractor(OUTPUT_DIM),
            num_outputs=len(target_names),
            target_names=list(target_names),
            input_length=input_length,
        )

    monkeypatch.setattr(mpra_model_mod, "create_mpra_model", _stub_create)

    module = MPRALightningModule(
        target_names=["y"],
        model_config={"_target_": "regrex.mpra.mpra_model.create_mpra_model", "input_length": 40},
        optimizer_config={},
        scheduler_config={},
        loss_fn_config={"_target_": "torch.nn.MSELoss"},
    )

    trainer = Trainer(
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
        default_root_dir=str(tmp_path),
    )
    trainer.test(module, datamodule=dm)

    assert "test__corr__y" in trainer.callback_metrics
    assert "test__loss" in trainer.callback_metrics
