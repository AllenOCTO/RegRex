"""Tests for train._run_inloop_test — defer held-out testing to inference.py.

train.py must not call trainer.test when the model has no test_step (the shared
BaseLightningModule doesn't), otherwise a datamodule with a real test split (e.g.
sequence regression) crashes with a MisconfigurationException. Held-out evaluation is
run separately via regrex/inference.py.
"""

from unittest.mock import MagicMock

import lightning as L

from regrex.train import _run_inloop_test


class _NoTestStep(L.LightningModule):
    def training_step(self, *args):  # no test_step -> like BaseLightningModule
        ...


class _WithTestStep(L.LightningModule):
    def test_step(self, *args): ...


class _DataModule:
    def __init__(self, loader):
        self._loader = loader

    def test_dataloader(self):
        return self._loader


def test_skips_when_no_test_split():
    trainer = MagicMock()
    _run_inloop_test(trainer, _NoTestStep(), _DataModule(None))
    trainer.test.assert_not_called()


def test_skips_when_model_has_no_test_step():
    trainer = MagicMock()
    _run_inloop_test(trainer, _NoTestStep(), _DataModule(object()))  # test split present
    trainer.test.assert_not_called()


def test_runs_when_model_defines_test_step():
    trainer = MagicMock()
    model = _WithTestStep()
    _run_inloop_test(trainer, model, _DataModule(object()))
    trainer.test.assert_called_once()
    assert trainer.test.call_args.kwargs.get("ckpt_path") == "best"


def test_skips_when_datamodule_has_no_test_dataloader():
    trainer = MagicMock()
    _run_inloop_test(trainer, _NoTestStep(), object())  # no test_dataloader attr
    trainer.test.assert_not_called()


class _StageGatedDataModule:
    def __init__(self):
        self._loader = None

    def setup(self, stage=None):
        if stage == "test":
            self._loader = object()

    def test_dataloader(self):
        return self._loader


def test_runs_when_test_split_requires_setup_stage_test():
    trainer = MagicMock()
    _run_inloop_test(trainer, _WithTestStep(), _StageGatedDataModule())
    trainer.test.assert_called_once()
    assert trainer.test.call_args.kwargs.get("ckpt_path") == "best"
