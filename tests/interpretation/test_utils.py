"""Tests for the shared interpretation helpers in ``regrex.interpretation.utils``."""

import pytest
from torch import nn

from regrex.interpretation.utils import eval_mode


def _partially_frozen_model() -> nn.Sequential:
    """Train mode at the root with BatchNorm and Dropout held in eval, as a frozen block is."""
    model = nn.Sequential(nn.Conv1d(4, 8, 3), nn.BatchNorm1d(8), nn.ReLU(), nn.Dropout(0.5), nn.Linear(8, 1))
    model.train()
    model[1].eval()
    model[3].eval()
    return model


class TestEvalMode:
    """The block runs in eval; afterwards every module has the mode it had before, not the root's."""

    def test_restores_each_module_and_undoes_changes_made_inside(self) -> None:
        model = _partially_frozen_model()
        before = [module.training for module in model.modules()]

        with eval_mode(model):
            assert not any(module.training for module in model.modules())
            model.train()  # what a library may do to the model inside the block

        assert [module.training for module in model.modules()] == before
        assert model.training and not model[1].training and not model[3].training

    def test_restores_on_error(self) -> None:
        model = _partially_frozen_model()
        before = [module.training for module in model.modules()]
        with pytest.raises(RuntimeError, match="boom"), eval_mode(model):
            raise RuntimeError("boom")
        assert [module.training for module in model.modules()] == before

    def test_eval_model_stays_in_eval(self) -> None:
        model = _partially_frozen_model().eval()
        with eval_mode(model):
            pass
        assert not any(module.training for module in model.modules())
