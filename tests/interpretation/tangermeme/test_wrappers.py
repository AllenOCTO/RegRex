"""Tests for load_model_for_tangermeme and the tangermeme EnformerWrapper."""

import importlib
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from enhancerdesigner.interpretation.tangermeme.wrappers import (
    EnformerWrapper,
    load_model_for_tangermeme,
)

_CFG_NO_WRAPPER = OmegaConf.create(
    {
        "model_class": "some.module.MyModel",
        "requires_wrapper": False,
    }
)

_CFG_WITH_WRAPPER = OmegaConf.create(
    {
        "model_class": "some.module.MyModel",
        "requires_wrapper": True,
        "wrapper": {
            "transpose_input": True,
            "disable_checkpointing": False,
        },
    }
)


def _mock_import(base_model: nn.Module):
    """Patch importlib.import_module so load_model_for_tangermeme skips real I/O."""
    mock_module = MagicMock()
    mock_module.MyModel.load_from_checkpoint.return_value = base_model
    return patch.object(importlib, "import_module", return_value=mock_module)


class TestLoadModelForTangermeme:
    def test_returns_base_model_without_wrapper(self, tmp_path: pytest.TempPathFactory) -> None:
        base_model = nn.Linear(4, 2)
        with _mock_import(base_model):
            result = load_model_for_tangermeme(str(tmp_path / "model.ckpt"), _CFG_NO_WRAPPER)
        assert result is base_model

    def test_wraps_model_when_required(self, tmp_path: pytest.TempPathFactory) -> None:
        base_model = nn.Linear(4, 2)
        with _mock_import(base_model):
            result = load_model_for_tangermeme(str(tmp_path / "model.ckpt"), _CFG_WITH_WRAPPER)
        assert isinstance(result, EnformerWrapper)
        assert result.model is base_model

    def test_model_is_in_eval_mode(self, tmp_path: pytest.TempPathFactory) -> None:
        base_model = nn.Linear(4, 2)
        base_model.train()
        with _mock_import(base_model):
            result = load_model_for_tangermeme(str(tmp_path / "model.ckpt"), _CFG_NO_WRAPPER)
        assert not result.training

    def test_device_placement(self, tmp_path: pytest.TempPathFactory) -> None:
        base_model = nn.Linear(4, 2)
        with _mock_import(base_model):
            result = load_model_for_tangermeme(str(tmp_path / "model.ckpt"), _CFG_NO_WRAPPER, device="cpu")
        assert next(result.parameters()).device.type == "cpu"


class TestEnformerWrapper:
    @pytest.fixture()
    def cfg(self) -> OmegaConf:
        return OmegaConf.create({"transpose_input": True, "disable_checkpointing": False})

    @pytest.fixture()
    def base_model(self) -> nn.Module:
        """Minimal model that accepts (B, L, 4) and returns (B, L, 4)."""
        return nn.Identity()

    def test_forward_transposes_input(self, base_model: nn.Module, cfg: OmegaConf) -> None:
        wrapper = EnformerWrapper(base_model, cfg)
        x = torch.randn(2, 4, 100)  # (B, 4, L) — tangermeme format
        out = wrapper(x)
        # Identity model passes through; after transpose in and implicit no-op, shape is (B, L, 4)
        assert out.shape == (2, 100, 4)

    def test_forward_skips_transpose_when_disabled(self, base_model: nn.Module) -> None:
        cfg = OmegaConf.create({"transpose_input": False, "disable_checkpointing": False})
        wrapper = EnformerWrapper(base_model, cfg)
        x = torch.randn(2, 4, 100)
        out = wrapper(x)
        assert out.shape == (2, 4, 100)
