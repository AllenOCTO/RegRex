"""Tests for load_model_for_tangermeme and the tangermeme TangermemeWrapper."""

import importlib
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from regrex.interpretation.tangermeme.inputs import with_placeholder_bases
from regrex.interpretation.tangermeme.wrappers import (
    CONTENT_MASK,
    SEQUENCE_CODES,
    TangermemeWrapper,
    load_model_for_tangermeme,
)
from regrex.interpretation.utils import concrete_base_mask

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
        assert isinstance(result, TangermemeWrapper)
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
        wrapper = TangermemeWrapper(base_model, cfg)
        x = torch.randn(2, 4, 100)  # (B, 4, L) — tangermeme format
        out = wrapper(x)
        # Identity model passes through; after transpose in and implicit no-op, shape is (B, L, 4)
        assert out.shape == (2, 100, 4)

    def test_forward_skips_transpose_when_disabled(self, base_model: nn.Module) -> None:
        cfg = OmegaConf.create({"transpose_input": False, "disable_checkpointing": False})
        wrapper = TangermemeWrapper(base_model, cfg)
        x = torch.randn(2, 4, 100)
        out = wrapper(x)
        assert out.shape == (2, 4, 100)

    def test_disable_checkpointing_delegates_to_model(self) -> None:
        """disable_gradient_checkpointing() on the model must be called when requested."""

        class _ModelWithCheckpointing(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.checkpointing_disabled = False

            def disable_gradient_checkpointing(self) -> None:
                self.checkpointing_disabled = True

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        model = _ModelWithCheckpointing()
        cfg = OmegaConf.create({"transpose_input": False, "disable_checkpointing": True})
        TangermemeWrapper(model, cfg)
        assert model.checkpointing_disabled

    def test_no_error_when_model_lacks_disable_method(self) -> None:
        """Wrapper must not raise for models that don't override disable_gradient_checkpointing()."""
        from regrex.models.base import BaseModel

        class _MinimalModel(BaseModel):
            """Minimal BaseModel that inherits the no-op disable_gradient_checkpointing."""

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def forward_onehot(self, x: torch.Tensor, **_) -> torch.Tensor:
                return x

            @property
            def target_names(self):
                return []

            @property
            def input_length(self):
                return 10

            @property
            def bin_size(self):
                return 10

            @property
            def output_bins(self):
                return 1

        cfg = OmegaConf.create({"transpose_input": False, "disable_checkpointing": True})
        TangermemeWrapper(_MinimalModel(), cfg)  # must not raise


class TestTangermemeWrapperOnBaseModel:
    """``TangermemeWrapper`` must reach a real BaseModel through its one-hot path."""

    def test_forward_matches_forward_onehot_on_dilated_cnn(self, small_cnn, acgt_onehot) -> None:
        cfg = OmegaConf.create({"transpose_input": True, "disable_checkpointing": False})
        wrapper = TangermemeWrapper(small_cnn, cfg)

        with torch.no_grad():
            out = wrapper(acgt_onehot)  # (B, 4, L) from tangermeme
            expected = small_cnn.forward_onehot(acgt_onehot.transpose(1, 2))
        torch.testing.assert_close(out, expected)


class TestRewrap:
    """Wrapping a wrapper unwraps it, so per-call options always apply to the model itself."""

    def test_rewrap_keeps_inner_config_and_reaches_model(self, acgt_onehot) -> None:
        from regrex.interpretation import deep_lift_shap
        from tests.interpretation.conftest import MultiSpeciesModel

        torch.manual_seed(0)
        model = MultiSpeciesModel(seq_len=acgt_onehot.shape[-1]).eval()
        user_cfg = OmegaConf.create({"transpose_input": True, "disable_checkpointing": False})
        user_wrapper = TangermemeWrapper(model, user_cfg)

        rewrapped = TangermemeWrapper(user_wrapper, species="mouse", sum_bins=True)
        assert rewrapped.model is model
        assert rewrapped.config is user_cfg
        with torch.no_grad():
            expected = model.forward_onehot(acgt_onehot.transpose(1, 2), species="mouse").sum(dim=1)
        torch.testing.assert_close(rewrapped(acgt_onehot), expected)

        n_mouse_tracks = model.num_tracks["mouse"]
        with pytest.raises((IndexError, ValueError)):
            deep_lift_shap(
                user_wrapper, acgt_onehot, target=n_mouse_tracks, species="mouse", n_shuffles=2, device="cpu"
            )


class TestSequenceCodes:
    """``sequence_codes`` restores the N and padding rows that tangermeme saw as a placeholder base."""

    def test_padded_input_matches_the_integer_forward(self, small_cnn, padded_sequence) -> None:
        integer = padded_sequence.integer_encoded  # (B, L) with N and padding
        fixed = ~concrete_base_mask(integer)
        assert fixed.any()
        placeholder = with_placeholder_bases(padded_sequence.one_hot, fixed).permute(0, 2, 1)  # (B, 4, L)
        wrapper = TangermemeWrapper(small_cnn, extra_inputs=(CONTENT_MASK, SEQUENCE_CODES))

        with torch.no_grad():
            # tangermeme hands auxiliary inputs over cast to the model dtype.
            out = wrapper(placeholder, padded_sequence.content_mask.float(), integer.float())
            expected = small_cnn(integer, content_mask=padded_sequence.content_mask)
        torch.testing.assert_close(out, expected)

    def test_codes_work_without_a_content_mask_on_any_module(self, padded_sequence) -> None:
        integer = padded_sequence.integer_encoded
        placeholder = with_placeholder_bases(padded_sequence.one_hot, ~concrete_base_mask(integer)).permute(0, 2, 1)
        cfg = OmegaConf.create({"transpose_input": False, "disable_checkpointing": False})
        wrapper = TangermemeWrapper(nn.Identity(), cfg, extra_inputs=(SEQUENCE_CODES,))

        torch.testing.assert_close(wrapper(placeholder, integer.float()), padded_sequence.one_hot.permute(0, 2, 1))
