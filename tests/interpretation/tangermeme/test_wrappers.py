"""Tests for load_model_for_tangermeme and the tangermeme TangermemeWrapper."""

import importlib
from unittest.mock import MagicMock, patch

import lightning as L
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from regrex.interpretation.tangermeme.inputs import with_placeholder_bases
from regrex.interpretation.tangermeme.wrappers import (
    CONTENT_MASK,
    SEQUENCE_CODES,
    TangermemeWrapper,
    gradient_checkpointing_disabled,
    load_model_for_tangermeme,
    unwrap_model,
)
from regrex.interpretation.utils import concrete_base_mask
from regrex.models.dilated_cnn import DilatedCNN
from regrex.models.head_adapters import GenericHeadAdapter
from regrex.models.lightning_module import BaseLightningModule
from tests.interpretation.conftest import ConvScalarModel

from .conftest import _dilated_cnn_kwargs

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

    def test_wrapper_mirrors_the_model_mode(self, small_cnn) -> None:
        """A fresh module defaults to training mode; the wrapper must report the model's mode instead."""
        cfg = OmegaConf.create({"transpose_input": True, "disable_checkpointing": False})
        assert not TangermemeWrapper(small_cnn.eval(), cfg).training
        assert TangermemeWrapper(small_cnn.train(), cfg).training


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


def _lightning_checkpoint(path) -> BaseLightningModule:
    """Save a small single-species DilatedCNN Lightning module as a checkpoint and return the module."""
    kwargs = _dilated_cnn_kwargs()
    model_config = {"_target_": "regrex.models.dilated_cnn.create_dilated_cnn", **kwargs}
    del model_config["num_classes"], model_config["target_names"]
    torch.manual_seed(0)
    module = BaseLightningModule(
        mode="single-species",
        species="human",
        target_names=kwargs["target_names"],
        model_config=model_config,
        optimizer_config={"_target_": "torch.optim.Adam", "_partial_": True},
        scheduler_config={},
        loss_fn_config={"_target_": "torch.nn.MSELoss"},
        learning_rate=1e-3,
        train_metrics_config=[],
        val_metrics_config=[],
    )
    # The keys Lightning's load_from_checkpoint reads; Trainer.save_checkpoint writes the same.
    checkpoint = {
        "pytorch-lightning_version": L.__version__,
        "hyper_parameters": dict(module.hparams),
        "state_dict": module.state_dict(),
    }
    torch.save(checkpoint, path)
    return module.eval()


class TestLightningModules:
    """A checkpoint-loaded Lightning module is driven through the BaseModel it contains."""

    def test_loader_returns_lightning_module_and_wrapper_reaches_its_model(self, tmp_path, acgt_onehot) -> None:
        path = tmp_path / "tiny.ckpt"
        _lightning_checkpoint(path)
        cfg = OmegaConf.create(
            {"model_class": "regrex.models.lightning_module.BaseLightningModule", "requires_wrapper": False}
        )

        loaded = load_model_for_tangermeme(str(path), cfg, device="cpu")

        assert isinstance(loaded, BaseLightningModule)
        assert type(unwrap_model(loaded)) is DilatedCNN
        wrapper = TangermemeWrapper(loaded)
        assert wrapper.model is loaded.model
        with torch.no_grad():
            expected = loaded.model.forward_onehot(acgt_onehot.transpose(1, 2))
            torch.testing.assert_close(wrapper(acgt_onehot), expected)

    def test_loader_wraps_the_inner_model_when_required(self, tmp_path) -> None:
        path = tmp_path / "tiny.ckpt"
        _lightning_checkpoint(path)
        cfg = OmegaConf.create(
            {
                "model_class": "regrex.models.lightning_module.BaseLightningModule",
                "requires_wrapper": True,
                "wrapper": {"transpose_input": True, "disable_checkpointing": False},
            }
        )

        loaded = load_model_for_tangermeme(str(path), cfg, device="cpu")

        assert isinstance(loaded, TangermemeWrapper)
        assert type(loaded.model) is DilatedCNN

    def test_deep_lift_shap_runs_on_a_checkpoint_loaded_module(self, tmp_path, acgt_onehot) -> None:
        from regrex.interpretation import deep_lift_shap

        path = tmp_path / "tiny.ckpt"
        _lightning_checkpoint(path)
        cfg = OmegaConf.create(
            {"model_class": "regrex.models.lightning_module.BaseLightningModule", "requires_wrapper": False}
        )
        loaded = load_model_for_tangermeme(str(path), cfg, device="cpu")

        attributions = deep_lift_shap(loaded, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")

        assert attributions.shape == acgt_onehot.shape
        assert torch.isfinite(attributions).all()
        assert attributions.abs().sum() > 0
        n_tracks = loaded.model.num_tracks
        with pytest.raises(IndexError):
            deep_lift_shap(loaded, acgt_onehot, target=n_tracks, n_shuffles=2, random_state=0, device="cpu")


class _CheckpointingConvModel(ConvScalarModel):
    """ConvScalarModel with a checkpointing switch that records its state at every forward."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._checkpointing = True
        self.states_seen: list[bool] = []

    @property
    def gradient_checkpointing(self) -> bool:
        return self._checkpointing

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self._checkpointing = enabled

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        self.states_seen.append(self._checkpointing)
        return super()._forward_impl(x)


class _TwoSwitchConvModel(ConvScalarModel):
    """ConvScalarModel with two separately switched components, snapshotted by name."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.switches = {"encoder": True, "decoder": False}

    @property
    def gradient_checkpointing(self) -> bool:
        return any(self.switches.values())

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.switches = dict.fromkeys(self.switches, enabled)

    def gradient_checkpointing_state(self) -> dict[str, bool]:
        return dict(self.switches)

    def restore_gradient_checkpointing(self, state: object) -> None:
        assert isinstance(state, dict)
        self.switches = dict(state)


class TestScopedCheckpointing:
    """Attribution switches checkpointing off for its run only and restores the caller's setting."""

    def test_deep_lift_shap_restores_checkpointing(self, acgt_onehot) -> None:
        from regrex.interpretation import deep_lift_shap

        torch.manual_seed(0)
        model = _CheckpointingConvModel(seq_len=acgt_onehot.shape[-1], num_tracks=3).eval()
        assert model.gradient_checkpointing

        deep_lift_shap(model, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")

        assert model.states_seen and not any(model.states_seen), "the model ran with checkpointing on"
        assert model.gradient_checkpointing, "checkpointing was not restored after attribution"

    def test_context_manager_restores_on_error_and_leaves_disabled_models_alone(self) -> None:
        model = _CheckpointingConvModel(seq_len=16, num_tracks=1)
        # A wrapper that does not disable at construction, so the scoped switch is what is tested.
        wrapper = TangermemeWrapper(model, OmegaConf.create({"transpose_input": False, "disable_checkpointing": False}))
        with pytest.raises(RuntimeError, match="boom"), gradient_checkpointing_disabled(wrapper):
            assert not model.gradient_checkpointing
            raise RuntimeError("boom")
        assert model.gradient_checkpointing

        model.set_gradient_checkpointing(False)
        with gradient_checkpointing_disabled(model):
            assert not model.gradient_checkpointing
        assert not model.gradient_checkpointing

        plain = nn.Linear(4, 2)
        with gradient_checkpointing_disabled(plain):
            pass  # modules without the API are left alone

    def test_rewrapping_a_user_wrapper_keeps_re_enabled_checkpointing(self, acgt_onehot) -> None:
        """A default user wrapper disables checkpointing when built; switching it back on later must stick."""
        from regrex.interpretation import deep_lift_shap, marginalize

        torch.manual_seed(0)
        model = _CheckpointingConvModel(seq_len=acgt_onehot.shape[-1], num_tracks=3).eval()
        user_wrapper = TangermemeWrapper(model)  # default config: disables at construction
        assert not model.gradient_checkpointing
        model.set_gradient_checkpointing(True)
        model.states_seen.clear()

        deep_lift_shap(user_wrapper, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")
        assert model.states_seen and not any(model.states_seen), "the model ran with checkpointing on"
        assert model.gradient_checkpointing, "rewrapping the user's wrapper disabled checkpointing for good"

        marginalize(user_wrapper, acgt_onehot, motif="ACGT", device="cpu")
        assert model.gradient_checkpointing, "marginalize must leave checkpointing unchanged"

    def test_adapter_switches_its_backbone_off_and_restores_it(self) -> None:
        """A fine-tuning adapter has no switch of its own: the scope must reach the backbone it wraps."""
        backbone = _CheckpointingConvModel(seq_len=16, num_tracks=3)
        adapter = GenericHeadAdapter(backbone, num_tracks=2, head_attr_name="head")
        assert adapter.gradient_checkpointing

        with gradient_checkpointing_disabled(adapter):
            assert not backbone.gradient_checkpointing, "the backbone kept checkpointing inside the scope"
            assert not adapter.gradient_checkpointing
        assert backbone.gradient_checkpointing and adapter.gradient_checkpointing

        adapter.set_gradient_checkpointing(False)
        assert not backbone.gradient_checkpointing

    def test_adapter_restores_each_backbone_component(self) -> None:
        """The backbone's own snapshot round-trips through the adapter, component by component."""
        backbone = _TwoSwitchConvModel(seq_len=16, num_tracks=3)
        adapter = GenericHeadAdapter(backbone, num_tracks=2, head_attr_name="head")
        before = dict(backbone.switches)

        with gradient_checkpointing_disabled(adapter):
            assert backbone.switches == {"encoder": False, "decoder": False}
        assert backbone.switches == before

    def test_deep_lift_shap_through_an_adapter_runs_the_backbone_without_checkpointing(self, acgt_onehot) -> None:
        from regrex.interpretation import deep_lift_shap

        torch.manual_seed(0)
        backbone = _CheckpointingConvModel(seq_len=acgt_onehot.shape[-1], num_tracks=3)
        adapter = GenericHeadAdapter(backbone, num_tracks=2, head_attr_name="head").eval()

        attributions = deep_lift_shap(adapter, acgt_onehot, target=1, n_shuffles=2, random_state=0, device="cpu")

        assert attributions.shape == acgt_onehot.shape
        assert backbone.states_seen and not any(backbone.states_seen), "the backbone ran with checkpointing on"
        assert backbone.gradient_checkpointing, "checkpointing was not restored after attribution"
