"""Tests for the shared head builder and the generic attached-head model.

The AlphaGenome encoder here is a stub, so these tests cover wiring (resolution, checks,
transpose, content spans, gradients, state names, freezing groups), not the encoder's
geometry. The real encoder geometry is checked in
``tests/models/test_alphagenome_encoder_geometry.py``. Pooling and the MLP head belong to
ScalarReadoutHead and are covered by ``tests/models/test_readout_head.py``.
"""

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir

from regrex.models.alphagenome import ALPHAGENOME_ENCODER_CHANNELS, AlphaGenomeWrapper
from regrex.models.base import BaseModel, ModelConstraints
from regrex.models.head_builder import AttachedHeadModel, attach_head, check_model_geometry, resolve_head_config
from regrex.models.pooling import AdaptiveAvgPoolFlatten, FlattenPool, MeanPool
from regrex.models.readout_head import ScalarReadoutHead
from regrex.training.freezing import apply_freezing_config, unfreeze_named_groups
from regrex.utils.fill_strategies import FillConfig
from regrex.utils.sequence_encoding import NUC_TO_IDX, NUM_BASES, PADDING_INDEX, indices_to_onehot

from .test_alphagenome_wrapper import _BIN_SIZE, _TEST_BINS, _TEST_INPUT, mock_alphagenome_cls  # noqa: F401

_MPRA_LENGTH = 281  # lentiMPRA construct length -> ceil(281 / 128) = 3 encoder bins
_MPRA_BINS = 3
_STUB_BINS = 4  # bins the fixed-bin stub emits; != in_channels so a missing transpose would fail
_CHANNELS = ALPHAGENOME_ENCODER_CHANNELS
_READOUT = "regrex.models.readout_head.ScalarReadoutHead"
_MEAN = {"_target_": "regrex.models.pooling.MeanPool"}
_ADAPTIVE = {"_target_": "regrex.models.pooling.AdaptiveAvgPoolFlatten", "output_bins": 2}
_FLATTEN_AUTO = {"_target_": "regrex.models.pooling.FlattenPool", "n_bins": "auto"}


class _StubEncoder(nn.Module):
    """Differentiable encoder stand-in: (B, L, 4) -> ((B, C, T), None) with a fixed bin count T."""

    def __init__(self, out_bins: int = _STUB_BINS) -> None:
        super().__init__()
        self.out_bins = out_bins
        self.proj = nn.Linear(4, _CHANNELS)

    def forward(self, x: torch.Tensor):
        h = self.proj(x).transpose(1, 2)  # (B, C, L)
        return nn.functional.adaptive_avg_pool1d(h, self.out_bins), None  # (B, C, T)


class _BinnedStubEncoder(nn.Module):
    """AlphaGenome-geometry stub: 128-bp ceil-mode bins; channels 0-3 carry the one-hot max."""

    def forward(self, x: torch.Tensor):
        h = nn.functional.pad(x, (0, _CHANNELS - NUM_BASES)).transpose(1, 2)  # (B, C, L)
        return nn.functional.max_pool1d(h, kernel_size=128, stride=128, ceil_mode=True), None


class _TinyAlphaGenome(nn.Module):
    """nn.Module stand-in for alphagenome_pytorch.AlphaGenome so state names register."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.tower = nn.Linear(2, 2)  # a layer past the cut point: kept in state, not run


@pytest.fixture
def ag_wrapper(mock_alphagenome_cls):  # noqa: F811
    """AlphaGenomeWrapper whose backbone is a small nn.Module with a fixed-bin encoder stub."""
    wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
    wrapper.model = _TinyAlphaGenome(_StubEncoder())
    return wrapper


def _head(pooling: dict, **params) -> dict:
    return {"_target_": _READOUT, "attach": "encoder", "pooling": pooling, **params}


def _attach(wrapper, pooling: dict, num_tracks: int = 1, input_length: int = _MPRA_LENGTH, **params):
    model, _resolved = attach_head(wrapper, _head(pooling, **params), num_tracks=num_tracks, input_length=input_length)
    assert isinstance(model, AttachedHeadModel)
    return model


def _onehot(batch: int, length: int = _MPRA_LENGTH) -> torch.Tensor:
    return torch.randn(batch, length, 4)


class _NoCutModel(BaseModel):
    """Backbone without cut points."""

    def forward(self, x):
        raise NotImplementedError

    def forward_onehot(self, x, species=None):
        raise NotImplementedError

    target_names = ["t"]
    input_length = 100
    bin_size = 1
    output_bins = 1


class TestOutputShape:
    def test_mean_output_shape(self, ag_wrapper):
        model = _attach(ag_wrapper, _MEAN, num_tracks=3)
        assert model.forward_onehot(_onehot(4)).shape == (4, 1, 3)

    def test_flatten_output_shape(self, ag_wrapper):
        pooling = {"_target_": "regrex.models.pooling.FlattenPool", "n_bins": _STUB_BINS}
        model, _ = attach_head(ag_wrapper, _head(pooling), num_tracks=2, input_length=512)  # ceil(512/128) = 4
        assert model.forward_onehot(_onehot(4)).shape == (4, 1, 2)

    def test_integer_forward_matches_shape(self, ag_wrapper):
        model = _attach(ag_wrapper, _MEAN)
        assert model.forward(torch.randint(0, 4, (5, _MPRA_LENGTH))).shape == (5, 1, 1)

    def test_geometry_properties(self, ag_wrapper):
        model = _attach(ag_wrapper, _MEAN)
        assert (model.input_length, model.bin_size, model.output_bins) == (_MPRA_LENGTH, 1, 1)
        assert model.min_input_length == 1  # the full-model AlphaGenome minimum does not apply


class TestTranspose:
    def test_channels_last_reaches_readout(self, ag_wrapper):
        # The stub emits (B, C=1536, T=4). Only after embed() transposes to (B, T, C) do the
        # channels match the readout's in_channels; a missing transpose raises in the head.
        model = _attach(ag_wrapper, _MEAN, num_tracks=2)
        assert model.forward_onehot(_onehot(3)).shape == (3, 1, 2)


class TestReadoutConstruction:
    def test_head_is_scalar_readout_head_sized_from_cut_point(self, ag_wrapper):
        model = _attach(ag_wrapper, _MEAN, num_tracks=2)
        assert isinstance(model.readout, ScalarReadoutHead)
        assert isinstance(model.readout.pooling, MeanPool)
        assert model.readout.in_channels == _CHANNELS
        assert model.readout.head.in_features == _CHANNELS

    def test_auto_bins_size_the_flattened_features(self, ag_wrapper):
        ag_wrapper.model.encoder = _BinnedStubEncoder()
        model, resolved = attach_head(ag_wrapper, _head(_FLATTEN_AUTO), num_tracks=1, input_length=_MPRA_LENGTH)
        assert isinstance(model.readout.pooling, FlattenPool)
        assert model.readout.pooling.n_bins == _MPRA_BINS
        assert model.readout.head.in_features == _CHANNELS * _MPRA_BINS
        assert resolved["pooling"] == {"_target_": "regrex.models.pooling.FlattenPool", "n_bins": _MPRA_BINS}
        assert model.forward_onehot(_onehot(2)).shape == (2, 1, 1)

    def test_mpra_finetuning_config_resolves_to_encoder_bins(self, ag_wrapper):
        with initialize_config_dir(config_dir=str(Path(__file__).parents[2] / "conf"), version_base=None):
            config = compose(config_name="config_finetune_alphagenome_mpra")

        model, resolved = attach_head(
            ag_wrapper, config.finetuning.adapter, num_tracks=1, input_length=config.data.input_length
        )

        assert isinstance(model.readout.pooling, FlattenPool)
        assert resolved["pooling"]["n_bins"] == _MPRA_BINS
        assert isinstance(model.readout.head, nn.Sequential)
        assert model.readout.head[0].in_features == _CHANNELS * _MPRA_BINS

    def test_mlp_head_is_sequential(self, ag_wrapper):
        model = _attach(ag_wrapper, _MEAN, num_tracks=2, hidden_sizes=[64])
        assert isinstance(model.readout.head, nn.Sequential)
        assert model.forward_onehot(_onehot(3)).shape == (3, 1, 2)

    def test_rejects_non_strategy_pooling(self, ag_wrapper):
        with pytest.raises(ValueError, match="PoolingStrategy"):
            attach_head(
                ag_wrapper,
                {"_target_": _READOUT, "attach": "encoder", "pooling": "mean"},
                num_tracks=1,
                input_length=_MPRA_LENGTH,
            )

    def test_rejects_bad_activation(self, ag_wrapper):
        with pytest.raises(ValueError, match="activation"):
            _attach(ag_wrapper, _MEAN, activation="tanh")


class TestAutoResolution:
    @pytest.mark.parametrize(("input_length", "n_bins"), [(_MPRA_LENGTH, 3), (400, 4)])
    def test_auto_is_ceil_of_cut_bins(self, input_length, n_bins):
        resolved = resolve_head_config(_head(_FLATTEN_AUTO), AlphaGenomeWrapper, input_length=input_length)
        assert resolved["pooling"]["n_bins"] == n_bins

    def test_explicit_mismatch_raises_flatten_message(self):
        explicit = {"_target_": "regrex.models.pooling.FlattenPool", "n_bins": 2}
        with pytest.raises(ValueError, match=r"FlattenPool is fixed-length: input_bins \(3\) must equal n_bins \(2\)"):
            resolve_head_config(_head(explicit), AlphaGenomeWrapper, input_length=_MPRA_LENGTH)

    def test_missing_length_for_auto_names_the_remedy(self):
        with pytest.raises(ValueError, match="needs the input length to resolve n_bins: auto; pass input_length"):
            resolve_head_config(_head(_FLATTEN_AUTO), AlphaGenomeWrapper, input_length=None)

    def test_cut_point_head_needs_length_to_build(self, ag_wrapper):
        with pytest.raises(ValueError, match="takes the input length from the data"):
            attach_head(ag_wrapper, _head(_MEAN), num_tracks=1, input_length=None)

    def test_auto_only_for_declared_auto_params(self):
        with pytest.raises(ValueError, match="'output_bins' cannot be 'auto'"):
            resolve_head_config(_head({**_ADAPTIVE, "output_bins": "auto"}), AlphaGenomeWrapper, input_length=281)

    def test_resolved_config_is_a_plain_copy(self):
        head = _head(_FLATTEN_AUTO)
        resolve_head_config(head, AlphaGenomeWrapper, input_length=_MPRA_LENGTH)
        assert head["pooling"]["n_bins"] == "auto"


class TestCompositionChecks:
    def test_head_without_cut_point_raises(self):
        with pytest.raises(
            ValueError, match=r"needs a backbone with an 'encoder' cut point; _NoCutModel declares \('output',\)"
        ):
            resolve_head_config(_head(_MEAN), _NoCutModel, input_length=100)

    def test_generic_head_needs_a_cut_point(self):
        with pytest.raises(ValueError, match="attaches at a backbone cut point; set 'attach'"):
            resolve_head_config({"_target_": _READOUT, "pooling": _MEAN}, AlphaGenomeWrapper, input_length=100)

    def test_adapter_rejects_other_backbones(self):
        head = {"_target_": "regrex.models.head_adapters.AlphaGenomeAdapter"}
        with pytest.raises(ValueError, match=r"AlphaGenomeAdapter accepts \('AlphaGenomeWrapper',\) backbones"):
            resolve_head_config(head, _NoCutModel, input_length=100)

    def test_missing_target_rejected_with_current_guidance(self) -> None:
        """A head block without ``_target_`` fails with retraining guidance, not a changelog pointer."""
        with pytest.raises(ValueError, match="retrain it with a current head block") as excinfo:
            resolve_head_config({"model_type": "alphagenome"}, AlphaGenomeWrapper, input_length=100)
        assert "CHANGELOG" not in str(excinfo.value)

    def test_alphagenome_minimum_applies_at_output_not_at_encoder(self, ag_wrapper):
        resolve_head_config(_head(_FLATTEN_AUTO), AlphaGenomeWrapper, input_length=_MPRA_LENGTH)  # no error
        ag_wrapper._input_length = _MPRA_LENGTH
        with pytest.raises(ValueError, match="below the architectural minimum 2048 bp"):
            check_model_geometry(ag_wrapper)


class TestModelConstraints:
    def test_one_message_lists_every_violation(self):
        constraints = ModelConstraints("scalar", bin_size=1, min_input_length=500, input_length_multiple=64)
        with pytest.raises(ValueError) as error:
            constraints.check(input_length=100, bin_size=2, output_bins=3, subject="Toy")
        message = str(error.value)
        assert message.startswith("Invalid geometry for Toy:")
        for fragment in ("below the architectural minimum 500 bp", "multiple of 64 bp", "fixed at 1", "must be 1"):
            assert fragment in message

    def test_profile_crop_rule(self):
        profile = ModelConstraints("profile")
        assert profile.violations(input_length=1024, bin_size=128, output_bins=8) == []
        (problem,) = profile.violations(input_length=896, bin_size=128, output_bins=8)
        assert "exceeds input_length // bin_size = 7" in problem

    def test_profile_output_needs_whole_input_bins(self):
        """A cropped binned output has no shared grid over a partial trailing bin (Enformer pads 2049 bp to 17 bins)."""
        (problem,) = ModelConstraints("profile").violations(input_length=2049, bin_size=128, output_bins=7)
        assert "not a multiple of bin_size=128" in problem
        assert ModelConstraints("profile").violations(input_length=2049, bin_size=128, output_bins=None) == []

    def test_derived_bins_skip_output_rules(self):
        assert ModelConstraints("profile").violations(input_length=281, bin_size=128, output_bins=None) == []

    def test_rejects_unknown_geometry(self):
        with pytest.raises(ValueError, match="output_geometry"):
            ModelConstraints("binned")  # type: ignore[arg-type]


class TestAdaptivePoolingContentMask:
    def test_adaptive_pooling_is_the_only_mask_consumer(self, ag_wrapper):
        adaptive = _attach(ag_wrapper, _ADAPTIVE)
        mean = _attach(ag_wrapper, _MEAN)
        assert adaptive.consumes_content_mask is True
        assert mean.consumes_content_mask is False

    @pytest.mark.parametrize("padding_value", [0.0, 0.25, 1.0])
    def test_scalar_prediction_is_padding_invariant(self, ag_wrapper, padding_value):
        torch.manual_seed(7)
        ag_wrapper.model.encoder = _BinnedStubEncoder()
        model = _attach(ag_wrapper, _ADAPTIVE, num_tracks=2)
        indices = torch.full((1, _MPRA_LENGTH), NUC_TO_IDX["A"])
        indices[:, -1] = NUC_TO_IDX["C"]
        content = indices_to_onehot(indices)

        pooled_features = []
        hook = model.readout.pooling.register_forward_hook(
            lambda _module, _inputs, output: pooled_features.append(output)
        )
        predictions = [model.forward_onehot(content)]
        for frame_length in (_MPRA_LENGTH, 512, 1024):
            left_padding = (frame_length - _MPRA_LENGTH) // 2
            frame = torch.full((1, frame_length, NUM_BASES), padding_value)
            frame[:, left_padding : left_padding + _MPRA_LENGTH] = content
            mask = torch.zeros(1, frame_length, dtype=torch.bool)
            mask[:, left_padding : left_padding + _MPRA_LENGTH] = True
            predictions.append(model.forward_onehot(frame, content_mask=mask))
        hook.remove()

        for features in pooled_features:
            torch.testing.assert_close(
                features.reshape(1, 2, _CHANNELS)[:, :, NUC_TO_IDX["C"]],
                torch.tensor([[0.0, 0.5]]),
            )
            torch.testing.assert_close(features, pooled_features[0])
        for prediction in predictions[1:]:
            torch.testing.assert_close(prediction, predictions[0], rtol=1e-6, atol=1e-7)

    def test_predict_on_design_forwards_mask_and_honors_fill_override(self, ag_wrapper):
        torch.manual_seed(7)
        ag_wrapper.model.encoder = _BinnedStubEncoder()
        model = _attach(ag_wrapper, _ADAPTIVE, num_tracks=2, input_length=_TEST_INPUT)
        indices = torch.full((1, _MPRA_LENGTH), NUC_TO_IDX["A"])
        indices[:, -1] = NUC_TO_IDX["C"]
        content = indices_to_onehot(indices)
        design = content.permute(0, 2, 1)

        encoder_lengths = []
        hook = ag_wrapper.model.encoder.register_forward_pre_hook(
            lambda _module, inputs: encoder_lengths.append(inputs[0].shape[1])
        )
        direct = model.forward_onehot(content)
        default = model.predict_on_design(design, fill=FillConfig(strategy="N"))
        exclude = model.predict_on_design(
            design,
            fill=FillConfig(strategy="pad_token", include_fill_in_signal=False),
        )
        model.predict_on_design(
            design,
            fill=FillConfig(strategy="N", include_fill_in_signal=True),
        )
        hook.remove()

        torch.testing.assert_close(default, direct[:, 0], rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(exclude, direct[:, 0], rtol=1e-6, atol=1e-7)
        assert encoder_lengths == [_MPRA_LENGTH, _MPRA_LENGTH, _MPRA_LENGTH, model.input_length]

    def test_mixed_lengths_preserve_order_and_gradients(self, ag_wrapper):
        torch.manual_seed(7)
        ag_wrapper.model.encoder = _BinnedStubEncoder()
        model = _attach(ag_wrapper, _ADAPTIVE, num_tracks=2, input_length=1024)
        lengths = [_MPRA_LENGTH, 128, 513, _MPRA_LENGTH]
        contents = []
        for length, terminal_base in zip(lengths, ("C", "G", "T", "G"), strict=True):
            indices = torch.full((1, length), NUC_TO_IDX["A"])
            indices[:, -1] = NUC_TO_IDX[terminal_base]
            contents.append(indices_to_onehot(indices).requires_grad_())
        expected = torch.cat([model.forward_onehot(content) for content in contents])
        expected.sum().backward()

        frame_length = 1024
        frame = torch.full((len(lengths), frame_length, NUM_BASES), 0.25)
        mask = torch.zeros(len(lengths), frame_length, dtype=torch.bool)
        for sample_index, (length, content) in enumerate(zip(lengths, contents, strict=True)):
            start = (frame_length - length) // 2
            frame[sample_index, start : start + length] = content.detach()[0]
            mask[sample_index, start : start + length] = True
        frame.requires_grad_()

        encoder_shapes = []
        hook = ag_wrapper.model.encoder.register_forward_pre_hook(
            lambda _module, inputs: encoder_shapes.append(tuple(inputs[0].shape))
        )
        actual = model.forward_onehot(frame, content_mask=mask)
        hook.remove()
        torch.testing.assert_close(actual, expected)
        assert encoder_shapes == [(1, 128, NUM_BASES), (2, _MPRA_LENGTH, NUM_BASES), (1, 513, NUM_BASES)]

        actual.sum().backward()
        assert frame.grad is not None
        assert torch.isfinite(frame.grad).all()
        assert torch.count_nonzero(frame.grad[mask]) > 0
        torch.testing.assert_close(frame.grad[~mask], torch.zeros_like(frame.grad[~mask]))
        for sample_index, content in enumerate(contents):
            assert content.grad is not None
            torch.testing.assert_close(frame.grad[sample_index, mask[sample_index]], content.grad[0])

    def test_integer_forward_extracts_content_before_encoding(self, ag_wrapper):
        ag_wrapper.model.encoder = _BinnedStubEncoder()
        model = _attach(ag_wrapper, _ADAPTIVE, input_length=512)
        content = torch.full((1, _MPRA_LENGTH), NUC_TO_IDX["A"])
        content[:, -1] = NUC_TO_IDX["C"]
        frame = torch.full((1, 512), PADDING_INDEX)
        start = (frame.size(1) - _MPRA_LENGTH) // 2
        frame[:, start : start + _MPRA_LENGTH] = content

        torch.testing.assert_close(
            model.forward(frame, content_mask=frame != PADDING_INDEX),
            model.forward(content),
        )

    def test_invalid_bp_mask_or_cut_geometry_fails_clearly(self, ag_wrapper):
        ag_wrapper.model.encoder = _BinnedStubEncoder()
        model = _attach(ag_wrapper, _ADAPTIVE)
        sequences = _onehot(1)
        mask = torch.ones(1, _MPRA_LENGTH, dtype=torch.bool)
        with pytest.raises(ValueError, match="content_mask shape"):
            model.forward_onehot(sequences, content_mask=mask[:, :-1])
        with pytest.raises(ValueError, match="dtype bool"):
            model.forward_onehot(sequences, content_mask=mask.float())
        with pytest.raises(ValueError, match="non-empty"):
            model.forward_onehot(sequences, content_mask=torch.zeros_like(mask))
        disjoint = torch.zeros_like(mask)
        disjoint[:, 0] = True
        disjoint[:, -1] = True
        with pytest.raises(ValueError, match="centered contiguous"):
            model.forward_onehot(sequences, content_mask=disjoint)
        ag_wrapper.model.encoder = _StubEncoder(out_bins=4)
        with pytest.raises(ValueError, match=r"cut point 'encoder' returned 4 bins for L=281; expected ceil"):
            model.forward_onehot(sequences, content_mask=mask)


class TestGradientFlow:
    def test_forward_onehot_preserves_gradients(self, ag_wrapper):
        model = _attach(ag_wrapper, _MEAN)
        x = _onehot(2).requires_grad_(True)
        model.forward_onehot(x).sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        assert torch.count_nonzero(x.grad) > 0


class TestStateAndFreezing:
    def test_state_dict_names(self, ag_wrapper):
        model = _attach(ag_wrapper, _MEAN, hidden_sizes=[8])
        assert list(model.state_dict()) == [
            "base_model.model.encoder.proj.weight",
            "base_model.model.encoder.proj.bias",
            "base_model.model.tower.weight",
            "base_model.model.tower.bias",
            "readout.head.0.weight",
            "readout.head.0.bias",
            "readout.head.3.weight",
            "readout.head.3.bias",
        ]

    def test_freezing_groups(self, ag_wrapper):
        structure = _attach(ag_wrapper, _MEAN).freezing_structure
        assert structure == {
            "backbone": ["base_model.model.encoder"],
            "encoder": ["base_model.model.encoder"],
            "head": ["readout"],
        }

    def test_freezing_paths_resolve_to_modules(self, ag_wrapper):
        model = _attach(ag_wrapper, _MEAN)
        named = dict(model.named_modules())
        for paths in model.freezing_structure.values():
            for path in paths:
                assert path in named

    def test_two_stage_groups_select_head_then_encoder(self, ag_wrapper):
        """config_finetune_alphagenome_mpra: Stage 1 [head], Stage 2 adds [encoder]; layers past the cut stay frozen."""
        model = _attach(ag_wrapper, _MEAN, hidden_sizes=[8])

        def trainable() -> set[str]:
            return {name for name, parameter in model.named_parameters() if parameter.requires_grad}

        apply_freezing_config(model, {"unfreeze_groups": ["head"]})
        assert trainable() == {name for name, _ in model.named_parameters() if name.startswith("readout.")}
        unfreeze_named_groups(model, ["encoder"])
        assert trainable() == {
            name for name, _ in model.named_parameters() if name.startswith(("readout.", "base_model.model.encoder."))
        }

    def test_attached_model_uses_cut_point_not_output_head(self, ag_wrapper):
        model = _attach(ag_wrapper, _ADAPTIVE)
        assert isinstance(model.readout.pooling, AdaptiveAvgPoolFlatten)
        assert model.base_model is ag_wrapper
