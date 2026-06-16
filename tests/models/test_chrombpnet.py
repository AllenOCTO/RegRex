"""Tests for ChromBPNetModel.

Coverage:
- Model instantiation and properties
- Forward pass shapes (integer and one-hot paths)
- forward_counts and forward_full
- Gradient flow through forward_onehot (design path)
- Architecture parameter constraints
- Keras h5 weight loading (mocked h5py)
- _compute_output_length helper
- BaseModel interface compliance
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.models.chrombpnet import (
    ChromBPNetModel,
    _compute_output_length,
    _load_conv1d_weights,
    _load_linear_weights,
    create_chrombpnet,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _minimal_kwargs(**overrides) -> dict:
    """Minimal ChromBPNetModel kwargs for fast tests (tiny architecture)."""
    defaults = {
        "filters": 16,
        "n_dil_layers": 2,
        "input_length": 256,
        "output_length": _compute_output_length(256, 21, 2, 75),
        "first_conv_kernel_size": 21,
        "profile_kernel_size": 75,
        "target_names": ["ATAC"],
    }
    defaults.update(overrides)
    return defaults


def _default_kwargs(**overrides) -> dict:
    """Default ENCODE-scale ChromBPNetModel kwargs (reduced filters for speed)."""
    defaults = {
        "filters": 32,
        "n_dil_layers": 8,
        "input_length": 2114,
        "output_length": _compute_output_length(2114, 21, 8, 75),
        "first_conv_kernel_size": 21,
        "profile_kernel_size": 75,
        "target_names": ["K562-ATAC"],
    }
    defaults.update(overrides)
    return defaults


@pytest.fixture
def minimal_model() -> ChromBPNetModel:
    return ChromBPNetModel(**_minimal_kwargs())


@pytest.fixture
def default_model() -> ChromBPNetModel:
    return ChromBPNetModel(**_default_kwargs())


# ---------------------------------------------------------------------------
# Helpers for computed output length
# ---------------------------------------------------------------------------


class TestComputeOutputLength:
    def test_default_encode_params(self):
        # Standard ENCODE ChromBPNet: input=2114, n=8, first_ks=21, prof_ks=75 → 1000
        result = _compute_output_length(2114, 21, 8, 75)
        assert result == 1000

    def test_reduction_per_layer(self):
        # Manual: 256 - 20 (first_conv) - 4 - 8 (2 dil layers) - 74 (profile) = 150
        result = _compute_output_length(256, 21, 2, 75)
        assert result == 256 - 20 - (4 + 8) - 74

    def test_single_dil_layer(self):
        result = _compute_output_length(200, 21, 1, 75)
        assert result == 200 - 20 - 4 - 74


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


class TestInitialization:
    def test_basic_init(self, minimal_model):
        assert minimal_model is not None
        assert isinstance(minimal_model, BaseModel)

    def test_target_names(self, minimal_model):
        assert minimal_model.target_names == ["ATAC"]

    def test_multi_track(self):
        model = ChromBPNetModel(**_minimal_kwargs(target_names=["ATAC", "DNase"]))
        assert model.num_tracks == 2
        assert len(model.target_names) == 2

    def test_dil_conv_count(self, minimal_model):
        assert len(minimal_model.dil_convs) == _minimal_kwargs()["n_dil_layers"]

    def test_properties(self, minimal_model):
        kwargs = _minimal_kwargs()
        assert minimal_model.input_length == kwargs["input_length"]
        assert minimal_model.output_bins == kwargs["output_length"]
        assert minimal_model.bin_size == 1
        assert minimal_model.num_tracks == 1

    def test_output_bins_matches_compute(self, default_model):
        expected = _compute_output_length(2114, 21, 8, 75)
        assert default_model.output_bins == expected

    def test_freezing_structure_keys(self, minimal_model):
        keys = set(minimal_model.freezing_structure)
        assert {"backbone", "conv_blocks", "profile_head", "counts_head"} <= keys


# ---------------------------------------------------------------------------
# Forward pass — shapes
# ---------------------------------------------------------------------------


class TestForwardShapes:
    def test_forward_integer_input(self, minimal_model):
        kwargs = _minimal_kwargs()
        B, L = 2, kwargs["input_length"]
        x = torch.randint(0, 4, (B, L))
        out = minimal_model.forward(x)
        assert out.shape == (B, kwargs["output_length"], 1), f"Unexpected shape: {out.shape}"

    def test_forward_onehot_shape(self, minimal_model):
        kwargs = _minimal_kwargs()
        B, L = 3, kwargs["input_length"]
        x = torch.rand(B, L, 4)
        out = minimal_model.forward_onehot(x)
        assert out.shape == (B, kwargs["output_length"], 1)

    def test_forward_counts_shape(self, minimal_model):
        kwargs = _minimal_kwargs()
        B, L = 2, kwargs["input_length"]
        x = torch.rand(B, L, 4)
        counts = minimal_model.forward_counts(x)
        assert counts.shape == (B, 1)

    def test_forward_full_shapes(self, minimal_model):
        kwargs = _minimal_kwargs()
        B, L = 2, kwargs["input_length"]
        x = torch.rand(B, L, 4)
        profile, counts = minimal_model.forward_full(x)
        assert profile.shape == (B, kwargs["output_length"], 1)
        assert counts.shape == (B, 1)

    def test_multi_track_output_shape(self):
        model = ChromBPNetModel(**_minimal_kwargs(target_names=["ATAC", "DNase"]))
        kwargs = _minimal_kwargs(target_names=["ATAC", "DNase"])
        B, L = 2, kwargs["input_length"]
        x = torch.rand(B, L, 4)
        out = model.forward_onehot(x)
        assert out.shape == (B, kwargs["output_length"], 2)

    def test_batch_size_one(self, minimal_model):
        kwargs = _minimal_kwargs()
        x = torch.randint(0, 4, (1, kwargs["input_length"]))
        out = minimal_model.forward(x)
        assert out.shape[0] == 1

    def test_default_scale_model(self, default_model):
        kwargs = _default_kwargs()
        B, L = 1, kwargs["input_length"]
        x = torch.randint(0, 4, (B, L))
        out = default_model.forward(x)
        assert out.shape == (B, 1000, 1)

    def test_forward_channels_first_onehot(self, minimal_model):
        """forward() must accept (B, 4, L) channels-first one-hot from tangermeme."""
        kwargs = _minimal_kwargs()
        B, L = 2, kwargs["input_length"]
        x = torch.zeros(B, 4, L)
        x[:, 0, :] = 1.0  # all-A one-hot
        out = minimal_model.forward(x)
        assert out.shape == (B, kwargs["output_length"], 1)


# ---------------------------------------------------------------------------
# Gradient flow (design path)
# ---------------------------------------------------------------------------


class TestGradientFlow:
    def test_forward_onehot_has_gradients(self, minimal_model):
        """forward_onehot must preserve gradients for Ledidi-style optimization."""
        kwargs = _minimal_kwargs()
        x = torch.rand(1, kwargs["input_length"], 4, requires_grad=True)
        out = minimal_model.forward_onehot(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert not torch.all(x.grad == 0), "All gradients are zero — likely a detach in forward_onehot"

    def test_forward_onehot_no_detach(self, minimal_model):
        """Verify the computation graph is attached (no .detach() in forward)."""
        kwargs = _minimal_kwargs()
        x = torch.rand(1, kwargs["input_length"], 4, requires_grad=True)
        out = minimal_model.forward_onehot(x)
        assert out.requires_grad, "Output does not require grad — gradient flow is broken"


# ---------------------------------------------------------------------------
# factory function
# ---------------------------------------------------------------------------


class TestCreateChrombpnet:
    def test_create_factory(self):
        kwargs = _minimal_kwargs()
        model = create_chrombpnet(**kwargs)
        assert isinstance(model, ChromBPNetModel)
        assert model.target_names == kwargs["target_names"]

    def test_species_list_ignored(self):
        """species_list is accepted but ignored (API parity with other factories)."""
        kwargs = _minimal_kwargs()
        model = create_chrombpnet(species_list=["human"], **kwargs)
        assert isinstance(model, ChromBPNetModel)


# ---------------------------------------------------------------------------
# Keras h5 weight loading helpers
# ---------------------------------------------------------------------------


class TestWeightLoaders:
    def test_load_conv1d_weights_kernel_only(self):
        conv = torch.nn.Conv1d(4, 8, kernel_size=3, padding=0)
        # Keras shape: (kernel_size, in, out)
        kernel = np.random.randn(3, 4, 8).astype(np.float32)
        _load_conv1d_weights(conv, {"kernel": kernel})
        # Expected PyTorch weight: (out, in, kernel_size)
        torch.testing.assert_close(
            conv.weight.data,
            torch.from_numpy(np.transpose(kernel, (2, 1, 0))),
        )

    def test_load_conv1d_weights_with_bias(self):
        conv = torch.nn.Conv1d(4, 8, kernel_size=3, padding=0)
        kernel = np.random.randn(3, 4, 8).astype(np.float32)
        bias = np.random.randn(8).astype(np.float32)
        _load_conv1d_weights(conv, {"kernel": kernel, "bias": bias})
        torch.testing.assert_close(conv.bias.data, torch.from_numpy(bias))

    def test_load_linear_weights(self):
        linear = torch.nn.Linear(16, 1)
        # Keras Dense kernel shape: (in, out) = (16, 1)
        kernel = np.random.randn(16, 1).astype(np.float32)
        bias = np.random.randn(1).astype(np.float32)
        _load_linear_weights(linear, {"kernel": kernel, "bias": bias})
        torch.testing.assert_close(linear.weight.data, torch.from_numpy(kernel.T))
        torch.testing.assert_close(linear.bias.data, torch.from_numpy(bias))


# ---------------------------------------------------------------------------
# from_keras_h5 (mocked)
# ---------------------------------------------------------------------------


def _make_mock_h5(
    nobias: bool = True,
    filters: int = 16,
    n_dil_layers: int = 2,
    input_length: int = 256,
    first_conv_kernel_size: int = 21,
    profile_kernel_size: int = 75,
) -> MagicMock:
    """Build a minimal mock h5py.File for testing from_keras_h5."""
    prefix = "wo_bias_bpnet" if nobias else "bpnet"
    prof_layer = "wo_bias_bpnet_prof_out_precrop" if nobias else "prof_out_precrop"
    count_layer = "wo_bias_bpnet_logcount_predictions" if nobias else "logcount_predictions"

    # Build weight arrays
    def make_conv_kernel(ks, in_ch, out_ch):
        return np.random.randn(ks, in_ch, out_ch).astype(np.float32)

    def make_conv_bias(out_ch):
        return np.zeros(out_ch, dtype=np.float32)

    layer_data: dict[str, dict] = {}

    # First conv
    first_key = f"{prefix}_1st_conv"
    layer_data[first_key] = {
        "kernel": make_conv_kernel(first_conv_kernel_size, 4, filters),
        "bias": make_conv_bias(filters),
    }

    # Dilated conv layers
    for i in range(1, n_dil_layers + 1):
        key = f"{prefix}_{i}conv"
        layer_data[key] = {
            "kernel": make_conv_kernel(3, filters, filters),
            "bias": make_conv_bias(filters),
        }

    # Profile conv
    layer_data[prof_layer] = {
        "kernel": make_conv_kernel(profile_kernel_size, filters, 1),
        "bias": make_conv_bias(1),
    }

    # Count dense
    layer_data[count_layer] = {
        "kernel": np.random.randn(filters, 1).astype(np.float32),
        "bias": np.zeros(1, dtype=np.float32),
    }

    return layer_data


class TestFromKerasH5:
    def test_missing_h5py_raises_import_error(self, tmp_path):
        h5_path = tmp_path / "model.h5"
        h5_path.touch()

        with patch.dict("sys.modules", {"h5py": None}):
            with pytest.raises(ImportError, match="h5py"):
                ChromBPNetModel.from_keras_h5(h5_path, ["ATAC"])

    def test_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ChromBPNetModel.from_keras_h5(tmp_path / "nonexistent.h5", ["ATAC"])

    def test_from_keras_h5_nobias(self, tmp_path, monkeypatch):
        """from_keras_h5 loads architecture from weight shapes and copies weights."""
        kwargs = {
            "nobias": True,
            "filters": 16,
            "n_dil_layers": 2,
            "input_length": 256,
            "first_conv_kernel_size": 21,
            "profile_kernel_size": 75,
        }
        mock_weights = _make_mock_h5(**kwargs)

        monkeypatch.setattr(
            "enhancerdesigner.models.chrombpnet._read_keras_weights",
            lambda _f: mock_weights,
        )
        monkeypatch.setattr(
            "enhancerdesigner.models.chrombpnet._infer_input_length",
            lambda _f: 256,
        )

        h5_path = tmp_path / "dummy.h5"
        h5_path.touch()  # file must exist for the FileNotFoundError guard

        with patch("h5py.File") as mock_h5_cls:
            mock_file = MagicMock()
            mock_h5_cls.return_value.__enter__.return_value = mock_file

            model = ChromBPNetModel.from_keras_h5(h5_path, ["ATAC"])

        assert isinstance(model, ChromBPNetModel)
        assert model.input_length == 256
        assert model.output_bins == _compute_output_length(256, 21, 2, 75)
        assert model.target_names == ["ATAC"]
        # Verify first_conv weights were loaded (kernel shape should match)
        expected_w = np.transpose(mock_weights["wo_bias_bpnet_1st_conv"]["kernel"], (2, 1, 0))
        torch.testing.assert_close(
            model.first_conv.weight.data,
            torch.from_numpy(expected_w),
        )

    def test_from_keras_h5_wrong_prefix_raises(self, tmp_path, monkeypatch):
        """nobias=True but file has bpnet_ prefix → clear error."""
        mock_weights = _make_mock_h5(nobias=False)  # has bpnet_ prefix

        monkeypatch.setattr(
            "enhancerdesigner.models.chrombpnet._read_keras_weights",
            lambda _f: mock_weights,
        )
        monkeypatch.setattr(
            "enhancerdesigner.models.chrombpnet._infer_input_length",
            lambda _f: 256,
        )

        h5_path = tmp_path / "dummy.h5"
        h5_path.touch()  # file must exist for the FileNotFoundError guard

        with patch("h5py.File") as mock_h5_cls:
            mock_file = MagicMock()
            mock_h5_cls.return_value.__enter__.return_value = mock_file

            with pytest.raises(ValueError, match="wo_bias_bpnet_1st_conv"):
                ChromBPNetModel.from_keras_h5(h5_path, ["ATAC"], nobias=True)


# ---------------------------------------------------------------------------
# from_pretrained
# ---------------------------------------------------------------------------


class TestFromPretrained:
    def test_from_pretrained_delegates_to_model_zoo(self, monkeypatch):
        """from_pretrained should call load_model with the given model_name."""
        mock_model = MagicMock(spec=ChromBPNetModel)
        mock_load = MagicMock(return_value=mock_model)
        monkeypatch.setattr("enhancerdesigner.models.model_zoo.load_model", mock_load)
        # Patch the import inside from_pretrained
        import enhancerdesigner.models.chrombpnet as cbpnet_module

        monkeypatch.setattr(
            cbpnet_module,
            "ChromBPNetModel",
            type(
                "ChromBPNetModel",
                (ChromBPNetModel,),
                {
                    "from_pretrained": classmethod(
                        lambda cls, model_name="chrombpnet-H1ESC-ATAC-fold0", **kwargs: mock_load(model_name)
                    )
                },
            ),
        )

        result = ChromBPNetModel.from_pretrained.__func__(ChromBPNetModel, "chrombpnet-H1ESC-ATAC-fold0")
        # The important thing is that load_model was called with the right name
        mock_load.assert_called_once_with("chrombpnet-H1ESC-ATAC-fold0")
        assert result is mock_model

    def test_from_pretrained_extra_kwargs_ignored(self, monkeypatch):
        """Hydra API-parity kwargs (bin_size, input_length, …) are silently ignored."""
        mock_model = MagicMock(spec=ChromBPNetModel)
        mock_load = MagicMock(return_value=mock_model)

        with patch("enhancerdesigner.models.model_zoo.load_model", mock_load):
            result = ChromBPNetModel.from_pretrained(
                "chrombpnet-H1ESC-ATAC-fold0",
                bin_size=1,
                input_length=2114,
                output_bins=1000,
            )
        mock_load.assert_called_once_with("chrombpnet-H1ESC-ATAC-fold0")
        assert result is mock_model
