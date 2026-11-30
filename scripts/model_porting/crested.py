"""Port a CRESTED Keras model to a RegRex PyTorch Lightning checkpoint.

Both the architecture *and* its hyperparameters (filter counts, kernel sizes,
layer counts, BatchNorm eps/momentum, dropout rate) are *derived by introspecting
the loaded Keras model*, so no architecture YAML is required. Per-architecture
weight transfer is dispatched through a registry keyed by CRESTED zoo name; add a
new ``@register_porter("<zoo_name>", detector=...)`` function to support another
architecture.

Activation choices (e.g. GELU/ReLU/Softplus for ``dilated_cnn``) follow the
CRESTED zoo defaults for the architecture — any mismatch is caught loudly by the
output-equivalence check in ``validate``.

See ``scripts/port_and_load_deeppbmc.py`` for an end-to-end usage example.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch

from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUM_BASES

logger = setup_logger(__name__)

DEFAULT_DROPOUT = 0.1  # CRESTED zoo default; used when no Dropout layer is present


# ---------------------------------------------------------------------------
# Architecture porter registry
# ---------------------------------------------------------------------------
@dataclass
class PortedModel:
    """A RegRex model built and populated from a Keras model."""

    model: BaseModel
    model_config: dict[str, Any]


# A porter takes (keras_model, target_names) and returns a populated PortedModel.
PorterFn = Callable[[Any, list[str]], PortedModel]
# A detector inspects a Keras model and returns True if this porter applies.
DetectorFn = Callable[[Any], bool]


@dataclass
class _Porter:
    port: PorterFn
    detect: DetectorFn


_ZOO_PORTERS: dict[str, _Porter] = {}


def register_porter(name: str, detector: DetectorFn) -> Callable[[PorterFn], PorterFn]:
    """Register a per-architecture porter (and its layer-signature detector) under its CRESTED zoo name."""

    def decorator(fn: PorterFn) -> PorterFn:
        _ZOO_PORTERS[name] = _Porter(port=fn, detect=detector)
        return fn

    return decorator


def get_porter(name: str) -> PorterFn:
    """Look up a porter by CRESTED zoo name, erroring with the supported set."""
    if name not in _ZOO_PORTERS:
        supported = ", ".join(sorted(_ZOO_PORTERS)) or "(none registered)"
        msg = f"Unsupported architecture '{name}'. Supported: {supported}"
        logger.error(msg)
        raise ValueError(msg)
    return _ZOO_PORTERS[name].port


def infer_architecture(keras_model: Any) -> str:
    """Infer the CRESTED zoo architecture by inspecting the Keras model's layers.

    Returns the single matching registered architecture name, erroring if zero or
    more than one porter's detector matches.
    """
    matches = [name for name, porter in _ZOO_PORTERS.items() if porter.detect(keras_model)]
    if len(matches) != 1:
        layer_names = [layer.name for layer in keras_model.layers]
        msg = (
            f"Could not infer a unique architecture (matched: {matches or 'none'}). "
            f"Pass --architecture explicitly. Keras layers: {layer_names}"
        )
        logger.error(msg)
        raise ValueError(msg)
    return matches[0]


# ---------------------------------------------------------------------------
# Keras introspection helpers
# ---------------------------------------------------------------------------
def _layers_by_name(keras_model: Any) -> dict[str, Any]:
    return {layer.name: layer for layer in keras_model.layers}


def _conv_kernel_to_torch(kernel: np.ndarray) -> torch.Tensor:
    """Convert a Keras conv1d kernel ``[W, in, out]`` to PyTorch ``[out, in, W]``."""
    return torch.tensor(kernel).permute(2, 1, 0)


def _load_bn(pt_bn: torch.nn.Module, keras_weights: list[np.ndarray]) -> None:
    """Copy Keras BatchNorm weights ``[gamma, beta, mean, var]`` into a PyTorch BN."""
    gamma, beta, mean, var = keras_weights
    pt_bn.weight.data = torch.tensor(gamma)
    pt_bn.bias.data = torch.tensor(beta)
    pt_bn.running_mean.data = torch.tensor(mean)
    pt_bn.running_var.data = torch.tensor(var)


def _bn_config(keras_bn: Any) -> dict[str, Any]:
    """Build a Hydra BatchNorm1d config from a Keras BatchNormalization layer."""
    cfg = keras_bn.get_config()
    return {
        "_target_": "torch.nn.BatchNorm1d",
        # Keras BN updates moving = m*moving + (1-m)*batch; PyTorch BN updates
        # running = (1-m')*running + m'*batch, so the PyTorch momentum is m' = 1 - m.
        "momentum": 1.0 - float(cfg["momentum"]),
        "eps": float(cfg["epsilon"]),
    }


def _first_dropout_rate(layers: dict[str, Any], default: float = DEFAULT_DROPOUT) -> float:
    """Return the rate of the first Dropout layer found, or a default if none exist."""
    for layer in layers.values():
        if type(layer).__name__ == "Dropout":
            return float(layer.get_config()["rate"])
    return default


# Keras dense-head activation name -> RegRex activation config (None means linear/identity).
# CRESTED dilated_cnn heads differ only here: softplus for peak-height regression
# (e.g. DeepBICCN2), linear for raw-count models (e.g. DeepBICCN).
_KERAS_ACTIVATION_TO_TORCH: dict[str, dict[str, Any] | None] = {
    "linear": None,
    "relu": {"_target_": "torch.nn.ReLU"},
    "gelu": {"_target_": "torch.nn.GELU"},
    "softplus": {"_target_": "torch.nn.Softplus"},
    "sigmoid": {"_target_": "torch.nn.Sigmoid"},
    "tanh": {"_target_": "torch.nn.Tanh"},
}


def _output_activation_config(dense_layer: Any) -> dict[str, Any] | None:
    """Map the Keras dense-head activation to a RegRex activation config (None = linear).

    The output activation is *derived* rather than assumed: published dilated_cnn
    models share one topology but differ in the head activation, so hardcoding it
    silently mis-ports whichever model doesn't match.
    """
    name = dense_layer.get_config().get("activation", "linear")
    if name not in _KERAS_ACTIVATION_TO_TORCH:
        supported = ", ".join(sorted(_KERAS_ACTIVATION_TO_TORCH))
        msg = f"Unsupported dense_out activation '{name}'. Add it to _KERAS_ACTIVATION_TO_TORCH (have: {supported})"
        logger.error(msg)
        raise ValueError(msg)
    return _KERAS_ACTIVATION_TO_TORCH[name]


# ---------------------------------------------------------------------------
# dilated_cnn
# ---------------------------------------------------------------------------
_DILATED_CONV_RE = re.compile(r"^bpnet_(\d+)conv$")
_BPNET_LAYER_RE = re.compile(r"^bpnet_\d+")


def _stem_layer(layers: dict[str, Any], keras_cls: str) -> Any:
    """Return the single non-bpnet layer of the given Keras class (the stem conv/BN).

    CRESTED names the stem layers ``conv1d``/``batch_normalization``, but appends a
    numeric suffix (e.g. ``conv1d_3``) when several models are built in one Keras
    session, so the stem is identified structurally rather than by exact name.
    """
    matches = [
        layer for name, layer in layers.items() if type(layer).__name__ == keras_cls and not _BPNET_LAYER_RE.match(name)
    ]
    if len(matches) != 1:
        found = [layer.name for layer in matches]
        msg = f"Expected exactly one stem {keras_cls} layer (non-bpnet), found {found}"
        logger.error(msg)
        raise ValueError(msg)
    return matches[0]


def _is_dilated_cnn(keras_model: Any) -> bool:
    """Detect the CRESTED dilated_cnn layout: a stem conv, ``bpnet_<i>conv`` stack, and a dense head."""
    layers = _layers_by_name(keras_model)
    has_dilated_stack = any(_DILATED_CONV_RE.match(name) for name in layers)
    has_stem_conv = any(
        type(layer).__name__ == "Conv1D" and not _BPNET_LAYER_RE.match(name) for name, layer in layers.items()
    )
    has_stem_bn = any(
        type(layer).__name__ == "BatchNormalization" and not _BPNET_LAYER_RE.match(name)
        for name, layer in layers.items()
    )
    return has_dilated_stack and has_stem_conv and has_stem_bn and "dense_out" in layers


def _derive_dilated_cnn_config(keras_model: Any) -> dict[str, Any]:
    """Derive a ``create_dilated_cnn`` config by introspecting Keras layers.

    Structural hyperparameters (sizes, counts, BN eps/momentum, dropout) and the
    output activation are read from the Keras model; the stem/block activations
    follow the CRESTED ``dilated_cnn`` defaults (verified by the equivalence check).
    """
    layers = _layers_by_name(keras_model)

    seq_len = int(keras_model.input_shape[1])

    # First conv kernel: [filter_size, in_channels, filters]
    stem_conv = _stem_layer(layers, "Conv1D")
    stem_bn = _stem_layer(layers, "BatchNormalization")
    first_conv_filter_size, _, first_conv_filters = (int(d) for d in stem_conv.get_weights()[0].shape)

    dil_indices = sorted(int(m.group(1)) for name in layers if (m := _DILATED_CONV_RE.match(name)))
    if dil_indices != list(range(1, len(dil_indices) + 1)):
        msg = f"Expected contiguous bpnet_<i>conv layers 1..N, found indices {dil_indices}"
        logger.error(msg)
        raise ValueError(msg)
    n_dil_layers = len(dil_indices)

    filter_size, _, num_filters = (int(d) for d in layers["bpnet_1conv"].get_weights()[0].shape)

    dil_normalization = _bn_config(layers["bpnet_1bn"]) if "bpnet_1bn" in layers else None
    dropout_p = _first_dropout_rate(layers)

    return {
        "_target_": "regrex.models.dilated_cnn.create_dilated_cnn",
        "input_length": seq_len,
        "output_bins": 1,
        "first_conv_filters": first_conv_filters,
        "first_conv_filter_size": first_conv_filter_size,
        "first_conv_activation": {"_target_": "torch.nn.GELU"},
        "first_conv_normalization": _bn_config(stem_bn),
        "first_conv_pool": None,
        "first_conv_dropout": {"_target_": "torch.nn.Dropout", "p": dropout_p},
        "n_dil_layers": n_dil_layers,
        "num_filters": num_filters,
        "filter_size": filter_size,
        "activation": {"_target_": "torch.nn.ReLU"},
        "normalization": dil_normalization,
        "dropout": {"_target_": "torch.nn.Dropout", "p": dropout_p},
        "output_activation": _output_activation_config(layers["dense_out"]),
        "dense_bias": bool(layers["dense_out"].get_config().get("use_bias", True)),
    }


def _transfer_dilated_cnn_weights(keras_model: Any, pt_model: BaseModel) -> None:
    layers = _layers_by_name(keras_model)

    # First conv block
    pt_model.first_conv.weight.data = _conv_kernel_to_torch(_stem_layer(layers, "Conv1D").get_weights()[0])
    _load_bn(pt_model.first_bn, _stem_layer(layers, "BatchNormalization").get_weights())

    # Dilated residual blocks
    for i, block in enumerate(pt_model.dil_layers, start=1):
        block["conv"].weight.data = _conv_kernel_to_torch(layers[f"bpnet_{i}conv"].get_weights()[0])
        if "bn" in block:
            _load_bn(block["bn"], layers[f"bpnet_{i}bn"].get_weights())

    # Output head: Keras Dense kernel [in, out] -> PyTorch Linear weight [out, in]
    k_dense = layers["dense_out"].get_weights()
    pt_model.output_linear.weight.data = torch.tensor(k_dense[0]).T
    if pt_model.output_linear.bias is not None:
        if len(k_dense) < 2:
            msg = "PyTorch output_linear has a bias but the Keras Dense layer has no bias weights"
            logger.error(msg)
            raise ValueError(msg)
        pt_model.output_linear.bias.data = torch.tensor(k_dense[1])


@register_porter("dilated_cnn", detector=_is_dilated_cnn)
def _port_dilated_cnn(keras_model: Any, target_names: list[str]) -> PortedModel:
    config = _derive_dilated_cnn_config(keras_model)
    model = hydra.utils.instantiate(config, target_names=target_names, _convert_="all", _recursive_=False)
    _transfer_dilated_cnn_weights(keras_model, model)
    return PortedModel(model=model, model_config=config)


# ---------------------------------------------------------------------------
# Loading, validation, saving
# ---------------------------------------------------------------------------
def load_target_names(path: Path) -> list[str]:
    """Read target names from a text file (one per line; blanks and ``#`` comments ignored)."""
    names = [line.strip() for line in path.read_text().splitlines()]
    names = [n for n in names if n and not n.startswith("#")]
    if not names:
        msg = f"No target names found in {path}"
        logger.error(msg)
        raise ValueError(msg)
    return names


def load_keras_model(path: Path) -> Any:
    """Load a CRESTED Keras model for inference (compile=False)."""
    import tensorflow as tf  # noqa: PLC0415 — optional 'crested' dependency group

    custom_objects: dict[str, Any] = {}
    try:
        from crested.tl.losses._cosinemse_log import CosineMSELogLoss  # noqa: PLC0415

        custom_objects["CosineMSELogLoss"] = CosineMSELogLoss
    except ImportError:
        logger.warning("crested not importable; loading without custom loss objects")

    return tf.keras.models.load_model(str(path), custom_objects=custom_objects, compile=False)


def verify_transfer(keras_model: Any, ported: PortedModel) -> None:
    """Spot-check that representative weights were copied correctly (diffs should be ~0)."""
    layers = _layers_by_name(keras_model)
    model = ported.model

    k_w = _stem_layer(layers, "Conv1D").get_weights()[0]
    pt_w = model.first_conv.weight.data.permute(2, 1, 0).numpy()
    logger.info(f"First conv weight max diff:     {np.max(np.abs(k_w - pt_w)):.2e}")

    k_bn = _stem_layer(layers, "BatchNormalization").get_weights()
    logger.info(f"First BN gamma max diff:        {np.max(np.abs(k_bn[0] - model.first_bn.weight.data.numpy())):.2e}")
    logger.info(
        f"First BN running_mean max diff: {np.max(np.abs(k_bn[2] - model.first_bn.running_mean.data.numpy())):.2e}"
    )

    k_dense = layers["dense_out"].get_weights()
    logger.info(
        f"Dense weight max diff:          {np.max(np.abs(k_dense[0].T - model.output_linear.weight.data.numpy())):.2e}"
    )


def validate(keras_model: Any, ported: PortedModel, rel_tol: float) -> None:
    """Compare Keras and PyTorch outputs on identical one-hot DNA input."""
    model = ported.model
    seq_len = model.input_length

    # Valid one-hot DNA (not random floats) to avoid argmax ambiguity
    x_np = np.eye(NUM_BASES, dtype=np.float32)[np.random.randint(0, NUM_BASES, size=(2, seq_len))]  # [2, L, 4]

    keras_model.trainable = False
    keras_out = keras_model.predict(x_np, verbose=0)  # [2, num_classes]

    model.eval()
    x_pt = torch.tensor(x_np).argmax(dim=-1)  # [2, L] LongTensor
    with torch.no_grad():
        pt_out = model(x_pt).squeeze(1).numpy()  # [2, num_classes]

    max_abs = float(np.max(np.abs(keras_out - pt_out)))
    max_rel = float(np.max(np.abs(keras_out - pt_out) / (np.abs(keras_out) + 1e-8)))
    logger.info(f"Output range (Keras):   [{keras_out.min():.3f}, {keras_out.max():.3f}]")
    logger.info(f"Output range (PyTorch): [{pt_out.min():.3f}, {pt_out.max():.3f}]")
    logger.info(f"Max absolute diff:      {max_abs:.2e}")
    logger.info(f"Max relative diff:      {max_rel:.2e}")

    if max_rel > rel_tol:
        msg = f"Validation failed: relative diff {max_rel:.2e} exceeds tolerance {rel_tol:.2e}"
        logger.error(msg)
        raise ValueError(msg)
    logger.info("Validation passed.")


def build_lightning_checkpoint(
    ported: PortedModel,
    target_names: list[str],
    *,
    mode: str = "single-species",
    species: str = "human",
    learning_rate: float = 1e-4,
) -> dict:
    """Assemble a Lightning-compatible checkpoint dict for inference loading.

    BaseLightningModule requires these hyper_parameters; optimizer/scheduler/loss
    configs use no-op defaults since this checkpoint is inference-only.
    """
    hyper_parameters = {
        "mode": mode,
        "species": species,
        "target_names": target_names,
        "model_config": ported.model_config,
        "optimizer_config": {"_target_": "torch.optim.Adam", "lr": learning_rate},
        "scheduler_config": {"_target_": "torch.optim.lr_scheduler.ConstantLR", "factor": 1.0},
        "loss_fn_config": {"_target_": "torch.nn.MSELoss"},
        "train_metrics_config": [{"_target_": "regrex.training.metrics.PearsonCorrAcrossBatchPerTarget"}],
        "val_metrics_config": [
            {"_target_": "regrex.training.metrics.MaskedMeanAbsoluteError"},
            {"_target_": "regrex.training.metrics.PearsonCorrAcrossBatchPerTarget"},
        ],
        "learning_rate": learning_rate,
    }

    # Lightning stores model weights under the "model." prefix
    state_dict = {f"model.{k}": v for k, v in ported.model.state_dict().items()}
    return {"hyper_parameters": hyper_parameters, "state_dict": state_dict}
