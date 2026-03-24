import numpy as np
import tensorflow as tf
import torch
from crested.tl.losses._cosinemse_log import CosineMSELogLoss

from enhancerdesigner.models.dilated_cnn import DilatedCNN
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger("model_porting_crested_keras_to_ed_pytorch")

MODEL_PATH = "/data/kasia/models/brain/crested/human_BG_20260204_finetune_epoch_12.keras"

# Target names for the brain cell types — must stay in sync with the
# AnnData obs_names used during training.
TARGET_NAMES = [
    "AMY-SLEA-BNST_D1_GABA",
    "AMY-SLEA-BNST_GABA",
    "Astrocyte",
    "BAM",
    "BF_SKOR1_Glut",
    "B_cells",
    "COP",
    "Endo",
    "Ependymal",
    "GPe-NDB-SI_LHX6-LHX8-GBX1_GABA",
    "GPe_MEIS2-SOX6_GABA",
    "GPe_SOX6-CTXND1_GABA",
    "GPi_Core",
    "GPi_Shell",
    "GPin-BF_Cholinergic_GABA",
    "ImAstro",
    "ImOligo",
    "LAMP5-CXCL14_GABA",
    "LAMP5-LHX6_GABA",
    "Microglia",
    "Monocyte",
    "OB_Dopa-GABA",
    "OB_FRMD7_GABA",
    "OPC",
    "OT_D1_ICj",
    "Oligo_OPALIN",
    "Oligo_PLEKHG1",
    "Pericyte",
    "SMC",
    "SN-VTR-HTH_GATA3-TCF7L2_GABA",
    "SN-VTR_CALB1_Dopa",
    "SN-VTR_GAD2_Dopa",
    "SN_EBF2_GABA",
    "SN_SEMA5A_GABA",
    "SN_SOX6_Dopa",
    "STH_PVALB-PITX2_Glut",
    "STR-BF_TAC3-PLPP4-LHX8_GABA",
    "STR_Cholinergic_GABA",
    "STR_D1D2_Hybrid_MSN",
    "STR_FS_PTHLH-PVALB_GABA",
    "STR_LYPD6-RSPO2_GABA",
    "STR_SST-ADARB2_GABA",
    "STR_SST-CHODL_GABA",
    "STR_SST-RSPO2_GABA",
    "STR_TAC3-PLPP4_GABA",
    "STRd_Cholinergic_GABA",
    "STRd_D1_Matrix_MSN",
    "STRd_D1_Striosome_MSN",
    "STRd_D2_Matrix_MSN",
    "STRd_D2_StrioMat_Hybrid_MSN",
    "STRd_D2_Striosome_MSN",
    "STRv_D1_MSN",
    "STRv_D1_NUDAP_MSN",
    "STRv_D2_MSN",
    "T_cells",
    "VIP_GABA",
    "VLMC",
    "VTR-HTH_Glut",
    "ZI-HTH_GABA",
]

# Model config dict — matches conf/model/crested_dilated_cnn.yaml exactly.
# This is the single source of truth for the architecture.
MODEL_CONFIG = {
    "_target_": "enhancerdesigner.models.dilated_cnn.create_dilated_cnn",
    "seq_len": 2114,
    "output_length": 1,
    "first_conv_filters": 512,
    "first_conv_filter_size": 5,
    "first_conv_activation": {"_target_": "torch.nn.GELU"},
    "first_conv_normalization": {"_target_": "torch.nn.BatchNorm1d", "momentum": 0.1, "eps": 0.001},
    "first_conv_pool": None,
    "first_conv_dropout": {"_target_": "torch.nn.Dropout", "p": 0.1},
    "n_dil_layers": 8,
    "num_filters": 512,
    "filter_size": 3,
    "activation": {"_target_": "torch.nn.ReLU"},
    "normalization": {"_target_": "torch.nn.BatchNorm1d", "momentum": 0.1, "eps": 0.001},
    "dropout": {"_target_": "torch.nn.Dropout", "p": 0.1},
    "output_activation": {"_target_": "torch.nn.Softplus"},
    "dense_bias": True,
}


def load_keras_model(path: str) -> tf.keras.Model:
    return tf.keras.models.load_model(path, custom_objects={"CosineMSELogLoss": CosineMSELogLoss}, compile=False)


def build_pytorch_model(num_classes: int) -> DilatedCNN:
    return DilatedCNN(
        seq_len=MODEL_CONFIG["seq_len"],
        num_classes=num_classes,
        target_names=TARGET_NAMES,
        output_length=MODEL_CONFIG["output_length"],
        first_conv_filters=MODEL_CONFIG["first_conv_filters"],
        first_conv_filter_size=MODEL_CONFIG["first_conv_filter_size"],
        first_conv_activation=MODEL_CONFIG["first_conv_activation"],
        first_conv_normalization=MODEL_CONFIG["first_conv_normalization"],
        first_conv_pool=MODEL_CONFIG["first_conv_pool"],
        first_conv_dropout=MODEL_CONFIG["first_conv_dropout"],
        n_dil_layers=MODEL_CONFIG["n_dil_layers"],
        num_filters=MODEL_CONFIG["num_filters"],
        filter_size=MODEL_CONFIG["filter_size"],
        activation=MODEL_CONFIG["activation"],
        normalization=MODEL_CONFIG["normalization"],
        dropout=MODEL_CONFIG["dropout"],
        output_activation=MODEL_CONFIG["output_activation"],
        dense_bias=MODEL_CONFIG["dense_bias"],
    )


def transfer_weights(keras_model: tf.keras.Model, pytorch_model: DilatedCNN) -> None:
    def conv_w(k):
        # Keras: [W, in, out] -> PyTorch: [out, in, W]
        return torch.tensor(k).permute(2, 1, 0)

    def load_bn(pt_bn, k_weights):
        gamma, beta, mean, var = k_weights
        pt_bn.weight.data = torch.tensor(gamma)
        pt_bn.bias.data = torch.tensor(beta)
        pt_bn.running_mean.data = torch.tensor(mean)
        pt_bn.running_var.data = torch.tensor(var)

    layers = {layer.name: layer for layer in keras_model.layers}

    # First conv block
    pytorch_model.first_conv.weight.data = conv_w(layers["conv1d"].get_weights()[0])
    load_bn(pytorch_model.first_bn, layers["batch_normalization"].get_weights())

    # Dilated residual blocks
    for i, pt_block in enumerate(pytorch_model.dil_layers, start=1):
        pt_block["conv"].weight.data = conv_w(layers[f"bpnet_{i}conv"].get_weights()[0])
        load_bn(pt_block["bn"], layers[f"bpnet_{i}bn"].get_weights())

    # Output head: Keras Dense kernel [512, 59] -> PyTorch Linear weight [59, 512]
    k_dense = layers["dense_out"].get_weights()
    pytorch_model.output_linear.weight.data = torch.tensor(k_dense[0]).T
    pytorch_model.output_linear.bias.data = torch.tensor(k_dense[1])


def verify_transfer(keras_model: tf.keras.Model, pytorch_model: DilatedCNN) -> None:
    """Spot-check that weights were copied correctly (should all be ~0)."""
    layers = {layer.name: layer for layer in keras_model.layers}

    k_w = layers["conv1d"].get_weights()[0]
    pt_w = pytorch_model.first_conv.weight.data.permute(2, 1, 0).numpy()
    logger.info(f"First conv weight max diff:     {np.max(np.abs(k_w - pt_w)):.2e}")

    k_bn = layers["batch_normalization"].get_weights()
    logger.info(
        f"First BN gamma max diff:        {np.max(np.abs(k_bn[0] - pytorch_model.first_bn.weight.data.numpy())):.2e}"
    )
    logger.info(
        f"First BN running_mean max diff: {np.max(np.abs(k_bn[2] - pytorch_model.first_bn.running_mean.data.numpy())):.2e}"
    )

    k_dense = layers["dense_out"].get_weights()
    pt_w = pytorch_model.output_linear.weight.data.numpy()
    logger.info(f"Dense weight max diff:          {np.max(np.abs(k_dense[0].T - pt_w)):.2e}")


def validate(keras_model: tf.keras.Model, pytorch_model: DilatedCNN) -> None:
    """Compare outputs on identical input. Uses proper one-hot DNA sequences."""
    # Use valid one-hot DNA (not random floats) to avoid argmax ambiguity
    x_np = np.eye(4)[np.random.randint(0, 4, size=(2, 2114))].astype(np.float32)  # [2, 2114, 4]

    # Keras: one-hot float input, softplus inside Dense
    keras_model.trainable = False
    keras_out = keras_model.predict(x_np, verbose=0)  # [2, num_classes]

    # PyTorch: integer-encoded input, softplus applied by output_activation
    pytorch_model.eval()
    x_pt = torch.tensor(x_np).argmax(dim=-1)  # [2, 2114] LongTensor
    with torch.no_grad():
        pt_out = pytorch_model(x_pt).squeeze(1).numpy()  # [2, num_classes]

    max_abs = float(np.max(np.abs(keras_out - pt_out)))
    max_rel = float(np.max(np.abs(keras_out - pt_out) / (np.abs(keras_out) + 1e-8)))
    logger.info(f"Output range (Keras):   [{keras_out.min():.3f}, {keras_out.max():.3f}]")
    logger.info(f"Output range (PyTorch): [{pt_out.min():.3f}, {pt_out.max():.3f}]")
    logger.info(f"Max absolute diff:      {max_abs:.2e}")
    logger.info(f"Max relative diff:      {max_rel:.2e}")

    if max_rel > 1e-2:
        logger.error("Validation failed: relative diff too large")
        raise ValueError("Validation failed")
    logger.info("Validation passed.")


keras_model = load_keras_model(MODEL_PATH)
num_classes = keras_model.output_shape[-1]
logger.info(f"Loaded Keras model with {num_classes} output classes")

pytorch_model = build_pytorch_model(num_classes)
transfer_weights(keras_model, pytorch_model)
verify_transfer(keras_model, pytorch_model)
validate(keras_model, pytorch_model)

# Save as a Lightning-compatible checkpoint so
# load_dilated_cnn_from_lightning_checkpoint() can load it directly.
# BaseLightningModule requires these hyper_parameters; optimizer/scheduler/loss
# configs use no-op defaults since this checkpoint is inference-only.
hyper_parameters = {
    "mode": "single-species",
    "species": "human",
    "target_names": TARGET_NAMES,
    "model_config": MODEL_CONFIG,
    "optimizer_config": {"_target_": "torch.optim.Adam", "lr": 1e-4},
    "scheduler_config": {"_target_": "torch.optim.lr_scheduler.ConstantLR", "factor": 1.0},
    "loss_fn_config": {"_target_": "torch.nn.MSELoss"},
    "train_metrics_config": [{"_target_": "enhancerdesigner.training.metrics.PearsonCorrAcrossBatchPerTarget"}],
    "val_metrics_config": [
        {"_target_": "enhancerdesigner.training.metrics.MaskedMeanAbsoluteError"},
        {"_target_": "enhancerdesigner.training.metrics.PearsonCorrAcrossBatchPerTarget"},
    ],
    "learning_rate": 1e-4,
}

# Lightning stores model weights under the "model." prefix
state_dict = {f"model.{k}": v for k, v in pytorch_model.state_dict().items()}

lightning_checkpoint = {
    "hyper_parameters": hyper_parameters,
    "state_dict": state_dict,
}

out_path = MODEL_PATH.replace(".keras", "_pytorch.ckpt")
torch.save(lightning_checkpoint, out_path)
logger.info(f"Saved Lightning checkpoint to {out_path}")
