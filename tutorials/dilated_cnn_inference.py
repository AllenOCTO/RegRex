# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Dilated CNN Inference
#
# Run inference on the dilated CNN model ported from CREsted (Keras) to
# enhancerdesigner (PyTorch).
#
# The model predicts accessibility across 59 brain cell types for 2114 bp
# DNA input sequences.

# %% [markdown]
# ## Configuration
#
# Set the path to the checkpoint and device.

# %%

import numpy as np
import torch

from enhancerdesigner.models.dilated_cnn import DilatedCNN, DilatedCNNConfig
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import seq_to_indices

logger = setup_logger("dilated_cnn_inference")

# %%
# --- User parameters ---
CHECKPOINT_PATH = "/data/kasia/models/brain/crested/human_BG_20260204_finetune_epoch_12_pytorch.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# %% [markdown]
# ## Build model from config
#
# TODO: this should be build from hydra!

# %%
NUM_CLASSES = 59  # determined from checkpoint: output_linear.weight shape [59, 512]

config = DilatedCNNConfig(
    seq_len=2114,
    num_classes=NUM_CLASSES,
    target_names=[f"class_{i}" for i in range(NUM_CLASSES)],
    output_length=1,
    first_conv_filters=512,
    first_conv_filter_size=5,
    first_conv_activation="gelu",
    first_conv_pool_size=0,
    first_conv_dropout=0.1,
    n_dil_layers=8,
    num_filters=512,
    filter_size=3,
    activation="relu",
    output_activation="softplus",  # matches original Keras model
    dropout=0.1,
    batch_norm=True,
    dense_bias=True,
)

model = DilatedCNN(config)
logger.info(f"Model architecture:\n{model}")

# %% [markdown]
# ## Load checkpoint

# %%
state_dict = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()
logger.info(f"Loaded checkpoint from {CHECKPOINT_PATH} onto {DEVICE}")

# %% [markdown]
# ## Prepare input sequences
#
# The model expects integer-encoded DNA sequences of length **2114 bp**.
# Inside `forward()`, integer indices are converted to one-hot automatically
# via `seq_indices_to_one_hot`.
#
# Encoding: A=0, C=1, G=2, T=3, N=4.
#
# You can provide sequences as:
# 1. Raw strings (converted below)
# 2. A FASTA file (example helper provided)

# %%
# --- Option 1: provide sequences directly ---
sequences = [
    "A" * 2114,  # poly-A (replace with real sequences)
    "ACGT" * 528 + "AC",  # repeating ACGT pattern (2114 bp)
]


def encode_sequences(seqs: list[str], seq_len: int = 2114) -> torch.Tensor:
    """Encode a list of DNA strings to a batched LongTensor.

    Parameters
    ----------
    seqs
        DNA strings. Each must be exactly ``seq_len`` bases.
    seq_len
        Expected sequence length (must match model config).

    Returns
    -------
    torch.Tensor
        Integer-encoded tensor of shape ``(B, seq_len)``, dtype ``int64``.
    """
    encoded = []
    for seq in seqs:
        assert len(seq) == seq_len, f"Sequence length {len(seq)} != expected {seq_len}"
        idx = seq_to_indices(seq.upper())
        encoded.append(torch.from_numpy(idx.astype(np.int64)))
    return torch.stack(encoded)


x = encode_sequences(sequences)
logger.info(f"Input tensor shape: {x.shape}, dtype: {x.dtype}")

# %%
# --- Option 2: load from FASTA ---
# Uncomment and set FASTA_PATH to use.
#
# FASTA_PATH = "/path/to/sequences.fa"
#
#
# def load_fasta(path: str, seq_len: int = 2114) -> tuple[list[str], list[str]]:
#     """Read sequences from a FASTA file.
#
#     Returns (names, sequences). Sequences shorter than ``seq_len`` are
#     center-padded with N; longer sequences are center-cropped.
#     """
#     names, seqs = [], []
#     current_name, current_seq = None, []
#     with open(path) as f:
#         for line in f:
#             line = line.strip()
#             if line.startswith(">"):
#                 if current_name is not None:
#                     seqs.append("".join(current_seq))
#                     names.append(current_name)
#                 current_name = line[1:]
#                 current_seq = []
#             else:
#                 current_seq.append(line)
#     if current_name is not None:
#         seqs.append("".join(current_seq))
#         names.append(current_name)
#
#     # Pad/crop to seq_len
#     adjusted = []
#     for s in seqs:
#         if len(s) < seq_len:
#             pad = seq_len - len(s)
#             left = pad // 2
#             right = pad - left
#             s = "N" * left + s + "N" * right
#         elif len(s) > seq_len:
#             start = (len(s) - seq_len) // 2
#             s = s[start : start + seq_len]
#         adjusted.append(s)
#
#     return names, adjusted
#
#
# seq_names, seq_strings = load_fasta(FASTA_PATH)
# x = encode_sequences(seq_strings)

# %% [markdown]
# ## Run inference

# %%
with torch.no_grad():
    x_device = x.to(DEVICE)
    predictions = model(x_device).cpu().numpy()  # (B, num_classes)

logger.info(f"Predictions shape: {predictions.shape}")
logger.info(f"Prediction range: [{predictions.min():.4f}, {predictions.max():.4f}]")

# %% [markdown]
# ## Inspect results

# %%
import pandas as pd

df = pd.DataFrame(predictions, columns=config.target_names)
df.index.name = "sequence"
df

# %%
# Per-sequence summary
logger.info("Per-sequence prediction summary:")
for i in range(len(predictions)):
    top_k = 5
    top_idx = np.argsort(predictions[i])[::-1][:top_k]
    top_vals = predictions[i][top_idx]
    top_names = [config.target_names[j] for j in top_idx]
    logger.info(f"  seq {i}: top-{top_k} classes = " + ", ".join(f"{n} ({v:.4f})" for n, v in zip(top_names, top_vals)))
