# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: enhancerdesigner
#     language: python
#     name: python3
# ---

# %% [markdown]
# # ChromBPNet — Loading pretrained models from Synapse
#
# This tutorial shows how to download pretrained ChromBPNet models from
# [Synapse (syn63862585)](https://www.synapse.org/Synapse:syn63862585)
# and run inference with them inside the enhancerdesigner framework.
#
# **What you will learn:**
# 1. Install the `synapse` optional dependency group
# 2. Authenticate with Synapse
# 3. Download a pretrained nobias model
# 4. Load the Keras `.h5` weights into a PyTorch `ChromBPNetModel`
# 5. Run inference and inspect profile + count predictions
# 6. Use the `load_model()` zoo entry (once downloaded)
#
# **Currently available models** (GSE267154 H1ESC ATAC-seq, 5-fold cross-validation):
#
# | Model name | Cell type | Assay | Source |
# |---|---|---|---|
# | `chrombpnet-H1ESC-ATAC-fold0` | H1ESC | ATAC-seq | GSE267154, fold 0 |
# | `chrombpnet-H1ESC-ATAC-fold1` | H1ESC | ATAC-seq | GSE267154, fold 1 |
# | `chrombpnet-H1ESC-ATAC-fold2` | H1ESC | ATAC-seq | GSE267154, fold 2 |
# | `chrombpnet-H1ESC-ATAC-fold3` | H1ESC | ATAC-seq | GSE267154, fold 3 |
# | `chrombpnet-H1ESC-ATAC-fold4` | H1ESC | ATAC-seq | GSE267154, fold 4 |
#
# All five models are packed in a single ~723 MB archive (`models.GSE267154.tar.gz`,
# Synapse entity `syn63862585`) that is downloaded once and cached locally.
# Individual fold `.h5` files are extracted on demand.

# %% [markdown]
# ## 1. Install the `synapse` optional dependency group
#
# The `synapse` group adds `synapseclient` (for downloading from Synapse) and
# `h5py` (for reading Keras `.h5` model files). It is intentionally kept
# separate from the main dependencies so users who do not need ChromBPNet
# models are not burdened by the extra packages.
#
# ```bash
# uv sync --group synapse
# # or, with pip:
# pip install "enhancerdesigner[synapse]"
# ```

# %% [markdown]
# ## 2. Authenticate with Synapse
#
# Create a free account at https://www.synapse.org, then run once in a terminal:
#
# ```bash
# synapse login
# ```
#
# This stores your credentials in `~/.synapseConfig`. Once done, all subsequent
# downloads are automatic.
#
# > **Note:** The GSE267154 ChromBPNet dataset (syn63862585) is publicly accessible
# > with a free Synapse account. No special data access request is required.

# %% [markdown]
# ## 3. Download models with the provided script
#
# The quickest path from the repository root:
#
# ```bash
# # Download fold 0 only (fastest, ~extracts one file from the cached archive)
# uv run --group synapse python scripts/download_chrombpnet_models.py --folds 0 --verify
#
# # Download all 5 folds (archive is downloaded once, ~723 MB)
# uv run --group synapse python scripts/download_chrombpnet_models.py --verify
# ```
#
# Models are cached in `~/.cache/enhancerdesigner/model_zoo/synapse/syn63862585/`
# and re-downloads are skipped automatically. The archive is only downloaded once;
# subsequent fold extractions are instant.

# %% [markdown]
# ## 4. Load a pretrained model in Python
#
# Once the `.h5` file is on disk, use `ChromBPNetModel.from_keras_h5()`.
# All architecture parameters (filters, dilation layers, kernel sizes,
# input/output lengths) are inferred directly from the weight shapes — no
# manual config needed.

# %%
from pathlib import Path

import torch

from enhancerdesigner.models.chrombpnet import ChromBPNetModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger("chrombpnet_tutorial")

# Path to the downloaded h5 file (set this to your actual cache path).
# The default cache location is ~/.cache/enhancerdesigner/model_zoo/synapse/
CACHE_DIR = Path.home() / ".cache" / "enhancerdesigner" / "model_zoo" / "synapse"
H5_PATH = CACHE_DIR / "syn63862585" / "fold_0" / "model.chrombpnet_nobias.fold_0.GSE267154.h5"

# %% [markdown]
# > **If you have not yet downloaded the model**, run the cell below (requires
# > `synapseclient` installed and `synapse login` completed).

# %%
# # Uncomment to download via the model zoo loader:
# from enhancerdesigner.models import load_model
# model = load_model("chrombpnet-H1ESC-ATAC-fold0")  # downloads + caches automatically

# %% [markdown]
# Load from a locally cached h5 file:

# %%
model = ChromBPNetModel.from_keras_h5(
    model_path=H5_PATH,
    target_names=["H1ESC-ATAC-fold0"],
    nobias=True,  # nobias=True for model.chrombpnet_nobias.*.h5 (the default)
)

logger.info("Loaded ChromBPNetModel")
logger.info("  input_length : %d bp", model.input_length)
logger.info("  output_bins  : %d positions", model.output_bins)
logger.info("  bin_size     : %d bp (base-resolution)", model.bin_size)
logger.info("  target_names : %s", model.target_names)

# %% [markdown]
# ## 5. Run inference on synthetic sequences
#
# ChromBPNet expects integer-encoded `(B, L)` input via `forward()`, or
# channels-last one-hot `(B, L, 4)` input via `forward_onehot()`.
#
# - `forward()` / `forward_onehot()` → **profile logits** `(B, output_length, num_tasks)`
# - `forward_counts()` → **log-count predictions** `(B, num_tasks)`
# - `forward_full()` → both at once

# %%
import numpy as np
from enhancerdesigner.data import generate_synthetic_sequence
from enhancerdesigner.utils.sequence_encoding import NUC_TO_IDX, seq_to_indices

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model.to(DEVICE)

# Generate a random synthetic sequence of the correct input length
seq_str = generate_synthetic_sequence(model.input_length)  # (L,) DNA string
seq_int = seq_to_indices(seq_str)                          # (L,) integer array
x_int = torch.tensor(seq_int, dtype=torch.long).unsqueeze(0).to(DEVICE)  # (1, L)

with torch.no_grad():
    profile_logits = model.forward(x_int)  # (1, 1000, 1)

logger.info("Profile logits shape : %s", tuple(profile_logits.shape))

# %% [markdown]
# ### Profile predictions
#
# The profile head outputs **unnormalised log-probabilities** (logits) over
# output positions. Convert to a predicted accessibility track by applying
# softmax across the position axis and scaling by the count prediction.

# %%
import matplotlib.pyplot as plt

with torch.no_grad():
    x_onehot = torch.zeros(1, model.input_length, 4, device=DEVICE)
    x_onehot[0, range(model.input_length), seq_int.tolist()] = 1.0

    profile_logits, log_counts = model.forward_full(x_onehot)

# Softmax over positions → predicted shape (fraction of reads per position)
profile_probs = torch.softmax(profile_logits.squeeze(-1), dim=-1).squeeze(0).cpu().numpy()

# Total predicted counts (exponentiated log-counts)
pred_counts = torch.exp(log_counts).item()

# Predicted reads per position
predicted_profile = profile_probs * pred_counts

logger.info("Predicted total counts : %.2f", pred_counts)
logger.info("Profile sum            : %.2f (== predicted counts)", predicted_profile.sum())

# %% [markdown]
# Plot the predicted accessibility profile:

# %%
fig, ax = plt.subplots(figsize=(12, 3))
positions = np.arange(model.output_bins)
ax.fill_between(positions, predicted_profile, alpha=0.7, color="steelblue")
ax.set_xlabel("Genomic position (relative to centre)")
ax.set_ylabel("Predicted accessibility (counts)")
ax.set_title("ChromBPNet predicted ATAC-seq profile — H1ESC fold 0 (synthetic sequence)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Batch inference on multiple sequences
#
# Use `forward()` with a batch of integer-encoded sequences for fast GPU inference.

# %%
BATCH_SIZE = 8

seqs = [seq_to_indices(generate_synthetic_sequence(model.input_length)) for _ in range(BATCH_SIZE)]
x_batch = torch.tensor(np.stack(seqs), dtype=torch.long).to(DEVICE)  # (B, L)

with torch.no_grad():
    profiles = model.forward(x_batch)  # (B, 1000, 1)

logger.info("Batch profile shape: %s", tuple(profiles.shape))

# %% [markdown]
# ## 7. Gradient-based sequence attribution (design path)
#
# `forward_onehot()` is fully differentiable — gradients flow back to the
# one-hot input. This enables saliency maps and gradient-based sequence design.

# %%
x_onehot_grad = torch.zeros(1, model.input_length, 4, device=DEVICE, requires_grad=True)
with torch.no_grad():
    x_onehot_grad.data[:] = x_onehot

# Compute gradients w.r.t. the mean profile prediction
profile_out = model.forward_onehot(x_onehot_grad)  # (1, 1000, 1)
loss = profile_out.mean()
loss.backward()

saliency = (x_onehot_grad.grad * x_onehot_grad).squeeze(0).cpu().detach().numpy()  # (L, 4)
saliency_per_position = saliency.sum(axis=-1)  # (L,)

# Plot attribution over centre 200 bp
centre = model.input_length // 2
window = slice(centre - 100, centre + 100)

fig, ax = plt.subplots(figsize=(12, 3))
ax.bar(range(200), saliency_per_position[window], color="tomato", width=1.0)
ax.set_xlabel("Position (centre ± 100 bp)")
ax.set_ylabel("Gradient × input")
ax.set_title("Saliency map — ChromBPNet H1ESC-ATAC fold 0 (synthetic sequence, centre window)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 8. Using `load_model()` from the model zoo
#
# Once a model has been downloaded and cached, it can also be loaded via the
# unified `load_model()` entry point. This is the same API used for Enformer
# and Borzoi:
#
# ```python
# from enhancerdesigner.models import load_model
#
# model = load_model("chrombpnet-H1ESC-ATAC-fold0")   # downloads on first call
# model = load_model("chrombpnet-H1ESC-ATAC-fold1")
# model = load_model("chrombpnet-H1ESC-ATAC-fold2")
# ```
#
# `load_model()` calls `ChromBPNetModel.from_keras_h5()` internally and
# returns the model in eval mode.

# %% [markdown]
# ## 9. List all available ChromBPNet models
#
# ```python
# from enhancerdesigner.models import list_models
#
# models = list_models()
# for name, desc in models.items():
#     if "chrombpnet" in name:
#         print(f"{name:45s}  {desc}")
# ```

# %%
from enhancerdesigner.models import list_models

for name, desc in list_models().items():
    if "chrombpnet" in name:
        print(f"{name:45s}  {desc[:60]}...")
