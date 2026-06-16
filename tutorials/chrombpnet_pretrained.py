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

# %% [markdown]
# ## 10. Genomic region visualization
#
# The `plot_genomic_region` utility overlays model predictions, attribution
# scores, and optional annotations (genes, BigWig tracks, cCREs) into a
# single multi-panel figure — the same visualization used by the
# `inference.py genomic_region` task.
#
# Below we show how to call it programmatically for a ChromBPNet model.
#
# **Key difference from Enformer/Borzoi:** ChromBPNet outputs base-resolution
# *profile logits* (1 bp per bin, 1000 output positions for 2114 bp input).
# We convert them to *predicted accessibility counts* (softmax × exp(counts))
# before plotting so the y-axis has a biologically meaningful scale.
#
# ### Inputs
#
# | Variable | Description |
# |---|---|
# | `FASTA_PATH` | Reference genome FASTA (hg38) — supply your own path |
# | `REGION` | Genomic region string `"chr:start-end"` exactly 2114 bp |
# | `BIGWIG_PATH` | Experimental ATAC-seq BigWig (optional) |
# | `GTF_PATH` | Gene annotation GTF (optional) |

# %%
import numpy as np
from omegaconf import OmegaConf
from pathlib import Path

from enhancerdesigner.interpretation import deep_lift_shap, plot_genomic_region
from enhancerdesigner.utils.sequence_encoding import indices_to_onehot, seq_to_indices

# ------------------------------------------------------------------
# Configuration — adjust these paths for your environment
# ------------------------------------------------------------------
FASTA_PATH  = "/path/to/hg38.fa"   # reference genome (required for real regions)
BIGWIG_PATH = None                  # experimental ATAC-seq BigWig (optional)
GTF_PATH    = None                  # gene annotation GTF (optional)

# A 2114 bp region (= model input_length). Any hg38 region works.
REGION      = "chr1:1000000-1002114"
TARGET_IDX  = 0    # track index (only one track for single-cell-type models)
OUTPUT_DIR  = Path("genomic_region_output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model.to(DEVICE)

# ------------------------------------------------------------------
# 1. Fetch and encode the sequence
# ------------------------------------------------------------------
from enhancerdesigner.utils.sequence_utils import parse_region

chrom, region_start, region_end = parse_region(REGION)

# Auto-centre to model.input_length if the supplied region differs in size
region_len = region_end - region_start
if region_len != model.input_length:
    centre = (region_start + region_end) // 2
    region_start = centre - model.input_length // 2
    region_end   = region_start + model.input_length
    logger.info(
        "Region resized to %d bp (model input_length); new window: %s:%d-%d",
        model.input_length, chrom, region_start, region_end,
    )

if FASTA_PATH != "/path/to/hg38.fa":
    from pyfaidx import Fasta

    fasta   = Fasta(FASTA_PATH)
    seq_str = str(fasta[chrom][region_start:region_end]).upper()
    seq_int = seq_to_indices(seq_str)
else:
    # No FASTA supplied: use a random synthetic sequence for demonstration
    from enhancerdesigner.data import generate_synthetic_sequence

    seq_str = generate_synthetic_sequence(model.input_length)
    seq_int = seq_to_indices(seq_str)
    logger.info("Using synthetic sequence (FASTA_PATH not set)")

seq_tensor = torch.tensor(seq_int, dtype=torch.long).unsqueeze(0).to(DEVICE)  # (1, L)

# ------------------------------------------------------------------
# 2. Predict accessibility (profile logits → softmax × exp(counts))
# ------------------------------------------------------------------
with torch.no_grad():
    profile_logits, log_counts = model.forward_full(
        indices_to_onehot(seq_tensor).to(DEVICE)  # (1, L, 4)
    )

pred_counts   = torch.exp(log_counts)                           # (1, num_tasks)
profile_probs = torch.softmax(profile_logits, dim=1)            # (1, 1000, 1) softmax over positions
predictions_t = profile_probs * pred_counts.unsqueeze(1)        # (1, 1000, 1)
pred_for_target = predictions_t[0, :, TARGET_IDX].cpu().numpy() # (1000,)

logger.info("Predicted total counts : %.2f", pred_counts[0, TARGET_IDX].item())
logger.info("Profile shape          : %s", pred_for_target.shape)

# ------------------------------------------------------------------
# 3. Attribution scores (DeepLIFT/SHAP over full 2114 bp input)
# ------------------------------------------------------------------
onehot_cf = indices_to_onehot(seq_tensor).permute(0, 2, 1).to(DEVICE)  # (1, 4, L) channels-first

attr_tensor = deep_lift_shap(
    model=model,
    X=onehot_cf,
    target=TARGET_IDX,
    n_shuffles=10,
    batch_size=1,
    random_state=42,
    device=DEVICE,
)
attributions = attr_tensor[0].abs().sum(dim=0).cpu().numpy()  # (L,) aggregated over nucleotides
logger.info("Attribution shape: %s", attributions.shape)

# ------------------------------------------------------------------
# 4. Optional: load experimental BigWig and gene annotations
# ------------------------------------------------------------------
from enhancerdesigner.interpretation import extract_bigwig_values, load_genes_from_gtf

model_bin_size = model.bin_size  # 1 for ChromBPNet (base resolution)
n_input_bins   = region_end - region_start  # 2114 positions at 1 bp each

if BIGWIG_PATH is not None:
    targets_full = extract_bigwig_values(
        BIGWIG_PATH, chrom, region_start, region_end, n_input_bins, model_bin_size
    )
    show_target = True
else:
    targets_full = np.zeros(n_input_bins)
    show_target  = False

genes = []
if GTF_PATH is not None:
    genes = load_genes_from_gtf(GTF_PATH, chrom, region_start, region_end)

# ------------------------------------------------------------------
# 5. Build a minimal Hydra-style config and call plot_genomic_region
# ------------------------------------------------------------------
viz_cfg = OmegaConf.create({
    "model": {"bin_size": model_bin_size},
    "genomic_region": {
        "visualization": {
            "output_file":        "chrombpnet_genomic_region.png",
            "dpi":                150,
            "figsize_width":      12,
            "figsize_per_track":  2.0,
            "show_target":        show_target,
            "show_prediction":    True,
            "show_attribution":   True,
            "show_genes":         len(genes) > 0,
            "show_enhancers":     False,
            "show_phylop":        False,
            "show_ccres":         False,
            "show_flanking_grey": True,
            "show_input_region":  True,
            "gene_track":         {"show_gene_names": True, "font_size": 10, "max_gene_name_length": 20},
            "attribution_track":  {"plot_type": "line", "color": "purple"},
        }
    },
})

plot_genomic_region(
    chrom=chrom,
    start=region_start,
    end=region_end,
    predictions=pred_for_target,
    targets_full=targets_full,
    attributions=attributions,
    genes=genes,
    phylop_scores=None,
    cfg=viz_cfg,
    output_dir=OUTPUT_DIR,
    cell_type=model.target_names[TARGET_IDX],
    enhancers=[],
    ccre_tracks=[],
)
logger.info("Plot saved to %s/chrombpnet_genomic_region.png", OUTPUT_DIR)

# %% [markdown]
# ### Using the inference CLI
#
# The same visualization can be run from the command line with the pretrained
# model config (requires a reference genome FASTA and the model h5 downloaded):
#
# ```bash
# uv run python enhancerdesigner/inference.py \
#     model=chrombpnet_pretrained \
#     task=genomic_region \
#     genomic_region.fasta_file=/path/to/hg38.fa \
#     genomic_region.chromosome=chr1 \
#     genomic_region.start=1000000 \
#     genomic_region.end=1002114 \
#     genomic_region.compute_attributions=true \
#     genomic_region.bigwig_file=/path/to/H1ESC_ATAC.bw
# ```
#
# Override the fold with `model.model_name=chrombpnet-H1ESC-ATAC-fold2`.
