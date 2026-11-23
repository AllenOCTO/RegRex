# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: regrex
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Model interpretation tutorial
# This tutorial demonstrates how to extract and visualise embeddings from a
# pretrained Enformer model.
#
# It covers:
#
# 1. Load a pretrained Enformer model
# 2. Generate deterministic sequences with embedded regulatory motifs
# 3. Extract species-aware layer embeddings
# 4. Visualise them with UMAP, t-SNE, and PCA

# The plot outputs show 6 data points or maybe data clusters. I'm guessing that's not expected, if it is, 
# it would be good to prepare the viewer that that's what they should expect as a minimal demo.

# %% [markdown]
# ## Setup

# %%
import os
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

from regrex.data import SequenceData, generate_synthetic_sequence
from regrex.inference_tasks.embeddings import run_embeddings
from regrex.models.enformer import EnformerWrapper
from regrex.utils.logger import setup_logger

logger = setup_logger("enformer_interpretation")

# %% [markdown]
# ## Configuration

# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1
N_SEQUENCES_PER_SPECIES = 3
RANDOM_SEED = 42
OUTPUT_DIR = Path(os.environ.get("REGREX_TUTORIAL_OUTPUT_DIR", "output")) / "model_interpretation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Load model

# %%
model = EnformerWrapper.from_pretrained()
model.to(DEVICE)
model.eval()

INPUT_LENGTH = model.input_length
BIN_SIZE = model.bin_size
logger.info(f"Loaded pretrained Enformer on {DEVICE} (input_length={INPUT_LENGTH}, bin_size={BIN_SIZE})")
logger.info(f"Species heads: { {k: len(v) for k, v in model.target_names.items()} }")

# %% [markdown]
# ## Generate portable input sequences
#
# Each species receives the same three motif programs on independently seeded
# random backgrounds. This keeps the tutorial deterministic and self-contained
# while giving the embedding plots controlled sequence differences to recover.

# %%
ASSEMBLY_TO_SPECIES = {"hg38": "human", "mm10": "mouse"}
MOTIF_PROGRAMS = {
    "GATA": "GATAAG",
    "E-box": "CACGTG",
    "CTCF": "CCGCGTGGTGGCAG",
}

sequences = []
metadata_rows = []
for assembly_index, (assembly, species) in enumerate(ASSEMBLY_TO_SPECIES.items()):
    for sequence_index, (program_name, motif) in enumerate(MOTIF_PROGRAMS.items()):
        motif_start = INPUT_LENGTH // 2 - len(motif) // 2
        sequences.append(
            generate_synthetic_sequence(
                INPUT_LENGTH,
                motifs={motif: [motif_start]},
                random_seed=RANDOM_SEED + assembly_index * N_SEQUENCES_PER_SPECIES + sequence_index,
            )
        )
        metadata_rows.append(
            {
                "Enhancer ID": f"{species}-{program_name.lower()}",
                "Species": assembly,
                "Primary TCP": program_name,
                "Class": "synthetic",
                "enformer_species": species,
            }
        )

metadata = pd.DataFrame(metadata_rows)
seq_data = SequenceData.from_model(sequences, model=model, metadata_df=metadata)
logger.info(f"Generated {len(seq_data)} self-contained sequence examples")

# %% [markdown]
# ## Extract layer embeddings
#
# We hook into one of the transformer tower layers and extract the
# hidden-state activations.  Because Enformer is multi-species, we process
# human and mouse sequences separately (each needs `species` passed to the
# forward call).

# %%
layers = model.list_layers()
logger.info(f"Total named layers: {len(layers)}")
# you can inspect the layers to pick a suitable one
layers[-5:]

# %% [markdown]
# For Enformer specifically, the meaningful extraction points are:
#
# - **`model.final_pointwise`** — 3072-dim, the canonical embedding. Best general-purpose choice.
# - **`model.transformer`** — 1536-dim, post-transformer but pre-pointwise projection. Same information content, just before the upproject + nonlinearity. Useful if you want a lower-dim representation without PCA.
# - **`model.transformer.N`** — individual transformer block outputs (N=0..10). Useful for probing how representations evolve across depth — earlier blocks capture more local grammar, later blocks more long-range regulatory logic.
# - **`model.conv_tower`** — 1536-dim, pre-transformer. Pure local motif features, no long-range attention. Good baseline to measure what the transformer adds.
# - **`model.stem`** — 768-dim, very low-level. Mostly k-mer detectors. Rarely useful except for probing.
#
# In practice, for most downstream tasks (variant effect prediction, enhancer classification, etc.), `final_pointwise` and `model.transformer` (last block output) are the two worth comparing. The rest are mainly useful for interpretability/probing experiments.

# %%
EMBED_LAYER = "model.transformer"  # the final transformer block output

# run_embeddings handles per-species extraction, UMAP/PCA/t-SNE, and saves plots.
color_cols = ["Primary TCP", "Class", "enformer_species"]
emb_cfg = OmegaConf.create(
    {
        "method": {
            "name": "embeddings",
            "layer": EMBED_LAYER,
            "batch_size": BATCH_SIZE,
            "umap": {"enabled": True, "n_neighbors": 2, "min_dist": 0.3, "color_by": color_cols},
            "tsne": {"enabled": True, "perplexity": 2, "color_by": color_cols},
            "pca": {"enabled": True, "color_by": color_cols},
        },
        "data": {"species_column": "enformer_species"},
        "save_embeddings": False,
        "seed": RANDOM_SEED,
        "plot": {"dpi": 150},
    }
)
all_embeddings = run_embeddings(model, seq_data, emb_cfg, OUTPUT_DIR)
logger.info(f"Extracted embeddings with shape {tuple(all_embeddings.shape)}")
