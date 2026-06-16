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
# # Pushing a Model to HuggingFace Hub
#
# This tutorial shows how to share a trained enhancer-designer model on
# [HuggingFace Hub](https://huggingface.co/). Pushing uploads the Lightning
# checkpoint and auto-generates a model card from checkpoint metadata.

# %% [markdown]
# ## Setup

# %%
import tempfile

import torch

from enhancerdesigner.hub import generate_model_card, push_to_hub
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger("push_model_to_hub")

# %% [markdown]
# ## Configuration
#
# Set `CHECKPOINT_PATH` to your trained `.ckpt` file and `REPO_ID` to the
# HuggingFace repository you want to create or update.
#
# Authentication is resolved automatically from the `HF_TOKEN` environment
# variable or the `.env` file. See the
# [HuggingFace Hub guide](../docs/guides/huggingface-hub.md) for setup details.

# %%
# Replace with your actual checkpoint path and repo ID.
# CHECKPOINT_PATH = "outputs/checkpoints/best.ckpt"
# REPO_ID = "AllenInstitute/my-enhancer-model"

# For this tutorial we use a synthetic checkpoint so the card can be rendered
# without a real training run.
_tmp = tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False)
torch.save(
    {
        "hyper_parameters": {
            "model_config": {"_target_": "enhancerdesigner.models.dilated_cnn.create_dilated_cnn"},
            "target_names": ["Microglia", "Astrocytes", "Excitatory_neurons", "Inhibitory_neurons"],
            "species": "human",
        }
    },
    _tmp.name,
)
CHECKPOINT_PATH = _tmp.name
REPO_ID = "AllenInstitute/my-enhancer-model"

# %% [markdown]
# ## Preview the model card
#
# Before pushing, it is useful to inspect the auto-generated model card.
# `generate_model_card` reads architecture, species, and target track names
# directly from the checkpoint's `hyper_parameters` dict.

# %%
card = generate_model_card(
    CHECKPOINT_PATH,
    REPO_ID,
    description="Sequence-to-function model trained on human brain enhancers.",
    tags=["brain", "enhancer", "human"],  # alphanumeric only; avoid [, {, &, *, !, leading #
    metrics={
        "eval__pearson_mean": 0.72,
        "eval__pearson_median": 0.68,
        "train__loss": 0.034,
    },
)
print(card)

# %% [markdown]
# ## Push to Hub
#
# `push_to_hub` will:
# 1. Create the repository if it does not exist.
# 2. Upload the `.ckpt` file.
# 3. Generate and upload the model card as `README.md`.
#
# Metrics are loaded automatically from the W&B summary file adjacent to the
# checkpoint if present. Pass `metrics=` explicitly to override.

# %%
# url = push_to_hub(
#     CHECKPOINT_PATH,
#     repo_id=REPO_ID,
#     private=True,
#     description="Sequence-to-function model trained on human brain enhancers.",
#     tags=["brain", "enhancer", "human"],  # alphanumeric only; avoid [, {, &, *, !, leading #
# )
# logger.info(f"Model available at: {url}")

# %% [markdown]
# ## Push with explicit metrics
#
# If W&B is not available or you want to include specific metrics, pass them
# directly. Keys follow the `train__loss` / `eval__corr__{track}` convention.

# %%
# metrics = {
#     "eval__pearson_mean": 0.72,
#     "eval__pearson_median": 0.68,
#     "train__loss": 0.034,
# }
#
# url = push_to_hub(
#     CHECKPOINT_PATH,
#     repo_id=REPO_ID,
#     private=True,
#     description="Sequence-to-function model trained on human brain enhancers.",
#     tags=["brain", "enhancer", "human"],
#     metrics=metrics,
# )
# logger.info(f"Model available at: {url}")

# %% [markdown]
# ## Loading the model back
#
# Once pushed, anyone with access can load the model in one line:

# %%
# from enhancerdesigner.models import load_model
#
# model = load_model(REPO_ID)
# logger.info(f"Loaded model with {len(model.target_names)} tracks, input_length={model.input_length}")
