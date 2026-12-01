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
# # Push a model to Hugging Face Hub
#
# **Question:** how do you share a trained RegRex checkpoint so that others can load it with one
# `load_model` call?
#
# **Expected result:** a private repository `<your-username>/regrex-tutorial-model` on
# [Hugging Face Hub](https://huggingface.co/) holding the checkpoint, its license and a model card
# generated from the checkpoint metadata, and a model loaded back from it.
#
# **Requirements.** A Hugging Face account and a token with write access in the `HF_TOKEN`
# environment variable or a `.env` file; see the
# [Hugging Face Hub guide](../../../guides/huggingface-hub/). No GPU is needed. The tutorial
# downloads the public 25 MB `AllenInstitute/BG-human-dilatedCNN` checkpoint as the model to share.
#
# !!! warning "This notebook writes to your Hugging Face account"
#     Running it creates or updates the private repository named below. The documentation build
#     never runs it. Delete the repository afterwards if you do not need it (see the last section).

# %%
from huggingface_hub import hf_hub_download, whoami
from IPython.display import Markdown, display

from regrex.hub import generate_model_card, get_hf_token, push_to_hub
from regrex.models import load_model
from regrex.utils.logger import setup_logger

logger = setup_logger("push_model_to_hub")

# %% [markdown]
# ## Choose a checkpoint and a destination
#
# Any Lightning `.ckpt` written by RegRex training works; replace `checkpoint_path` with your own
# (for example `outputs/checkpoints/best.ckpt`). Here we download a published checkpoint and its
# license, which allows non-commercial redistribution with the notice kept.
#
# Every Hugging Face account can create repositories under its own username, so the destination
# is derived from your token.

# %%
SOURCE_REPO = "AllenInstitute/BG-human-dilatedCNN"
checkpoint_path = hf_hub_download(SOURCE_REPO, "human_dilatedCNN_epoch_12.ckpt")
license_path = hf_hub_download(SOURCE_REPO, "LICENSE")

token = get_hf_token(required=True)
REPO_ID = f"{whoami(token=token)['name']}/regrex-tutorial-model"
DESCRIPTION = f"Copy of {SOURCE_REPO}, pushed while following the RegRex Hugging Face Hub tutorial."
TAGS = ["regrex", "enhancer", "human"]  # alphanumeric only; avoid [, {, &, *, !, leading #
logger.info("Destination repository: %s", REPO_ID)

# %% [markdown]
# ## Preview the model card
#
# `generate_model_card` reads the architecture, species and target track names from the
# checkpoint's `hyper_parameters`. `push_to_hub` uploads the same card as the repository's
# `README.md`.

# %%
card = generate_model_card(checkpoint_path, REPO_ID, description=DESCRIPTION, tags=TAGS)
display(Markdown(card))

# %% [markdown]
# ## Push to the Hub
#
# `push_to_hub` creates the repository if it does not exist, uploads the checkpoint and the
# license file, and writes the model card. `private=True` keeps the repository visible only to
# you until you change it on the Hub.
#
# Evaluation metrics go into the card as well. By default they are read from a W&B summary next to
# the checkpoint; pass them explicitly with
# `metrics={"eval__pearson_mean": ..., "train__loss": ...}` (keys follow the `train__loss` /
# `eval__corr__{track}` convention).

# %%
url = push_to_hub(
    checkpoint_path,
    repo_id=REPO_ID,
    private=True,
    description=DESCRIPTION,
    tags=TAGS,
    license="other",
    license_name="allen-institute-software-license",
    license_file=license_path,
)
logger.info("Model available at: %s", url)

# %% [markdown]
# ## Load the model back
#
# Anyone with access to the repository loads it in one line. For a private repository,
# `load_model` uses the same `HF_TOKEN`.

# %%
model = load_model(REPO_ID)
logger.info("Loaded %d tracks, input_length=%d", len(model.target_names), model.input_length)

# %% [markdown]
# ## Clean up
#
# To delete the tutorial repository:
#
# ```python
# from huggingface_hub import delete_repo
#
# delete_repo(REPO_ID, token=token)
# ```
