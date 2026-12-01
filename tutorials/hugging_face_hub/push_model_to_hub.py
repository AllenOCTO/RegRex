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
# [Hugging Face Hub](https://huggingface.co/) holding a checkpoint and a model card generated from
# its metadata, and the same model loaded back from the Hub.
#
# **Requirements.** A Hugging Face account and a token with write access in the `HF_TOKEN`
# environment variable or a `.env` file; see the
# [Hugging Face Hub guide](../../../guides/huggingface-hub/). No GPU or downloads are needed: the
# model to share is trained for one epoch on random data, which takes under a minute on a CPU.
#
# !!! warning "This notebook writes to your Hugging Face account"
#     Running it creates or updates the private repository named below. The documentation build
#     never runs it. Delete the repository afterwards if you do not need it (see the last section).

# %%
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import whoami
from IPython.display import Markdown, display

import regrex as rr
from regrex.experiments import Training
from regrex.hub import generate_model_card, get_hf_token, push_to_hub
from regrex.models import load_model
from regrex.utils.logger import setup_logger

logger = setup_logger("push_model_to_hub")

# %% [markdown]
# ## Make a checkpoint to share
#
# Any Lightning `.ckpt` written by RegRex training can be pushed; with your own run, set
# `checkpoint_path` to its best checkpoint and skip this section. Here we write one quickly: a
# `dilated_cnn` trained for one epoch on random sequences with random targets for two made-up
# cell types. It learns nothing, but it is a real checkpoint with the metadata the Hub card and
# `load_model` read.
#
# The three overrides keep the run local and portable: `~logger` turns off W&B logging, and the
# trainer runs on the CPU in 32-bit precision.

# %%
rng = np.random.default_rng(0)
n_sequences, input_length = 48, 2114
tracks = ["cell_type_a", "cell_type_b"]
workdir = Path(tempfile.mkdtemp(prefix="regrex-hub-"))

data = rr.Data.from_arrays(
    rng.integers(0, 4, size=(n_sequences, input_length)),  # integer DNA, (N, L)
    rng.random((n_sequences, 1, len(tracks)), dtype=np.float32),  # targets, (N, output_bins, C)
    tracks=pd.DataFrame({"track_id": tracks, "strand": "."}),
    track_roles={"strand": "strand"},
    sequences=pd.DataFrame({"id": [f"seq{i}" for i in range(n_sequences)], "fold": ["train"] * 40 + ["val"] * 8}),
    sequence_roles={"fold": "split"},
    species="human",
    target_metadata={"target": {"kind": "continuous"}},
).to_zarr(workdir / "random.zarr").split("fold")

training = Training(
    model=rr.Model("dilated_cnn"),
    data=data,
    task="peak_regression",
    max_epochs=1,
    batch_size=8,
    num_workers=0,
    seed=0,
    output_dir=workdir / "run",
    overrides=["~logger", "trainer.accelerator=cpu", "trainer.precision=32"],
)
checkpoint_path = training.run().best_checkpoint
logger.info("Checkpoint to share: %s", checkpoint_path)

# %% [markdown]
# ## Choose the destination
#
# Every Hugging Face account can create repositories under its own username, so the destination
# is derived from your token.

# %%
token = get_hf_token(required=True)
REPO_ID = f"{whoami(token=token)['name']}/regrex-tutorial-model"
DESCRIPTION = "DilatedCNN trained for one epoch on random data while following the RegRex Hub tutorial."
TAGS = ["regrex", "tutorial"]  # alphanumeric only; avoid [, {, &, *, !, leading #
logger.info("Destination repository: %s", REPO_ID)

# %% [markdown]
# ## Preview the model card
#
# `generate_model_card` reads the architecture, species and track names from the checkpoint.
# `push_to_hub` uploads the same card as the repository's `README.md`.

# %%
card = generate_model_card(checkpoint_path, REPO_ID, description=DESCRIPTION, tags=TAGS)
display(Markdown(card))

# %% [markdown]
# ## Check what will be uploaded
#
# The checkpoint file goes to the Hub unchanged. Besides the weights it holds the full resolved
# run config and a provenance record: package versions and git commit, the seed, the hardware
# settings, and the identity of the training data, including the **local path** of the dataset
# store. Anyone who can read the repository can read these. Look at them before you push, and
# keep the repository private if a path or setting should not be shared.

# %%
provenance = rr.Model.from_checkpoint(checkpoint_path).provenance
{key: provenance[key] for key in ("data", "versions", "seed")}

# %% [markdown]
# ## Push to the Hub
#
# `push_to_hub` creates the repository if it does not exist, uploads the checkpoint and writes the
# model card. `private=True` keeps the repository visible only to you: a new repository is created
# private, and if the repository already exists as a public one, `push_to_hub` stops instead of
# uploading.
#
# For a real model, add what readers need to reuse it: evaluation metrics with
# `metrics={"eval__pearson_mean": ..., "train__loss": ...}` (read from a W&B summary next to the
# checkpoint when omitted), and a license with `license=` or `license_file=`.

# %%
url = push_to_hub(checkpoint_path, repo_id=REPO_ID, private=True, description=DESCRIPTION, tags=TAGS)
logger.info("Model available at: %s", url)

# %% [markdown]
# ## Load the model back
#
# Anyone with access to the repository loads it in one line. For a private repository,
# `load_model` uses the same `HF_TOKEN`.

# %%
model = load_model(REPO_ID)
logger.info("Loaded %s with tracks %s", type(model).__name__, model.target_names)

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
