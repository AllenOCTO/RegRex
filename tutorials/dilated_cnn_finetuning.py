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
# # Finetuning a Dilated CNN with a custom head
#
# This tutorial showcases the finetuning building blocks in regrex on a small,
# fully synthetic example that runs anywhere (CPU, no downloads). It complements
# `tutorials/dilated_cnn_inference.py`, which runs inference on a pretrained
# model; here we take a (pretend-pretrained) `DilatedCNN` backbone and adapt it
# to a **new task** with a **new head**.
#
# We cover:
#
# 1. Replacing the output head to change the number of tracks (default linear probe).
# 2. Swapping in a **deeper MLP head** via `head_factory`.
# 3. **Freezing** the backbone vs. full finetuning, and counting trainable params.
# 4. Running a few training steps to confirm the head learns on synthetic targets.

# %% [markdown]
# > **Note — this is a runnable scaffold, not yet a scientific example.**
# > It uses fully synthetic data so it runs anywhere (CPU, no downloads) and
# > teaches the finetuning API. Reworking it into a real problem — train a
# > `DilatedCNN` on BICCN Motor Cortex data, then finetune on experimentally
# > tested enhancers — is tracked separately, along with the requirement that all
# > tutorials run without hardcoded local paths and solve an actual problem.

# %% [markdown]
# ## Setup

# %%
import copy

import torch
import torch.nn as nn

from regrex.models.dilated_cnn import create_dilated_cnn
from regrex.models.head_adapters import DilatedCNNAdapter
from regrex.models.head_builder import attach_head
from regrex.training.freezing import apply_freezing_config
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUM_BASES

logger = setup_logger("dilated_cnn_finetuning")

torch.manual_seed(0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def count_params(module: nn.Module) -> tuple[int, int]:
    """Return (trainable, total) parameter counts for a module."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return trainable, total


# %% [markdown]
# ## A small "pretrained" backbone
#
# We build a tiny `DilatedCNN` to stand in for a pretrained checkpoint. In a real
# workflow you would load one with `load_model(...)` (see the inference tutorial);
# the finetuning API below is identical regardless of how the backbone was obtained.
#
# The source model predicts 6 tracks; we will adapt it to a different task.

# %%
SEQ_LEN = 500
SOURCE_TRACKS = [f"source_track_{i}" for i in range(6)]

pretrained = create_dilated_cnn(
    target_names=SOURCE_TRACKS,
    input_length=SEQ_LEN,
    output_bins=1,  # scalar (global-average-pooled) output
    first_conv_filters=32,
    first_conv_filter_size=15,
    first_conv_pool=None,
    first_conv_activation={"_target_": "torch.nn.GELU"},
    first_conv_normalization={"_target_": "torch.nn.BatchNorm1d"},
    first_conv_dropout={"_target_": "torch.nn.Dropout", "p": 0.1},
    n_dil_layers=4,
    num_filters=32,
    filter_size=3,
    activation={"_target_": "torch.nn.ReLU"},
    normalization=None,
    dropout={"_target_": "torch.nn.Dropout", "p": 0.1},
    output_activation=None,
    dense_bias=True,
).to(DEVICE)

logger.info(f"Backbone input_length={pretrained.input_length}, output_bins={pretrained.output_bins}")
logger.info(f"Source head: {pretrained.output_linear}")

# %% [markdown]
# ## Synthetic finetuning task
#
# Random integer-encoded sequences `(B, L)` with values in `{0,1,2,3}`. For the
# targets we use the frozen backbone as a *teacher*: each new-task target is a
# random linear mix of the backbone's own predictions plus a little noise. This
# guarantees the signal is learnable from the backbone features, so a head
# trained on top of a frozen backbone can actually fit it (a genuine probe).

# %%
NEW_TRACKS = ["new_task_a", "new_task_b", "new_task_c"]
N_SAMPLES = 256

seqs = torch.randint(0, NUM_BASES, (N_SAMPLES, SEQ_LEN), device=DEVICE)

pretrained.eval()
with torch.no_grad():
    source_out = pretrained(seqs)  # (N, 1, 6)
projection = torch.randn(len(SOURCE_TRACKS), len(NEW_TRACKS), device=DEVICE)
targets = source_out @ projection + 0.05 * torch.randn(N_SAMPLES, 1, len(NEW_TRACKS), device=DEVICE)
logger.info(f"Synthetic data: seqs={tuple(seqs.shape)}, targets={tuple(targets.shape)}")

# %% [markdown]
# ## 1. Default head replacement (linear probe)
#
# `DilatedCNNAdapter` replaces the final `output_linear` layer with a fresh
# `nn.Linear` sized to the new number of tracks. This only changes the **output
# shape**; the head stays a single linear layer.

# %%
linear_adapter = DilatedCNNAdapter(copy.deepcopy(pretrained), num_tracks=len(NEW_TRACKS)).to(DEVICE)
linear_adapter.target_names = NEW_TRACKS

with torch.no_grad():
    out = linear_adapter(seqs[:4])
logger.info(f"Linear-probe head: {linear_adapter.base_model.output_linear}")
logger.info(f"Output shape: {tuple(out.shape)}  (B, output_bins, new_tracks)")

# %% [markdown]
# ## 2. Custom deeper MLP head via `head_factory`
#
# For classifier finetuning or richer regression heads, the replacement head can
# be an arbitrary module. Pass a `head_factory(in_features, num_tracks) -> nn.Module`;
# it is used directly instead of mirroring the old linear layer. `in_features` is
# inferred from the pretrained head so the new head slots in cleanly.


# %%
def mlp_head(in_features: int, num_tracks: int) -> nn.Module:
    """A two-hidden-layer MLP head with dropout."""
    return nn.Sequential(
        nn.Linear(in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, num_tracks),
    )


mlp_adapter = DilatedCNNAdapter(copy.deepcopy(pretrained), num_tracks=len(NEW_TRACKS), head_factory=mlp_head).to(DEVICE)
mlp_adapter.target_names = NEW_TRACKS

with torch.no_grad():
    out = mlp_adapter(seqs[:4])
logger.info(f"MLP head: {mlp_adapter.base_model.output_linear}")
logger.info(f"Output shape: {tuple(out.shape)}  (unchanged contract: B, output_bins, new_tracks)")

# %% [markdown]
# A finetuning config selects the head with a head block (`finetuning.adapter`, e.g.
# `conf/head/dilated_cnn.yaml`) whose `_target_` names the adapter class. The shared
# head builder used by `train.py` checks that the head accepts this backbone and builds
# it. An importable head factory can be named in the block as
# `head_factory: {_target_: my_module.mlp_head, _partial_: true}`.

# %%
config_adapter, resolved_head = attach_head(
    copy.deepcopy(pretrained),
    {"_target_": "regrex.models.head_adapters.DilatedCNNAdapter"},
    num_tracks=len(NEW_TRACKS),
    input_length=pretrained.input_length,
)
logger.info(f"Config-built adapter: {type(config_adapter).__name__}, head block: {resolved_head}")

# %% [markdown]
# ## 3. Freeze the backbone vs. full finetune
#
# Whether this is a *probe* (frozen backbone) or a *full finetune* is controlled
# by the freezing config, independently of the head. `apply_freezing_config` with
# `unfreeze_groups=[head]` freezes everything except the head.

# %%
frozen = DilatedCNNAdapter(copy.deepcopy(pretrained), num_tracks=len(NEW_TRACKS), head_factory=mlp_head).to(DEVICE)
apply_freezing_config(frozen, {"unfreeze_groups": ["head"]})

full = DilatedCNNAdapter(copy.deepcopy(pretrained), num_tracks=len(NEW_TRACKS), head_factory=mlp_head).to(DEVICE)
# no freezing config -> everything trainable

frozen_trainable, frozen_total = count_params(frozen)
full_trainable, full_total = count_params(full)
logger.info(f"Frozen backbone : {frozen_trainable:>7,} / {frozen_total:,} params trainable (head only)")
logger.info(f"Full finetune   : {full_trainable:>7,} / {full_total:,} params trainable (head + backbone)")

# %% [markdown]
# ## 4. Train the head on the synthetic targets
#
# A short training loop over the head-only (frozen) adapter. We put the whole
# adapter in `eval()` mode so the frozen backbone's BatchNorm running statistics
# don't drift, then flip only the trainable head back to `train()` so its Dropout
# stays active while it learns. Loss should drop as the MLP head fits the teacher
# signal — confirming gradients flow to the new head.

# %%
model = frozen
model.eval()  # freeze backbone stats: BatchNorm/Dropout in inference mode
model.base_model.output_linear.train()  # re-enable the trainable head's Dropout
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-2)

batch_size = 64
n_epochs = 15
for epoch in range(n_epochs):
    perm = torch.randperm(N_SAMPLES, device=DEVICE)
    epoch_loss = 0.0
    n_batches = 0
    for start in range(0, N_SAMPLES, batch_size):
        idx = perm[start : start + batch_size]
        preds = model(seqs[idx])  # (B, 1, C)
        loss = loss_fn(preds, targets[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        n_batches += 1
    if epoch % 3 == 0 or epoch == n_epochs - 1:
        logger.info(f"epoch {epoch:>2d}  mean MSE = {epoch_loss / n_batches:.4f}")

# %% [markdown]
# ## Summary
#
# - `DilatedCNNAdapter` (and `GenericHeadAdapter`) replace the output head; by
#   default this is a linear probe that only changes the output shape.
# - `head_factory` lets you install any head — e.g. a deeper MLP — through the
#   same adapter interface, reachable from Python or from a Hydra `finetuning.adapter`
#   config.
# - Freezing is orthogonal: pair a frozen backbone with a linear or MLP head for a
#   (non-)linear probe, or unfreeze it for a full finetune.
#
# Next steps: point the backbone at a real checkpoint via `load_model(...)`, and
# swap the synthetic targets for a `ZarrDataModule` / scalar dataset to run the
# full training pipeline (`regrex/train.py --config-name config_finetune_dilated_cnn`).
