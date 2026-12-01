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
# # Implementing a New Model in RegRex
#
# This tutorial walks through building a custom sequence-to-function model from
# scratch that integrates cleanly with the RegRex training, inference, and
# sequence-design pipelines.
#
# The example is a simple three-block convolutional network (no dilation, no
# transformers) so the architecture code stays short and the interface
# requirements stay front and centre.
#
# **What you'll learn**
#
# - The two-path forward contract (`forward` for training, `forward_onehot` for
#   gradient-based design)
# - Why `forward_onehot` must be fully differentiable and how to keep it that way
# - The four required properties every model must expose, and the output geometry
#   it declares
# - How to train it with `Training.run`, check held-out predictions and see which
#   bases it learned to use
# - How to declare it in YAML so the same recipe runs from the command line
#
# **Requirements:** a CPU and about two minutes; no downloads.

# %% [markdown]
# ## 1. The `BaseModel` contract
#
# Every model in RegRex inherits from `regrex.models.base.BaseModel`, which
# enforces two things: a set of abstract methods you must implement, and the
# tensor shape conventions those methods must respect.
#
# ### Shape conventions
#
# Dimension labels: `B` = batch size, `L` = sequence length in base pairs.
#
# | Tensor | Shape | Notes |
# |--------|-------|-------|
# | Integer input | `(B, L)` | Values in {0, 1, 2, 3} for A/C/G/T; 4 = N; −1 = padding |
# | One-hot input | `(B, L, 4)` | Channels-last float; use canonical encoding |
# | Model output | `(B, output_bins, num_tracks)` | Always 3-D, even for scalar models |
#
# For scalar models (single prediction per sequence), `output_bins = 1` and the
# output is `(B, 1, num_tracks)`.
#
# ### What you must implement
#
# ```
# forward(x)         — integer input (B, L) → predictions (B, output_bins, num_tracks)
# forward_onehot(x)  — one-hot input (B, L, 4) → predictions (B, output_bins, num_tracks)
#                      *** must be fully differentiable ***
# target_names       — list[str] of output track names
# input_length       — expected input length in base pairs
# bin_size           — base pairs per output bin (1 for scalar/GAP models)
# output_bins        — number of output bins (1 for scalar/GAP models)
# constraints        — ModelConstraints("scalar") or ModelConstraints("profile"):
#                      what the output bins mean (see section 3)
# ```

# %% [markdown]
# ## 2. Sequence encoding — always use the canonical utilities
#
# Never hardcode nucleotide indices or one-hot vectors. Import them from
# `regrex.utils.sequence_encoding`.

# %%
from regrex.utils.sequence_encoding import (
    NUM_BASES,  # 4 — number of standard DNA bases
    N_INDEX,  # 4 — integer index for ambiguous base N
    PADDING_INDEX,  # -1 — integer index for padding
    NUC_TO_IDX,  # {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
    indices_to_onehot,  # the canonical integer → one-hot conversion
)

print(f"NUC_TO_IDX = {NUC_TO_IDX}")
print(f"N_INDEX    = {N_INDEX}")
print(f"PADDING_INDEX = {PADDING_INDEX}")
print(f"NUM_BASES  = {NUM_BASES}")

# %% [markdown]
# `indices_to_onehot` converts an integer-encoded `(B, L)` tensor to a
# float one-hot `(B, L, 4)` tensor using the project's canonical encoding:
# N → `[0, 0, 0, 0]`, padding → `[0.25, 0.25, 0.25, 0.25]`.

# %%
import torch

batch = torch.tensor([[NUC_TO_IDX["A"], NUC_TO_IDX["C"], N_INDEX, PADDING_INDEX]])
onehot = indices_to_onehot(batch)
print(f"Input:  {batch}")
print(f"Output: {onehot}")

# %% [markdown]
# ## 3. Implementing `SimpleCNN`
#
# The model is three convolutional blocks (Conv1d → BatchNorm → ReLU), followed
# by global average pooling and a linear head.  It predicts a scalar per track
# (`output_bins = 1`).
#
# ### Key design choices
#
# 1. **Shared private method** — both `forward` and `forward_onehot` delegate to
#    `_forward_channels_first`, which works on a `(B, NUM_BASES, L)`
#    channels-first tensor.  This avoids duplicating the conv stack logic.
#
# 2. **Gradient-safe `forward_onehot`** — the only operation before the shared
#    path is `.transpose(1, 2)`, which is differentiable.  No `.detach()`,
#    `.item()`, `.numpy()`, or `torch.no_grad()` blocks appear anywhere in the
#    forward path.
#
# 3. **Output shape** — the linear output `(B, num_tracks)` is unsqueezed to
#    `(B, 1, num_tracks)` to satisfy the `(B, output_bins, num_tracks)` contract.
#
# 4. **Declared output geometry** — a single output bin could be one pooled value
#    per sequence or a one-bin profile. `constraints = ModelConstraints("scalar")`
#    says it is pooled, so RegRex selects scalar tasks and losses for it. Training
#    refuses a one-bin model that does not declare this.

# %%
import torch.nn as nn

from regrex.models import BaseModel
from regrex.models.base import ModelConstraints
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_onehot

logger = setup_logger(__name__)


class SimpleCNN(BaseModel):
    """Simple three-block convolutional network for sequence-to-function prediction.

    Applies three Conv1d + BatchNorm + ReLU blocks, global average pooling,
    and a linear head. Produces one scalar prediction per output track
    (``output_bins = 1``).

    Args:
        input_length: Input sequence length in base pairs.
        num_filters: Number of filters (channels) in each conv block.
        kernel_size: Convolutional kernel size (same padding preserves length).
        num_tracks: Number of output tracks.
        target_names: Names of the output tracks (length must equal num_tracks).
    """

    constraints = ModelConstraints("scalar")  # one pooled prediction per sequence and track

    def __init__(
        self,
        *,
        input_length: int,
        num_filters: int,
        kernel_size: int,
        num_tracks: int,
        target_names: list[str],
    ) -> None:
        super().__init__()

        if len(target_names) != num_tracks:
            msg = f"len(target_names)={len(target_names)} must equal num_tracks={num_tracks}"
            logger.error(msg)
            raise ValueError(msg)

        self._input_length = input_length
        self._target_names = list(target_names)

        # Three convolutional blocks with same-padding so the sequence length
        # is unchanged throughout the conv stack.
        self.conv_blocks = nn.Sequential(
            self._make_block(NUM_BASES, num_filters, kernel_size),
            self._make_block(num_filters, num_filters, kernel_size),
            self._make_block(num_filters, num_filters, kernel_size),
        )

        # Global average pooling collapses the sequence dimension → (B, num_filters).
        self.gap = nn.AdaptiveAvgPool1d(1)

        # Linear head maps filters → tracks.
        self.head = nn.Linear(num_filters, num_tracks)

    @staticmethod
    def _make_block(in_channels: int, out_channels: int, kernel_size: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding="same", bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
        )

    # ------------------------------------------------------------------
    # BaseModel properties
    # ------------------------------------------------------------------

    @property
    def target_names(self) -> list[str]:
        return self._target_names

    @property
    def input_length(self) -> int:
        return self._input_length

    @property
    def bin_size(self) -> int:
        # Global average pooling → one scalar per track → bin_size = 1.
        return 1

    @property
    def output_bins(self) -> int:
        return 1

    # ------------------------------------------------------------------
    # Forward paths
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for training (integer-encoded input).

        Args:
            x: Integer-encoded sequences of shape ``(B, L)``.

        Returns:
            Predictions of shape ``(B, 1, num_tracks)``.
        """
        # Convert integers to one-hot using the canonical project utility.
        # Output is (B, L, 4) channels-last.
        x_onehot = indices_to_onehot(x)

        expected_shape = (x.size(0), self._input_length, NUM_BASES)
        if x_onehot.shape != expected_shape:
            msg = f"Expected one-hot shape {expected_shape}, got {tuple(x_onehot.shape)}"
            logger.error(msg)
            raise ValueError(msg)

        # Transpose to channels-first (B, 4, L) for Conv1d, then run the shared
        # conv stack.
        return self._forward_channels_first(x_onehot.transpose(1, 2))

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """Forward pass for gradient-based design (one-hot input).

        This path is used by Ledidi and other gradient-based methods.  It must
        be fully differentiable — no detach, no .item(), no .numpy().

        Args:
            x: One-hot encoded sequences, channels-last: ``(B, L, 4)``.
            species: Ignored. Accepted for API compatibility with multi-species
                models.

        Returns:
            Predictions of shape ``(B, 1, num_tracks)``.
        """
        # .transpose is differentiable; gradients flow back to x unchanged.
        return self._forward_channels_first(x.transpose(1, 2))

    def _forward_channels_first(self, x: torch.Tensor) -> torch.Tensor:
        """Shared conv stack on channels-first input ``(B, NUM_BASES, L)``.

        Both forward paths call this after converting their respective inputs
        to channels-first layout.

        Args:
            x: Channels-first one-hot tensor of shape ``(B, NUM_BASES, L)``.

        Returns:
            Predictions of shape ``(B, 1, num_tracks)``.
        """
        x = self.conv_blocks(x)  # (B, num_filters, L)
        x = self.gap(x).squeeze(-1)  # (B, num_filters)
        x = self.head(x)  # (B, num_tracks)
        return x.unsqueeze(1)  # (B, 1, num_tracks)


# %% [markdown]
# ## 4. Smoke test: output shape and dtype

# %%
BATCH = 4
SEQ_LEN = 512
NUM_TRACKS = 8
NUM_FILTERS = 64
KERNEL_SIZE = 9

track_names = [f"track_{i}" for i in range(NUM_TRACKS)]

model = SimpleCNN(
    input_length=SEQ_LEN,
    num_filters=NUM_FILTERS,
    kernel_size=KERNEL_SIZE,
    num_tracks=NUM_TRACKS,
    target_names=track_names,
)
model.eval()

# Integer-encoded input (values 0–3)
x_int = torch.randint(0, NUM_BASES, (BATCH, SEQ_LEN))
with torch.no_grad():
    out_int = model(x_int)

print(f"forward()        input shape:  {x_int.shape}")
print(f"forward()        output shape: {out_int.shape}")
assert out_int.shape == (BATCH, 1, NUM_TRACKS)

# One-hot input (B, L, 4) float
x_onehot = indices_to_onehot(x_int)
with torch.no_grad():
    out_onehot = model.forward_onehot(x_onehot)

print(f"forward_onehot() input shape:  {x_onehot.shape}")
print(f"forward_onehot() output shape: {out_onehot.shape}")
assert out_onehot.shape == (BATCH, 1, NUM_TRACKS)

print("\nProperties:")
print(f"  target_names  : {model.target_names}")
print(f"  input_length  : {model.input_length}")
print(f"  bin_size      : {model.bin_size}")
print(f"  output_bins   : {model.output_bins}")
print(f"  num_tracks    : {model.num_tracks}")

# %% [markdown]
# ## 5. Gradient flow through `forward_onehot`
#
# Gradient-based design methods (e.g. Ledidi) optimise the input one-hot
# tensor directly.  For this to work, gradients must flow all the way from
# the loss back through the model to `x`.
#
# Verify this by computing a dummy loss and checking `x.grad` is non-zero
# after `backward()`.

# %%
x_design = torch.zeros(1, SEQ_LEN, NUM_BASES, requires_grad=True)
# Initialise with a valid one-hot sequence.
with torch.no_grad():
    x_design[:, :, NUC_TO_IDX["A"]] = 1.0  # all-A sequence

model.eval()  # keep BatchNorm/Dropout in inference mode during design optimisation (gradients still flow)
predictions = model.forward_onehot(x_design)  # (1, 1, num_tracks)
loss = predictions.sum()
loss.backward()

assert x_design.grad is not None, "No gradient reached x — forward_onehot is broken!"
assert x_design.grad.abs().sum() > 0, "Gradients are zero — check for detach() in the forward path."

print(f"x_design.grad.shape : {x_design.grad.shape}")
print(f"grad L1 norm        : {x_design.grad.abs().sum():.4f}")
print("Gradient flow: OK")

# %% [markdown]
# ## 6. Both paths must agree (up to float precision)
#
# `forward` and `forward_onehot` must produce identical predictions given
# equivalent inputs.  This is a useful sanity check after any architectural
# change.

# %%
model.eval()

x_int_single = torch.randint(0, NUM_BASES, (2, SEQ_LEN))
x_oh_single = indices_to_onehot(x_int_single)  # (2, L, 4) using canonical encoding

with torch.no_grad():
    out_a = model(x_int_single)
    out_b = model.forward_onehot(x_oh_single)

torch.testing.assert_close(out_a, out_b)
print("Both paths agree: OK")

# %% [markdown]
# ## 7. Train it with RegRex
#
# The checks above test the contract. Now train `SimpleCNN` through the same
# `Training` API the built-in models use, on a problem with a known answer: random
# 512 bp sequences with zero to three copies of the E-box `CACGTG` planted in each.
# The target is the number of E-boxes in the sequence plus noise, so a model that
# learns the motif should predict it well on sequences it never saw.
#
# `Data.from_arrays` takes the integer sequences `(N, L)` and targets
# `(N, output_bins, C)`, here `(N, 1, 1)`. The `fold` column assigns each sequence
# to `train`, `val` or `test`, and the track is unstranded (`"."`). `to_zarr`
# writes the dataset store to disk, which `Training.run` reads from.

# %%
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import regrex as rr
from regrex.experiments import Training
from regrex.plotting import plot_contribution_tracks, plot_measured_predicted
from regrex.utils.sequence_encoding import seq_to_indices

rng = np.random.default_rng(0)
NUM_SEQUENCES = 1200
MOTIF = seq_to_indices("CACGTG")  # E-box, (6,)

seq = rng.integers(0, NUM_BASES, size=(NUM_SEQUENCES, SEQ_LEN))  # (N, L)
for row in seq:
    for start in rng.choice(SEQ_LEN - len(MOTIF), size=rng.integers(0, 4), replace=False):
        row[start : start + len(MOTIF)] = MOTIF
windows = np.lib.stride_tricks.sliding_window_view(seq, len(MOTIF), axis=1)  # (N, L - 5, 6)
motif_counts = (windows == MOTIF).all(axis=-1).sum(axis=1)  # (N,), includes chance occurrences
activity = np.clip(motif_counts + rng.normal(0, 0.3, NUM_SEQUENCES), 0, None).astype(np.float32)

fold = np.repeat(["train", "val", "test"], [900, 150, 150])
workdir = Path(tempfile.mkdtemp(prefix="regrex-custom-model-"))
data = rr.Data.from_arrays(
    seq,
    activity[:, None, None],  # (N, output_bins=1, C=1)
    tracks=pd.DataFrame({"track_id": ["ebox_activity"], "strand": ["."]}),
    sequences=pd.DataFrame({"id": [f"seq_{i}" for i in range(NUM_SEQUENCES)], "fold": fold}),
    species="human",  # a label for the store; the sequences are synthetic
    target_metadata={"target": {"kind": "continuous"}},
    sequence_roles={"fold": "split"},
    track_roles={"strand": "strand"},
).to_zarr(workdir / "ebox.zarr")
pd.Series(fold).value_counts()

# %% [markdown]
# `Model.from_module` wraps the live module without copying it, so training updates
# `module` itself, starting from the weights it was built with; seed PyTorch first so
# they are the same on every run. A borrowed module has no recipe of its own, so
# `config="default"` names the training setup: AdamW with a linear learning-rate warmup.
# That warmup
# lasts 5,000 steps, which suits long runs; this run has about 600, so
# `scheduler.total_iters=20` shortens it. `mpra_regression` fits one scalar per
# sequence with a mean-squared-error loss and no reverse-complement augmentation.
# Training takes about a minute on a CPU.

# %%
torch.manual_seed(0)  # the initial weights; Training(seed=...) does not re-initialise a borrowed module
module = SimpleCNN(input_length=SEQ_LEN, num_filters=32, kernel_size=9, num_tracks=1, target_names=["ebox_activity"])
model = rr.Model.from_module(module)
training = Training(
    model=model,
    data=data.split("fold"),
    task="mpra_regression",
    config="default",
    augment=[],
    max_epochs=20,
    batch_size=32,
    learning_rate=3e-3,
    num_workers=0,
    seed=0,
    output_dir=workdir / "run",
    overrides=[
        "trainer.accelerator=cpu",
        "trainer.precision=32",
        "trainer.enable_progress_bar=false",
        "data.pin_memory=false",
        "scheduler.total_iters=20",
        "~logger",  # no W&B
    ],
)
result = training.run()
pd.Series(result.metrics)[["val__loss", "val__corr", "val__ccc"]].round(3)

# %% [markdown]
# These are the last epoch's validation metrics. Training updated `module` in place,
# so it now holds the last epoch's weights; the checkpoint with the lowest validation
# loss is saved separately at `result.best_checkpoint`. The 150 test sequences took
# no part in training or checkpoint selection. Predict them with `module` and compare
# with the target.

# %%
test = fold == "test"
module.eval()
with torch.no_grad():
    predicted = module(torch.from_numpy(seq[test])).squeeze((1, 2)).numpy()  # (150,)
plot_measured_predicted(
    activity[test],
    predicted,
    xlabel="Target: E-box count plus noise",
    ylabel="SimpleCNN prediction",
    title="150 held-out sequences",
)
plt.show()

# %% [markdown]
# The points should rise with the E-box count and lie close to the diagonal, with
# Pearson r well above 0.5. To see what the model uses, explain one held-out
# sequence with integrated gradients. `rr.contributions` runs through
# `forward_onehot`, which is why that path must keep its gradients. The boxes mark
# the E-boxes in the sequence.

# %%
row = np.flatnonzero(test)[np.argmax(motif_counts[test])]  # the test sequence with the most E-boxes
explained = rr.contributions(model, seq[row : row + 1], num_steps=32, seed=0)
starts = np.flatnonzero((windows[row] == MOTIF).all(axis=-1))
on_motif = sum(explained.scores[0, 0, s : s + len(MOTIF)].sum() for s in starts) / explained.scores[0, 0].sum()
logger.info(
    f"{len(starts)} E-boxes cover {len(starts) * len(MOTIF)} of {SEQ_LEN} bp and get {on_motif:.0%} of the scores"
)

plot_contribution_tracks(
    explained.scores[0],  # (C=1, L, 4)
    seq[row],
    [f"seq_{row}, ebox_activity"],
    regions=[(int(s), int(s) + len(MOTIF)) for s in starts],
    region_labels=["E-box"] * len(starts),
    figsize=(12, 2.4),
    title="Integrated gradients for a held-out sequence",
    xlabel="Position (bp)",
)
plt.show()

# %% [markdown]
# Peaks should fall inside the boxes: the model has found the motif rather than a
# shortcut. The logged line compares the share of the scores on the E-boxes with
# the share of the sequence they cover; spread evenly, the two would match.
#
# ## 8. Run the same recipe from YAML and the command line
#
# A borrowed module trains only in Python: `training.to_yaml()` refuses it, because
# nothing could rebuild the module in another process. To export a recipe, declare
# the model in a config instead. Keep the code in your own project; nothing goes
# into the RegRex package.
#
# **`my_models.py`** — the `SimpleCNN` class above, plus a factory. RegRex builds
# models from config by calling the `_target_` with the config values and two
# arguments it injects from the data: `target_names` and `species_list`.
#
# ```python
# def create_simple_cnn(
#     target_names: list[str], species_list: list[str] | None = None, **params
# ) -> SimpleCNN:
#     """Build a SimpleCNN from config; RegRex injects target_names and species_list."""
#     if species_list is not None and len(species_list) != 1:
#         msg = f"SimpleCNN has one output head, got species_list={species_list}."
#         logger.error(msg)
#         raise ValueError(msg)
#     return SimpleCNN(num_tracks=len(target_names), target_names=target_names, **params)
# ```
#
# **`configs/model/my_model.yaml`**
#
# ```yaml
# _target_: my_models.create_simple_cnn
# target_names: null  # injected at runtime from the data
# input_length: 512
# num_filters: 32
# kernel_size: 9
# ```
#
# Then declare the model by name and pass the same `config_dirs` to `Training`. Keep
# the other arguments as above, but give the recipe a new `output_dir`: section 7's
# directory already holds a finished run's checkpoints.
#
# ```python
# model = rr.Model("my_model", config_dirs=["configs"])
# training = Training(model=model, data=data.split("fold"), task="mpra_regression",
#                     config_dirs=["configs"], output_dir=workdir / "cli-run", ...)
# training.to_yaml("recipe.yaml")
# ```
#
# The exported file records the data path, the output directory, the model config and
# the search path for `configs/`. Replay it from a shell with `my_models.py` importable:
#
# ```bash
# PYTHONPATH=. regrex-train --config-dir . --config-name recipe
# ```
#
# ## Next steps
#
# - [Training for peak regression](../train_dilated_cnn_peak_regression/) trains a
#   built-in model on real accessibility data with the same `Training` API.
# - [Finetuning](../../../guides/finetuning/) adds a new head to a pretrained model.
