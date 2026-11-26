# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: regrex
#     language: python
#     name: python3
# ---

# Imports follow the notebook sections where they are introduced.
# ruff: noqa: E402

# %% [markdown]
# # Python quick start: from DNA to a plot
#
# **Question:** what CAGE activity does pretrained Enformer predict around the human
# *HBE1* promoter in K562 and HepG2? List the available models, load a real sequence,
# and draw two predicted tracks. No training, Hydra command or W&B login is needed.
#
# **Expected result:** *HBE1* encodes embryonic ε-globin. The erythroleukaemia line K562
# transcribes it; the liver line HepG2 does not. For this pretrained checkpoint and this
# input window, the K562 track carries a clear CAGE peak at the TSS and the HepG2 track
# stays low everywhere: the K562 value at the TSS is more than ten times the largest HepG2
# value anywhere in the window. That ratio describes this checkpoint on this sequence; it
# is not a threshold every model must meet.
#
# **Requirements:** install RegRex first. This example uses one CUDA GPU and network
# access for public model weights and a checksum-verified sequence file under 1 MB.
# Tested on an NVIDIA L40S: about one minute with cached downloads and 3.8 GB peak
# GPU tensor allocation; total device memory use also includes runtime overhead.
# Smaller GPUs have not been verified for this example.
# Model loading is separate from prediction and may take longer on the first run.
# The two tracks are predictions, not experimental measurements. This locus overlaps
# Enformer's training regions, so this is an API demonstration, not a held-out test.

# %% [markdown]
# ## Discover models
#
# The result maps registered checkpoint names to descriptions. Listing does not
# download weights. Some entries require access to private weights; this example uses
# the public `enformer-pretrained` checkpoint. These names select trained weights,
# whereas architecture configs such as `enformer` declare a model for training.

# %%
# --8<-- [start:discovery]
import regrex as rr

rr.list_models()
# --8<-- [end:discovery]

# %% [markdown]
# ## Load a real sequence
#
# This uses the same versioned input as the [promoter-attribution tutorial](../gradient_attribution/).
# The [bundle README](https://regrex-data.s3.amazonaws.com/tutorial/attribution/v1/README.md)
# records its sources and licences. `pooch` checks and caches the download. The HBE1
# row contains 196,608 bases of hg38 centred on its transcription start site (TSS).

# %%
# --8<-- [start:inputs]
import matplotlib.pyplot as plt
import pandas as pd
import pooch
import torch

from regrex.data import SequenceData
from regrex.models import load_model
from regrex.plotting import plot_tracks

path = pooch.retrieve(
    "https://regrex-data.s3.amazonaws.com/tutorial/attribution/v1/loci.tsv",
    known_hash="sha256:0532102c841b11e5321874fbb17a0adfd122b8b34e8c58b9b39c0660ed7873ba",
)
hbe1 = pd.read_csv(path, sep="\t", index_col="name").loc["HBE1"]
# --8<-- [end:inputs]

# %% [markdown]
# ## Predict and plot
#
# `load_model` returns an evaluation-mode model; `SequenceData` handles encoding and
# device placement. Enformer has separate species heads, so pass `species="human"`
# before selecting its K562 and HepG2 CAGE tracks (indices 4828 and 5109).
# `inference_mode` avoids storing gradients for this forward pass.
#
# The horizontal axis is the output-bin index, **not a genomic coordinate**. Each bin
# spans 128 bp; the 896 output bins cover the central 114,688 bp of the input.
# CAGE predicts transcription-initiation signal in the model's training-target units.
# Both rows share the same vertical scale, with cell types labelled explicitly. That shared
# scale is what shows the contrast: the HepG2 row is expected to stay low across the
# window, more than tenfold below the K562 peak at the TSS, so it looks almost flat. It is a
# prediction of little activity, not an empty track.

# %%
# --8<-- [start:prediction]
model = load_model("enformer-pretrained", device="cuda")
sequences = SequenceData.from_model([hbe1["sequence"]], model=model)
with torch.inference_mode():
    prediction = model.forward_onehot(sequences.prepare_onehot(), species="human")
profiles = prediction[0][:, [4828, 5109]].cpu().numpy()
fig, axes = plot_tracks(
    profiles, ["K562 CAGE", "HepG2 CAGE"], xlabel="Output bin (128 bp)", title="HBE1: predicted CAGE"
)
plt.show()
# --8<-- [end:prediction]

# %% [markdown]
# ## Check the result
#
# Verify the output dimensions, finite predictions and the precise FANTOM5 libraries
# behind the selected track indices. Descriptions alone need not be unique. The last
# check is the contrast the figure shows for this checkpoint and input: the K562 value at
# the TSS bin must exceed the largest HepG2 value anywhere in the window at least tenfold,
# so a low HepG2 row passes and a lost contrast fails. The TSS sits in the central output
# bin because the input window is centred on it.

# %%
from regrex.interpretation import load_target_metadata

metadata = load_target_metadata("human").set_index("index")
assert metadata.loc[[4828, 5109], "identifier"].tolist() == ["CNhs11250", "CNhs12328"]
assert len(hbe1["sequence"]) == model.input_length
assert prediction.shape == (1, model.output_bins, len(model.target_names["human"]))
assert profiles.shape == (model.output_bins, 2)
assert torch.isfinite(prediction).all()
assert len(axes) == 2
tss_bin = model.output_bins // 2
k562_at_tss, hepg2_window_max = profiles[tss_bin, 0], profiles[:, 1].max()
assert k562_at_tss > 10 * hepg2_window_max, (
    f"K562 at the TSS ({k562_at_tss:.1f}) is not tenfold the HepG2 window maximum ({hepg2_window_max:.1f})"
)
pd.DataFrame(
    {
        "identifier": metadata.loc[[4828, 5109], "identifier"].tolist(),
        "cell type": ["K562", "HepG2"],
        "statistic": ["predicted CAGE at the TSS bin", "largest predicted CAGE in the window"],
        "value": [k562_at_tss, hepg2_window_max],
    }
).round(1)

# %%
{"peak_gpu_allocated_gb": torch.cuda.max_memory_allocated() / 1e9}

# %% [markdown]
# The plot compares model predictions across the same genomic window, not measured
# expression or evidence of model accuracy. For a view centred on the HBE1 TSS and an
# explanation of individual bases, continue to the [promoter-attribution tutorial](../gradient_attribution/).
# It also shows how to switch to ALB and why cell-type context matters.
#
# To reuse a downloaded model in the notebook-oriented API, wrap it with
# `rr.Model.from_module(model)`; `rr.Model.from_checkpoint("enformer-pretrained")`
# instead loads another model. For your own DNA, replace `hbe1["sequence"]`; supply
# the model's full input context rather than treating a short promoter as the full locus.
