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

# %% [markdown]
# # Python quick start: from DNA to a plot
#
# **Question:** what CAGE activity does pretrained Enformer predict in K562 and HepG2
# around two human promoters, *HBE1* and *ACTB*? List the available models, load two real
# sequences, and draw the predicted tracks. No training, Hydra command or W&B login is needed.
#
# **Expected result:** *HBE1* encodes embryonic ε-globin. The erythroleukaemia line K562
# transcribes it; the liver line HepG2 does not. For this pretrained checkpoint and this
# input window, the K562 track carries a clear CAGE peak at the TSS and the HepG2 track
# stays low everywhere: the K562 value at the TSS is more than ten times the largest HepG2
# value anywhere in the window. *ACTB* encodes β-actin, a housekeeping gene; here both
# cell types show a strong peak at its TSS, within fivefold of each other. These ratios
# describe this checkpoint on these sequences; they are not thresholds every model must meet.
#
# **Requirements:** install RegRex with the
# [notebooks extra](../../../getting-started/installation/#from-github-into-your-own-project)
# (`regrex-bio[notebooks]`, or `uv sync --extra notebooks` in a checkout), which provides
# `pooch` for the checksum-verified download. This example needs network access for public
# model weights and a checksum-verified sequence file under 1 MB. It uses a CUDA GPU when
# one is available and the CPU otherwise. Tested on an NVIDIA H200: about one minute with
# cached downloads and 6.5 GB peak GPU tensor allocation for the two sequences in one
# batch; total device memory use also includes runtime overhead. On a CPU the prediction
# took 15 seconds on a 48-core server, longer on a laptop, and about 6 GB of memory.
# Smaller GPUs have not been verified for this example; to halve the peak, predict the
# two rows of `loci` one at a time.
# Model loading is separate from prediction and may take longer on the first run.
# The tracks are predictions, not experimental measurements. The HBE1 window overlaps
# Enformer's training regions and the ACTB window its validation regions, so this is an
# API demonstration, not a held-out test.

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
# ## Load two real sequences
#
# This uses version 2 of the input bundle behind the
# [promoter-attribution tutorial](../gradient_attribution/), which adds the ACTB promoter.
# The [bundle README](https://regrex-data.s3.amazonaws.com/tutorial/attribution/v2/README.md)
# records its sources and licences. `pooch` checks and caches the download. Each row of
# `loci.tsv` holds 196,608 bases of hg38 centred on a promoter's transcription start site
# (TSS); this example takes the HBE1 and ACTB rows.

# %%
# --8<-- [start:inputs]
import matplotlib.pyplot as plt
import pandas as pd
import pooch
import torch

from regrex.data import SequenceData
from regrex.interpretation import load_target_metadata
from regrex.models import load_model
from regrex.plotting import plot_tracks

path = pooch.retrieve(
    "https://regrex-data.s3.amazonaws.com/tutorial/attribution/v2/loci.tsv",
    known_hash="sha256:81b0af43fd65a28ee9fca2872a605fcfab705ac0509e10f3ba52f5b3462b5e4e",
)
loci = pd.read_csv(path, sep="\t", index_col="name").loc[["HBE1", "ACTB"]]
# --8<-- [end:inputs]

# %% [markdown]
# ## Predict and plot
#
# `load_model` returns an evaluation-mode model; `SequenceData` handles encoding and
# device placement for both sequences at once. Enformer has separate species heads, so
# pass `species="human"`. Its 5,313 human tracks are listed by `load_target_metadata`;
# we select the K562 and HepG2 CAGE tracks by their FANTOM5 library identifiers, because
# descriptions alone need not be unique. To find the candidates for another cell type, run
# `from regrex.interpretation import search_targets` and then
# `search_targets(r"^CAGE:.*K562")`. `inference_mode` avoids storing gradients for this
# forward pass.
#
# The horizontal axis is the output-bin index, **not a genomic coordinate**. Each bin
# spans 128 bp; the 896 output bins cover the central 114,688 bp of the input, so the
# TSS sits in the middle of each figure. CAGE predicts transcription-initiation signal in
# the model's training-target units. One figure is drawn per promoter; within a figure the
# two cell types share the vertical scale, with cell types labelled explicitly.
#
# That shared scale is what shows the contrast at HBE1: the HepG2 row stays low across the
# window, more than tenfold below the K562 peak at the TSS, so it looks almost flat. It is
# a prediction of little activity, not an empty track. At ACTB both rows carry a strong
# peak at the centre.

# %%
# --8<-- [start:prediction]
device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model("enformer-pretrained", device=device)
targets = load_target_metadata("human").set_index("identifier")
tracks = targets.loc[["CNhs11250", "CNhs12328"], "index"].tolist()  # K562 and HepG2 CAGE
sequences = SequenceData.from_model(loci["sequence"].tolist(), model=model)
with torch.inference_mode():
    prediction = model.forward_onehot(sequences.prepare_onehot(), species="human")
profiles = prediction[:, :, tracks].cpu().numpy()  # (2 promoters, output_bins, 2 cell types)
for name, locus_profiles in zip(loci.index, profiles):
    fig, axes = plot_tracks(
        locus_profiles, ["K562 CAGE", "HepG2 CAGE"], xlabel="Output bin (128 bp)", title=f"{name}: predicted CAGE"
    )
    plt.show()
# --8<-- [end:prediction]

# %% [markdown]
# ## Check the result
#
# Verify the output dimensions, finite predictions and the track indices behind the
# selected FANTOM5 libraries. The last checks are the two patterns the figures show for
# this checkpoint and these inputs. The
# TSS sits in the central output bin because each window is centred on it; "at the TSS"
# below means the largest value within two bins of it. At HBE1 the K562 value at the TSS
# must exceed the largest HepG2 value anywhere in the window at least tenfold, so a low
# HepG2 row passes and a lost contrast fails. At ACTB both cell types must exceed 100 at the
# TSS and lie within fivefold of each other, so a promoter firing in one cell type only fails.

# %%
assert tracks == [4828, 5109]
assert loci["sequence"].str.len().eq(model.input_length).all()
assert prediction.shape == (2, model.output_bins, len(model.target_names["human"]))
assert profiles.shape == (2, model.output_bins, 2)
assert torch.isfinite(prediction).all()
assert len(axes) == 2
tss_bin = model.output_bins // 2
at_tss = profiles[:, tss_bin - 2 : tss_bin + 3].max(axis=1)  # (2 promoters, 2 cell types), within two bins of the TSS
in_window = profiles.max(axis=1)  # (2 promoters, 2 cell types), anywhere in the window
hbe1_k562_tss, hbe1_hepg2_window = at_tss[0, 0], in_window[0, 1]
assert hbe1_k562_tss > 10 * hbe1_hepg2_window, (
    f"HBE1: K562 at the TSS ({hbe1_k562_tss:.1f}) is not tenfold the HepG2 window maximum ({hbe1_hepg2_window:.1f})"
)
actb_tss = at_tss[1]
assert actb_tss.min() > 100 and actb_tss.max() < 5 * actb_tss.min(), (
    f"ACTB: values at the TSS {actb_tss.round(1).tolist()} are not both strong"
)
pd.DataFrame(
    {
        "promoter": ["HBE1", "HBE1", "ACTB", "ACTB"],
        "cell type": ["K562", "HepG2"] * 2,
        "at the TSS": at_tss.ravel(),
        "largest in the window": in_window.ravel(),
    }
).round(1)

# %%
# Peak GPU tensor memory of this run, as quoted in the requirements above (None on a CPU).
{"peak_gpu_allocated_gb": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None}

# %% [markdown]
# The plots compare model predictions across each genomic window, not measured
# expression or evidence of model accuracy. Together they show the two behaviours a
# sequence-to-function model must get right: a promoter that is active in one cell type
# only (HBE1) and one that is active in both (ACTB). For a view centred on the HBE1 TSS and
# an explanation of individual bases, continue to the
# [promoter-attribution tutorial](../gradient_attribution/). It also shows how to switch to
# ALB and why cell-type context matters.
#
# To reuse a downloaded model in the notebook-oriented API, wrap it with
# `rr.Model.from_module(model)`; `rr.Model.from_checkpoint("enformer-pretrained")`
# instead loads another model. For your own DNA, replace the sequences in `loci`; supply
# the model's full input context rather than treating a short promoter as the full locus.
