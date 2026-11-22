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
# # Predicting the effect of a single-base variant
#
# This example asks how one A-to-C substitution changes two predicted
# accessibility tracks. It uses a small synthetic reference and a public
# DilatedCNN checkpoint, so the numbers demonstrate the API rather than a
# biological claim. Change the ALT base below and compare the deltas.
#
# The first run downloads model weights. A CPU is sufficient; no genome
# download or credentials are needed.

# %%
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np

import regrex

model = regrex.Model.from_checkpoint("AllenInstitute/BG-human-dilatedCNN")
track_names = model.module.track_names_for_species()[:2]
input_length = model.input_length

# %% [markdown]
# ## Make a tiny reference and VCF
#
# Coordinates in VCF are one-based. The input window is as long as the model's
# input, with the substitution near its centre.

# %%
rng = np.random.default_rng(17)
reference = "".join(rng.choice(list("ACGT"), size=input_length))
position = input_length // 2 + 1
ref_base = reference[position - 1]
alt_base = next(base for base in "ACGT" if base != ref_base)

workdir = TemporaryDirectory()
root = Path(workdir.name)
fasta = root / "toy.fa"
vcf = root / "toy.vcf"
_ = fasta.write_text(f">chrToy\n{reference}\n")
_ = vcf.write_text(
    "##fileformat=VCFv4.2\n"
    "##contig=<ID=chrToy,length=" + str(input_length) + ">\n"
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    f"chrToy\t{position}\ttoy_snp\t{ref_base}\t{alt_base}\t.\tPASS\t.\n"
)

# %% [markdown]
# ## Score the paired sequences
#
# `delta` is ALT minus REF after summing the model's output bins. A positive
# number means a higher model prediction for the alternate allele in that track.

# %%
effects = regrex.score_variants(model, vcf, fasta=fasta, tracks=track_names)
results = effects.to_dataframe()
results[["chrom", "pos", "ref", "alt", *(f"delta_{name}" for name in track_names)]]

# %% [markdown]
# ## Compare tracks
#
# The bars are model predictions on synthetic DNA, not measured variant effects.

# %%
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(track_names, effects.delta[0])
ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylabel("ALT − REF prediction")
ax.set_title("Predicted effect of a synthetic SNP")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Use a real variant set
#
# For a VCF/BCF, provide the matching indexed reference FASTA:
#
# ```python
# effects = regrex.score_variants(model, "variants.vcf.gz", fasta="hg38.fa", tracks=["cell_type"])
# effects.to_dataframe().to_csv("effects.tsv", sep="\t", index=False)
# ```
#
# For a GWAS table, first load `VariantData.from_tsv(...)` so the source
# column names are explicit. The loader currently scores SNP alleles; it skips
# indels and symbolic alleles.
#
# Paired windows that already exist, for example from an MPRA design, need no
# genome at all:
#
# ```python
# from regrex.data.inputs.variant_data import VariantData
#
# pairs = VariantData.from_sequences(ref_strings, alt_strings, input_length=model.input_length)
# effects = regrex.score_variants(model, pairs, tracks=track_names)
# ```
