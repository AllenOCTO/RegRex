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
# This example asks how single-base substitutions change two predicted
# accessibility tracks. It uses a small synthetic reference and a public
# DilatedCNN checkpoint, so the numbers demonstrate the API rather than a
# biological claim. The first part scores one SNP; the second scores a panel
# of SNPs in one call and shows which of them the model is sensitive to.
#
# The first run downloads model weights. A CPU is sufficient; no genome
# download or credentials are needed.

# %%
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np

import regrex
from regrex.plotting import CATEGORY_COLORS, PUBLICATION_RC, plot_signed_bars

plt.style.use(PUBLICATION_RC)  # the shared publication style for figures composed in this notebook

model = regrex.Model.from_checkpoint("AllenInstitute/BG-human-dilatedCNN")
track_names = model.module.track_names_for_species()[:2]
input_length = model.input_length

# %% [markdown]
# ## Make a tiny reference and VCF
#
# The reference is random DNA exactly one model input long, drawn with a fixed
# seed. The SNP sits at its centre, so the model sees the same amount of
# context on both sides. Its alternate allele is simply the first base that
# differs from the reference. VCF coordinates are one-based.

# %%
rng = np.random.default_rng(17)
reference = "".join(rng.choice(list("ACGT"), size=input_length))
position = input_length // 2 + 1
ref_base = reference[position - 1]
alt_base = next(base for base in "ACGT" if base != ref_base)

workdir = TemporaryDirectory()
root = Path(workdir.name)
fasta = root / "toy.fa"
_ = fasta.write_text(f">chrToy\n{reference}\n")

vcf_header = (
    f"##fileformat=VCFv4.2\n##contig=<ID=chrToy,length={input_length}>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
)


def vcf_record(pos: int, alt: str) -> str:
    """Return one biallelic SNP line for the toy contig, named by its change."""
    ref = reference[pos - 1]
    return f"chrToy\t{pos}\t{pos}{ref}>{alt}\t{ref}\t{alt}\t.\tPASS\t."


vcf = root / "toy.vcf"
_ = vcf.write_text(vcf_header + vcf_record(position, alt_base) + "\n")

# %% [markdown]
# ## Score the paired sequences
#
# `delta` is ALT minus REF after summing the model's output bins. A positive
# number means a higher model prediction for the alternate allele in that track.

# %%
effects = regrex.score_variants(model, vcf, fasta=fasta, tracks=track_names)
results = effects.to_dataframe()
results[["variant_id", "ref", "alt", *(f"delta_{name}" for name in track_names)]]

# %% [markdown]
# ## Compare tracks
#
# The bars are model predictions on synthetic DNA, not measured variant effects.

# %%
fig = plot_signed_bars(
    effects.delta[0],
    labels=track_names,
    value_label="ALT − REF prediction",
    title="Predicted effect of a synthetic SNP",
)
plt.show()

# %% [markdown]
# ## Score a panel of SNPs
#
# A VCF usually holds many variants, and one `score_variants` call scores them
# all. This panel is every substitution within 15 bases of the SNP above:
# 31 positions with three alternate alleles each. Scoring it takes about a
# minute and a half on a CPU.

# %%
panel_vcf = root / "panel.vcf"
panel_records = [
    vcf_record(pos, alt) for pos in range(position - 15, position + 16) for alt in "ACGT" if alt != reference[pos - 1]
]
_ = panel_vcf.write_text(vcf_header + "\n".join(panel_records) + "\n")

panel = regrex.score_variants(model, panel_vcf, fasta=fasta, tracks=track_names, batch_size=16)
panel_df = panel.to_dataframe()
lead_track = track_names[0]
delta_columns = [f"delta_{name}" for name in track_names]
len(panel_df)

# %% [markdown]
# ### Most substitutions barely matter
#
# A histogram of every predicted change shows the bulk of the panel piled up
# around zero, a few units either way against a reference prediction that is
# far larger (the `ref_` columns). Only a handful of substitutions sit in the
# tails.

# %%
fig, ax = plt.subplots(figsize=(5, 3))
bins = np.linspace(panel_df[delta_columns].min().min(), panel_df[delta_columns].max().max(), 25)
for name, color in zip(track_names, CATEGORY_COLORS, strict=False):
    ax.hist(panel_df[f"delta_{name}"], bins=bins, alpha=0.6, color=color, label=name)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("ALT − REF prediction")
ax.set_ylabel("Substitutions")
ax.set_title(f"All {len(panel_df)} predicted changes")
ax.legend(frameon=False)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### The strongest predicted changes
#
# Ranking by absolute change in the first track picks out the substitutions the
# model is most sensitive to. The table lists them with the reference
# prediction for scale; the bars show both tracks.

# %%
strongest = panel_df.reindex(panel_df[f"delta_{lead_track}"].abs().sort_values(ascending=False).index).head(10)
strongest[["variant_id", f"ref_{lead_track}", *delta_columns]]

# %%
strongest = strongest.sort_values(f"delta_{lead_track}")
fig, axes = plt.subplots(1, len(track_names), figsize=(7, 0.3 * len(strongest) + 1.2))
for ax, name in zip(axes, track_names, strict=True):
    plot_signed_bars(
        strongest[f"delta_{name}"].to_numpy(),
        labels=list(strongest["variant_id"]),
        horizontal=True,
        value_label="ALT − REF prediction",
        title=name,
        ax=ax,
    )
for ax in axes[1:]:
    ax.tick_params(labelleft=False)
fig.suptitle(f"Strongest predicted changes ({len(strongest)} of {len(panel_df)} substitutions)")
fig.tight_layout()
plt.show()

# %% [markdown]
# The two tracks largely agree on which substitutions matter and in which
# direction. In random DNA the model is responding to short sequence features
# it learned during training; at a real locus the same ranking points to
# candidate functional variants. For a dense scan of every position in a
# window, use the in silico mutagenesis tools described in the Interpretation
# API reference.
#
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
