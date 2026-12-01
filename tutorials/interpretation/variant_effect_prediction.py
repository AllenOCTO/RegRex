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
# **Question:** how much does a single-base substitution change a model's
# predicted regulatory activity, and which substitutions in a window matter
# most?
#
# `regrex.score_variants` answers it by predicting the reference and alternate
# alleles of each variant in the same window and reporting the difference. This
# example uses a small synthetic reference and a public DilatedCNN checkpoint,
# so the numbers demonstrate the API rather than a biological claim. The first
# part scores one SNP supplied three different ways; the second scores a panel
# of 93 SNPs in one call and shows which of them the model is sensitive to.
#
# **Expected result.** The three input routes (a VCF, a GWAS-style table and
# paired strings) give identical ALT − REF predictions for the same SNP. Across
# the panel, most substitutions change the prediction by a small fraction of
# the reference value, a few in the tails dominate, and the two tracks rank
# the substitutions similarly. The checks at the end fail if any of this
# regresses.
#
# **Requirements.** A CPU, and network access for the checkpoint
# (`AllenInstitute/BG-human-dilatedCNN`, about 25 MB, downloaded
# once from the Hugging Face Hub). No GPU, genome download or credentials are
# needed. With four threads of an Intel Xeon Platinum 8581C the notebook runs
# in about 6 minutes, and in about 30 seconds with all 224 cores; it peaks at
# about 1.6 GB of memory. The 93-SNP panel is the slowest cell.
#
# To run it, download [the notebook](variant_effect_prediction.ipynb) and open
# it in a Jupyter environment where `regrex-bio` is installed, or execute it
# from a RegRex checkout:
#
# ```bash
# uv run --group tutorials python scripts/tutorial_docs.py execute --execution cpu \
#   --name variant_effect_prediction --output-dir executed
# ```

# %%
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import regrex
from regrex.data.inputs.variant_data import VariantData
from regrex.plotting import PUBLICATION_RC, plot_distributions, plot_signed_bars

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
# ## Three ways to supply variants
#
# `score_variants` takes a VCF/BCF path, as above, or a `VariantData` built by
# one of its loaders. A GWAS Catalog table carries chromosome, position and a
# `rs<ID>-<ALLELE>` risk allele in named columns, so `VariantData.from_tsv`
# asks for those column names explicitly and still needs the FASTA. Paired
# reference and alternate windows that already exist, for example from an MPRA
# design, go straight to `VariantData.from_sequences` with no genome at all.
# All three routes describe the same SNP here and must agree.

# %%
gwas = root / "gwas.tsv"
pd.DataFrame(
    {
        "SNPS": ["rs1"],
        "CHR_ID": ["chrToy"],
        "CHR_POS": [position],
        "STRONGEST SNP-RISK ALLELE": [f"rs1-{alt_base}"],
        "DISEASE/TRAIT": ["toy trait"],
    }
).to_csv(gwas, sep="\t", index=False)
from_table = VariantData.from_tsv(
    gwas,
    fasta,
    input_length=input_length,
    chr_col="CHR_ID",
    pos_col="CHR_POS",
    allele_col="STRONGEST SNP-RISK ALLELE",
)

alternate = reference[: position - 1] + alt_base + reference[position:]
from_strings = VariantData.from_sequences([reference], [alternate], pd.DataFrame({"variant_id": ["toy_snp"]}))

routes = {
    "VCF path": effects,
    "VariantData.from_tsv": regrex.score_variants(model, from_table, tracks=track_names),
    "VariantData.from_sequences": regrex.score_variants(model, from_strings, tracks=track_names),
}
agreement = pd.DataFrame({route: result.delta[0] for route, result in routes.items()}, index=track_names).T
agreement.round(4)

# %% [markdown]
# ## Score a panel of SNPs
#
# A VCF usually holds many variants, and one `score_variants` call scores them
# all. This panel is every substitution within 15 bases of the SNP above:
# 31 positions with three alternate alleles each. Scoring it is the slowest
# step of the notebook and takes most of the runtime stated at the top.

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
# One violin per track of every predicted change shows the bulk of the panel
# piled up around zero, a few units either way against a reference prediction
# that is far larger (the `ref_` columns). Only a handful of substitutions,
# the points in the tails, stand out.

# %%
fig = plot_distributions(
    [panel_df[column].to_numpy() for column in delta_columns],
    labels=track_names,
    kind="violin",
    points=True,
    ylabel="ALT − REF prediction",
    title=f"All {len(panel_df)} predicted changes in the panel",
    figsize=(5.5, 3.2),
)
_ = fig.axes[0].axhline(0, color="black", linewidth=0.8)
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
# How closely do the two tracks agree? A rank correlation over the whole panel
# and the share of substitutions with the same sign of change put a number on it.

# %%
rank_correlation = stats.spearmanr(panel_df[delta_columns[0]], panel_df[delta_columns[1]]).statistic
same_sign = (np.sign(panel_df[delta_columns[0]]) == np.sign(panel_df[delta_columns[1]])).mean()
pd.Series({"Spearman correlation": rank_correlation, "Same direction": same_sign}, name="Both tracks").round(3)

# %% [markdown]
# The two tracks largely agree on which substitutions matter and in which
# direction: Spearman ρ ≈ 0.99, and 90 of the 93 substitutions move both
# tracks the same way. In random DNA the model is responding to short sequence features
# it learned during training; at a real locus the same ranking points to
# candidate functional variants. For a dense scan of every position in a
# window, use the in silico mutagenesis tools described in the
# [Interpretation API reference](../../../api/interpretation/).
#
# ## Checks
#
# These assertions encode the expected result stated at the top: the three
# input routes agree, the panel is complete, and the model is not indifferent
# to every substitution. They fail if the behaviour this page demonstrates
# regresses.

# %%
routes_delta = agreement.to_numpy()
np.testing.assert_allclose(routes_delta, np.broadcast_to(routes_delta[0], routes_delta.shape), rtol=1e-5, atol=1e-6)
assert len(panel_df) == 31 * 3, "the panel should hold every substitution at 31 positions"
assert np.isfinite(panel_df[delta_columns].to_numpy()).all(), "a prediction is not finite"
assert (panel_df[f"delta_{lead_track}"] != 0).any(), "the model is insensitive to every substitution"
shared = panel_df.loc[panel_df["variant_id"] == f"{position}{ref_base}>{alt_base}", delta_columns].to_numpy()
np.testing.assert_allclose(shared, effects.delta, rtol=1e-4, atol=1e-5)  # the single-SNP and panel calls agree

# %% [markdown]
# ## Use a real variant set
#
# For a VCF/BCF, provide the reference FASTA of the build the model was
# trained on; the BG-human checkpoints expect hg38. Chromosome names may carry
# or omit the `chr` prefix on either side:
#
# ```python
# effects = regrex.score_variants(model, "variants.vcf.gz", fasta="hg38.fa", tracks=["cell_type"])
# effects.to_dataframe().to_csv("effects.tsv", sep="\t", index=False)
# ```
#
# GWAS tables and paired windows follow the two `VariantData` routes shown
# above. The loaders score SNP alleles only; indels and symbolic alleles are
# skipped with a count in the log.
