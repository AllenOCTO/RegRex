# Interpretation API

## Contribution scores (public API)

<!-- autosummary:
regrex.api.attribution.*
-->

## Variant effects (public API)

`regrex.score_variants` scores paired reference and alternate SNP windows in
memory and returns the paired predictions and ALT-minus-REF values. The Hydra
runner uses this same scoring path, then writes its existing rankings and plots.
This separates prediction from reporting; the alternative of exposing the
runner directly would require Python callers to construct Hydra configuration
and an output directory. Input parsing remains in `VariantData`: VCF/BCF paths
are accepted directly, delimited tables go through `VariantData.from_tsv`, and
paired REF/ALT strings go through `VariantData.from_sequences`, which needs no
reference genome.

::: regrex.api.variant_effects
    options:
      show_source: false

## Gradient-based attribution

<!-- autosummary:
regrex.interpretation.gradient.attribution.*
-->

## DeepLIFT/SHAP attribution (tangermeme)

<!-- autosummary:
regrex.interpretation.tangermeme.attribution.*
-->

## Seqlet discovery (tangermeme)

<!-- autosummary:
regrex.interpretation.tangermeme.seqlets.*
-->

## Motif marginalization (tangermeme)

<!-- autosummary:
regrex.interpretation.tangermeme.marginalization.*
-->

## Tangermeme model wrappers

<!-- autosummary:
regrex.interpretation.tangermeme.wrappers.*
-->

## Tangermeme input decoding

::: regrex.interpretation.tangermeme.inputs
    options:
      show_source: true

## Marginalization analysis

<!-- autosummary:
regrex.interpretation.marginalization_analysis.*
-->

## Genomic region analysis

<!-- autosummary:
regrex.interpretation.genomic.annotations.*
regrex.interpretation.genomic.visualization.*
-->

## Target utilities

<!-- autosummary:
regrex.interpretation.target_utils.*
-->

## Embeddings

<!-- autosummary:
regrex.interpretation.embeddings.*
-->
