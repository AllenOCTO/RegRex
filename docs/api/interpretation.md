# Interpretation API

## Contribution scores (public API)

<!-- autosummary:
regrex.api.attribution.*
-->

## Variant effects (public API)

`regrex.score_variants` scores paired reference and alternate SNP windows in
memory and returns the paired predictions and ALT-minus-REF values. It only
converts its inputs: the scoring itself is
`regrex.interpretation.variant_effects.predict_variant_effects`, which takes a
`BaseModel` and a `VariantData`. The Hydra runner calls that same function, then
writes its rankings and plots, so the Python API and the command line cannot
drift apart. Input parsing remains in `VariantData`: VCF/BCF paths are accepted
directly by `regrex.score_variants`, delimited tables go through
`VariantData.from_tsv`, and paired REF/ALT strings go through
`VariantData.from_sequences`, which needs no reference genome.

::: regrex.api.variant_effects
    options:
      show_source: false

## Variant effect scoring

<!-- autosummary:
regrex.interpretation.variant_effects.*
-->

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
