# Interpretation API

## Contribution scores (public API)

<!-- autosummary:
regrex.api.attribution.*
-->

## Variant effects (public API)

`regrex.score_variants` scores paired reference and alternate SNP windows in
memory and returns the paired predictions and ALT-minus-REF values, one per
variant and track. `regrex.variant_profiles` returns the same predictions in
every output bin, for looking at where a variant acts. Both only convert their
inputs: the scoring itself is `predict_variant_effects` and
`predict_variant_profiles` in `regrex.interpretation.variant_effects`, which take
a `BaseModel` and a `VariantData` and share one prediction loop. The Hydra runner
calls those same functions for its table and its top-hit plots, so the Python API
and the command line cannot drift apart. Input parsing remains in `VariantData`: VCF/BCF paths are accepted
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
