"""
Interpretation module for sequence-to-function models.

Provides two tiers of interpretation methods:

1. **Gradient-based methods** (model-agnostic): Work with any BaseModel
2. **Tangermeme-based methods** (higher-level): Optimized for Enformer/finetuned models

Plus shared utilities for embeddings, target selection, and genomic analysis.
"""

# Gradient-based methods (model-agnostic)
# Shared utilities
from regrex.interpretation.embeddings import (
    extract_layer_embeddings,
    extract_pooled_embeddings,
)

# Genomic region analysis
from regrex.interpretation.genomic import (
    extract_bigwig_values,
    extract_cell_type_from_bigwig,
    load_enhancers_from_tsv,
    load_genes_from_gtf,
    plot_genomic_region,
    plot_variant_effect,
)
from regrex.interpretation.gradient import (
    center_ism,
    contribution_scores,
    in_silico_mutagenesis,
    integrated_gradients,
    integrated_gradients_with_residual,
    observed_scores,
    saliency_map,
)

# Marginalization analysis
from regrex.interpretation.marginalization_analysis import (
    compare_motif_effects,
    run_marginalization_analysis,
)

# Tangermeme-based methods (higher-level)
from regrex.interpretation.tangermeme import (
    TangermemeWrapper,
    analyze_seqlets,
    deep_lift_shap,
    load_model_for_tangermeme,
    marginalize,
)
from regrex.interpretation.target_utils import (
    get_target_info,
    load_target_metadata,
    print_target_summary,
    resolve_targets,
    search_targets,
)

__all__ = [
    # Gradient-based methods
    "saliency_map",
    "integrated_gradients",
    "in_silico_mutagenesis",
    "contribution_scores",
    "integrated_gradients_with_residual",
    "center_ism",
    "observed_scores",
    # Tangermeme-based methods
    "deep_lift_shap",
    "marginalize",
    "analyze_seqlets",
    "TangermemeWrapper",
    "load_model_for_tangermeme",
    # Shared utilities
    "extract_layer_embeddings",
    "extract_pooled_embeddings",
    "load_target_metadata",
    "resolve_targets",
    "get_target_info",
    "search_targets",
    "print_target_summary",
    # Genomic region analysis
    "load_genes_from_gtf",
    "load_enhancers_from_tsv",
    "extract_bigwig_values",
    "extract_cell_type_from_bigwig",
    "plot_genomic_region",
    "plot_variant_effect",
    # Marginalization analysis
    "run_marginalization_analysis",
    "compare_motif_effects",
]
