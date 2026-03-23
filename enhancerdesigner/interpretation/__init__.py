"""
Interpretation module for sequence-to-function models.

Provides two tiers of interpretation methods:

1. **Gradient-based methods** (model-agnostic): Work with any BaseModel
2. **Tangermeme-based methods** (higher-level): Optimized for Enformer/finetuned models

Plus shared utilities for embeddings, target selection, and genomic analysis.
"""

# Gradient-based methods (model-agnostic)
from enhancerdesigner.interpretation.gradient import (
    saliency_map,
    integrated_gradients,
    in_silico_mutagenesis,
    contribution_scores,
)

# Tangermeme-based methods (higher-level)
from enhancerdesigner.interpretation.tangermeme import (
    deep_lift_shap,
    marginalize,
    analyze_seqlets,
    EnformerWrapper,
    load_model_from_checkpoint,
)

# Shared utilities
from enhancerdesigner.interpretation.embeddings import (
    extract_layer_embeddings,
)
from enhancerdesigner.interpretation.target_utils import (
    load_target_metadata,
    resolve_targets,
    get_target_info,
    search_targets,
    print_target_summary,
)

# Genomic region analysis
from enhancerdesigner.interpretation.genomic import (
    load_genes_from_gtf,
    load_enhancers_from_tsv,
    extract_bigwig_values,
    extract_cell_type_from_bigwig,
    plot_genomic_region,
    style_track_axis,
)

__all__ = [
    # Gradient-based methods
    "saliency_map",
    "integrated_gradients",
    "in_silico_mutagenesis",
    "contribution_scores",
    # Tangermeme-based methods
    "deep_lift_shap",
    "marginalize",
    "analyze_seqlets",
    "EnformerWrapper",
    "load_model_from_checkpoint",
    # Shared utilities
    "extract_layer_embeddings",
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
    "style_track_axis",
]
