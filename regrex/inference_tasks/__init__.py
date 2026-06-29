"""Inference task runners.

Each module implements a single inference task (embeddings, contributions, etc.).
The entry point in ``inference.py`` dispatches to the appropriate runner.
"""

from enhancerdesigner.inference_tasks.contributions import run_contributions
from enhancerdesigner.inference_tasks.embeddings import run_embeddings
from enhancerdesigner.inference_tasks.genomic_region import run_genomic_region
from enhancerdesigner.inference_tasks.marginalization import run_marginalization
from enhancerdesigner.inference_tasks.saturation_mutagenesis import run_saturation_mutagenesis
from enhancerdesigner.inference_tasks.seqlets import run_seqlets
from enhancerdesigner.inference_tasks.variant_effects import run_variant_effects

__all__ = [
    "run_contributions",
    "run_embeddings",
    "run_genomic_region",
    "run_marginalization",
    "run_saturation_mutagenesis",
    "run_seqlets",
    "run_variant_effects",
]
