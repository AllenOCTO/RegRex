"""
DEPRECATED: This module has been moved to enhancerdesigner.data.sequences

This file provides backward compatibility. Please update your imports to:
    from enhancerdesigner.data.sequences import ...
"""

import warnings

warnings.warn(
    "enhancerdesigner.generating.inputs is deprecated. "
    "Please use enhancerdesigner.data.sequences instead.",
    DeprecationWarning,
    stacklevel=2
)

# Re-export for backward compatibility
from enhancerdesigner.data.sequences import (  # noqa: F401, E402
    FileSequenceProvider,
    GenomicRegionProvider,
    RandomSequenceProvider,
    SequenceProvider,
    YamlSequenceProvider,
)

__all__ = [
    "SequenceProvider",
    "RandomSequenceProvider",
    "FileSequenceProvider",
    "YamlSequenceProvider",
    "GenomicRegionProvider",
]
