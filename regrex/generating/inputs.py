"""
DEPRECATED: This module has been moved to regrex.data.sequences

This file provides backward compatibility. Please update your imports to:
    from regrex.data.sequences import ...
"""

import warnings

warnings.warn(
    "regrex.generating.inputs is deprecated. Please use regrex.data.sequences instead.",
    DeprecationWarning,
    stacklevel=2,
)

# Re-export for backward compatibility
from regrex.data.sequences import (  # noqa: F401, E402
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
