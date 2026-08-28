"""Typed result returned by :func:`regrex.generating.runner.run_generation`."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from regrex.experiments.provenance import Provenance


@dataclass
class GenerationResult:
    """Typed wrapper around a Ledidi generation run.

    ``raw`` preserves the full dict returned by ``LedidiGenerator.generate()`` (designed
    sequences, predictions, optimization history, edit accounting, ...) unchanged, so
    existing consumers (``LedidiGenerator.log_results``, notebooks, scripts) keep working
    against the same keys. This wrapper adds the experiment-facing metadata the design
    document requires: ``config``, ``experiment_id``, ``provenance``, ``output_dir``, and an
    ``artifacts`` index built from the generator's own saved paths.
    """

    raw: dict[str, Any]
    config: dict[str, Any]
    experiment_id: str
    provenance: Provenance
    output_dir: Path
    artifacts: dict[str, Path | list[Path]] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        """Support ``result["designed_sequences"]``-style access for backward compatibility."""
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        """Dict-like ``.get`` over the raw generation results."""
        return self.raw.get(key, default)
