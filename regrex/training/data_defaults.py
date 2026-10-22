"""Assumptions for undeclared training metadata, shared by previews and checkpoint provenance."""

from collections.abc import Iterable
from typing import Literal, TypedDict


class MetadataDefaults(TypedDict, total=False):
    """Only the declarations supplied by training, never explicit source metadata."""

    target_metadata: dict[str, dict[str, str]]
    strand: Literal["."]


def metadata_defaults(missing_target_kinds: Iterable[str], *, strand_declared: bool) -> MetadataDefaults:
    """Describe continuous/unstranded defaults without altering stored declarations."""
    defaults: MetadataDefaults = {}
    targets = {name: {"kind": "continuous"} for name in missing_target_kinds}
    if targets:
        defaults["target_metadata"] = targets
    if not strand_declared:
        defaults["strand"] = "."
    return defaults
