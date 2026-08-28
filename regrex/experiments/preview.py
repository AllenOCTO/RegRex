"""Metadata-only preview primitives: JSON-safety reporting and experiment previews.

These are structural inspections only -- no pickling, saving, or execution is attempted.
Task-specific ``Experiment`` subclasses (not implemented in this slice) are expected to
build an :class:`ExperimentPreview` from these primitives plus their own compatibility and
work-size estimates.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

_JSON_SAFE_SCALAR_TYPES = (type(None), bool, int, float, str)

CompatibilitySeverity = Literal["error", "warning"]


@dataclass(frozen=True)
class NonSerializableInput:
    """A named input that cannot be represented in a JSON-safe, headless config."""

    name: str
    type_name: str
    reason: str

    def to_json_dict(self) -> dict[str, object]:
        """Return this finding as a plain JSON-safe dict."""
        return {"name": self.name, "type_name": self.type_name, "reason": self.reason}


@dataclass(frozen=True)
class CompatibilityIssue:
    """A model/data/loss/metric mismatch surfaced at preview time instead of at run time."""

    severity: CompatibilitySeverity
    code: str
    message: str

    def to_json_dict(self) -> dict[str, object]:
        """Return this issue as a plain JSON-safe dict."""
        return {"severity": self.severity, "code": self.code, "message": self.message}


def is_json_safe(value: object) -> bool:
    """Return whether ``value`` is representable as plain JSON (recursively).

    ``Path`` is treated as JSON-safe (it stringifies losslessly for this purpose); mappings
    require string keys; sequences exclude ``str``/``bytes``/``bytearray``, which are
    already handled as scalars. Anything else (tensors, modules, datamodules, arbitrary
    objects) is reported as not JSON-safe.
    """
    if isinstance(value, _JSON_SAFE_SCALAR_TYPES):
        return True
    if isinstance(value, Path):
        return True
    if isinstance(value, Mapping):
        return all(isinstance(key, str) and is_json_safe(item) for key, item in value.items())
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return all(is_json_safe(item) for item in value)
    return False


def describe_serializability(name: str, value: object) -> NonSerializableInput | None:
    """Return a :class:`NonSerializableInput` for ``value`` if it is not JSON-safe."""
    if is_json_safe(value):
        return None
    type_name = f"{type(value).__module__}.{type(value).__qualname__}"
    reason = f"'{name}' is a live {type_name} object; only JSON-safe config values can run headless"
    return NonSerializableInput(name=name, type_name=type_name, reason=reason)


def check_serializability(inputs: Mapping[str, object]) -> tuple[NonSerializableInput, ...]:
    """Report every input in ``inputs`` that blocks headless execution.

    Args:
        inputs: Mapping of input name (e.g. ``"model"``, ``"datamodule"``) to the live
            value an ``Experiment`` was constructed with.

    Returns:
        Findings in the same order as ``inputs``, omitting JSON-safe entries.
    """
    findings = [
        finding for name, value in inputs.items() if (finding := describe_serializability(name, value)) is not None
    ]
    return tuple(findings)


@dataclass(frozen=True)
class ExperimentPreview:
    """A read-only summary of what ``Experiment.run()`` would do, without doing it.

    Never mutates state and never runs compute; ``estimated_work`` and ``compatibility``
    are supplied by the concrete ``Experiment`` subclass that builds this preview.
    """

    experiment_id: str
    output_dir: Path
    resolved_choices: Mapping[str, str] = field(default_factory=dict)
    non_serializable: tuple[NonSerializableInput, ...] = ()
    compatibility: tuple[CompatibilityIssue, ...] = ()
    estimated_work: Mapping[str, int] = field(default_factory=dict)

    @property
    def is_headless_safe(self) -> bool:
        """Whether this preview has no live-object escapes or blocking compatibility errors."""
        has_errors = any(issue.severity == "error" for issue in self.compatibility)
        return not self.non_serializable and not has_errors

    def to_json_dict(self) -> dict[str, object]:
        """Return this preview as a plain JSON-safe dict."""
        return {
            "experiment_id": self.experiment_id,
            "output_dir": str(self.output_dir),
            "resolved_choices": dict(self.resolved_choices),
            "non_serializable": [item.to_json_dict() for item in self.non_serializable],
            "compatibility": [item.to_json_dict() for item in self.compatibility],
            "estimated_work": dict(self.estimated_work),
        }
