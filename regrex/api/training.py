"""Training contracts and shallow result records, without a runner or composition."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import torch

from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from .model import Model


logger = setup_logger(__name__)


class _ReadOnlyMapping[K, V](Mapping[K, V]):
    """Shallow snapshot with standard pickle/deepcopy support, including asdict."""

    __slots__ = ("_data",)

    def __init__(self, values: Mapping[K, V]) -> None:
        self._data = MappingProxyType(dict(values))

    def __getitem__(self, key: K) -> V:
        return self._data[key]

    def __iter__(self) -> Iterator[K]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __reduce__(self) -> tuple[type[_ReadOnlyMapping[K, V]], tuple[dict[K, V]]]:
        return type(self), (dict(self._data),)


def _same_metric(actual: float | torch.Tensor, expected: float | torch.Tensor) -> bool:
    """Compare exact values and shapes, treating matching NaN positions as equal."""
    if actual is expected:
        return True
    if isinstance(actual, torch.Tensor) or isinstance(expected, torch.Tensor):
        if (
            not isinstance(actual, torch.Tensor)
            or not isinstance(expected, torch.Tensor)
            or actual.shape != expected.shape
        ):
            return False
        return bool(((actual == expected) | (torch.isnan(actual) & torch.isnan(expected))).all())
    return actual == expected or (math.isnan(actual) and math.isnan(expected))


def _load_recorded(
    record: TrainingStageResult | TrainingResult, checkpoint: Literal["best", "last"] | str | Path, owner: str
) -> Model:
    """Load the checkpoint *record* names by selector, or an explicit path, as a new Model."""
    from .model import Model

    model = record.provenance.get("model")
    if isinstance(model, Mapping) and model.get("origin") == "module":
        message = (
            f"{owner}.load_model: this run trained a borrowed module (Model.from_module), whose checkpoints "
            "record no architecture to rebuild. The trained Model holds the best weights; to reload a file, "
            "load its state_dict into a module of the same architecture."
        )
        logger.error(message)
        raise ValueError(message)
    if checkpoint in ("best", "last"):
        path = record.best_checkpoint if checkpoint == "best" else record.last_checkpoint
        if path is None:
            message = f"{owner}.load_model({checkpoint!r}): this record has no {checkpoint} checkpoint."
            logger.error(message)
            raise ValueError(message)
    else:
        path = Path(checkpoint)
    return Model.from_checkpoint(Path(path), checkpoint_source="local")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TrainingStageResult:
    """Record actual stage outputs and selected checkpoint paths.

    Metrics are final captured trainer metrics, not best-checkpoint re-evaluation
    or implicit test metrics. Config is complete and resolved, not identity-filtered;
    provenance records actual execution. Artifact names map only to written paths.
    ``best_checkpoint`` and ``last_checkpoint`` identify the stage's selected
    best and latest saved checkpoint paths, or None when unavailable.
    Artifacts contain only paths written by this execution.
    Mappings are shallow, read-only copies; nested objects/tensors are not frozen.
    Records compare by identity, not contents, and are unhashable.
    They support pickle, deepcopy and dataclasses.asdict
    when their payloads do.
    """

    __hash__ = None

    metrics: Mapping[str, float | torch.Tensor]
    config: Mapping[str, object]
    provenance: Mapping[str, object]
    artifacts: Mapping[str, Path]
    best_checkpoint: Path | None = None
    last_checkpoint: Path | None = None

    def __post_init__(self) -> None:
        for name in ("metrics", "config", "provenance", "artifacts"):
            object.__setattr__(self, name, _ReadOnlyMapping(getattr(self, name)))

    def load_model(self, checkpoint: Literal["best", "last"] | str | Path = "best") -> Model:
        """Load stage best/last by selector or recorded path, without optimizer state.

        Loading delegates to the shared Model checkpoint loader (``Model.from_checkpoint``,
        local files only) and returns a new Model each call, so earlier candidates are not
        changed. A selector with no recorded checkpoint fails.
        """
        return _load_recorded(self, checkpoint, "TrainingStageResult")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TrainingResult:
    """Record the selected best model and actual run outputs.

    ``model`` is the usable best model selected from the final stage, after
    terminal training state is captured and the selected checkpoint is restored.
    The checkpoint-backed wrapper is exportable when unchanged; each subsequent
    run rebuilds it without mutating this result. Selection must fail clearly if
    no best checkpoint exists, rather than silently substituting final weights.
    ``stages`` is a nonempty mapping in execution order. Metrics and checkpoint
    paths must match its final named stage. Config/provenance/artifacts describe
    the whole execution, not just that stage, and retain their supplied values.
    Mappings are shallow, read-only copies; nested values remain mutable.
    Records compare by identity, not contents, and are unhashable.
    They support pickle, deepcopy and dataclasses.asdict
    when their payloads do.
    Creating a record neither checks paths nor claims an execution occurred.
    """

    __hash__ = None

    model: Model
    metrics: Mapping[str, float | torch.Tensor]
    stages: Mapping[str, TrainingStageResult]
    config: Mapping[str, object]
    provenance: Mapping[str, object]
    artifacts: Mapping[str, Path]
    best_checkpoint: Path
    last_checkpoint: Path | None = None

    def __post_init__(self) -> None:
        stages = dict(self.stages)
        if not stages:
            message = "TrainingResult requires at least one named stage."
            logger.error(message)
            raise ValueError(message)
        if self.best_checkpoint is None:
            message = "TrainingResult requires best_checkpoint."
            logger.error(message)
            raise ValueError(message)
        final = next(reversed(stages.values()))
        for name in ("best_checkpoint", "last_checkpoint"):
            if getattr(self, name) != getattr(final, name):
                message = f"TrainingResult.{name} must match the final named stage."
                logger.error(message)
                raise ValueError(message)
        if self.metrics.keys() != final.metrics.keys() or any(
            not _same_metric(value, final.metrics[name]) for name, value in self.metrics.items()
        ):
            message = "TrainingResult.metrics must match the final named stage."
            logger.error(message)
            raise ValueError(message)
        for name in ("metrics", "stages", "config", "provenance", "artifacts"):
            object.__setattr__(self, name, _ReadOnlyMapping(stages if name == "stages" else getattr(self, name)))

    def load_model(self, checkpoint: Literal["best", "last"] | str | Path = "best") -> Model:
        """Load final-stage best/last by selector or recorded path, without trainer state.

        Loading delegates to the shared Model checkpoint loader (``Model.from_checkpoint``,
        local files only) and returns a new Model each call, without changing ``model`` or
        earlier candidates. A selector with no recorded checkpoint fails.
        """
        return _load_recorded(self, checkpoint, "TrainingResult")
