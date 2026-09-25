"""Training contracts and shallow result records, without a runner or composition."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from ._contracts import _OMITTED, _Omitted, _unsupported

if TYPE_CHECKING:
    import torch

    from regrex.data.augmentations import Augmentation

    from .data import Data
    from .model import Model
    from .task import Task


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointInfo:
    """Value record describing a retained checkpoint from a training stage."""

    path: Path
    stage: str
    epoch: int | None = None
    global_step: int | None = None
    monitor: str | None = None
    score: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class StageResult:
    """Record actual stage outputs and its retained checkpoint inventory.

    Metrics are final captured trainer metrics, not best-checkpoint re-evaluation
    or implicit test metrics. Config is complete and resolved, not identity-filtered;
    provenance records actual execution. Artifact names map only to written paths.
    ``best_checkpoint`` and ``last_checkpoint`` identify the stage's selected
    best and latest saved checkpoint paths;
    ``checkpoints`` may include earlier retained saves from a resumed run, while
    artifacts contain only paths written by this execution.
    Mappings are shallow, read-only copies; nested objects/tensors are not frozen.
    """

    metrics: Mapping[str, float | torch.Tensor]
    config: Mapping[str, object]
    provenance: Mapping[str, object]
    artifacts: Mapping[str, Path]
    best_checkpoint: Path | None = None
    last_checkpoint: Path | None = None
    checkpoints: tuple[CheckpointInfo, ...] = ()

    def __post_init__(self) -> None:
        for name in ("metrics", "config", "provenance", "artifacts"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def load_model(self, checkpoint: Literal["best", "last"] | str | Path = "best") -> Model:
        """Load stage best/last or an inventory path without resuming optimizer state.

        Loading delegates to the shared Model checkpoint loader and does not
        mutate previously loaded candidates. Runtime loading is unsupported here.
        """
        _unsupported("StageResult.load_model")


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingResult:
    """Record the selected best model and actual run outputs.

    ``model`` is the usable best model selected from the final stage, after
    terminal training state is captured and the selected checkpoint is restored.
    Its live wrapper supports experiment chaining but is non-exportable;
    exportable chaining requires explicit ``Model.from_checkpoint`` on a saved
    checkpoint. If no best checkpoint exists, selection must fail clearly rather
    than silently substituting final weights.
    Metrics/config/provenance/artifacts follow StageResult semantics. Mappings
    are shallow, read-only copies; nested values remain mutable.
    ``best_checkpoint`` and ``last_checkpoint`` preserve final-stage paths;
    ``checkpoints`` is the retained inventory, including eligible earlier saves
    from a resumed run, while artifacts contain only paths written by this execution.
    Creating a record neither checks paths nor claims an execution occurred.
    """

    model: Model
    metrics: Mapping[str, float | torch.Tensor]
    stages: Mapping[str, StageResult]
    config: Mapping[str, object]
    provenance: Mapping[str, object]
    artifacts: Mapping[str, Path]
    best_checkpoint: Path | None = None
    last_checkpoint: Path | None = None
    checkpoints: tuple[CheckpointInfo, ...] = ()

    def __post_init__(self) -> None:
        for name in ("metrics", "stages", "config", "provenance", "artifacts"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def load_model(self, checkpoint: Literal["best", "last"] | str | Path = "best") -> Model:
        """Load final-stage best/last or an inventory path without resuming trainer state.

        Loading delegates to the shared Model checkpoint loader without mutating
        ``model`` or earlier candidates. Runtime loading is unsupported here.
        """
        _unsupported("TrainingResult.load_model")


class TrainingExperiment:
    """Declare training through the same future runner/configuration as the CLI.

    Omitted config means ``default`` unless the Model supplies a checkpoint,
    which requires an explicit training setup. A private ``<omitted>`` default
    preserves omission versus explicit null for named overrides. Null is never
    silently treated as omission or stringified; invalid nulls must fail during
    future composition. All operations currently raise NotImplementedError.
    """

    def __init__(
        self,
        *,
        model: Model,
        data: Data,
        task: Task | str,
        config: str | _Omitted = _OMITTED,
        split: str | None | _Omitted = _OMITTED,
        max_epochs: int | None | _Omitted = _OMITTED,
        batch_size: int | None | _Omitted = _OMITTED,
        learning_rate: float | None | _Omitted = _OMITTED,
        num_workers: int | None | _Omitted = _OMITTED,
        augment: Sequence[str | Mapping[str, object] | Augmentation] | None | _Omitted = _OMITTED,
        seed: int | None | _Omitted = _OMITTED,
        name: str | None | _Omitted = _OMITTED,
        output_dir: str | Path | None | _Omitted = _OMITTED,
        resume: Literal["auto"] | Literal[False] | str | Path = "auto",
        overrides: Sequence[str] = (),
    ) -> None:
        """Declare required components, ordered config overrides and resume policy.

        Precedence is group defaults, component configs, named arguments, then
        Hydra overrides; conflicting explicit values must fail. Omitted split
        may resolve only when data exposes exactly one split option. Preview and
        construction neither build objects nor create output directories.
        """
        _unsupported("TrainingExperiment")

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainingExperiment:
        """Declare an experiment from an exported complete configuration."""
        _unsupported("TrainingExperiment.from_yaml")

    def preview(self) -> Mapping[str, object]:
        """Return an explicitly keyed description without runtime side effects.

        Keys: ``config`` (complete resolved mapping), ``origins`` (explicit
        value sources), ``compatibility`` (checks and explanations), ``components``
        (live/config origin and exportability by component), ``exportable``
        (bool), ``seed`` (int), ``output_dir`` (Path), and ``stages`` (ordered
        stage descriptions). No objects are built, moved, adapted or seeded here.
        """
        _unsupported("TrainingExperiment.preview")

    def to_yaml(self, path: str | Path) -> Path:
        """Write complete replayable YAML and return its path, rejecting live components."""
        _unsupported("TrainingExperiment.to_yaml")

    def run(self) -> TrainingResult:
        """Seed before construction, run shared training and return the selected best model.

        Auto resume requires matching result-affecting config/input identity;
        False rejects an existing run. Explicit paths resume training state
        from exactly that checkpoint, preserving same-root W&B identity or
        recording parent lineage with a new identity in a new root.
        Finalization captures terminal training state before restoring the final
        stage's best weights, records the selected checkpoint, and fails clearly
        if no best checkpoint exists. Property access does not load checkpoints.
        """
        _unsupported("TrainingExperiment.run")

    @property
    def output_dir(self) -> Path:
        """Return explicit output_dir or deterministic hydraruns/name, shared by preview/run."""
        _unsupported("TrainingExperiment.output_dir")
