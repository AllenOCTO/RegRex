"""Operation-aware model/data compatibility preflight.

One pure entry point -- :func:`check_compatibility` -- compares what a *model* expects
against what a *run's data* delivers (a :class:`~regrex.data.target_view.TargetView` per
species) and returns :class:`CompatibilityIssue` records. It never mutates, never opens a
store, and never raises for an incompatibility; callers decide (see
:func:`raise_for_issues`).

What is checked depends on the :class:`Operation`, because the identity relationships
genuinely differ:

* ``TRAIN_SCRATCH`` -- the head is derived from the data, so requiring predeclared track
  names would be tautological. Only head *width* and geometry must agree.
* ``RESUME`` / ``EVALUATE`` -- an existing head is reused, so ordered track identity must
  match exactly (or via an explicit mapping the caller supplies).
* ``FINETUNE`` -- track identity may change on purpose when the head is replaced.
* ``INFER`` -- predictions carry the model's own track names; the data's track labels are
  informational.

Storage self-consistency stays in :mod:`regrex.data.target_storage`, and pipeline/stored
space agreement is enforced by the existing validators during view resolution. This module
adds no duplicate error logic: it only compares model, run, and data.

Trained-view policy
-------------------
When a checkpoint records the views it was trained on (``trained_views``), those are
compared against the run's current views as well. The rules are deliberately conservative
and only ever *reject on known conflicts*:

* ``RESUME`` -- the same run continuing: geometry *and* stored crop, authoritative ordered
  tracks, effective space, and a known processing recipe must all match.
* ``EVALUATE`` -- a trained head scoring new data: a known effective-space or ordered-track
  conflict is an error, but an explicit ordered track subset naming trained tracks is
  allowed.
* ``INFER`` -- predictions carry the model's own names, so conflicts only warn.
* ``FINETUNE`` with a replacement head -- identity changes on purpose and is reported.

*Unknown* is never treated as compatible or incompatible: a legacy checkpoint, an external
public checkpoint, or a store with no recorded space or track names produces warnings.
Storage arrangement (selected array name, materialization fingerprint) is not by itself a
scientific incompatibility -- the same values can be delivered lazily or read back from a
published derived array -- so it only ever warns.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

from regrex.data.target_view import TargetView
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


@runtime_checkable
class CompatibilityModel(Protocol):
    """The model facts a compatibility check reads.

    Structurally satisfied by every :class:`~regrex.models.base.BaseModel`; declared as a
    protocol so the checker stays pure and testable without instantiating an architecture.
    """

    @property
    def input_length(self) -> int:
        """Expected input sequence length in base pairs."""
        ...

    @property
    def bin_size(self) -> int:
        """Base pairs per output bin."""
        ...

    @property
    def output_bins(self) -> int:
        """Number of output bins the model consumes targets for."""
        ...

    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        """Ordered track names, flat or per species."""
        ...


class Operation(StrEnum):
    """What the run is about to do with the model and the data."""

    TRAIN_SCRATCH = "train_scratch"
    RESUME = "resume"
    FINETUNE = "finetune"
    EVALUATE = "evaluate"
    INFER = "infer"


class Severity(StrEnum):
    """How a compatibility issue should be treated."""

    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True, slots=True)
class CompatibilityIssue:
    """A single model/data disagreement.

    Attributes:
        severity: :attr:`Severity.ERROR` for a known incompatibility, :attr:`Severity.WARNING`
            for unknown or legacy provenance that cannot be checked.
        code: Stable machine-readable identifier, e.g. ``"input_length_mismatch"``.
        message: Human-readable explanation.
        species: Species/head the issue belongs to, or ``None`` for run-level issues.
        expected: What the model/run expects, rendered as text.
        actual: What the data delivers, rendered as text.
        fix: Actionable Python/Hydra change, when one is known.
    """

    severity: Severity
    code: str
    message: str
    species: str | None = None
    expected: str | None = None
    actual: str | None = None
    fix: str | None = None

    def render(self) -> str:
        """One-line rendering for terminals and notebooks."""
        scope = f"[{self.species}] " if self.species else ""
        line = f"{self.severity.value.upper()} {scope}{self.code}: {self.message}"
        if self.expected is not None or self.actual is not None:
            line += f" (expected {self.expected}, actual {self.actual})"
        if self.fix:
            line += f" Fix: {self.fix}"
        return line


def render_issues(issues: Sequence[CompatibilityIssue]) -> str:
    """Render issues as a compact multi-line report.

    Args:
        issues: Issues returned by :func:`check_compatibility`.

    Returns:
        One line per issue, prefixed by a counts summary; a success line when empty.
    """
    if not issues:
        return "compatibility: 0 errors, 0 warnings"
    errors = sum(issue.severity is Severity.ERROR for issue in issues)
    header = f"compatibility: {errors} errors, {len(issues) - errors} warnings"
    return "\n".join([header, *(f"  {issue.render()}" for issue in issues)])


def raise_for_issues(issues: Sequence[CompatibilityIssue], *, context: str) -> None:
    """Log warnings and raise on errors.

    Args:
        issues: Issues returned by :func:`check_compatibility`.
        context: Human-readable identification of the run, used in messages.

    Raises:
        ValueError: If any issue has :attr:`Severity.ERROR`.
    """
    for issue in issues:
        if issue.severity is Severity.WARNING:
            logger.warning("%s %s", context, issue.render())
    errors = [issue for issue in issues if issue.severity is Severity.ERROR]
    if not errors:
        return
    report = "\n".join(f"  {issue.render()}" for issue in errors)
    msg = f"{context} is incompatible with the data:\n{report}"
    logger.error(msg)
    raise ValueError(msg)


def _model_track_names(model: CompatibilityModel, species: str) -> tuple[str, ...] | None:
    """Ordered track names the model declares for one species, or ``None`` if it has no head."""
    names = model.target_names
    if isinstance(names, Mapping):
        head = names.get(species)
        return None if head is None else tuple(str(name) for name in head)
    return tuple(str(name) for name in names)


def _model_species(model: CompatibilityModel) -> tuple[str, ...] | None:
    """Species heads a model declares, or ``None`` when it has a single flat head."""
    names = model.target_names
    return tuple(str(species) for species in names) if isinstance(names, Mapping) else None


def _check_geometry(model: CompatibilityModel, view: TargetView, operation: Operation) -> list[CompatibilityIssue]:
    """Input length, bin size, and stored-vs-consumed target bins.

    Only the input window is a hard requirement for every operation. The target side of the
    geometry -- binning and stored bins -- is what a run *consumes targets* for, so an
    inference run, which feeds sequences and reads predictions, reports those differences
    instead of refusing to run against a store whose targets it never touches.
    """
    issues: list[CompatibilityIssue] = []
    species = view.species
    target_severity = Severity.WARNING if operation is Operation.INFER else Severity.ERROR
    model_input_length = int(model.input_length)
    if model_input_length != view.geometry.input_length:
        issues.append(
            CompatibilityIssue(
                severity=Severity.ERROR,
                code="input_length_mismatch",
                message="the model's input window differs from the length the dataset delivers",
                species=species,
                expected=f"{model_input_length} bp",
                actual=f"{view.geometry.input_length} bp",
                fix=(
                    "set the model's input_length to the dataset window "
                    f"(e.g. model.input_length={view.geometry.input_length}) or rebuild the store "
                    f"with seq width {model_input_length} + 2*shift_pad"
                ),
            )
        )

    model_bin_size = int(model.bin_size)
    if view.geometry.bin_size is None:
        issues.append(
            CompatibilityIssue(
                severity=Severity.WARNING,
                code="bin_size_unknown",
                message="the store records no target bin_size, so binning agreement cannot be checked",
                species=species,
                expected=f"{model_bin_size} bp/bin",
                actual="unknown",
                fix="rebuild the store so the target array records 'bin_size'",
            )
        )
    elif view.geometry.bin_size != model_bin_size:
        issues.append(
            CompatibilityIssue(
                severity=target_severity,
                code="bin_size_mismatch",
                message="the model's output binning differs from the stored target binning",
                species=species,
                expected=f"{model_bin_size} bp/bin",
                actual=f"{view.geometry.bin_size} bp/bin",
                fix=f"set the model's bin_size to {view.geometry.bin_size} or rebuild targets at {model_bin_size} bp",
            )
        )

    consumed_bins = int(model.output_bins)
    stored_bins = view.geometry.stored_target_bins
    if stored_bins < consumed_bins:
        issues.append(
            CompatibilityIssue(
                severity=target_severity,
                code="target_bins_insufficient",
                message="the stored targets have fewer bins than the model consumes; no central crop can supply them",
                species=species,
                expected=f">= {consumed_bins} bins",
                actual=f"{stored_bins} bins",
                fix=f"rebuild the targets with at least {consumed_bins} bins or reduce the model's output_bins",
            )
        )
    elif (stored_bins - consumed_bins) % 2 == 1:
        # Targets wider than the model's output are centrally cropped, which is intended
        # (Enformer/Borzoi). An odd surplus cannot be split evenly, so the crop sits half a
        # bin off centre -- worth surfacing, not worth rejecting.
        issues.append(
            CompatibilityIssue(
                severity=Severity.WARNING,
                code="target_crop_off_center",
                message="the central crop of the stored targets is offset by half a bin because the surplus is odd",
                species=species,
                expected=f"{consumed_bins} bins (even surplus)",
                actual=f"{stored_bins} bins",
                fix=f"store an even surplus around the model's {consumed_bins} output bins",
            )
        )
    return issues


def _check_target_space(view: TargetView, operation: Operation) -> list[CompatibilityIssue]:
    """Whether the values the run sees have a known meaning."""
    if view.effective_space is not None:
        return []
    severity = Severity.WARNING
    message = "the space of the targets this run consumes is unknown (legacy store with no recorded space)"
    fix = (
        "publish a derived target array (data.target_array=<name>) or rebuild the store so the "
        "stored target space is recorded"
    )
    if operation in {Operation.EVALUATE, Operation.INFER}:
        message += "; metrics cannot be verified to be reported in a known space"
    return [
        CompatibilityIssue(
            severity=severity,
            code="target_space_unknown",
            message=message,
            species=view.species,
            expected="a recorded target space",
            actual="unknown",
            fix=fix,
        )
    ]


def _resolve_expected_tracks(
    view: TargetView,
    track_mapping: Sequence[str] | None,
) -> tuple[tuple[str, ...], CompatibilityIssue | None]:
    """Data tracks the run claims to use, honouring an explicit ordered subset mapping."""
    if track_mapping is None:
        return view.track_names, None
    selected = tuple(str(name) for name in track_mapping)
    missing = [name for name in selected if name not in view.track_names]
    if missing:
        return selected, CompatibilityIssue(
            severity=Severity.ERROR,
            code="track_mapping_unresolved",
            message="the requested track mapping names tracks the data does not provide",
            species=view.species,
            expected=f"tracks present in {view.target_array!r}",
            actual=f"missing {missing}",
            fix="correct the track mapping to name only tracks present in the selected target array",
        )
    return selected, None


def _check_tracks(
    model: CompatibilityModel,
    view: TargetView,
    operation: Operation,
    *,
    replaces_head: bool,
    track_mapping: Sequence[str] | None,
) -> list[CompatibilityIssue]:
    """Track count and, where the operation demands it, ordered track identity."""
    issues: list[CompatibilityIssue] = []
    species = view.species
    data_tracks, mapping_issue = _resolve_expected_tracks(view, track_mapping)
    if mapping_issue is not None:
        issues.append(mapping_issue)
        return issues

    model_tracks = _model_track_names(model, species)
    if model_tracks is None:
        return issues

    if operation is Operation.TRAIN_SCRATCH:
        # The head is derived from the data, so names are not a contract; only the width is.
        if len(model_tracks) != len(data_tracks):
            issues.append(
                CompatibilityIssue(
                    severity=Severity.ERROR,
                    code="track_count_mismatch",
                    message="the model head has a different width than the data provides tracks",
                    species=species,
                    expected=f"{len(model_tracks)} tracks",
                    actual=f"{len(data_tracks)} tracks",
                    fix="drop model.target_names so the head is derived from the data, or align the two",
                )
            )
        elif tuple(model_tracks) != tuple(data_tracks):
            # A head derived from the data carries the data's own names, so a difference can
            # only come from explicitly configured names: labelling track i with another
            # track's name would mislabel every prediction the run produces.
            issues.append(
                CompatibilityIssue(
                    severity=Severity.ERROR,
                    code="track_names_mismatch",
                    message="the configured head names differ from the data tracks it would be trained on",
                    species=species,
                    expected=f"{list(model_tracks[:3])}...",
                    actual=f"{list(data_tracks[:3])}...",
                    fix="drop model.target_names so the head inherits the dataset's track names, or align the two",
                )
            )
        return issues

    if operation is Operation.FINETUNE and replaces_head:
        issues.append(
            CompatibilityIssue(
                severity=Severity.WARNING,
                code="track_identity_adapted",
                message="the head is replaced, so the model's track identity is intentionally re-derived from the data",
                species=species,
                expected=f"{len(model_tracks)} pretrained tracks",
                actual=f"{len(data_tracks)} data tracks",
                fix=None,
            )
        )
        return issues

    if len(model_tracks) != len(data_tracks):
        issues.append(
            CompatibilityIssue(
                # Inference feeds sequences and reads the model's own tracks back, so a store
                # with a different number of target tracks is irrelevant to what it produces.
                severity=Severity.WARNING if operation is Operation.INFER else Severity.ERROR,
                code="track_count_mismatch",
                message="the trained head predicts a different number of tracks than the data provides",
                species=species,
                expected=f"{len(model_tracks)} tracks",
                actual=f"{len(data_tracks)} tracks",
                fix=(
                    "select the matching target array (data.target_array=<name>) or evaluate the "
                    "subset explicitly via the entry's track mapping"
                ),
            )
        )
        return issues

    if tuple(model_tracks) == tuple(data_tracks):
        return issues

    if not view.track_names_authoritative:
        # Positional placeholders are not labels; the order cannot be confirmed or refuted.
        issues.append(
            CompatibilityIssue(
                severity=Severity.WARNING,
                code="track_names_unknown",
                message="the store records no track names, so the model's track order cannot be verified",
                species=species,
                expected=f"{list(model_tracks[:3])}...",
                actual="unlabelled tracks",
                fix="rebuild the store with 'celltype_names' so track identity is checkable",
            )
        )
        return issues

    severity = Severity.WARNING if operation is Operation.INFER else Severity.ERROR
    issues.append(
        CompatibilityIssue(
            severity=severity,
            code="track_order_mismatch",
            message=(
                "the trained head's ordered tracks differ from the data's tracks; "
                "predictions and targets would be mislabelled"
            ),
            species=species,
            expected=f"{list(model_tracks[:3])}...",
            actual=f"{list(data_tracks[:3])}...",
            fix=(
                "select the target array the model was trained on (data.target_array=<name>) or "
                "supply an explicit ordered track mapping for this species"
            ),
        )
    )
    return issues


#: Geometry fields that must be identical for a resume to be the *same* scientific run.
_RESUME_GEOMETRY_FIELDS = ("input_length", "bin_size", "num_tracks", "stored_target_bins", "shift_pad")

#: Geometry fields the model architecture itself cannot survive a change of. Inference
#: narrows this to the input window: it consumes no targets, so the target side of the
#: geometry cannot make its predictions wrong.
_HARD_GEOMETRY_FIELDS = ("input_length", "bin_size", "num_tracks")


def _geometry_differences(trained: TargetView, current: TargetView, fields: Sequence[str]) -> list[str]:
    """Names of geometry fields that differ between two views, ignoring unknowns."""
    differences = []
    for field in fields:
        trained_value = getattr(trained.geometry, field)
        current_value = getattr(current.geometry, field)
        if trained_value is None or current_value is None:
            continue
        if trained_value != current_value:
            differences.append(f"{field}: {trained_value} != {current_value}")
    return differences


def _trained_view_severity(operation: Operation, *, replaces_head: bool) -> Severity:
    """Severity for a *known* trained-vs-current identity conflict.

    ``INFER`` reports the model's own track names, and a fine-tune that replaces the head
    adapts identity on purpose, so both only report. ``RESUME`` and ``EVALUATE`` reuse a
    trained head against data that must mean the same thing, so they reject.
    """
    if operation is Operation.INFER:
        return Severity.WARNING
    if operation is Operation.FINETUNE and replaces_head:
        return Severity.WARNING
    return Severity.ERROR


def _check_trained_geometry(
    trained: TargetView,
    current: TargetView,
    operation: Operation,
    *,
    replaces_head: bool,
) -> list[CompatibilityIssue]:
    """Whether the trained geometry and crop still describe the current data."""
    fields = ("input_length",) if operation is Operation.INFER else _HARD_GEOMETRY_FIELDS
    hard = _geometry_differences(trained, current, fields)
    if hard and not (operation is Operation.FINETUNE and replaces_head):
        return [
            CompatibilityIssue(
                severity=Severity.ERROR,
                code="trained_geometry_mismatch",
                message="the data's geometry differs from the geometry the checkpoint was trained on",
                species=current.species,
                expected=trained.describe(),
                actual=current.describe(),
                fix="point the run at the dataset geometry the checkpoint was trained on, or retrain",
            )
        ]
    if hard:
        return [
            CompatibilityIssue(
                severity=Severity.WARNING,
                code="trained_view_adapted",
                message="the replacement head adapts the checkpoint's geometry to new data on purpose",
                species=current.species,
                expected=trained.describe(),
                actual=current.describe(),
            )
        ]
    if operation is not Operation.RESUME:
        # A wider or narrower stored crop is legitimate outside a resume: the central crop
        # to the model's output_bins is checked against the model geometry separately.
        return []
    crop = _geometry_differences(trained, current, _RESUME_GEOMETRY_FIELDS)
    if not crop:
        return []
    return [
        CompatibilityIssue(
            severity=Severity.ERROR,
            code="trained_geometry_mismatch",
            message="resuming requires the same stored geometry and crop the run was trained with",
            species=current.species,
            expected=trained.describe(),
            actual=current.describe(),
            fix="resume against the dataset the run was trained on, or start a finetuning run instead",
        )
    ]


def _check_trained_space(
    trained: TargetView,
    current: TargetView,
    operation: Operation,
    *,
    replaces_head: bool,
) -> list[CompatibilityIssue]:
    """Whether the values mean the same thing as they did during training.

    Conservative rules, applied only where both sides are *known*:

    * ``effective_space`` -- what the loop actually sees. A known difference (e.g. raw
      coverage now vs squashed then) is a real incompatibility.
    * ``processing_fingerprint`` -- the *effective* recipe, whether applied lazily at
      runtime or baked into a published array. Two known but different recipes producing the
      same declared space still produce differently scaled values, so that is a conflict;
      the same recipe applied on either route is not.
    * ``materialization_fingerprint`` / ``target_array`` -- *storage arrangement*. The same
      science can be delivered lazily from the source array or read back from a published
      derived array, so a difference here only reports. One side being ``None`` (a source
      array, or a legacy store) is unknown, never a conflict.
    """
    issues: list[CompatibilityIssue] = []
    severity = _trained_view_severity(operation, replaces_head=replaces_head)
    if trained.effective_space is None or current.effective_space is None:
        issues.append(
            CompatibilityIssue(
                severity=Severity.WARNING,
                code="trained_target_space_unknown",
                message="the checkpoint's or the data's effective target space is unknown, so it cannot be compared",
                species=current.species,
                expected=trained.effective_space or "unknown",
                actual=current.effective_space or "unknown",
                fix="rebuild or publish targets that record their space so training and this run can be compared",
            )
        )
    elif trained.effective_space != current.effective_space:
        issues.append(
            CompatibilityIssue(
                severity=severity,
                code="trained_target_space_mismatch",
                message="this run's targets are in a different space than the checkpoint was trained on",
                species=current.species,
                expected=trained.effective_space,
                actual=current.effective_space,
                fix=(
                    "select the target array or target_processing that reproduces the trained space "
                    f"({trained.effective_space!r})"
                ),
            )
        )
    elif (
        trained.processing_fingerprint is not None
        and current.processing_fingerprint is not None
        and trained.processing_fingerprint != current.processing_fingerprint
    ):
        issues.append(
            CompatibilityIssue(
                severity=severity,
                code="trained_pipeline_mismatch",
                message="the target-processing recipe differs from the one the checkpoint was trained with",
                species=current.species,
                expected=trained.processing_fingerprint[:12],
                actual=current.processing_fingerprint[:12],
                fix=(
                    "restore the trained data.target_processing settings, or select the published "
                    "target array carrying that recipe"
                ),
            )
        )

    if trained.target_array != current.target_array or (
        trained.materialization_fingerprint != current.materialization_fingerprint
    ):
        issues.append(
            CompatibilityIssue(
                severity=Severity.WARNING,
                code="trained_materialization_differs",
                message=(
                    "the targets come from a different storage route than during training; "
                    "this is compatible only if the two routes deliver the same values"
                ),
                species=current.species,
                expected=f"{trained.target_array!r} ({trained.materialization_fingerprint or 'source'})",
                actual=f"{current.target_array!r} ({current.materialization_fingerprint or 'source'})",
            )
        )
    return issues


def _check_trained_tracks(
    trained: TargetView,
    current: TargetView,
    operation: Operation,
    *,
    replaces_head: bool,
    track_mapping: Sequence[str] | None,
) -> list[CompatibilityIssue]:
    """Whether the ordered tracks still are the ones the checkpoint learned."""
    severity = _trained_view_severity(operation, replaces_head=replaces_head)
    if not trained.track_names_authoritative or not current.track_names_authoritative:
        if tuple(trained.track_names) == tuple(current.track_names):
            return []
        return [
            CompatibilityIssue(
                severity=Severity.WARNING,
                code="trained_track_names_unknown",
                message="one side records no authoritative track names, so trained track identity cannot be verified",
                species=current.species,
                expected=f"{list(trained.track_names[:3])}...",
                actual=f"{list(current.track_names[:3])}...",
                fix="rebuild the store with 'celltype_names' so trained track identity is checkable",
            )
        ]

    if track_mapping is not None and operation is not Operation.RESUME:
        # An explicit ordered subset is a deliberate statement of which trained tracks the
        # run uses, so it is allowed as long as every named track was actually trained.
        unknown = [name for name in track_mapping if name not in trained.track_names]
        if unknown:
            return [
                CompatibilityIssue(
                    severity=Severity.ERROR,
                    code="trained_track_mapping_unresolved",
                    message="the requested track mapping names tracks the checkpoint was never trained on",
                    species=current.species,
                    expected=f"a subset of {list(trained.track_names[:3])}...",
                    actual=f"unknown {unknown}",
                    fix="map only tracks present in the checkpoint's trained target view",
                )
            ]
        return []

    if tuple(trained.track_names) == tuple(current.track_names):
        return []
    return [
        CompatibilityIssue(
            severity=severity,
            code="trained_track_order_mismatch",
            message="the data's ordered tracks differ from the ones the checkpoint was trained on",
            species=current.species,
            expected=f"{list(trained.track_names[:3])}...",
            actual=f"{list(current.track_names[:3])}...",
            fix=(
                "select the target array the checkpoint was trained on, or supply an explicit "
                "ordered track mapping for this species"
            ),
        )
    ]


def _check_trained_view(
    trained_views: Mapping[str, TargetView] | None,
    view: TargetView,
    operation: Operation,
    *,
    replaces_head: bool,
    track_mapping: Sequence[str] | None,
) -> list[CompatibilityIssue]:
    """Compare one species' current view against the view the checkpoint was trained on."""
    if operation is Operation.TRAIN_SCRATCH:
        return []
    if trained_views is None:
        return [
            CompatibilityIssue(
                severity=Severity.WARNING,
                code="trained_view_unknown",
                message="the checkpoint records no trained target view, so trained-vs-current identity is unchecked",
                species=view.species,
                expected="a recorded trained target view",
                actual="unknown (legacy checkpoint or external weights)",
                fix="retrain or re-save the checkpoint with this version so it records its target views",
            )
        ]
    trained = trained_views.get(view.species)
    if trained is None:
        return [
            CompatibilityIssue(
                severity=Severity.WARNING,
                code="trained_view_unknown",
                message="the checkpoint records no trained target view for this species",
                species=view.species,
                expected=f"one of {sorted(trained_views)}",
                actual="none",
                fix="route this run to a species the checkpoint was trained on, or accept the unchecked head",
            )
        ]
    issues = _check_trained_geometry(trained, view, operation, replaces_head=replaces_head)
    issues.extend(_check_trained_space(trained, view, operation, replaces_head=replaces_head))
    issues.extend(
        _check_trained_tracks(
            trained,
            view,
            operation,
            replaces_head=replaces_head,
            track_mapping=track_mapping,
        )
    )
    return issues


def _check_routing(
    model: CompatibilityModel,
    views: Mapping[str, TargetView],
    requested: Sequence[str],
) -> list[CompatibilityIssue]:
    """Species/head routing between the run's species and the model's heads."""
    issues: list[CompatibilityIssue] = []
    heads = _model_species(model)
    if heads is None:
        if len(requested) > 1:
            issues.append(
                CompatibilityIssue(
                    severity=Severity.ERROR,
                    code="head_routing_ambiguous",
                    message="the model has one flat head but the run delivers several species",
                    expected="1 species",
                    actual=f"{list(requested)}",
                    fix="restrict the run to one species or use a multi-species model with per-species heads",
                )
            )
        return issues
    for species in requested:
        if species not in heads:
            issues.append(
                CompatibilityIssue(
                    severity=Severity.ERROR,
                    code="species_head_missing",
                    message="the run delivers a species the model has no head for",
                    species=species,
                    expected=f"one of {sorted(heads)}",
                    actual=species,
                    fix=f"remove {species!r} from data.species or load a model with a head for it",
                )
            )
    unused = [species for species in views if species not in requested]
    if unused:
        logger.debug("Species %s are present in the data but not routed for this operation.", unused)
    return issues


def check_compatibility(
    *,
    model: CompatibilityModel,
    views: Mapping[str, TargetView] | None,
    operation: Operation,
    species: Sequence[str] | None = None,
    replaces_head: bool = False,
    track_mapping: Mapping[str, Sequence[str]] | None = None,
    trained_views: Mapping[str, TargetView] | None = None,
) -> tuple[CompatibilityIssue, ...]:
    """Compare a model against the resolved per-species target views for one operation.

    Args:
        model: Anything satisfying :class:`CompatibilityModel` (every
            :class:`~regrex.models.base.BaseModel` does).
        views: Resolved views keyed by species, or ``None`` when the datamodule provides
            no target contract (non-Zarr or legacy runs). ``None`` yields a single
            warning; nothing is guessed and nothing is rejected.
        operation: What the run is about to do (see :class:`Operation`).
        species: Species/heads this run routes, defaulting to every species in ``views``.
        replaces_head: ``True`` when fine-tuning replaces the prediction head, so track
            identity is expected to change.
        track_mapping: Optional ``{species: [data track names]}`` giving the explicit
            ordered subset of data tracks the run uses instead of all of them.
        trained_views: Views recorded in the model's checkpoint, i.e. what the model was
            actually trained on. ``None`` means unknown (legacy checkpoint or externally
            published weights) and only ever produces warnings.

    Returns:
        Issues in species order; empty when everything checkable agrees.
    """
    if views is None:
        return (
            CompatibilityIssue(
                severity=Severity.WARNING,
                code="target_view_unavailable",
                message=("the datamodule exposes no resolved target view, so model/data compatibility was not checked"),
                expected="a Zarr-backed datamodule with setup() called",
                actual="no per-species view",
                fix="call datamodule.setup() first, or accept that this datamodule carries no target contract",
            ),
        )

    requested = list(species) if species is not None else sorted(views)
    issues: list[CompatibilityIssue] = list(_check_routing(model, views, requested))
    mapping = track_mapping or {}
    for name in requested:
        view = views.get(name)
        if view is None:
            issues.append(
                CompatibilityIssue(
                    severity=Severity.WARNING,
                    code="species_view_missing",
                    message="no target view was resolved for a requested species",
                    species=name,
                    expected="a resolved view",
                    actual="none",
                    fix=f"ensure the datamodule builds a dataset for {name!r}",
                )
            )
            continue
        issues.extend(_check_geometry(model, view, operation))
        issues.extend(_check_target_space(view, operation))
        issues.extend(
            _check_tracks(
                model,
                view,
                operation,
                replaces_head=replaces_head,
                track_mapping=mapping.get(name),
            )
        )
        issues.extend(
            _check_trained_view(
                trained_views,
                view,
                operation,
                replaces_head=replaces_head,
                track_mapping=mapping.get(name),
            )
        )
    return tuple(issues)
