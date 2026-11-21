"""Evaluation manifest — declares what to evaluate.

A single :class:`EvaluationManifest` holds every entry; each entry's
``entry_type`` (defaulting to ``stage1``) dispatches it to the matching
dataclass, so one config can request both evaluation modes at once:

- :class:`EvalEntry` — Stage 1 model × dataset × split benchmarking.
- :class:`ValidatedEnhancerEntry` — validated natural enhancer evaluation,
  where the user supplies an explicit label-to-track mapping.

All modes share the same config shape and vocabulary: a top-level ``manifest``
mapping holding optional **shared fields** plus an ``entries`` list. Each entry
names a ``model`` (the reference to load — a checkpoint path, model-zoo name, or
HuggingFace id) and an optional ``name`` (identity label, defaulting to
``model``). Shared fields are merged into every entry, so models that differ
only in their checkpoint can be listed compactly.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pandas as pd
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

from regrex.data.preparation.bigwig_signal import BIGWIG_SUMMARY_METHODS, BigWigSummary
from regrex.evaluation.accessibility import AccessibilityConfig
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.evaluation.score_source import ScoreSource

logger = setup_logger(__name__)

# Default metrics applied when an entry does not specify any.
DEFAULT_METRICS: list[str] = [
    "pearson_per_target",
    "mae",
    "mse",
    "cosine",
]

# Entry-type discriminators. Each manifest entry declares one under
# ``entry_type``; absence defaults to Stage 1, so legacy stage-1 manifests
# (which never set the field) keep loading unchanged.
STAGE1_ENTRY_TYPE = "stage1"
VALIDATED_ENHANCER_ENTRY_TYPE = "validated_enhancer_eval"


def _require_entry_fields(raw: Mapping[str, object], required: tuple[str, ...], index: int) -> None:
    """Raise a consistent error if any ``required`` field is absent or null in ``raw``."""
    missing = [key for key in required if raw.get(key) is None]
    if missing:
        msg = f"Entry {index} missing required fields: {missing}"
        logger.error(msg)
        raise ValueError(msg)


def _validate_eval_tracks(tracks: object, context: str) -> list[str] | None:
    """Validate an optional ordered Stage 1 target panel."""
    if tracks is None:
        return None
    if not isinstance(tracks, (list, ListConfig)) or not tracks:
        msg = f"{context} 'eval_tracks' must be a non-empty list of unique track names or null."
        logger.error(msg)
        raise ValueError(msg)
    if any(not isinstance(track, str) or not track.strip() for track in tracks):
        msg = f"{context} 'eval_tracks' must contain only non-blank string track names."
        logger.error(msg)
        raise ValueError(msg)
    if len(set(tracks)) != len(tracks):
        msg = f"{context} 'eval_tracks' must not contain duplicate track names."
        logger.error(msg)
        raise ValueError(msg)
    return list(tracks)


#: Keys whose expressions are resolved by their consumer, not by manifest parsing.
_DEFERRED_INTERPOLATION_KEYS = frozenset({"data_overrides"})


def _deferred_nodes(raw: object, prefix: str = "") -> Iterator[tuple[str, object]]:
    """Yield ``(dotted path, unresolved subtree)`` for every deferred key in *raw*."""
    if isinstance(raw, dict):
        for key, value in raw.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if key in _DEFERRED_INTERPOLATION_KEYS:
                yield path, value
            else:
                yield from _deferred_nodes(value, path)
    elif isinstance(raw, list):
        for index, value in enumerate(raw):
            yield from _deferred_nodes(value, f"{prefix}[{index}]")


def _restore_deferred(resolved: object, unresolved: object) -> None:
    """Put each deferred subtree of *unresolved* back over its blanked counterpart."""
    if isinstance(resolved, dict) and isinstance(unresolved, dict):
        for key, value in resolved.items():
            if key in _DEFERRED_INTERPOLATION_KEYS and key in unresolved:
                resolved[key] = unresolved[key]
            else:
                _restore_deferred(value, unresolved.get(key))
    elif isinstance(resolved, list) and isinstance(unresolved, list) and len(resolved) == len(unresolved):
        for value, raw_value in zip(resolved, unresolved, strict=True):
            _restore_deferred(value, raw_value)


def _to_plain_mapping(cfg: DictConfig | Mapping[str, Any]) -> dict:
    """Resolve a Hydra ``DictConfig`` (or plain mapping) to a plain ``dict``.

    Everything resolves against the eval config except the deferred keys above.
    ``data_overrides`` describes the entry's own composed data config, so
    ``${data.batch_size}`` there must mean the overridden value, not whatever the
    eval config happens to carry at its top level; resolving it here would read the
    wrong node, or fail outright when the eval config has no such node. Those
    subtrees are blanked on a copy before resolution and put back unresolved, for
    :func:`~regrex.evaluation.evaluator._resolve_data_config` to resolve after the
    merge.
    """
    if isinstance(cfg, DictConfig):
        unresolved = OmegaConf.to_container(cfg, resolve=False) or {}
        deferred = dict(_deferred_nodes(unresolved))
        if deferred:
            cfg = copy.deepcopy(cfg)  # keeps the parent link, so other expressions still resolve
            for path in deferred:
                OmegaConf.update(cfg, path, None, merge=False)
        resolved = OmegaConf.to_container(cfg, resolve=True) or {}
        _restore_deferred(resolved, unresolved)
    else:
        resolved = dict(cfg)
    if not isinstance(resolved, Mapping):
        msg = f"Expected a mapping; got {type(resolved).__name__}"
        logger.error(msg)
        raise ValueError(msg)
    return dict(resolved)


def _expand_entries(manifest: Mapping[str, object]) -> list[dict]:
    """Expand a ``manifest`` mapping into one config dict per entry.

    All fields other than ``entries`` are treated as shared parameters and merged
    into every entry; entry-specific values win on conflict. Expansion looks at
    the *merged* ``model``, so a list of models works at either level:

    - On an entry, it fans that entry out across the listed models.
    - At the shared ``manifest`` level, it fans **every** entry across the
      models, which is the idiom for benchmarking one model set across several
      eval methods (e.g. a Stage 1 entry and a validated-enhancer entry). An
      entry that sets its own ``model`` overrides the shared list for itself.

    A validated-enhancer entry may instead set ``model_groups`` (see
    :func:`_expand_model_groups`) to pair groups of models with the
    ``target_to_track`` mapping they share, which is the idiom for scoring
    architectures with different track vocabularies on the same table.

    Raises:
        ValueError: If any item under ``entries`` is not a mapping, or an entry
            sets both ``model`` and ``model_groups``.
    """
    raw = dict(manifest)
    entries = raw.pop("entries", []) or []
    if not isinstance(entries, list):
        msg = f"'entries' must be a list, got {type(entries).__name__}"
        logger.error(msg)
        raise ValueError(msg)
    shared = raw
    resolved: list[dict] = []
    for index, item in enumerate(entries):
        if not isinstance(item, Mapping):
            msg = f"Entry {index} must be a dict, got {type(item).__name__}"
            logger.error(msg)
            raise ValueError(msg)
        item_dict = dict(item)
        if item_dict.get("model") is not None and item_dict.get("model_groups") is not None:
            msg = f"Entry {index}: set either 'model' or 'model_groups', not both."
            logger.error(msg)
            raise ValueError(msg)
        merged = {**shared, **item_dict}
        if merged.get("model_groups") is not None:
            resolved.extend(_expand_model_groups(merged, index))
            continue
        model_field = merged.get("model")
        if isinstance(model_field, list):
            for model in model_field:
                resolved.append({**merged, "model": model})
        else:
            resolved.append(merged)
    return resolved


def _expand_model_groups(merged: Mapping[str, object], index: int) -> list[dict]:
    """Expand a ``model_groups`` validated-enhancer entry into one config per model.

    Each group pairs a non-empty ``models`` list (models that share a track
    vocabulary) with the ``target_to_track`` mapping to use for them. Every model
    expands into its own config carrying that group's mapping, so downstream
    parsing and per-model validation are unchanged. The entry's own ``model`` (if
    inherited from a shared field) is dropped in favour of the group models.

    Args:
        merged: Entry config with shared fields already merged in.
        index: Position of the entry, used in error messages.

    Returns:
        One config dict per model across all groups.

    Raises:
        ValueError: If the entry is not a validated-enhancer entry, ``model_groups``
            is not a non-empty list, or any group lacks ``models`` /
            ``target_to_track``.
    """
    if _entry_type_of(merged) != VALIDATED_ENHANCER_ENTRY_TYPE:
        msg = f"Entry {index}: 'model_groups' is only valid for '{VALIDATED_ENHANCER_ENTRY_TYPE}' entries."
        logger.error(msg)
        raise ValueError(msg)
    groups = merged["model_groups"]
    if not isinstance(groups, list) or not groups:
        msg = f"Entry {index}: 'model_groups' must be a non-empty list of groups."
        logger.error(msg)
        raise ValueError(msg)
    base = {key: value for key, value in merged.items() if key not in ("model", "model_groups", "target_to_track")}
    resolved: list[dict] = []
    for group_index, group in enumerate(groups):
        if not isinstance(group, Mapping):
            msg = f"Entry {index} model_groups[{group_index}] must be a mapping with 'models' and 'target_to_track'."
            logger.error(msg)
            raise ValueError(msg)
        models = group.get("models")
        if isinstance(models, str):
            models = [models]
        if not isinstance(models, list) or not models:
            msg = f"Entry {index} model_groups[{group_index}]: 'models' must be a non-empty list."
            logger.error(msg)
            raise ValueError(msg)
        mapping = group.get("target_to_track")
        if mapping is None:
            msg = f"Entry {index} model_groups[{group_index}]: 'target_to_track' is required."
            logger.error(msg)
            raise ValueError(msg)
        for model in models:
            resolved.append({**base, "model": model, "target_to_track": mapping})
    return resolved


@dataclass
class EvalEntry:
    """A single evaluation job: one model on one dataset/split(s).

    Args:
        name: Identity label for this entry (defaults to ``model`` when omitted).
        model: Model reference to load — a Lightning ``.ckpt`` path for Stage 1.
        dataset: Name of a ``conf/data/*`` config (resolved by Hydra compose).
        datamodule: Loading preset from ``conf/datamodule/*`` for dataset-only configs.
            Omit for data configs that already define a complete datamodule.
        data_overrides: Entry-specific data settings merged into the composed data config
            before its interpolations resolve, e.g. ``zarr_root``, ``target_array`` or
            ``batch_size``. They participate in prediction-cache identity.
        accessibility: Opt-in paired peak accessibility plots and correlations.
        splits: Which data splits to evaluate on.
        metrics: Which metrics to compute (keys into :data:`METRIC_REGISTRY`).
        eval_species: Species whose data to score (for multi-species datasets).
        eval_tracks: Ordered target names to score; ``None`` scores the full vocabulary.
        model_species: Head to route predictions through (multi-species models).
            Reserved for stage 2+ (multi-head routing); currently unused.
        inverse_transform: Report metrics in raw coverage space instead of the model's target
            space. ``None`` (default) scores predictions as the model emits them;
            ``"auto"`` inverts using the target-space params recorded on the dataset; a
            mapping is an explicit
            :func:`~regrex.data.targets.target_transforms.build_target_transform` spec.
    """

    name: str
    model: str
    dataset: str
    splits: list[str] = field(default_factory=lambda: ["test"])
    metrics: list[str] = field(default_factory=lambda: list(DEFAULT_METRICS))
    eval_species: list[str] | None = None
    model_species: str | None = None
    inverse_transform: str | Mapping[str, object] | None = None
    datamodule: str | None = None
    data_overrides: dict[str, object] = field(default_factory=dict)
    accessibility: AccessibilityConfig | None = None
    eval_tracks: list[str] | None = None

    def __post_init__(self) -> None:
        self.eval_tracks = _validate_eval_tracks(self.eval_tracks, f"EvalEntry {self.name!r}")


def _build_eval_entry(raw: Mapping[str, object], index: int) -> EvalEntry:
    """Construct an :class:`EvalEntry` from an expanded entry config dict."""
    _require_entry_fields(raw, ("model", "dataset"), index)

    if str(raw["dataset"]).strip() in ("", "??", "???"):
        msg = f"Entry {index}: set 'dataset' to a conf/data config name with this model's measured targets and splits"
        logger.error(msg)
        raise ValueError(msg)

    datamodule = raw.get("datamodule")
    if datamodule is not None and (not isinstance(datamodule, str) or not datamodule.strip()):
        msg = f"Entry {index} 'datamodule' must be a non-empty string or null."
        logger.error(msg)
        raise ValueError(msg)

    splits_raw = raw.get("splits", ["test"])
    if not isinstance(splits_raw, (ListConfig, list)):
        msg = f"Entry {index} 'splits' must be a list; got {type(splits_raw).__name__}"
        logger.error(msg)
        raise ValueError(msg)
    splits = [str(s) for s in splits_raw]

    metrics_raw = raw.get("metrics", list(DEFAULT_METRICS))
    if not isinstance(metrics_raw, (ListConfig, list)):
        msg = f"Entry {index} 'metrics' must be a list; got {type(metrics_raw).__name__}"
        logger.error(msg)
        raise ValueError(msg)
    metrics = [str(m) for m in metrics_raw]

    eval_species_raw = raw.get("eval_species")
    if eval_species_raw is None:
        eval_species: list[str] | None = None
    elif isinstance(eval_species_raw, (ListConfig, list)):
        eval_species = [str(s) for s in eval_species_raw]
    else:
        msg = f"Entry {index} 'eval_species' must be a list; got {type(eval_species_raw).__name__}"
        logger.error(msg)
        raise ValueError(msg)

    model_species_raw = raw.get("model_species")
    model_species = str(model_species_raw) if model_species_raw is not None else None

    inverse_transform_raw = raw.get("inverse_transform")
    if inverse_transform_raw is not None and not isinstance(inverse_transform_raw, (str, Mapping, DictConfig)):
        msg = (
            f"Entry {index} 'inverse_transform' must be 'auto' or a transform spec mapping; "
            f"got {type(inverse_transform_raw).__name__}"
        )
        logger.error(msg)
        raise ValueError(msg)
    if isinstance(inverse_transform_raw, str) and inverse_transform_raw != "auto":
        msg = f"Entry {index} 'inverse_transform' string must be 'auto'; got {inverse_transform_raw!r}"
        logger.error(msg)
        raise ValueError(msg)
    inverse_transform = (
        OmegaConf.to_container(inverse_transform_raw, resolve=True)
        if isinstance(inverse_transform_raw, DictConfig)
        else inverse_transform_raw
    )

    model = str(raw["model"])
    overrides_raw = raw.get("data_overrides", {})
    if not isinstance(overrides_raw, Mapping):
        msg = f"Entry {index} 'data_overrides' must be a mapping; got {type(overrides_raw).__name__}"
        logger.error(msg)
        raise ValueError(msg)
    overrides = cast(
        dict[str, object],
        OmegaConf.to_container(overrides_raw, resolve=False)
        if isinstance(overrides_raw, DictConfig)
        else dict(overrides_raw),
    )
    accessibility_raw = raw.get("accessibility")
    accessibility = None
    if accessibility_raw is not None and accessibility_raw is not False:
        if accessibility_raw is True:
            accessibility_raw = {}
        if not isinstance(accessibility_raw, Mapping):
            msg = f"Entry {index} 'accessibility' must be a mapping or boolean"
            logger.error(msg)
            raise ValueError(msg)
        try:
            structured = OmegaConf.merge(OmegaConf.structured(AccessibilityConfig), dict(accessibility_raw))
            accessibility = cast(AccessibilityConfig, OmegaConf.to_object(structured))
        except (ValueError, TypeError, OmegaConfBaseException) as exc:
            logger.error("Invalid accessibility options for entry %d: %s", index, exc)
            raise
    entry = EvalEntry(
        name=str(raw.get("name") or model),
        model=model,
        dataset=str(raw["dataset"]),
        datamodule=datamodule,
        splits=splits,
        metrics=metrics,
        eval_species=eval_species,
        model_species=model_species,
        inverse_transform=cast("str | Mapping[str, object] | None", inverse_transform),
        data_overrides=overrides,
        accessibility=accessibility,
        eval_tracks=_validate_eval_tracks(raw.get("eval_tracks"), f"Entry {index}"),
    )

    if not Path(entry.model).exists():
        logger.warning("Checkpoint not found for entry '%s': %s", entry.name, entry.model)

    return entry


# ---------------------------------------------------------------------------
# Validated-enhancer evaluation entry
# ---------------------------------------------------------------------------


@dataclass
class ValidatedEnhancerEntry:
    """Manifest entry for validated natural enhancer evaluation.

    Sequences come from one of two sources:

    1. If ``sequence_column`` is set and present in the table, the column is
       read directly and centre-cropped/padded to ``model.input_length``; rows
       whose value is not valid DNA are reported in the skipped table.
    2. Otherwise sequences are fetched from genome FASTA(s) using coordinates
       in the enhancer table.

    Args:
        entry_type: Must be ``"validated_enhancer_eval"``.
        model: Model reference to load — a model-zoo name, HuggingFace id, or
            local ``.ckpt`` path.
        name: Identity label for this entry (defaults to ``model`` when omitted).
        metrics: Metric names to compute.
        enhancer_table: Path to a ``.csv`` or ``.parquet`` file with enhancer data.
        sequence_column: Optional column containing pre-extracted DNA sequence
            strings. When set, ``fasta`` is not required.
        fasta: Mapping from species/assembly name to FASTA path. Use the
            single key ``"_default"`` for single-assembly tables
            (``species_column`` is ignored in that case).
        coord_column: Column containing ``chr:start-end`` coordinates.
        species_column: Column naming the assembly per row (used when
            ``fasta`` contains multiple assemblies).
        enhancer_id_column: Column containing unique enhancer identifiers.
        target_column: Column containing cell-type / target labels.
        target_to_track: Mapping from target label to a model track name, a list
            of track names (multi-track target), or ``None``/empty list to
            explicitly skip rows with that label.
        species_filter: Optional list of species to keep (requires a ``Species`` column).
        species: Species key for multi-species models (passed to ``forward_onehot``).
        batch_size: Batch size for inference.
        topk: ``k`` for top-k accuracy metric.
        class_column: Optional column containing experimental hit-class labels
            (e.g., ``On_Target_strong`` / ``Off_Target_weak`` / ``No_Labeling_none``).
            When set, rows whose value starts with any prefix in
            ``positive_class_prefixes`` are treated as true positives for AUROC;
            ranking/accuracy plots restrict to those rows.
        positive_class_prefixes: Prefixes that identify positive (true target hit)
            rows in ``class_column``. A row is positive iff its class value starts
            with any of these prefixes. Defaults to ``["On_Target"]``. May be
            specified in YAML as a single string or a list.
        restrict_to_shared_targets: When ``True``, evaluate every model in the
            manifest only on the cell-type labels shared by all of them (the
            intersection of labels each model can predict). Both the scored rows
            and the ranking candidate set are restricted to the shared labels, so
            top-1 / rank / specificity are comparable across models with different
            track vocabularies. A label is "supported" by a model when at least
            one of its mapped tracks is in ``model.target_names``; with this flag
            set, mapped tracks absent from a model are dropped (logged) instead of
            raising. Applies within the entry's ``cohort``; an independent entry
            (no ``cohort``) is restricted to its own supported labels.
        cohort: Optional name of the matched comparison cohort this entry belongs
            to. Entries sharing a ``cohort`` are evaluated on the enhancer IDs
            retained by every member (and, with ``restrict_to_shared_targets``,
            on the target labels every member supports). Entries without a
            ``cohort`` are independent jobs: their populations are never
            intersected with other entries. Members of one cohort must share
            ``enhancer_table``, ``enhancer_id_column``, ``target_column`` and
            ``restrict_to_shared_targets``.
        signal_summary: Interval summary (``"mean"`` or ``"max"``) applied when the
            model is a bigWig-signal oracle
            (:class:`~regrex.evaluation.score_source.BigWigScoreSource`); each
            enhancer's score per track is that statistic over its coordinate
            span. Ignored by checkpoint/pretrained models. Defaults to ``"mean"``.
    """

    entry_type: str
    model: str
    name: str = ""
    fasta: dict[str, str] = field(default_factory=dict)
    sequence_column: str | None = None
    metrics: list[str] = field(default_factory=list)
    enhancer_table: Path = field(default_factory=lambda: Path(""))
    coord_column: str = "Coordinates"
    species_column: str = "Species"
    enhancer_id_column: str = "Enhancer ID"
    target_column: str = "Primary TCP"
    target_to_track: dict[str, list[str]] = field(default_factory=dict)
    species_filter: list[str] | None = None
    species: str | None = None
    batch_size: int = 16
    topk: int = 5
    class_column: str | None = None
    positive_class_prefixes: list[str] = field(default_factory=lambda: ["On_Target"])
    restrict_to_shared_targets: bool = False
    cohort: str | None = None
    signal_summary: BigWigSummary = "mean"

    def __post_init__(self) -> None:
        # One normalization for config-parsed and directly constructed entries, so
        # ``" pair "`` and ``"pair"`` always name the same cohort.
        self.cohort = _normalize_cohort(self.cohort, repr(self.name))


def load_table(table_path: Path) -> pd.DataFrame:
    """Load a CSV or parquet enhancer table from disk."""
    suffix = table_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(table_path)
    if suffix == ".parquet":
        return pd.read_parquet(table_path)
    msg = f"Unsupported enhancer_table format: {table_path}. Expected .csv or .parquet."
    logger.error(msg)
    raise ValueError(msg)


def resolve_track_names(model: BaseModel, species: str | None) -> list[str]:
    """Return the track names a model predicts, selecting the ``species`` head if needed.

    For multi-species models (``model.target_names`` is a dict keyed by species),
    ``species`` is required and must name an available head; single-species models
    return their track list directly.

    Raises:
        ValueError: If ``species`` is required but missing or unknown.
    """
    target_names = model.target_names
    if isinstance(target_names, dict):
        if species is None:
            msg = "Validated enhancer evaluation requires `species` when model.target_names is a dict."
            logger.error(msg)
            raise ValueError(msg)
        if species not in target_names:
            available = sorted(target_names)
            msg = f"Unknown species '{species}' for model target names. Available species: {available}"
            logger.error(msg)
            raise ValueError(msg)
        return target_names[species]
    return target_names


def _normalize_track_value(label: str, value: object) -> list[str]:
    """Coerce a ``target_to_track`` value to a list of track names.

    ``None`` and empty list both indicate "skip rows with this label".
    A bare string is wrapped into a single-element list.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, ListConfig)):
        tracks = [str(track) for track in value]
        if any(not track for track in tracks):
            msg = f"target_to_track['{label}'] contains an empty track name"
            logger.error(msg)
            raise ValueError(msg)
        return tracks
    msg = f"target_to_track['{label}'] must be null, a string, or a list of strings; got {type(value).__name__}"
    logger.error(msg)
    raise ValueError(msg)


def validate_validated_enhancer_entry(
    entry: ValidatedEnhancerEntry, model: ScoreSource | BaseModel, table: pd.DataFrame | None = None
) -> None:
    """Validate table/mapping consistency for a validated-enhancer entry.

    ``model`` may be a :class:`~regrex.evaluation.score_source.ScoreSource` or a
    plain :class:`~regrex.models.base.BaseModel` (wrapped automatically). Pass
    ``table`` to reuse an already-loaded enhancer table (the scoring path loads
    it too); it is loaded from ``entry.enhancer_table`` when omitted.
    """
    from regrex.evaluation.score_source import as_score_source

    source = as_score_source(model)
    table = load_table(entry.enhancer_table) if table is None else table

    # bigWig-signal oracle sources are scored by genomic-coordinate lookup, so they
    # always require coord_column regardless of sequence_column.
    is_signal_model = not source.needs_sequence_input

    required_columns = [entry.enhancer_id_column, entry.target_column]
    if is_signal_model or entry.sequence_column is None:
        required_columns.append(entry.coord_column)
    else:
        required_columns.append(entry.sequence_column)
    missing_columns = [column for column in required_columns if column not in table.columns]
    if missing_columns:
        msg = f"Missing required columns in enhancer_table {entry.enhancer_table}: {missing_columns}"
        logger.error(msg)
        raise ValueError(msg)

    # bigWig-signal oracle sources are scored by genomic-coordinate lookup, so they
    # need neither a sequence column nor FASTA(s); they only require coord_column
    # (validated above). Skip the sequence/FASTA requirement checks for them.
    if entry.sequence_column is None and not is_signal_model:
        if not entry.fasta:
            msg = (
                "validated_enhancer_eval entry must declare either 'sequence_column' "
                "or at least one fasta path under 'fasta'."
            )
            logger.error(msg)
            raise ValueError(msg)

        missing_fastas = [path for path in entry.fasta.values() if not Path(path).exists()]
        if missing_fastas:
            msg = f"FASTA paths declared in entry.fasta do not exist: {missing_fastas}"
            logger.error(msg)
            raise ValueError(msg)

        multi_assembly = not (len(entry.fasta) == 1 and "_default" in entry.fasta)
        if multi_assembly and entry.species_column not in table.columns:
            msg = (
                f"fasta has multiple assemblies but species_column '{entry.species_column}' "
                f"is missing from {entry.enhancer_table}"
            )
            logger.error(msg)
            raise ValueError(msg)

    if entry.species_filter is not None:
        if entry.species_column not in table.columns:
            msg = f"species_filter is set but enhancer_table has no '{entry.species_column}' column."
            logger.error(msg)
            raise ValueError(msg)
        table = table[table[entry.species_column].isin(entry.species_filter)].copy()

    unique_targets = set(table[entry.target_column].dropna().astype(str).unique().tolist())
    mapping_keys = set(entry.target_to_track.keys())

    missing_keys = sorted(unique_targets - mapping_keys)
    if missing_keys:
        msg = f"target_to_track is missing keys for labels: {missing_keys}"
        logger.error(msg)
        raise ValueError(msg)

    extra_keys = sorted(mapping_keys - unique_targets)
    if extra_keys:
        msg = f"target_to_track contains extra keys not present in table targets: {extra_keys}"
        logger.error(msg)
        raise ValueError(msg)

    known_tracks = set(source.track_names(entry.species))
    mapped_tracks = {track for tracks in entry.target_to_track.values() for track in tracks}
    unknown_tracks = sorted(mapped_tracks - known_tracks)
    if unknown_tracks:
        if entry.restrict_to_shared_targets:
            # With shared-target restriction the intersection drops labels whose
            # tracks this model lacks, so a missing track is expected, not fatal.
            logger.warning(
                "Model '%s' is missing mapped tracks %s; their labels will be excluded from the shared set.",
                entry.name,
                unknown_tracks,
            )
        else:
            msg = f"target_to_track contains track names not in model.target_names: {unknown_tracks}"
            logger.error(msg)
            raise ValueError(msg)

    if entry.class_column is not None and entry.class_column not in table.columns:
        msg = f"class_column '{entry.class_column}' not found in enhancer_table {entry.enhancer_table}"
        logger.error(msg)
        raise ValueError(msg)


def _normalize_positive_class_prefixes(raw: Mapping[str, object]) -> list[str]:
    """Accept either a single string or a list for ``positive_class_prefixes``.

    Also accepts the legacy singular key ``positive_class_prefix`` (string) for
    backwards compatibility with older manifest files.
    """
    if "positive_class_prefixes" in raw:
        value = raw["positive_class_prefixes"]
    elif "positive_class_prefix" in raw:
        value = raw["positive_class_prefix"]
    else:
        return ["On_Target"]
    if value is None:
        return ["On_Target"]
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, ListConfig)):
        prefixes = [str(item) for item in value]
        if not prefixes or any(not p for p in prefixes):
            msg = f"positive_class_prefixes must be a non-empty list of non-empty strings; got {list(value)!r}"
            logger.error(msg)
            raise ValueError(msg)
        return prefixes
    msg = f"positive_class_prefixes must be a string or list of strings; got {type(value).__name__}"
    logger.error(msg)
    raise ValueError(msg)


def _normalize_cohort(value: object, where: str) -> str | None:
    """Return the stripped ``cohort`` name, or ``None`` for an independent entry.

    ``where`` identifies the entry in the error (its manifest index or name).

    Raises:
        ValueError: If ``cohort`` is set but is not a non-blank string.
    """
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        msg = f"Entry {where}: 'cohort' must be a non-blank string naming the comparison cohort; got {value!r}."
        logger.error(msg)
        raise ValueError(msg)
    return value.strip()


# Fields every member of a matched cohort must agree on: they define which rows the
# shared enhancer IDs and target labels refer to.
_COHORT_SHARED_FIELDS: tuple[str, ...] = (
    "enhancer_table",
    "enhancer_id_column",
    "target_column",
    "restrict_to_shared_targets",
)


def validate_validated_enhancer_cohorts(entries: list[ValidatedEnhancerEntry]) -> None:
    """Check the cohort declarations of a manifest's validated-enhancer entries.

    Every entry needs a distinct ``name`` because the combined output tables and
    the per-model plot directories are keyed by it. Within a matched cohort every
    member must share the fields in :data:`_COHORT_SHARED_FIELDS`; otherwise the
    intersected enhancer IDs or target labels would equate rows from different
    tables or label vocabularies. Each cohort also needs its own comparison plot
    directory, so two cohort names that differ only in case or punctuation are
    rejected. Independent entries (``cohort`` ``None``) are not compared with
    anything and need no further checks.

    Raises:
        ValueError: On a duplicate entry name, a cohort whose members disagree
            on a shared field, or two cohorts that would share a plot directory.
            The message names the entries, field or cohorts.
    """
    by_name: dict[str, list[ValidatedEnhancerEntry]] = {}
    for entry in entries:
        by_name.setdefault(entry.name, []).append(entry)
    duplicates = sorted(name for name, group in by_name.items() if len(group) > 1)
    if duplicates:
        msg = (
            f"Validated-enhancer entries share the name(s) {duplicates}; results are keyed by entry name. "
            "Give each entry a distinct 'name', or drop 'name' on a fanned-out entry so the model reference is used."
        )
        logger.error(msg)
        raise ValueError(msg)

    by_cohort: dict[str, list[ValidatedEnhancerEntry]] = {}
    for entry in entries:
        if entry.cohort is not None:
            by_cohort.setdefault(entry.cohort, []).append(entry)
    # Deferred import: validated_enhancers imports this module.
    from regrex.evaluation.validated_enhancers import cohort_plot_subdirs

    cohort_plot_subdirs(by_cohort)
    for cohort, members in by_cohort.items():
        if len(members) == 1:
            logger.info("Cohort '%s' has a single member (%s); nothing to intersect.", cohort, members[0].name)
        for field_name in _COHORT_SHARED_FIELDS:
            values = {getattr(member, field_name) for member in members}
            if len(values) > 1:
                detail = ", ".join(f"{member.name}={getattr(member, field_name)!r}" for member in members)
                msg = (
                    f"Cohort '{cohort}' members disagree on '{field_name}' ({detail}). "
                    "Entries in one cohort must evaluate the same enhancer rows; give the differing entries "
                    "their own cohort or no cohort."
                )
                logger.error(msg)
                raise ValueError(msg)


def _build_validated_enhancer_entry(
    entry_cfg: Mapping[str, object] | DictConfig, index: int = 0
) -> ValidatedEnhancerEntry:
    """Construct a :class:`ValidatedEnhancerEntry` from config without model coupling.

    Performs config-only parsing and normalization. Model-dependent checks
    (track-name resolution, table/mapping consistency) are deferred to
    :func:`validate_validated_enhancer_entry`, which runs at evaluation time
    once a model is loaded.

    Args:
        entry_cfg: Raw config mapping (Hydra ``DictConfig`` or plain dict).
        index: Position of this entry in the manifest, for error messages.

    Returns:
        Parsed :class:`ValidatedEnhancerEntry`.

    Raises:
        ValueError: If the config is malformed or missing required fields.
    """
    raw_container = OmegaConf.to_container(entry_cfg, resolve=True) if isinstance(entry_cfg, DictConfig) else entry_cfg
    if not isinstance(raw_container, Mapping):
        msg = f"Validated enhancer entry config must be a mapping; got {type(raw_container).__name__}"
        logger.error(msg)
        raise ValueError(msg)
    raw: dict[str, object] = {str(k): v for k, v in raw_container.items()}
    _require_entry_fields(raw, ("model", "enhancer_table", "enhancer_id_column", "target_column"), index)
    metrics = [
        "validated_enhancer_top1_accuracy",
        "validated_enhancer_topk_accuracy",
        "validated_enhancer_target_rank",
        "validated_enhancer_specificity_ratio",
        "validated_enhancer_top1_top2_gap",
    ]
    raw_mapping = raw.get("target_to_track", {}) or {}
    if not isinstance(raw_mapping, Mapping):
        msg = f"'target_to_track' must be a mapping; got {type(raw_mapping).__name__}"
        logger.error(msg)
        raise ValueError(msg)
    target_to_track = {
        str(label): _normalize_track_value(label=str(label), value=value) for label, value in raw_mapping.items()
    }
    raw_fasta = raw.get("fasta", {}) or {}
    if not isinstance(raw_fasta, Mapping):
        msg = f"'fasta' must be a mapping of assembly to path; got {type(raw_fasta).__name__}"
        logger.error(msg)
        raise ValueError(msg)
    fasta = {str(key): str(value) for key, value in raw_fasta.items()}
    species_filter_raw = raw.get("species_filter")
    if species_filter_raw is not None and not isinstance(species_filter_raw, list):
        msg = f"'species_filter' must be a list; got {type(species_filter_raw).__name__}"
        logger.error(msg)
        raise ValueError(msg)
    raw_metrics = raw.get("metrics", metrics)
    if not isinstance(raw_metrics, list):
        msg = f"'metrics' must be a list; got {type(raw_metrics).__name__}"
        logger.error(msg)
        raise ValueError(msg)
    model = str(raw["model"])
    cohort = _normalize_cohort(raw.get("cohort"), str(index))
    signal_summary = str(raw.get("signal_summary", "mean"))
    if signal_summary not in BIGWIG_SUMMARY_METHODS:
        msg = f"'signal_summary' must be 'mean' or 'max'; got {signal_summary!r}"
        logger.error(msg)
        raise ValueError(msg)
    entry = ValidatedEnhancerEntry(
        entry_type=str(raw.get("entry_type", "validated_enhancer_eval")),
        model=model,
        name=str(raw.get("name") or model),
        fasta=fasta,
        sequence_column=str(raw["sequence_column"]) if raw.get("sequence_column") is not None else None,
        metrics=[str(m) for m in raw_metrics],
        enhancer_table=Path(str(raw["enhancer_table"])),
        coord_column=str(raw.get("coord_column", "Coordinates")),
        species_column=str(raw.get("species_column", "Species")),
        enhancer_id_column=str(raw["enhancer_id_column"]),
        target_column=str(raw["target_column"]),
        target_to_track=target_to_track,
        species_filter=[str(s) for s in species_filter_raw] if species_filter_raw is not None else None,
        species=str(raw["species"]) if raw.get("species") is not None else None,
        batch_size=int(str(raw.get("batch_size", 16))),
        topk=int(str(raw.get("topk", 5))),
        class_column=str(raw["class_column"]) if raw.get("class_column") is not None else None,
        positive_class_prefixes=_normalize_positive_class_prefixes(raw),
        restrict_to_shared_targets=bool(raw.get("restrict_to_shared_targets", False)),
        cohort=cohort,
        signal_summary=cast("BigWigSummary", signal_summary),
    )
    return entry


def load_validated_enhancer_entry(
    entry_cfg: Mapping[str, object] | DictConfig, model: ScoreSource | BaseModel
) -> ValidatedEnhancerEntry:
    """Create and validate a :class:`ValidatedEnhancerEntry` from config.

    Convenience wrapper that builds the entry
    (:func:`_build_validated_enhancer_entry`) and validates it against a
    loaded model or score source (:func:`validate_validated_enhancer_entry`).

    Args:
        entry_cfg: Raw config mapping (Hydra ``DictConfig`` or plain dict).
        model: Loaded model or score source; used to validate
            ``target_to_track`` values.

    Returns:
        Validated :class:`ValidatedEnhancerEntry`.

    Raises:
        ValueError: If the config is invalid or mapping references unknown tracks.
    """
    entry = _build_validated_enhancer_entry(entry_cfg)
    validate_validated_enhancer_entry(entry=entry, model=model)
    return entry


# ---------------------------------------------------------------------------
# Unified manifest: mix Stage 1 and validated-enhancer entries in one config
# ---------------------------------------------------------------------------


def _entry_type_of(raw: Mapping[str, object]) -> str:
    """Return an entry's declared ``entry_type``, defaulting to Stage 1."""
    value = raw.get("entry_type")
    return str(value) if value is not None else STAGE1_ENTRY_TYPE


def build_entry(raw: Mapping[str, object], index: int) -> EvalEntry | ValidatedEnhancerEntry:
    """Dispatch one expanded entry config to its dataclass by ``entry_type``.

    Args:
        raw: Expanded entry config (shared fields already merged in).
        index: Position of the entry, used in error messages.

    Returns:
        An :class:`EvalEntry` (Stage 1) or :class:`ValidatedEnhancerEntry`.

    Raises:
        ValueError: If ``entry_type`` is set to an unrecognized value.
    """
    entry_type = _entry_type_of(raw)
    if entry_type == VALIDATED_ENHANCER_ENTRY_TYPE:
        return _build_validated_enhancer_entry(raw, index)
    if entry_type == STAGE1_ENTRY_TYPE:
        return _build_eval_entry(raw, index)
    msg = (
        f"Entry {index} has unknown entry_type '{entry_type}'. "
        f"Expected '{STAGE1_ENTRY_TYPE}' or '{VALIDATED_ENHANCER_ENTRY_TYPE}'."
    )
    logger.error(msg)
    raise ValueError(msg)


@dataclass
class EvaluationManifest:
    """Heterogeneous manifest mixing Stage 1 and validated-enhancer entries.

    Each entry is dispatched to its dataclass by ``entry_type`` (defaulting to
    ``stage1`` when absent), so a single config can request both evaluation
    modes at once. The evaluator partitions entries by type via
    :attr:`stage1_entries` / :attr:`validated_enhancer_entries` and runs each
    pipeline.

    Args:
        entries: Parsed entries, preserving manifest order.
    """

    entries: list[EvalEntry | ValidatedEnhancerEntry]

    @classmethod
    def from_config(cls, cfg: DictConfig | Mapping[str, Any]) -> EvaluationManifest:
        """Build a unified manifest from an eval config subtree.

        Expects ``cfg.manifest`` to hold optional shared fields plus an
        ``entries`` list; each entry is merged with the shared fields and
        dispatched on its ``entry_type``.

        Args:
            cfg: Eval config subtree (Hydra ``DictConfig`` or plain mapping).

        Returns:
            Parsed :class:`EvaluationManifest`.

        Raises:
            ValueError: If the config has no entries or any entry is malformed.
        """
        manifest = _to_plain_mapping(cfg.get("manifest", {}) or {})
        entry_cfgs = _expand_entries(manifest)
        if not entry_cfgs:
            logger.error("Manifest config contains no entries")
            raise ValueError("Manifest config must contain at least one entry under 'manifest.entries'")
        entries = [build_entry(raw, index) for index, raw in enumerate(entry_cfgs)]
        validate_validated_enhancer_cohorts([entry for entry in entries if isinstance(entry, ValidatedEnhancerEntry)])
        n_stage1 = sum(isinstance(entry, EvalEntry) for entry in entries)
        logger.info(
            "Loaded evaluation manifest: %d stage-1 + %d validated-enhancer entries",
            n_stage1,
            len(entries) - n_stage1,
        )
        return cls(entries=entries)

    @property
    def stage1_entries(self) -> list[EvalEntry]:
        """Stage 1 entries, in manifest order."""
        return [entry for entry in self.entries if isinstance(entry, EvalEntry)]

    @property
    def validated_enhancer_entries(self) -> list[ValidatedEnhancerEntry]:
        """Validated-enhancer entries, in manifest order."""
        return [entry for entry in self.entries if isinstance(entry, ValidatedEnhancerEntry)]
