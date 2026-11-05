"""Generation records: one run and many runs, read back from what a run wrote.

These records replace recovering a design's settings from its directory name.
Everything they report comes from the run's own files — the configuration it was
composed from, its candidates at full precision, and its loss history — so a run
reopened a year later says what it was, without the notebook that launched it.

Nothing here scores, ranks across runs, or decides which candidate is best:
``candidates`` is a ``DataFrame``, and selecting from it is the researcher's.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch

from regrex.generating._record import (
    CANDIDATES_FILENAME,
    CONFIG_FILENAME,
    FILL_CONTEXT_FILENAME,
    FILL_CONTEXT_KEY,
    LOSS_HISTORY_FILENAME,
    TRACK_PREFIX,
    RunRecord,
    discover_runs,
    read_run_record,
)
from regrex.generating._settings import SETTINGS_KEY
from regrex.utils.logger import setup_logger

from ._contracts import _ReadOnlyMapping

if TYPE_CHECKING:
    from regrex.data.inputs.sequence_data import SequenceData
    from regrex.models.base import BaseModel

    from .model import Model

logger = setup_logger(__name__)

#: Artifacts a run writes beside its record, by the name they are reported under.
#: Only files that exist are reported, so a key's absence means the run did not
#: write it rather than that it was lost.
_ARTIFACT_FILENAMES = {
    "config": CONFIG_FILENAME,
    "candidates": CANDIDATES_FILENAME,
    "loss_history": LOSS_HISTORY_FILENAME,
    "fill_context": FILL_CONTEXT_FILENAME,
    "fasta": "sequences.fasta",
    "original": "original_sequence.txt",
    "evolution": "sequence_evolution.txt",
}

#: Glob for the opt-in per-position trajectory capture.
_TRAJECTORY_GLOB = "optimization_trajectory*.npz"

#: Column naming the design itself. Every other column describes it.
_SEQUENCE_COLUMN = "sequence"
_CANDIDATE_ID_COLUMN = "candidate_id"
_RUN_ID_COLUMN = "run_id"
_RUN_DIR_COLUMN = "run_dir"


def _as_module(model: Model | BaseModel) -> BaseModel:
    """Return the live module, whether given a ``regrex.Model`` or a module."""
    from .model import Model as PublicModel

    return model.module if isinstance(model, PublicModel) else model


def _read_original(data: bytes) -> str | None:
    """Read the starting sequence out of ``original_sequence.txt``.

    The file leads with a ``#`` comment carrying the original prediction, which
    is prose and is not parsed: only the sequence lines are returned.
    """
    lines = [line.strip() for line in data.decode("utf-8").splitlines()]
    sequence = "".join(line for line in lines if line and not line.startswith("#"))
    return sequence or None


def _track_columns(candidates: pd.DataFrame) -> list[str]:
    return [name for name in candidates.columns if name.startswith(TRACK_PREFIX)]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GenerationResult:
    """One generation run, as it was recorded.

    ``candidates`` is one row per retained candidate at full precision, in the
    order the run stored them, which its ``candidate_order`` column names:
    ``"rank"`` means a generation objective sorted them best first, ``"sample"``
    means nothing scored them. ``config`` is what the run was composed from.
    ``artifacts`` maps a name to a path that exists; a missing key means the run
    wrote no such file.

    The record describes one execution. It does not claim the run is
    reproducible, that its oracle is still available, or that a candidate is
    good: it reports what was predicted, not whether that prediction holds.

    Mappings are shallow, read-only copies; the frames are the record's own, so
    callers that intend to modify one should copy it first. Records compare by
    identity and are unhashable.
    """

    __hash__ = None

    run_id: str
    run_dir: Path
    candidates: pd.DataFrame
    config: Mapping[str, Any]
    artifacts: Mapping[str, Path]
    loss_history: pd.DataFrame | None = None
    wandb: Mapping[str, Any] | None = None
    _record: RunRecord | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "config", _ReadOnlyMapping(self.config))
        object.__setattr__(self, "artifacts", _ReadOnlyMapping(self.artifacts))
        if self.wandb is not None:
            object.__setattr__(self, "wandb", _ReadOnlyMapping(self.wandb))

    # ----------------------------------------------------------------- #
    # Reopening
    # ----------------------------------------------------------------- #

    @classmethod
    def open(cls, run_dir: str | Path) -> GenerationResult:
        """Reopen the run recorded under *run_dir*, without a model or network.

        Accepts the directory holding the record or the run directory above it,
        so a path copied from a sweep layout works unchanged.

        Raises:
            FileNotFoundError: No generation record is present.
        """
        return cls._from_record(read_run_record(run_dir))

    @classmethod
    def _from_record(cls, record: RunRecord) -> GenerationResult:
        artifacts = {
            name: record.run_dir / filename
            for name, filename in _ARTIFACT_FILENAMES.items()
            if (record.run_dir / filename).exists()
        }
        return cls(
            run_id=record.run_id,
            run_dir=record.run_dir,
            candidates=record.candidates,
            config=record.config,
            artifacts=artifacts,
            loss_history=record.loss_history,
            wandb=record.wandb,
            _record=record,
        )

    # ----------------------------------------------------------------- #
    # Reading the run
    # ----------------------------------------------------------------- #

    def __len__(self) -> int:
        return len(self.candidates)

    @property
    def sequences(self) -> list[str]:
        """The designed sequences, in stored order."""
        return list(self.candidates[_SEQUENCE_COLUMN])

    @property
    def track_names(self) -> list[str]:
        """Oracle tracks the run recorded a prediction for, in column order."""
        return [name[len(TRACK_PREFIX) :] for name in _track_columns(self.candidates)]

    @property
    def predictions(self) -> pd.DataFrame:
        """What the oracle predicted *during the run*, one row per candidate.

        These are the recorded values, not a fresh forward pass; use
        :meth:`predict` to run a model over the candidates now.
        """
        frame = self.candidates[_track_columns(self.candidates)].copy()
        frame.columns = self.track_names
        frame.index = pd.Index(self.candidates[_CANDIDATE_ID_COLUMN], name=_CANDIDATE_ID_COLUMN)
        return frame

    @property
    def on_target(self) -> list[str]:
        """Tracks the run designed *for*, as it was composed. Empty if unrecorded."""
        named = self._settings.get("on_target")
        if isinstance(named, Sequence) and not isinstance(named, str):
            return [str(name) for name in named]
        return []

    @property
    def off_target(self) -> Any:
        """What competed with the design: ``"all"``, ``"none"``, or the tracks named."""
        return self._settings.get("off_target")

    @property
    def objective(self) -> str | Mapping[str, Any] | None:
        """The generation objective that ranked the candidates, or ``None``."""
        objective = self._settings.get("objective")
        if isinstance(objective, Mapping):
            return _ReadOnlyMapping(objective)
        return str(objective) if isinstance(objective, str) else None

    @property
    def _settings(self) -> Mapping[str, Any]:
        """The canonical settings block, written the same way by both paths.

        A CLI run records the document Hydra composed and a Python run the
        arguments it was given; neither spells the other's. This block is what
        both of them write, so one reader describes a run from either.
        """
        settings = self.config.get(SETTINGS_KEY)
        return settings if isinstance(settings, Mapping) else {}

    @property
    def original(self) -> str | None:
        """The starting sequence, or ``None`` if the run recorded none."""
        data = self._artifact_payloads(("original_sequence.txt",)).get("original_sequence.txt")
        return None if data is None else _read_original(data)

    @property
    def wandb_url(self) -> str | None:
        """The W&B run this generation logged to, when it logged to one."""
        return self.wandb.get("url") if isinstance(self.wandb, Mapping) else None

    def trajectory(self) -> dict[str, np.ndarray] | None:
        """Per-position optimization trajectory, or ``None`` when not captured.

        Trajectory capture is opt-in (``trajectory`` on ``Generation``) because it
        writes one array per captured iteration. Keys are the archive's own; a
        run that captured several optimizations prefixes them with its index.
        """
        payloads = self._artifact_payloads((_TRAJECTORY_GLOB,))
        paths = sorted(Path(name) for name in payloads if Path(name).match(_TRAJECTORY_GLOB))
        if not paths:
            return None
        captured: dict[str, np.ndarray] = {}
        for path in paths:
            prefix = "" if len(paths) == 1 else f"{path.stem.rsplit('_', 1)[-1]}/"
            with np.load(BytesIO(payloads[path.name])) as archive:
                captured.update({f"{prefix}{key}": archive[key] for key in archive.files})
        return captured

    # ----------------------------------------------------------------- #
    # Handing candidates to the rest of RegRex
    # ----------------------------------------------------------------- #

    def to_sequence_data(self, *, model: Model | BaseModel, include_original: bool = False) -> SequenceData:
        """Return the candidates as a container the rest of RegRex already takes.

        The container is built to *model*'s geometry, and ``metadata_df`` is this
        record's candidate table, so every row keeps its id, run and predictions.
        ``include_original`` prepends the starting sequence, marked by
        ``is_original`` in the metadata.

        The result goes straight into ``regrex.interpretation.contribution_scores``
        and ``extract_layer_embeddings``, which take a ``BaseSequenceData``.
        """
        rows = self.candidates.copy()
        rows["is_original"] = False
        sequences = list(rows[_SEQUENCE_COLUMN])
        if include_original:
            original = self.original
            if original is None:
                message = (
                    f"Run {self.run_id} recorded no starting sequence, so include_original has nothing to add. "
                    f"Expected {_ARTIFACT_FILENAMES['original']} in {self.run_dir}."
                )
                logger.error(message)
                raise ValueError(message)
            head = pd.DataFrame([{_RUN_ID_COLUMN: self.run_id, _CANDIDATE_ID_COLUMN: f"{self.run_id}-original"}])
            head["is_original"] = True
            head[_SEQUENCE_COLUMN] = original
            rows = pd.concat([head, rows], ignore_index=True)
            sequences = [original, *sequences]
        return _sequence_data(sequences, rows, model, **self._placement(model))

    def select(self, candidate_ids: Iterable[str], *, model: Model | BaseModel) -> SequenceData:
        """Return the named candidates as a container, in the order named.

        Raises:
            KeyError: An id this run does not hold, naming it.
            ValueError: *model* is not one of the oracles this run designed against.
        """
        rows = _selected_rows(self.candidates, candidate_ids, f"run {self.run_id}")
        return _sequence_data(list(rows[_SEQUENCE_COLUMN]), rows, model, **self._placement(model))

    def _placement(self, model: Model | BaseModel) -> dict[str, Any]:
        """How this run placed its designs in *model*'s window, for rebuilding them.

        Checking the oracle here as well as in :meth:`predict` is deliberate: a
        container feeds attribution and embeddings, which are read as statements
        about this run's designs just as its predictions are.
        """
        index = self._oracle_index(_as_module(model))
        return {
            "fill": self._recorded_fill(index),
            "fill_template": self._replayable_context(index),
            "content_ranges": self._settings.get("input", {}).get("content_ranges"),
        }

    def predict(self, model: Model | BaseModel, *, batch_size: int = 32) -> pd.DataFrame:
        """Run *model* over the candidates now and return one row per candidate.

        Named apart from :attr:`predictions` because it answers a different
        question: what this model says today, which is not what the run recorded
        unless the model and the settings are the same.

        The call reproduces how generation queried its oracle, at the design's own
        length and under the fill the run recorded, so a re-prediction with the
        run's own oracle is comparable with :attr:`predictions`.

        A design shorter than the oracle's window has its flanks filled, and how
        exactly this reproduces the run depends on what the run left behind:

        * It recorded its flanks (``record_fill_context=True``, see
          :attr:`fill_context`) — they are replayed, and any fill reproduces the
          run's numbers exactly.
        * It did not, and filled deterministically (``n``, ``pad_token``) — the
          same flanks are rebuilt, and the numbers match exactly.
        * It did not, and filled stochastically — new flanks are drawn, and the
          result is a re-measurement under the same strategy, not a replay.

        *model* has to be one of the run's oracles: same window, same bin size and
        the same tracks in the same order. A model that differs answers a different
        question, and its numbers would still be labelled with the run's track
        names, so it is refused rather than quietly scored.
        """
        from regrex.generating.evaluation import predict_designs

        module = _as_module(model)
        index = self._oracle_index(module)
        settings = self._oracle_settings(index)
        predicted = predict_designs(
            module,
            self.sequences,
            batch_size=batch_size,
            fill_template=self._replayable_context(index),
            content_ranges=self._settings.get("input", {}).get("content_ranges"),
            **settings,
        )
        matrix = predicted.detach().cpu().reshape(len(self), -1)
        from regrex.generating._settings import oracle_track_names

        selected = settings.get("target_tracks")
        names = (
            [oracle_track_names(module, settings.get("species"))[index] for index in selected]
            if selected is not None
            else settings.get("target_names")
            or _prediction_column_names(module, settings.get("species"), matrix.shape[1])
        )
        return pd.DataFrame(
            matrix.numpy(),
            columns=names,
            index=pd.Index(self.candidates[_CANDIDATE_ID_COLUMN], name=_CANDIDATE_ID_COLUMN),
        )

    def fill_context(self) -> dict[str, np.ndarray] | None:
        """The flanks the run filled its oracles' windows with, or ``None``.

        One ``(1|n_candidates, input_length, 4)`` array per oracle, keyed by the
        oracle's position in the run. ``None`` unless the run was asked to record
        them (``Generation(record_fill_context=True)``, or
        ``generator.record_fill_context=true`` from the command line), which is
        what makes :meth:`predict` a replay rather than a re-measurement.
        """
        from regrex.generating._record import _decode_fill_context

        return _decode_fill_context(self._artifact_payloads(()))

    def _artifact_payloads(self, patterns: Sequence[str]) -> Mapping[str, bytes]:
        if self._record is None or self.run_dir != self._record.run_dir:
            raise ValueError("Reopen this result to capture its publication before reading artifacts.")
        return self._record.artifact_payloads(patterns)

    def _recorded_oracles(self) -> list[Mapping[str, Any]]:
        """The oracle contracts this run recorded, in the order the run held them."""
        oracles = self._settings.get("oracles")
        if not isinstance(oracles, Sequence) or isinstance(oracles, str):
            return []
        return [entry for entry in oracles if isinstance(entry, Mapping)]

    def _oracle_index(self, module: BaseModel) -> int | None:
        """Which of the run's oracles *module* is, or ``None`` if the run named none.

        Matched on the whole contract — window, bin size and ordered tracks — not
        on the window alone. A model that merely takes the same number of bases
        predicts different quantities, and its columns would still be labelled
        with the run's track names.

        Raises:
            ValueError: The run recorded its oracles and *module* is not one of them.
        """
        from regrex.generating._settings import describe_contract_mismatch, matching_oracle_indices

        recorded = self._recorded_oracles()
        if not recorded:
            return None
        species = self._recorded_species()
        matches = matching_oracle_indices(recorded, module, species)
        if not matches:
            msg = (
                f"{type(module).__name__} is not an oracle of run {self.run_id}, so its predictions "
                f"would not be comparable with the ones the run recorded:\n"
                f"{describe_contract_mismatch(recorded, module, species)}\n"
                "Pass the oracle this run designed against."
            )
            logger.error(msg)
            raise ValueError(msg)
        if len(matches) != 1:
            msg = (
                f"Oracle selection for run {self.run_id} is ambiguous after comparing weights and structure "
                f"(matching oracles {matches}). The saved fill context cannot be assigned uniquely to this model."
            )
            logger.error(msg)
            raise ValueError(msg)
        return matches[0]

    def _replayable_context(self, index: int | None) -> np.ndarray | None:
        """The flanks recorded for the run's *index*-th oracle, if it recorded any."""
        context = self.fill_context()
        if not context or index is None:
            return None
        return context.get(FILL_CONTEXT_KEY.format(index=index))

    def _target_config(self, index: int | None) -> Mapping[str, Any]:
        """How the run queried one of its oracles, or an empty mapping."""
        oracles = self._recorded_oracles()
        position = 0 if index is None else index
        if position >= len(oracles):
            return {}
        settings = oracles[position].get("settings")
        return settings if isinstance(settings, Mapping) else {}

    def _recorded_species(self) -> str | None:
        species = self._target_config(None).get("species")
        return str(species) if isinstance(species, str) else None

    def _oracle_settings(self, index: int | None = None) -> dict[str, Any]:
        """Recover how the run queried one of its oracles, defaulting to the engine's own."""
        recorded = self._target_config(index)
        return {
            "reduce": recorded.get("reduce", "mean"),
            "padding_mode": recorded.get("padding_mode", "random"),
            "species": recorded.get("species"),
            "fill": self._recorded_fill(index),
            "target_names": recorded.get("target_names") if recorded.get("sparsity_mode") == "ignore" else None,
            "target_tracks": recorded.get("target_tracks"),
        }

    def _recorded_fill(self, index: int | None = None) -> Any:
        """Rebuild the fill the run actually used for one oracle.

        The record holds the resolved configuration — strategy, placement, seed,
        signal masking — because those decide the numbers, and a preset name only
        names today's version of them.
        """
        recorded = self._target_config(index).get("fill")
        if not isinstance(recorded, Mapping):
            return None
        from regrex.utils.fill_strategies import FillConfig

        fields = {str(key): value for key, value in recorded.items() if key != "_target_"}
        return FillConfig(**fields)


def _prediction_column_names(module: BaseModel, species: str | None, width: int) -> list[str]:
    """Name prediction columns after the model's tracks when the count matches."""
    names = getattr(module, "target_names", None)
    if isinstance(names, Mapping):
        names = names.get(species) if species is not None else None
    if isinstance(names, Sequence) and not isinstance(names, str) and len(names) == width:
        return [str(name) for name in names]
    return [f"track{index}" for index in range(width)]


def _sequence_data(
    sequences: Sequence[str],
    metadata: pd.DataFrame,
    model: Model | BaseModel,
    *,
    fill: Any = None,
    fill_template: Any = None,
    content_ranges: Sequence[Sequence[int]] | None = None,
) -> SequenceData:
    from regrex.data.inputs.sequence_data import SequenceData
    from regrex.generating.evaluation import place_designs_in_window

    module = _as_module(model)
    # A design shorter than the window goes back where the run put it, under the
    # run's own fill, before the container is built. Letting from_model centre-pad
    # instead would move it, and every score would then describe another input.
    placed, content_mask = place_designs_in_window(
        module, sequences, fill=fill, fill_template=fill_template, content_ranges=content_ranges
    )
    _check_designs_fit(placed, module)
    # Built from the encoding, not from text: the container then keeps the fill as
    # the fill — padding stays padding and N stays N — so its content mask still
    # says which positions the run designed.
    return SequenceData.from_integer_encoded_with_model(
        placed,
        model=module,
        metadata_df=metadata.reset_index(drop=True),
        content_mask=content_mask,
    )


def _check_designs_fit(placed: torch.Tensor, module: BaseModel) -> None:
    """Refuse to build a container the designs do not actually fill.

    ``SequenceData.from_model`` centre-pads or crops to the model's input length.
    Reached with designs that are still short — a run that recorded no fill to
    place them under — it would quietly return padded sequences that are no longer
    what the run produced, and every downstream score would describe something else.

    Raises:
        ValueError: The designs do not span the model's window.
    """
    lengths = {int(placed.shape[-1])} if placed.numel() else set()
    expected = getattr(module, "input_length", None)
    if not lengths or expected is None or lengths == {int(expected)}:
        return
    message = (
        f"This model takes {int(expected)} bp but the designs are {sorted(lengths)} bp and the run "
        "recorded no fill to place them under, so a container would centre-pad them somewhere the "
        "run never put them. Pass the oracle these were designed against; if it is, re-run the "
        "design with a stated fill so the placement is recorded."
    )
    logger.error(message)
    raise ValueError(message)


def _selected_rows(candidates: pd.DataFrame, candidate_ids: Iterable[str], owner: str) -> pd.DataFrame:
    """Return the rows *candidate_ids* names, in the order named."""
    wanted = [str(value) for value in candidate_ids]
    by_id = candidates.set_index(_CANDIDATE_ID_COLUMN, drop=False)
    missing = [value for value in wanted if value not in by_id.index]
    if missing:
        message = f"{owner} holds no candidate {missing}. Ids come from the candidate_id column."
        logger.error(message)
        raise KeyError(message)
    duplicated = set(by_id.index[by_id.index.duplicated()])
    repeated = sorted(value for value in dict.fromkeys(wanted) if value in duplicated)
    if repeated:
        # Identity is location-independent on purpose, so one configuration run
        # twice gives two directories holding the same ids. Returning both rows
        # for one id would quietly hand back more candidates than were asked for.
        message = (
            f"{owner} holds {repeated} more than once, so the selection is ambiguous. The same "
            "configuration run twice produces the same ids in two directories; select from one "
            "run, or use run_dir to tell the copies apart."
        )
        logger.error(message)
        raise KeyError(message)
    return by_id.loc[wanted].reset_index(drop=True)


@dataclass(frozen=True, slots=True, eq=False)
class GenerationCollection:
    """Every generation run found under one root, read back together.

    This is what replaces globbing for ``sequences.fasta`` and recovering run
    settings from directory names: each run carries its own configuration, so
    :attr:`candidates` can join those settings onto every candidate.

    The collection reads; it does not rank across runs. Two runs' objective
    losses are comparable only if they were scored against the same objective,
    which the collection cannot assume, so sorting and selecting stay the
    researcher's, on the table it hands back.
    """

    __hash__ = None

    runs: tuple[GenerationResult, ...]

    @classmethod
    def open(cls, root: str | Path) -> GenerationCollection:
        """Read every run recorded anywhere under *root*, in a stable order.

        Raises:
            FileNotFoundError: *root* does not exist.
        """
        found = discover_runs(root)
        if not found:
            logger.warning(
                f"No generation records under {root}. Runs written before the record existed have "
                "only sequences.fasta, which parse_design_fasta can still read."
            )
        return cls(runs=tuple(GenerationResult.open(run_dir) for run_dir in found))

    def __len__(self) -> int:
        return len(self.runs)

    def __iter__(self) -> Iterator[GenerationResult]:
        return iter(self.runs)

    def __getitem__(self, key: int | str) -> GenerationResult:
        """Index by position, or look a run up by its ``run_id``."""
        if isinstance(key, int):
            return self.runs[key]
        for run in self.runs:
            if run.run_id == key:
                return run
        message = f"No run {key!r} in this collection. Ids come from summary()['run_id']."
        logger.error(message)
        raise KeyError(message)

    def summary(self) -> pd.DataFrame:
        """One row per run: identity, location, candidate count and flat settings.

        Settings are flattened to ``config.<path>`` columns, so runs that differ
        in one setting differ in one column. A run that recorded a setting the
        others did not leaves them empty rather than inventing a value.
        """
        return pd.DataFrame([{**_run_settings(run), "n_candidates": len(run)} for run in self.runs])

    @property
    def candidates(self) -> pd.DataFrame:
        """Every candidate from every run, with that run's settings joined on.

        Runs that recorded different tracks keep their own ``opt_`` columns, so a
        value is empty where that run has no such track — never zero, which would
        read as a prediction.

        Each run's settings are attached to its own candidates before the runs are
        concatenated, rather than joined on afterwards. ``run_id`` deliberately
        ignores where a run wrote, so one configuration run twice shares an id, and
        a join on it would pair every candidate with both runs' settings.
        """
        if not self.runs:
            return pd.DataFrame()
        frames = []
        for run in self.runs:
            rows = run.candidates.copy()
            for column, value in _run_settings(run).items():
                # Assigned per row: a setting can be a list, which pandas would
                # otherwise try to spread across the rows.
                rows[column] = [value] * len(rows)
            frames.append(rows)
        return pd.concat(frames, ignore_index=True)

    def to_sequence_data(self, *, model: Model | BaseModel, include_originals: bool = False) -> SequenceData:
        """Return every candidate as one container, built to *model*'s geometry.

        ``include_originals`` prepends each run's starting sequence, de-duplicated
        across runs: the same original repeats in every run that designed from it,
        and one container should hold it once. Those rows are marked ``is_original``.
        """
        rows = self.candidates
        if rows.empty:
            message = "This collection holds no candidates, so there is nothing to build a container from."
            logger.error(message)
            raise ValueError(message)
        rows = rows.copy()
        rows["is_original"] = False

        if include_originals:
            seen: dict[str, GenerationResult] = {}
            for run in self.runs:
                original = run.original
                if original is not None and original not in seen:
                    seen[original] = run
            heads = pd.DataFrame(
                [
                    {
                        _RUN_ID_COLUMN: run.run_id,
                        _RUN_DIR_COLUMN: str(run.run_dir),
                        _CANDIDATE_ID_COLUMN: f"{run.run_id}-original",
                        "is_original": True,
                        _SEQUENCE_COLUMN: sequence,
                    }
                    for sequence, run in seen.items()
                ]
            )
            rows = pd.concat([heads, rows], ignore_index=True) if not heads.empty else rows

        return self._container(rows, model)

    def select(self, candidate_ids: Iterable[str], *, model: Model | BaseModel) -> SequenceData:
        """Return the named candidates from anywhere in the collection, in order.

        Raises:
            KeyError: An id no run in this collection holds, naming it.
            ValueError: *model* is not the oracle one of the selected runs designed
                against, or a run recorded no fill to place a short design under.
        """
        rows = _selected_rows(self.candidates, candidate_ids, "this collection")
        return self._container(rows, model)

    def _container(self, rows: pd.DataFrame, model: Model | BaseModel) -> SequenceData:
        """Build one container, placing each row through the run that produced it.

        A collection holds runs that designed at different lengths and under
        different fills, so there is no one placement for all of them. Taking the
        rows as plain strings skipped both the placement and the per-run oracle
        check: a short design was refused although its own run recorded a fill for
        it, and a full-window design was accepted against an oracle predicting
        other tracks, which the single-run API refuses.

        Rows are matched to their execution by ``run_dir``, not by ``run_id``: the id
        is deliberately independent of where the output landed, so two executions of
        one configuration share it. Keyed by id, the second execution replaced the
        first in the lookup and its flanks were used for the first run's candidates.
        """
        from regrex.data.inputs.sequence_data import SequenceData
        from regrex.generating.evaluation import place_designs_in_window

        module = _as_module(model)
        by_dir = {str(run.run_dir): run for run in self.runs}
        placed = [torch.empty(0)] * len(rows)
        masks = [torch.empty(0, dtype=torch.bool)] * len(rows)
        for run_dir, group in rows.groupby(_RUN_DIR_COLUMN, sort=False):
            run = by_dir.get(str(run_dir))
            if run is None:
                message = f"This collection holds no run at {run_dir!r}, so its candidates cannot be placed."
                logger.error(message)
                raise KeyError(message)
            encoded, content_mask = place_designs_in_window(
                module, list(group[_SEQUENCE_COLUMN]), **run._placement(model)
            )
            _check_designs_fit(encoded, module)
            for offset, position in enumerate(rows.index.get_indexer(group.index)):
                placed[position] = encoded[offset]
                masks[position] = content_mask[offset]

        stacked = torch.stack(placed)
        return SequenceData.from_integer_encoded_with_model(
            stacked,
            model=module,
            metadata_df=rows.reset_index(drop=True),
            content_mask=torch.stack(masks),
        )


def _run_settings(run: GenerationResult) -> dict[str, Any]:
    """Identity, location and flattened settings for one run.

    ``run_dir`` is what actually distinguishes two executions of one configuration,
    since ``run_id`` is deliberately independent of where the output landed.
    """
    return {
        _RUN_ID_COLUMN: run.run_id,
        _RUN_DIR_COLUMN: str(run.run_dir),
        "on_target": ",".join(run.on_target),
        **_flatten(run.config, "config"),
    }


def _flatten(config: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    """Flatten nested settings to ``prefix.path`` keys, leaving lists whole."""
    flat: dict[str, Any] = {}
    for key, value in config.items():
        path = f"{prefix}.{key}"
        if isinstance(value, Mapping):
            flat.update(_flatten(value, path))
        else:
            flat[path] = value
    return flat
