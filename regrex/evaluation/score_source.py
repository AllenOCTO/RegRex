"""Score sources: a uniform interface over the things that score enhancers.

A :class:`ScoreSource` produces a ``(N, C)`` score matrix for a
validated-enhancer entry. Two concrete sources exist:

- :class:`SequenceScoreSource` wraps a trained :class:`~regrex.models.base.BaseModel`
  and scores by running the sequence forward path (FASTA or an explicit
  sequence column).
- :class:`BigWigScoreSource` wraps a :class:`~regrex.data.preparation.bigwig_signal.BigWigSignalReader`
  and scores by reading measured signal at each enhancer's genomic coordinate.

This is the abstraction that lets a trained model and a measured-signal oracle
be compared head-to-head without the evaluator special-casing either one.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import pandas as pd
import torch

from regrex.data.preparation.bigwig_signal import BigWigSignalReader, load_bigwig_reader
from regrex.models.base import BaseModel
from regrex.models.model_zoo import load_model
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.evaluation.manifest import ValidatedEnhancerEntry

logger = setup_logger(__name__)
_BIGWIG_PREFIX = "bigwig:"


@runtime_checkable
class ScoreSource(Protocol):
    """Produces a ``(N, C)`` score matrix for a validated-enhancer entry."""

    @property
    def needs_sequence_input(self) -> bool:
        """True when scoring consumes DNA sequence (so FASTA/sequence_column is required)."""
        ...

    def track_names(self, species: str | None) -> list[str]:
        """The track vocabulary this source scores onto (what ``target_to_track`` maps to)."""
        ...

    def score(
        self,
        table: pd.DataFrame,
        entry: ValidatedEnhancerEntry,
        skipped: list[dict[str, object]],
    ) -> tuple[torch.Tensor, pd.DataFrame]:
        """Return ``(scores, filtered_table)``; record dropped rows into ``skipped``."""
        ...

    def close(self) -> None:
        """Release any held resources (e.g. bigWig handles)."""
        ...


class SequenceScoreSource:
    """Score enhancers with a trained model's sequence forward path."""

    def __init__(self, model: BaseModel):
        self._model = model

    @property
    def model(self) -> BaseModel:
        return self._model

    @property
    def needs_sequence_input(self) -> bool:
        return True

    def track_names(self, species: str | None) -> list[str]:
        # Local import avoids a module-level cycle (manifest imports this module).
        from regrex.evaluation.manifest import resolve_track_names

        return resolve_track_names(self._model, species)

    def score(
        self,
        table: pd.DataFrame,
        entry: ValidatedEnhancerEntry,
        skipped: list[dict[str, object]],
    ) -> tuple[torch.Tensor, pd.DataFrame]:
        # Local import avoids a module-level cycle with validated_enhancers.
        from regrex.evaluation.validated_enhancers import _score_from_fasta, _score_from_sequence_column

        if entry.sequence_column is not None:
            return _score_from_sequence_column(table=table, entry=entry, model=self._model, skipped=skipped)
        return _score_from_fasta(table=table, entry=entry, model=self._model, skipped=skipped)

    def close(self) -> None:
        return None


class BigWigScoreSource:
    """Score enhancers from measured per-cell-type bigWig signal (oracle baseline)."""

    def __init__(self, reader: BigWigSignalReader):
        self._reader = reader

    @property
    def reader(self) -> BigWigSignalReader:
        return self._reader

    @property
    def needs_sequence_input(self) -> bool:
        return False

    def track_names(self, species: str | None) -> list[str]:  # noqa: ARG002 - measured signal is species-agnostic
        return self._reader.track_names

    def score(
        self,
        table: pd.DataFrame,
        entry: ValidatedEnhancerEntry,
        skipped: list[dict[str, object]],
    ) -> tuple[torch.Tensor, pd.DataFrame]:
        from regrex.evaluation.validated_enhancers import _score_from_bigwig

        return _score_from_bigwig(table=table, entry=entry, reader=self._reader, skipped=skipped)

    def close(self) -> None:
        self._reader.close()


def as_score_source(obj: ScoreSource | BaseModel) -> ScoreSource:
    """Return ``obj`` unchanged if it is a score source, else wrap a model in one.

    Lets the public validated-enhancer entry points accept either a
    :class:`ScoreSource` or a plain :class:`~regrex.models.base.BaseModel`.
    """
    if isinstance(obj, BaseModel):
        return SequenceScoreSource(obj)
    if isinstance(obj, ScoreSource):
        return obj
    msg = f"Expected a ScoreSource or BaseModel, got {type(obj).__name__}."
    logger.error(msg)
    raise TypeError(msg)


def build_score_source(
    model_ref: str,
    *,
    device: str | None = None,
    registry_path: Path | None = None,
    **zoo_kwargs: object,
) -> ScoreSource:
    """Resolve a manifest ``model`` reference to the score source it names.

    A ``bigwig:`` prefix yields a :class:`BigWigScoreSource`; anything else is
    loaded through the model zoo (:func:`~regrex.models.model_zoo.load_model`)
    and wrapped in a :class:`SequenceScoreSource`.
    """
    if model_ref.startswith(_BIGWIG_PREFIX):
        manifest_path = model_ref.removeprefix(_BIGWIG_PREFIX)
        if not manifest_path:
            msg = "A bigWig score source must specify a track manifest after 'bigwig:'."
            logger.error(msg)
            raise ValueError(msg)
        return BigWigScoreSource(load_bigwig_reader(manifest_path))
    model = load_model(model_ref, device=device, registry_path=registry_path, **zoo_kwargs)  # type: ignore[arg-type]
    return SequenceScoreSource(model)
