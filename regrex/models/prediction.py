"""Shared plain-prediction core for sequence-to-function models.

This module holds the pure compute path used by every consumer that wants raw
model predictions for a set of sequences: no Hydra config, no filesystem
writes, no experiment tracking, no plotting. Runners (``regrex/inference.py``
and :mod:`regrex.inference_tasks`), notebooks, and future facade layers
(``RegRexModel`` / ``InferenceExperiment``) are expected to call
:func:`predict_sequences` rather than hand-rolling batching, device transfer,
``.cpu().numpy()`` conversion, bin squeezing, or DataFrame construction.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd
import torch

from regrex.data.base import BaseSequenceData
from regrex.data.sequence_data import SequenceData
from regrex.interpretation.utils import eval_mode
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

SEQUENCE_INDEX_COLUMN = "sequence_index"
SEQUENCE_ID_COLUMN = "sequence_id"
BIN_INDEX_COLUMN = "bin_index"
TARGET_COLUMN = "target"
PREDICTION_COLUMN = "prediction"


@dataclass(frozen=True)
class PredictionResult:
    """Typed result of a plain prediction run.

    Attributes:
        predictions: Raw predictions of shape ``(N, output_bins, C)`` on CPU.
        target_names: Ordered track names for the ``C`` axis of ``predictions``.
        species: Species/head identity used for the run, or ``None`` for
            single-head models.
        bin_size: Model bin size in base pairs, used to derive bin coordinates.
        sequence_ids: Optional per-sequence identifiers, length ``N``.
        metadata_df: Optional per-sequence metadata (``N`` rows) carried through
            from the input container.
        model_name: Class name of the model that produced the predictions.
        provenance: Free-form, small provenance mapping for the future facade
            layer (e.g. batch size, device).
        output_offset: Start of the centered binned output window in input-relative
            base pairs. Zero for full-window outputs and scalar models.
    """

    predictions: torch.Tensor
    target_names: list[str]
    species: str | None = None
    bin_size: int = 1
    sequence_ids: list[str] | None = None
    metadata_df: pd.DataFrame | None = None
    model_name: str | None = None
    provenance: dict[str, str | int] = field(default_factory=dict)
    output_offset: int = 0

    def __post_init__(self) -> None:
        if self.predictions.ndim != 3:
            msg = (
                f"predictions must have shape (N, output_bins, C), got shape {tuple(self.predictions.shape)} "
                f"with {self.predictions.ndim} dimensions."
            )
            logger.error(msg)
            raise ValueError(msg)
        if len(self.target_names) != self.predictions.shape[2]:
            msg = (
                f"target_names has {len(self.target_names)} entries but predictions carry "
                f"{self.predictions.shape[2]} tracks."
            )
            logger.error(msg)
            raise ValueError(msg)
        if self.sequence_ids is not None and len(self.sequence_ids) != self.predictions.shape[0]:
            msg = (
                f"sequence_ids has {len(self.sequence_ids)} entries but predictions carry "
                f"{self.predictions.shape[0]} sequences."
            )
            logger.error(msg)
            raise ValueError(msg)

    @property
    def n_sequences(self) -> int:
        """Number of predicted sequences (``N``)."""
        return int(self.predictions.shape[0])

    @property
    def output_bins(self) -> int:
        """Number of output bins per sequence."""
        return int(self.predictions.shape[1])

    @property
    def num_tracks(self) -> int:
        """Number of output tracks (``C``)."""
        return int(self.predictions.shape[2])

    @property
    def is_scalar(self) -> bool:
        """Whether the model produced a single bin per sequence."""
        return self.output_bins == 1

    def numpy(self):  # noqa: ANN201 - numpy array typing adds no clarity here
        """Return the raw ``(N, output_bins, C)`` predictions as a numpy array."""
        return self.predictions.detach().cpu().numpy()

    def to_scalar_frame(self) -> pd.DataFrame:
        """Wide, one-row-per-sequence table with one column per track.

        Only defined for scalar models (``output_bins == 1``); the bin axis is
        squeezed exactly once, here, so callers never do it themselves.

        Returns:
            DataFrame with ``sequence_index``, optional ``sequence_id`` and
            metadata columns, and one float column per target name.

        Raises:
            ValueError: If the model produced more than one output bin.
        """
        if not self.is_scalar:
            msg = (
                f"to_scalar_frame() requires a scalar model (output_bins == 1) but this result has "
                f"{self.output_bins} bins. Use to_long_frame() for binned outputs, or reduce bins explicitly."
            )
            logger.error(msg)
            raise ValueError(msg)

        frame = self._identifier_frame()
        values = self.predictions[:, 0, :].detach().cpu().numpy()
        for track_idx, name in enumerate(self.target_names):
            frame[name] = values[:, track_idx]
        return frame

    def to_long_frame(self) -> pd.DataFrame:
        """Tidy long table with one row per (sequence, bin, target).

        Bin coordinates are relative to the model input window:
        ``bin_start = output_offset + bin_index * bin_size`` and
        ``bin_end = bin_start + bin_size``.

        Returns:
            DataFrame with ``sequence_index``, optional ``sequence_id`` and
            metadata columns, plus ``bin_index``, ``bin_start``, ``bin_end``,
            ``target`` and ``prediction``.
        """
        identifiers = self._identifier_frame()
        values = self.predictions.detach().cpu().numpy().reshape(-1)

        n_bins = self.output_bins
        n_tracks = self.num_tracks
        repeats = n_bins * n_tracks

        long_frame = identifiers.loc[identifiers.index.repeat(repeats)].reset_index(drop=True)
        bin_index = [b for _ in range(self.n_sequences) for b in range(n_bins) for _ in range(n_tracks)]
        targets = [name for _ in range(self.n_sequences) for _ in range(n_bins) for name in self.target_names]

        long_frame[BIN_INDEX_COLUMN] = bin_index
        long_frame["bin_start"] = [self.output_offset + bin_idx * self.bin_size for bin_idx in bin_index]
        long_frame["bin_end"] = [self.output_offset + (bin_idx + 1) * self.bin_size for bin_idx in bin_index]
        long_frame[TARGET_COLUMN] = targets
        long_frame[PREDICTION_COLUMN] = values
        return long_frame

    def to_frame(self) -> pd.DataFrame:
        """Tidy table view chosen by output geometry.

        Scalar models (``output_bins == 1``) get the wide per-sequence table
        from :meth:`to_scalar_frame`; binned models get the explicit long table
        from :meth:`to_long_frame`. Axes are never silently flattened.

        Returns:
            The wide or long DataFrame, depending on ``output_bins``.
        """
        return self.to_scalar_frame() if self.is_scalar else self.to_long_frame()

    def _identifier_frame(self) -> pd.DataFrame:
        """Per-sequence identifier/metadata columns, one row per sequence."""
        frame = pd.DataFrame({SEQUENCE_INDEX_COLUMN: range(self.n_sequences)})
        if self.sequence_ids is not None:
            frame[SEQUENCE_ID_COLUMN] = list(self.sequence_ids)
        if self.metadata_df is not None and len(self.metadata_df) == self.n_sequences:
            extra = self.metadata_df.reset_index(drop=True)
            extra = extra.loc[:, [c for c in extra.columns if c not in frame.columns]]
            frame = pd.concat([frame, extra], axis=1)
        return frame


def resolve_species(model: BaseModel, species: str | None) -> str | None:
    """Resolve the species head to use for *model*.

    Args:
        model: Model whose ``target_names`` determines whether heads are
            species-keyed.
        species: Requested species, or ``None``.

    Returns:
        The species key to forward to the model, or ``None`` for single-head
        models.

    Raises:
        ValueError: If the model is multi-species and ``species`` is missing or
            unknown.
    """
    target_names = model.target_names
    if not isinstance(target_names, dict):
        if species is not None:
            logger.debug("Model %s is single-species; ignoring species=%r.", type(model).__name__, species)
        return None

    available = sorted(target_names)
    if species is None:
        msg = (
            f"{type(model).__name__} has multiple species heads {available} but no species was given. "
            f"Pass species={available[0]!r} (or another available species) explicitly."
        )
        logger.error(msg)
        raise ValueError(msg)
    if species not in target_names:
        msg = f"Species {species!r} is not available for {type(model).__name__}. Available species: {available}."
        logger.error(msg)
        raise ValueError(msg)
    return species


def resolve_target_names(model: BaseModel, species: str | None) -> list[str]:
    """Ordered track names for the head selected by *species*.

    Args:
        model: Model providing ``target_names``.
        species: Species key for multi-species models, ``None`` otherwise.

    Returns:
        List of track names matching the ``C`` axis of the model output.
    """
    target_names = model.target_names
    if isinstance(target_names, dict):
        resolved = resolve_species(model, species)
        assert resolved is not None
        return list(target_names[resolved])
    return list(target_names)


def as_sequence_data(
    sequences: BaseSequenceData | torch.Tensor | str | Sequence[str],
    model: BaseModel,
) -> BaseSequenceData:
    """Coerce a canonical sequence input into a :class:`BaseSequenceData`.

    Args:
        sequences: Existing sequence container, integer-encoded tensor ``(N, L)``,
            a single DNA string, or a sequence of DNA strings.
        model: Model the container will be bound to (geometry and device).

    Returns:
        A container bound to *model*.

    Raises:
        ValueError: If a tensor input does not match ``model.input_length`` or is
            not 2-D.
        TypeError: If the input type is not supported.
    """
    if isinstance(sequences, BaseSequenceData):
        return sequences
    if isinstance(sequences, torch.Tensor):
        if sequences.ndim != 2:
            msg = (
                f"Integer-encoded sequence tensors must have shape (N, L); got shape {tuple(sequences.shape)}. "
                "One-hot inputs are not accepted here — pass integer encodings or a SequenceData container."
            )
            logger.error(msg)
            raise ValueError(msg)
        if sequences.shape[1] != model.input_length:
            msg = (
                f"Sequence length {sequences.shape[1]} does not match {type(model).__name__}.input_length="
                f"{model.input_length}. Pad/crop the sequences (e.g. via SequenceData.from_model) before predicting."
            )
            logger.error(msg)
            raise ValueError(msg)
        return SequenceData.from_integer_encoded_with_model(sequences.long(), model=model)
    if isinstance(sequences, str):
        return SequenceData.from_model([sequences], model=model)
    if isinstance(sequences, Sequence) and all(isinstance(item, str) for item in sequences):
        return SequenceData.from_model(list(sequences), model=model)

    msg = (
        f"Unsupported sequence input type {type(sequences).__name__}. Pass a BaseSequenceData, an integer-encoded "
        "tensor of shape (N, L), or a sequence of DNA strings."
    )
    logger.error(msg)
    raise TypeError(msg)


def predict_sequences(
    model: BaseModel,
    sequences: BaseSequenceData | torch.Tensor | str | Sequence[str],
    *,
    batch_size: int = 8,
    species: str | None = None,
    device: str | torch.device | None = None,
    show_progress: bool = False,
) -> PredictionResult:
    """Run plain predictions for a loaded model over a set of sequences.

    Batching, device transfer, ``eval`` mode, gradient suppression, and result
    assembly are handled here so callers never repeat them. Predictions keep the
    canonical ``(N, output_bins, C)`` shape for every model, including scalar
    models where ``output_bins == 1``.

    Args:
        model: Loaded model implementing :class:`~regrex.models.base.BaseModel`.
        sequences: Sequence container, integer-encoded tensor ``(N, L)``, a single
            DNA string, or a sequence of DNA strings.
        batch_size: Number of sequences per forward pass; the final batch may be
            shorter.
        species: Species head for multi-species models. Required (and validated)
            when the model exposes species-keyed ``target_names``.
        device: Optional device to move the model to before predicting. When
            ``None`` the model stays where it is. Existing containers are rebound
            to the requested device without modifying the original container.
        show_progress: Whether to display a progress bar while batching.

    Returns:
        A :class:`PredictionResult` with raw predictions, ordered track names for
        the selected head, identifiers/metadata, and tidy table views.

    Raises:
        ValueError: If ``batch_size`` is not positive, the species is ambiguous or
            unknown, the input geometry disagrees with the model, or the model
            output does not match its declared ``(output_bins, C)`` geometry.
    """
    if batch_size < 1:
        msg = f"batch_size must be >= 1, got {batch_size}."
        logger.error(msg)
        raise ValueError(msg)

    resolved_species = resolve_species(model, species)
    target_names = resolve_target_names(model, resolved_species)

    if device is not None:
        model.to(torch.device(device))
        if isinstance(sequences, BaseSequenceData):
            parameter = next(model.parameters(), None)
            model_device = parameter.device if parameter is not None else torch.device(device)
            sequences = sequences.with_model_device(model_device)

    seq_data = as_sequence_data(sequences, model)
    seq_data.assert_compatible_with(model)
    if seq_data.input_length != model.input_length:
        msg = (
            f"Sequence container input_length={seq_data.input_length} does not match "
            f"{type(model).__name__}.input_length={model.input_length}."
        )
        logger.error(msg)
        raise ValueError(msg)

    n_sequences = len(seq_data)
    logger.info(
        "Predicting %d sequences with %s (batch_size=%d, species=%s)",
        n_sequences,
        type(model).__name__,
        batch_size,
        resolved_species,
    )

    outputs: list[torch.Tensor] = []
    desc = "Predicting" if show_progress else None
    with eval_mode(model), torch.no_grad():
        for start, end, batch in seq_data.iter_onehot_batches(batch_size, desc=desc):
            out = model.forward_onehot(batch, species=resolved_species)
            _validate_output(out, expected_batch=end - start, model=model, n_targets=len(target_names))
            outputs.append(out.detach().to("cpu"))

    if outputs:
        predictions = torch.cat(outputs, dim=0)
    else:
        predictions = torch.empty(0, model.output_bins, len(target_names))

    metadata = seq_data.metadata_df
    sequence_ids = (
        metadata[SEQUENCE_ID_COLUMN].astype(str).tolist()
        if metadata is not None and SEQUENCE_ID_COLUMN in metadata.columns
        else seq_data.names
    )

    return PredictionResult(
        predictions=predictions,
        target_names=target_names,
        species=resolved_species,
        bin_size=model.bin_size,
        sequence_ids=sequence_ids,
        metadata_df=metadata,
        model_name=type(model).__name__,
        provenance={
            "batch_size": batch_size,
            "device": str(next(model.parameters()).device) if any(True for _ in model.parameters()) else "cpu",
        },
        output_offset=(model.input_length - model.output_length_bp) // 2 if model.output_bins > 1 else 0,
    )


def _validate_output(out: torch.Tensor, *, expected_batch: int, model: BaseModel, n_targets: int) -> None:
    """Assert a batch output matches the canonical ``(B, output_bins, C)`` contract."""
    if out.ndim != 3:
        msg = (
            f"{type(model).__name__}.forward_onehot returned a {out.ndim}-D tensor "
            f"{tuple(out.shape)}; expected (B, output_bins, C)."
        )
        logger.error(msg)
        raise ValueError(msg)
    expected = (expected_batch, model.output_bins, n_targets)
    if tuple(out.shape) != expected:
        msg = (
            f"{type(model).__name__}.forward_onehot returned shape {tuple(out.shape)} but "
            f"{expected} was expected from output_bins/target_names. Fix the model configuration."
        )
        logger.error(msg)
        raise ValueError(msg)
