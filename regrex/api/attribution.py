"""Public contribution scores: input conversion over ``regrex.interpretation.gradient.attribution``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
import torch

from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    import matplotlib.pyplot as plt

    from regrex.data.inputs.base import BaseSequenceData
    from regrex.models.base import BaseModel

    from .data import Data
    from .model import Model

logger = setup_logger(__name__)

Method = Literal["integrated_gradients", "saliency", "ism"]


@dataclass(frozen=True, eq=False)
class ContributionScores:
    """Contribution scores for each sequence, track, position and base.

    Attributes:
        scores: Hypothetical scores ``(N, C, L, 4)``, one per base at every position, in
            track order. ``"ism"`` scores are prediction changes mean-centred over the four
            bases, so ``scores[..., b] - scores[..., wild type]`` is the effect of mutating
            to ``b``. N and padding positions are zero.
        sequences: The scored integer-encoded sequences ``(N, L)``.
        content_mask: ``(N, L)``, ``True`` at biological content and ``False`` at fill,
            as the model saw it.
        sequence_ids: One identifier per row.
        tracks: The explained track names, in score order.
        method: The attribution method.
        completeness_residual: For integrated gradients, ``(N, C)``: the summed observed
            scores minus ``f(input) - mean f(baseline)``, in model-output units; ``None``
            for other methods.
    """

    scores: npt.NDArray[np.float32]
    sequences: npt.NDArray[np.int64]
    content_mask: npt.NDArray[np.bool_]
    sequence_ids: tuple[str, ...]
    tracks: tuple[str, ...]
    method: str
    completeness_residual: npt.NDArray[np.float32] | None = None

    @property
    def observed(self) -> npt.NDArray[np.float32]:
        """Return each position's observed-base score, ``(N, C, L, 4)``, as a logo shows it."""
        from regrex.interpretation.gradient.attribution import observed_scores

        return observed_scores(torch.from_numpy(self.scores), torch.from_numpy(self.sequences)).numpy()

    def plot(
        self,
        sequence: int | str = 0,
        track: int | str | Sequence[int | str] | None = 0,
        *,
        start: int | None = None,
        end: int | None = None,
        style: Literal["logo", "bar"] = "logo",
        title: str | None = None,
        ax: plt.Axes | Sequence[plt.Axes] | None = None,
        **plot_options: Any,
    ) -> plt.Figure:
        """Plot the observed-base scores of one sequence, for one track or one row per track.

        The x axis shows input positions unless ``origin`` is given. Further keyword arguments
        (``origin``, ``strand``, ``regions``, ``region_labels``, ``mark``, ``tick_step``, ...) are
        passed to :func:`regrex.plotting.plot_contribution_scores`.

        Args:
            sequence: Row position, or a value of ``sequence_ids``.
            track: Position in ``tracks`` or a track name for a single plot. A sequence of them, or
                ``None`` for every track, draws one row per track on a shared x axis and y scale
                with :func:`regrex.plotting.plot_contribution_tracks`, which is how cell types
                are compared.
            start: First input position to draw; defaults to the first content position.
            end: End input position (exclusive); defaults to one past the last content position.
            style: ``"logo"`` or ``"bar"``.
            title: Title; defaults to ``"<sequence id> | <track> | <method>"`` for one track and
                ``"<sequence id> | <method>"`` for several.
            ax: Existing axes to draw on; one axes per track when several tracks are drawn.
            **plot_options: Options of :func:`regrex.plotting.plot_contribution_scores`.
        """
        from matplotlib.axes import Axes

        from regrex.plotting import plot_contribution_scores, plot_contribution_tracks

        row = _position(sequence, self.sequence_ids, "sequence")
        content = np.flatnonzero(self.content_mask[row])
        if start is None:
            start = int(content[0]) if len(content) else 0
        if end is None:
            end = int(content[-1]) + 1 if len(content) else self.sequences.shape[1]
        if isinstance(track, int | str):
            column = _position(track, self.tracks, "track")
            if ax is not None and not isinstance(ax, Axes):
                msg = "ax must be a single axes when one track is plotted"
                logger.error(msg)
                raise TypeError(msg)
            return plot_contribution_scores(
                self.scores[row, column, start:end],
                self.sequences[row, start:end],
                style=style,
                title=title
                if title is not None
                else f"{self.sequence_ids[row]} | {self.tracks[column]} | {self.method}",
                ax=ax,
                start=start,
                **plot_options,
            )
        columns = (
            list(range(len(self.tracks))) if track is None else [_position(t, self.tracks, "track") for t in track]
        )
        if isinstance(ax, Axes):
            msg = f"ax must be one axes per track ({len(columns)}) when several tracks are plotted"
            logger.error(msg)
            raise TypeError(msg)
        fig, _ = plot_contribution_tracks(
            self.scores[row, columns, start:end],
            self.sequences[row, start:end],
            [self.tracks[column] for column in columns],
            style=style,
            title=title if title is not None else f"{self.sequence_ids[row]} | {self.method}",
            axes=ax,
            start=start,
            **plot_options,
        )
        return fig


def contributions(
    model: Model,
    sequences: Data | str | Sequence[str] | npt.ArrayLike,
    *,
    tracks: str | int | Sequence[str | int] | None = None,
    method: Method = "integrated_gradients",
    species: str | None = None,
    batch_size: int | None = None,
    reduce_bins: Literal["sum", "mean"] = "sum",
    bins: tuple[int, int] | None = None,
    baseline_type: Literal["dinucleotide_shuffle", "shuffle", "zeros"] | None = None,
    gap_handling: Literal["segment", "join"] | None = None,
    num_baselines: int | None = None,
    num_steps: int | None = None,
    seed: int | None = None,
    positions: tuple[int, int] | None = None,
) -> ContributionScores:
    """Compute contribution scores of *sequences* for the chosen *tracks* of *model*.

    Example:
        >>> scores = regrex.contributions(model, data.select(sequences=ids), tracks="D1_MSN")
        >>> scores.plot(0)

    Args:
        model: A live Model, such as ``Model.from_checkpoint(...)``; it runs on its module's
            current device and is left in its current training mode.
        sequences: A single-species Data view (every selected row is read), DNA strings
            (centre-padded or cropped to the model's input length) or integer-encoded
            sequences ``(N, input_length)``.
        tracks: Track names or indices to explain separately; required unless the model has
            one track.
        method: ``"integrated_gradients"`` (expected IG over shuffled baselines),
            ``"saliency"`` (input gradients) or ``"ism"`` (in-silico mutagenesis).
        species: Species head of a multi-species model.
        batch_size: Inputs per forward pass: path points for integrated gradients, mutants for
            ISM, sequences for saliency. Defaults to the method's own default.
        reduce_bins: How each track's output bins are reduced to one value to explain.
        bins: ``(start, end)`` window of output bins to reduce, end exclusive; all bins by
            default. Use it to explain one locus of a profile model.
        baseline_type: Integrated gradients only: ``"dinucleotide_shuffle"`` (default),
            ``"shuffle"`` or ``"zeros"``. Baselines keep N and padding fixed.
        gap_handling: Integrated gradients only: how N, padding and fill split a shuffled
            baseline. ``"segment"`` (default) shuffles each contiguous run of scored bases on
            its own; ``"join"`` shuffles the scored bases as one sequence across gaps.
        num_baselines: Integrated gradients only: shuffled baselines to average over.
        num_steps: Integrated gradients only: trapezoid intervals along each path. Check
            ``completeness_residual`` and increase it when the residual is large.
        seed: Integrated gradients only: seed for the baseline shuffles.
        positions: ISM only: ``(start, end)`` window of input positions to mutate.

    Raises:
        ValueError: An option the method does not take, or tracks missing for a multi-track
            model.
        KeyError: An unknown track name.
    """
    from regrex.interpretation.gradient.attribution import attribute

    from .model import Model

    if not isinstance(model, Model):
        msg = f"contributions takes a regrex.Model, got {type(model).__name__}; wrap a module with Model.from_module()."
        logger.error(msg)
        raise TypeError(msg)
    module = model.module
    container, sequence_ids = _sequence_container(sequences, module)
    if len(container) == 0:
        msg = "contributions got no sequences; check the Data selection or the input list."
        logger.error(msg)
        raise ValueError(msg)
    if tracks is None:
        names = module.track_names_for_species(species)
        if len(names) != 1:
            msg = (
                f"Choose tracks to explain: the model has {len(names)} tracks "
                f"(first: {names[:5]}); pass names or indices as tracks=."
            )
            logger.error(msg)
            raise ValueError(msg)
        tracks = 0
    track_indices, track_names = module.resolve_tracks(tracks, species)
    if not track_indices or len(set(track_indices)) != len(track_indices):
        msg = f"tracks must be non-empty and unique, got {tracks}"
        logger.error(msg)
        raise ValueError(msg)
    options = {
        name: value
        for name, value in (
            ("batch_size", batch_size),
            ("bins", bins),
            ("baseline_type", baseline_type),
            ("gap_handling", gap_handling),
            ("num_baselines", num_baselines),
            ("num_steps", num_steps),
            ("seed", seed),
            ("positions", positions),
        )
        if value is not None
    }
    scores, residual = attribute(
        module, container, track_indices, method, species=species, reduce_bins=reduce_bins, **options
    )
    return ContributionScores(
        scores=scores.numpy(),
        sequences=container.integer_encoded.cpu().numpy(),
        content_mask=container.content_mask.cpu().numpy(),
        sequence_ids=sequence_ids,
        tracks=tuple(track_names),
        method=method,
        completeness_residual=None if residual is None else residual.numpy(),
    )


def _sequence_container(sequences: object, module: BaseModel) -> tuple[BaseSequenceData, tuple[str, ...]]:
    """Return a sequence container for *sequences* on *module*'s geometry and device, with row IDs.

    An existing container (SequenceData, GenomicData, VariantData) is used as is, keeping its
    geometry and metadata; the core methods check that it fits the model.
    """
    from regrex.data.inputs.base import BaseSequenceData
    from regrex.data.inputs.sequence_data import SequenceData

    from .data import Data

    if isinstance(sequences, BaseSequenceData):
        names = sequences.names
        if names is not None and len(set(names)) == len(names):
            return sequences, tuple(names)
        return sequences, tuple(f"seq_{i}" for i in range(len(sequences)))
    if isinstance(sequences, Data):
        integer_encoded, mask, ids = sequences.sequence_inputs()
        container = SequenceData.from_integer_encoded_with_model(
            torch.from_numpy(integer_encoded), module, content_mask=torch.from_numpy(mask)
        )
        return container, ids
    if isinstance(sequences, str) or (
        isinstance(sequences, Sequence) and len(sequences) > 0 and all(isinstance(s, str) for s in sequences)
    ):
        container = SequenceData.from_model([sequences] if isinstance(sequences, str) else list(sequences), module)
    else:
        array = np.asarray(sequences)
        if not np.issubdtype(array.dtype, np.integer):
            msg = (
                "sequences must be Data, a sequence container, DNA strings or integer-encoded (N, L); "
                f"got dtype {array.dtype}."
            )
            logger.error(msg)
            raise TypeError(msg)
        container = SequenceData.from_integer_encoded_with_model(torch.from_numpy(np.atleast_2d(array)), module)
    return container, tuple(f"seq_{i}" for i in range(len(container)))


def _position(key: int | str, labels: tuple[str, ...], axis: str) -> int:
    """Return the position of *key*: an integer position or one of *labels*."""
    if isinstance(key, str):
        if key not in labels:
            msg = f"Unknown {axis} {key!r}; available: {list(labels[:5])}"
            logger.error(msg)
            raise KeyError(msg)
        return labels.index(key)
    if not -len(labels) <= key < len(labels):
        msg = f"{axis} position {key} is out of range for {len(labels)} {axis}s"
        logger.error(msg)
        raise IndexError(msg)
    return key % len(labels)
