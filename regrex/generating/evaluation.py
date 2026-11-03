"""Score finished candidates and put them in an order, apart from producing them.

Producing a sequence and judging it are different jobs. The generation objective
cannot leave the generator — it *is* the loss Ledidi optimizes — but everything
that happens to candidates once optimization has stopped belongs here:

* :func:`score_candidates` measures each finished candidate. Only the generator
  holds the prepared objective and the predictions at that moment, so it is the
  generator that calls this; the numbers are evidence of the run and go into its
  record either way.
* :func:`rank_candidates` turns those numbers into an order. That is a decision,
  not a measurement, and it is separable: the same scores support a different
  order whenever the comparison changes.
* :func:`reorder` applies one permutation to everything that is per-candidate,
  in one place. Scattering ``index_select`` calls through the generator is what
  previously lost the draw each candidate came from.
* :func:`predict_designs` runs an oracle over finished designs the way generation
  ran it, so a re-prediction is comparable with what the run recorded.

Ordering *across* runs is deliberately absent. Two runs' objective losses are
comparable only if they were scored against the same objective, which nothing
here can check, so a collection hands back a table and the researcher decides.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

import torch

from regrex.generating.edit_policy import HardEditBudget
from regrex.generating.loss_composition import NormalizedLossComposition
from regrex.utils.fill_strategies import fill_design_to_length
from regrex.utils.global_state import preserved_module_state
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import PADDING_INDEX, one_hot_to_indices, seq_to_indices, seq_to_one_hot_torch

logger = setup_logger(__name__)

#: How the returned candidates are ordered. ``"rank"`` means a generation objective
#: scored every candidate and they are sorted best first. ``"sample"`` means nothing
#: scored them, so they keep the order they were produced in — draws from the fitted
#: distribution under ``n_samples``, or one optimized result per ``n_repeats`` restart.
#: Candidate 1 is then simply the first, not the best.
CANDIDATE_ORDER_RANK = "rank"
CANDIDATE_ORDER_SAMPLE = "sample"


class ScorableObjective(Protocol):
    """What :func:`score_candidates` needs of a prepared generation objective.

    Stated as a protocol rather than the concrete class so the split is real: this
    module depends on two calls, not on how the generator prepares them.
    """

    def per_sequence_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor: ...

    def component_per_sequence_losses(
        self, predictions: torch.Tensor, targets: torch.Tensor
    ) -> dict[str, torch.Tensor]: ...


@dataclass(frozen=True)
class CandidateScores:
    """What a run measured about each finished candidate.

    ``objective_losses`` is the generation objective's loss per candidate and
    ``component_losses`` its named parts, so a candidate's score can be read
    back as the sum of what drove it. ``contributions`` is present only when a
    :class:`~regrex.generating.loss_composition.NormalizedLossComposition`
    blended the objective with edit cost, and holds that blend's terms.

    ``ranking_loss`` is the single number an ordering would sort by: the
    objective loss alone, or the composed total when edits are priced in. It is
    stated rather than re-derived so that what was ranked is never in doubt.

    Every tensor has one entry per candidate, in the same order.
    """

    objective_losses: torch.Tensor
    component_losses: Mapping[str, torch.Tensor]
    ranking_loss: torch.Tensor
    contributions: Mapping[str, torch.Tensor] | None = None

    def __len__(self) -> int:
        return int(self.objective_losses.shape[0])


def score_candidates(
    objective_loss: ScorableObjective,
    predictions: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_balance: NormalizedLossComposition | None = None,
    edit_fractions: torch.Tensor | None = None,
) -> CandidateScores:
    """Measure each finished candidate under the objective that produced it.

    Args:
        objective_loss: The prepared generation objective, which answers
            ``per_sequence_loss`` and ``component_per_sequence_losses``.
        predictions: Oracle predictions for the candidates, ``(N, ...)``.
        targets: Ledidi's targets, passed through unchanged; a threshold-free
            objective ignores them.
        loss_balance: Blends the objective with edit cost when given, which then
            decides ``ranking_loss``.
        edit_fractions: Fraction of the design each candidate changed, required
            by *loss_balance* and ignored without it.

    Raises:
        ValueError: *loss_balance* is given without *edit_fractions*.
    """
    objective_losses = objective_loss.per_sequence_loss(predictions, targets)
    component_losses = objective_loss.component_per_sequence_losses(predictions, targets)

    if loss_balance is None:
        return CandidateScores(
            objective_losses=objective_losses,
            component_losses=component_losses,
            ranking_loss=objective_losses,
        )

    if edit_fractions is None:
        message = (
            "loss_balance prices edits into the ranking, so edit_fractions must say what fraction of "
            "the design each candidate changed."
        )
        logger.error(message)
        raise ValueError(message)

    composed = loss_balance.compose(objective_losses, edit_fractions)
    contributions = {
        "edit_fraction": edit_fractions,
        "normalized_output_loss": composed.normalized_output_loss,
        "normalized_input_loss": composed.normalized_input_loss,
        "weighted_output_contribution": composed.weighted_output_contribution,
        "weighted_input_contribution": composed.weighted_input_contribution,
        "total_loss": composed.total_loss,
    }
    return CandidateScores(
        objective_losses=objective_losses,
        component_losses=component_losses,
        ranking_loss=composed.total_loss,
        contributions=contributions,
    )


def rank_candidates(scores: CandidateScores) -> torch.Tensor:
    """Return the permutation that puts the candidates best first.

    The sort is stable, so candidates that score identically keep the order they
    were produced in rather than being shuffled by an arbitrary tie-break.

    The permutation is the return value, not a side effect: it says which draw
    each ranked position came from, and that mapping is the only order that does
    not change when the scoring does.
    """
    return torch.argsort(scores.ranking_loss, stable=True)


def reorder(
    order: torch.Tensor,
    *,
    sequences: torch.Tensor,
    predictions: torch.Tensor,
    scores: CandidateScores,
    budget: HardEditBudget | None = None,
) -> tuple[torch.Tensor, torch.Tensor, CandidateScores, HardEditBudget | None]:
    """Apply one permutation to everything that is per-candidate.

    Every per-candidate array has to move together or a row stops describing its
    own candidate, so they are reordered here rather than wherever each happens
    to be built.

    Returns:
        The reordered sequences, predictions, scores and edit budget.

    Raises:
        ValueError: *order* does not have one entry per candidate.
    """
    expected = int(sequences.shape[0])
    if int(order.shape[0]) != expected:
        message = f"order has {int(order.shape[0])} entries for {expected} candidates."
        logger.error(message)
        raise ValueError(message)

    reordered_scores = CandidateScores(
        objective_losses=_take(scores.objective_losses, order),
        component_losses={name: _take(value, order) for name, value in scores.component_losses.items()},
        ranking_loss=_take(scores.ranking_loss, order),
        contributions=(
            None
            if scores.contributions is None
            else {name: _take(value, order) for name, value in scores.contributions.items()}
        ),
    )
    return (
        _take(sequences, order),
        _take(predictions, order),
        reordered_scores,
        None if budget is None else _reorder_budget(budget, order),
    )


def _reorder_budget(budget: HardEditBudget, order: torch.Tensor) -> HardEditBudget:
    """Keep the budget's per-candidate facts aligned with the candidates.

    ``fraction`` and ``allowance`` describe the run, not a candidate, so they are
    carried over unchanged.
    """
    return replace(
        budget,
        candidate_counts=_take(budget.candidate_counts, order),
        feasible=_take(budget.feasible, order),
        retained_indices=_take(budget.retained_indices, order),
    )


def _fail(message: str) -> None:
    logger.error(message)
    raise ValueError(message)


def _take(values: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Select along the candidate axis, moving the index to the tensor's device."""
    return values.index_select(0, order.to(values.device))


def predict_designs(
    module: Any,
    sequences: Sequence[str],
    *,
    reduce: str = "mean",
    padding_mode: str = "random",
    species: str | None = None,
    fill: Any = None,
    fill_template: Any = None,
    batch_size: int = 32,
    target_names: Sequence[str] | None = None,
    target_tracks: Sequence[int] | None = None,
    content_ranges: Sequence[Sequence[int]] | None = None,
) -> torch.Tensor:
    """Run an oracle over finished designs the way generation ran it.

    The oracle predicts in eval mode, under no-grad, and is handed back in the mode
    it arrived in. Both halves matter: inference semantics are what makes two
    predictions of one design agree, and the module is the caller's.

    Designs are encoded at their own length and handed to
    ``BaseModel.predict_on_design``, which is the call generation makes: it fills
    the flanks out to the oracle's window itself, under the run's fill strategy.

    Padding the designs out first — as building a container does — produces a
    different input, so the predictions drift from the ones the run recorded for
    the very same sequences. They have to go in at design length.

    *fill_template* is the ``(1, input_length, 4)`` window a run recorded, which
    makes this a replay: the designs are placed back into the very context the
    oracle saw, and any fill reproduces the run's numbers exactly. Without it,
    how closely this reproduces a run depends on the fill — a deterministic
    strategy (``n``, ``pad_token``) gives the numbers back exactly, while a
    stochastic one draws new flanks even when seeded, since the run drew its own
    once and did not record them, making the result a re-measurement under the
    same strategy rather than a replay.

    Raises:
        ValueError: *sequences* is empty or the designs are not all one length.
    """
    if not sequences:
        _fail("No designs to predict.")
    lengths = {len(sequence) for sequence in sequences}
    if len(lengths) != 1:
        _fail(f"Designs must all be one length to predict together, got {sorted(lengths)}.")

    from regrex.generating._settings import oracle_track_names

    tracks = oracle_track_names(module, species)
    selected = (
        list(target_tracks)
        if target_tracks is not None
        else ([tracks.index(name) for name in target_names] if target_names else None)
    )
    device = next(module.parameters()).device
    one_hot = torch.stack([seq_to_one_hot_torch(sequence, channels_first=True) for sequence in sequences]).to(device)
    template = None if fill_template is None else torch.as_tensor(fill_template).to(device)
    source_mask = _source_mask(_encode_designs(sequences), content_ranges).to(device)

    chunks: list[torch.Tensor] = []
    # Eval mode as well as no-grad: no-grad only stops the graph, it does not stop
    # dropout dropping units or BatchNorm folding these designs into its running
    # statistics. Left in training mode, two predictions of one design disagree and
    # neither matches what the run recorded. The mode is restored afterwards —
    # including on failure — because the module belongs to the caller.
    with preserved_module_state([module]), torch.no_grad():
        module.eval()
        for start in range(0, one_hot.shape[0], batch_size):
            predicted = module.predict_on_design(
                one_hot[start : start + batch_size],
                padding_mode=padding_mode,
                reduce=reduce,
                species=species,
                target_tracks=selected,
                fill=fill,
                fill_template=template,
                source_mask=source_mask[start : start + batch_size],
            )
            # predict_on_design returns a content mask too when asked for one;
            # this never asks, so each chunk is a plain tensor.
            chunks.append(predicted[0] if isinstance(predicted, tuple) else predicted)
    return torch.cat(chunks, dim=0)


def place_designs_in_window(
    module: Any,
    sequences: Sequence[str],
    *,
    fill: Any = None,
    fill_template: Any = None,
    content_ranges: Sequence[Sequence[int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each design integer-encoded as the full oracle window it was scored inside, and its content mask.

    A design shorter than the oracle's window was never shown to the oracle on its
    own: the run placed it at the fill's placement and filled the flanks around it.
    Building a container by centre-padding instead puts the design somewhere the
    run never put it, so every score taken from that container describes a
    different input.

    Integer-encoded rather than spelled back out as bases, because a fill is not
    always a base. The project's encoding already distinguishes the two things a
    fill leaves behind — an all-zero column is ``N``, a uniform column is padding —
    and reading the window as text collapses both onto real nucleotides, turning a
    ``pad_token`` flank into a run of adenines and presenting invented context as
    biological content.

    Returns ``(encoded, content_mask)``. The mask is the one
    :func:`fill_design_to_length` computed while placing the design, not one
    re-derived from the result: a random fill is made of ordinary bases, so nothing
    in the encoding distinguishes a drawn flank from a designed position, and a
    32 bp design in a 64 bp window came back with all 64 positions marked as
    content. The source's recorded content ranges are applied inside that placement,
    including for full-window designs. Older records fall back to canonical padding
    markers when they do not contain an authoritative source mask.

    Returns the designs encoded unchanged when they already span the window, or when
    the run recorded no fill to place them under — there is then nothing to
    reproduce, and inventing flanks would be worse than leaving them as they are.
    """
    window = getattr(module, "input_length", None)
    lengths = {len(sequence) for sequence in sequences}
    encoded = _encode_designs(sequences)
    source_mask = _source_mask(encoded, content_ranges)
    if fill is None or window is None or not lengths or lengths == {int(window)}:
        return encoded, source_mask
    if len(lengths) != 1:
        _fail(f"Designs must all be one length to place in a window together, got {sorted(lengths)}.")

    design = torch.stack([seq_to_one_hot_torch(sequence, channels_first=True) for sequence in sequences])
    template = None if fill_template is None else torch.as_tensor(fill_template)
    padded, content_mask = fill_design_to_length(
        design.permute(0, 2, 1),  # (B, 4, L) -> (B, L, 4), the channels-last fill contract
        int(window),
        int(getattr(module, "bin_size", 1) or 1),
        fill,
        fill_template=template,
        source_mask=source_mask,
    )
    return _encode_window(padded.detach()), content_mask.detach()


def _encode_designs(sequences: Sequence[str]) -> torch.Tensor:
    """Integer-encode designs that already span the window."""
    return torch.stack([torch.as_tensor(seq_to_indices(sequence), dtype=torch.long) for sequence in sequences])


def _encode_window(padded: torch.Tensor) -> torch.Tensor:
    """Use the canonical N/padding/base encoding for a placed window."""
    return torch.as_tensor(one_hot_to_indices(padded), dtype=torch.long)


def _source_mask(encoded: torch.Tensor, content_ranges: Sequence[Sequence[int]] | None) -> torch.Tensor:
    source_mask = encoded != PADDING_INDEX
    if content_ranges is not None:
        source_mask = torch.zeros_like(encoded, dtype=torch.bool)
        for start, stop in content_ranges:
            if not 0 <= start <= stop <= encoded.shape[1]:
                _fail("Recorded content ranges do not fit the design length.")
            source_mask[:, start:stop] = True
    return source_mask
