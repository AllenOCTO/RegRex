"""Generation methods behind one explicit lookup.

A method adapter owns what differs between optimizers: how the common design
arguments become its parameters, which configurations and oracles it refuses,
how it runs, and how its recorded parameters replay. Everything the methods
share keeps its existing owner: :class:`~regrex.generating.edit_policy.EditAccounting`
for budgets, :mod:`regrex.generating.evaluation` for scores and ordering,
:mod:`regrex.generating._record` for identity and readback, and
:class:`~regrex.generating.generator.SequenceGenerator` for run and oracle
preparation.

Adding a method means writing one adapter and naming it in :data:`METHODS`;
nothing in the shared composition, execution or replay code branches on a name.

Names come in three layers. The lowercase identifier (``ledidi``, ``gradabeam``)
is the configuration value, this package's module and the upstream distribution.
The display name is how the method's authors spell it (``Ledidi``, ``GrAdaBeam``)
and is the only spelling that reaches a person, through
:attr:`GenerationMethod.display_name`. Every type that names a method is then
``<DisplayName><Role>``: ``LedidiAdapter``, ``GrAdaBeamOracle``,
``GrAdaBeamWithBudget``. A private helper inside a method's module is named for
what it does, not for the method the module already names. Upstream classes keep
whatever spelling their authors chose, which is why ``GradaBeam`` appears inside
``_gradabeam.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from regrex.generating.loss_composition import NormalizedLossComposition
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

#: Optimizer keys the public API sets from its own arguments, mapped to the argument
#: that owns each (``None``: always on). A caller cannot set the same thing twice
#: under two names, and a replay reads these back through the arguments.
OWNED_METHOD_KEYS: dict[str, str | None] = {
    "n_samples": "n_candidates",
    "input_mask": "design_window",
    "trajectory_interval": "trajectory",
    "return_history": None,
}


@dataclass(frozen=True)
class GeneratorSetup:
    """Everything one optimization run receives.

    Sequences use ``(1, 4, L)``; ``targets`` is ``(1, C)``; ``content_mask`` is
    ``(1, L)``. ``oracle`` is the scoring and gradient oracle; ``logged_oracle`` is
    the same module, wrapped for real-time logging when a W&B run is active, for
    methods that call the oracle through their own optimizer. ``objective`` is the
    prepared generation objective in Ledidi's two-input loss form, or ``None``
    when the run has no objective. ``staged`` says the initialization differs from
    the persistent reference, so cumulative edits are counted against the reference.
    """

    oracle: torch.nn.Module
    logged_oracle: torch.nn.Module
    initialization: torch.Tensor
    reference: torch.Tensor
    targets: torch.Tensor
    objective: torch.nn.Module | None
    loss_balance: NormalizedLossComposition | None
    content_mask: torch.Tensor
    protected_positions: Sequence[int]
    seed: int | None
    max_edits: int | None
    max_edit_fraction: float | None
    parameters: Mapping[str, Any]
    device: torch.device
    staged: bool
    callback: Callable[..., None]


@dataclass(frozen=True)
class GeneratorResult:
    """What a method hands back: candidates ``(B, 4, L)``, its history and what it ran with.

    ``history`` is the method's scalar loss history (a dict, a list of dicts for
    repeated Ledidi restarts, or ``None``). ``effective_parameters`` is recorded as
    the run's ``method_params``: the parameters the method actually used, including
    live objects the record later describes.
    """

    candidates: torch.Tensor
    history: Any
    effective_parameters: dict[str, Any]


class GenerationMethod(Protocol):
    """The contract every optimization method implements."""

    name: str
    #: How the method is written in messages addressed to a person.
    display_name: str
    #: The ``loss/`` preset the Python API supplies for ``input_loss`` when the caller
    #: names none, or ``None`` for a method that takes no input loss.
    default_input_loss: str | None

    def compose_parameters(
        self,
        *,
        design_window: tuple[int, int] | None,
        design_length: int,
        n_candidates: int | None,
        trajectory: int | None,
        input_loss: Any,
        output_loss: Any,
        extra: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Turn the common design arguments into this method's parameters."""
        ...

    def check_configuration(
        self,
        *,
        method_params: Mapping[str, Any],
        generation_objective: Any,
        loss_balance: NormalizedLossComposition | None,
    ) -> None:
        """Refuse a run configuration this method cannot execute."""
        ...

    def check_oracle(self, oracle: torch.nn.Module) -> None:
        """Refuse an oracle this method cannot optimize against."""
        ...

    def run(self, setup: GeneratorSetup) -> GeneratorResult:
        """Optimize and return the candidates with their history."""
        ...

    def replay_parameters(
        self,
        recorded: Mapping[str, Any],
        *,
        stated: Mapping[str, Any],
        chosen: Mapping[str, str],
        executed: bool,
        prepared_objective: bool,
        path: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read this method's recorded parameters back for :class:`Generation`.

        ``recorded`` is the ``method_params`` of a record or job, ``stated`` what the
        caller said, ``chosen`` the presets a CLI job's defaults select, ``executed``
        whether the document is a completed record, and ``prepared_objective`` whether
        that record optimized a prepared generation objective, so its ``output_loss``
        is derived rather than configured. Returns the ``method_params`` to compose
        with and the recipes (Hydra descriptors) of components instantiated from the
        record, so an export can write them again.
        """
        ...


def _ledidi() -> GenerationMethod:
    from regrex.generating._ledidi import LedidiAdapter

    return LedidiAdapter()


def _gradabeam() -> GenerationMethod:
    from regrex.generating._gradabeam import GrAdaBeamAdapter

    return GrAdaBeamAdapter()


#: The methods a run may select, by the name configuration uses. Constructed on
#: lookup so selecting Ledidi never imports the GrAdaBeam engine.
METHODS: dict[str, Callable[[], GenerationMethod]] = {
    "ledidi": _ledidi,
    "gradabeam": _gradabeam,
}


def method_adapter(name: str) -> GenerationMethod:
    """Return the adapter for *name*.

    Raises:
        ValueError: *name* is not a known generation method.
    """
    try:
        build = METHODS[name]
    except (KeyError, TypeError):
        message = f"Unknown generation method {name!r}; choose {' or '.join(METHODS)}"
        logger.error(message)
        raise ValueError(message) from None
    return build()


def history_runs(history: object) -> list[dict[str, Any]]:
    """Flatten the histories one call can produce: per target, and per Ledidi restart."""
    if isinstance(history, dict):
        return [history]
    if isinstance(history, list):
        return [run for item in history for run in history_runs(item)]
    return []
