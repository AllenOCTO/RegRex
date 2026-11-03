"""Execution obligations: checks that need observed values or loaded weights.

Metadata evaluation (:mod:`regrex._config.requirements`) never reports these as ``PASS``.
They depend on a loss's or recipe's runtime semantics, such as a Poisson loss's input
space, and are recorded here so the later runner can enforce them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# Public config paths and defining-module paths of each loss class. A borrowed loss
# matches through any of its class paths, so subclasses keep their base's obligations.
_POISSON_NLL_LOSSES = frozenset({"torch.nn.PoissonNLLLoss", "torch.nn.modules.loss.PoissonNLLLoss"})
_POISSON_MULTINOMIAL_LOSSES = frozenset(
    {"regrex.losses.PoissonMultinomial", "regrex.losses.poisson_multinomial.PoissonMultinomial"}
)


@dataclass(frozen=True)
class Obligation:
    """A check that execution must perform.

    ``check`` is a stable identifier, ``rule`` the declaration that implies it, and
    ``reason`` what execution must verify.
    """

    check: str
    rule: str
    reason: str


def training_obligations(
    loss_classes: Sequence[str], requires: Mapping[str, Any] | None, *, log_input: object = True
) -> tuple[Obligation, ...]:
    """Return the value-dependent checks that executing a task with this loss and ``requires`` must perform.

    *loss_classes* are the loss recipe's ``_target_``, or every class path of a borrowed
    loss. *log_input* is a ``PoissonNLLLoss`` input mode (PyTorch defaults to log-rates);
    predictions may be negative only when it is exactly ``True``.
    """
    classes = set(loss_classes)
    poisson_nll = bool(classes & _POISSON_NLL_LOSSES)
    obligations: list[Obligation] = []
    if poisson_nll or classes & _POISSON_MULTINOMIAL_LOSSES:
        obligations.append(
            Obligation("targets.finite_nonnegative", "loss._target_", "every unmasked target is finite and >= 0")
        )
        if not (poisson_nll and log_input is True):
            obligations.append(Obligation("predictions.nonnegative", "loss._target_", "every prediction is >= 0"))
    data = (requires or {}).get("data", {})
    if "counts" in data.get("target_kind", ()):
        obligations.append(
            Obligation(
                "targets.integer_counts",
                "requires.data.target_kind",
                "targets are integers when the selected array's kind is counts",
            )
        )
    if data.get("class_axis") == "tracks":
        obligations += [
            Obligation(
                "targets.one_hot",
                "requires.data.class_axis",
                "each target row contains only 0 or 1 and exactly one entry equals 1",
            ),
            Obligation(
                "targets.class_order_labels",
                "requires.data.class_axis",
                "the loaded training dataset's declared class_order equals its track axis, in order "
                "(re-evaluated from the store's metadata at datamodule setup, before the first batch)",
            ),
            Obligation(
                "target_mask.valid_scalar_bins",
                "requires.data.class_axis",
                "no training or validation batch marks a scalar target bin invalid, from target_mask or the "
                "content_mask fallback, until classification metrics consume the mask",
            ),
        ]
    return tuple(obligations)


def inference_obligations(recipe: Mapping[str, Any], options: Mapping[str, Any]) -> tuple[Obligation, ...]:
    """Return the execution checks a validated inference recipe leaves pending."""
    obligations = [
        Obligation(
            "inputs.model_geometry",
            "recipe.requires",
            "sequences match the model's input length and encoding; no measured targets are read",
        ),
    ]
    if recipe["output"] == "embeddings":
        obligations += [
            Obligation(
                "embeddings.representation",
                "recipe.representation",
                f"extract the {recipe['representation']} backbone output immediately before the output head, "
                "never output logits or a transformer layer path",
            ),
            Obligation(
                "embeddings.pooling",
                "pooling",
                f"{options['pooling']}-pool each sequence once over its valid content-mask positions, "
                "not over channels or already pooled predictions",
            ),
            Obligation("embeddings.rows", "recipe.output", "one embedding row per input sequence, in input order"),
        ]
    return tuple(obligations)
