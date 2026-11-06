"""GrAdaBeam's minimized-score and mutation-gradient adapter.

The optimizer owns its score cache. An adapter is scoped to one immutable oracle,
objective, original design and fill context; never reuse it across runs.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, NoReturn, cast

import numpy as np
import torch
import xxhash
from gradabeam.gradabeam_optimizer import RolloutNode
from gradabeam.tism import TISMModelClass, grad_torch_to_tism_torch

from regrex.generating._composition import replayable_setting
from regrex.generating._methods import OWNED_METHOD_KEYS, GeneratorResult, GeneratorSetup
from regrex.generating.edit_policy import EditAccounting, frozen_positions
from regrex.generating.evaluation import ScorableObjective, score_candidates
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import IDX_TO_NUC, N_INDEX, NUM_BASES, indices_to_onehot, seq_to_indices

logger = setup_logger(__name__)


class _StableRolloutNode(RolloutNode):
    """Keep upstream set-based beam ties independent of Python's hash seed.

    Hash the same fields as the pinned upstream node, with a stable string hash.
    Sampling, fitness and upstream node equality remain unchanged.
    """

    def __hash__(self) -> int:
        return hash((xxhash.xxh64_intdigest(self.seq), self.fitness, self.mutations_per_sequence))


class _BudgetedChoiceRNG:
    """Condition only the pinned sampler's draws, retaining upstream likelihoods.

    For mixture p(a) = alpha / M + (1-alpha) g(a), and feasible event F,
    sampling uses p(a | F) = p(a) / P(F). Bayes' posterior for an observed
    feasible action remains alpha / (M p(a)): F contributes no further evidence.
    Upstream must therefore see the original p(a) and alpha for its PBT update
    and residual-action cache. Its sampler delegates its one draw to this object.
    The search's own NumPy generator supplies every random number.
    """

    def __init__(self, rng: np.random.Generator, masks: Sequence[np.ndarray | None]) -> None:
        self.rng = rng
        self.masks = iter(masks)

    def choice(self, a: np.ndarray, *, size: int, replace: bool, p: np.ndarray) -> np.ndarray:
        allowed = next(self.masks)
        if allowed is not None:
            p = np.where(allowed, p, 0.0)
            p = p / p.sum()
        return self.rng.choice(a, size=size, replace=replace, p=p)


class GrAdaBeamOracle(TISMModelClass):
    """Adapt the shared prepared objective without changing its loss sign.

    GrAdaBeam's ``ModelWrapper`` negates scores and mutation deltas itself.
    ``content_mask`` is authoritative; N and protected positions remain fixed.
    The reference has shape ``(1, 4, L)`` and the mask has shape ``(1, L)``.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        objective: ScorableObjective,
        targets: torch.Tensor,
        reference: torch.Tensor,
        *,
        content_mask: torch.Tensor,
        initialization: torch.Tensor | None = None,
        protected_positions: Sequence[int] = (),
        score_batch_size: int = 1,
    ) -> None:
        if isinstance(score_batch_size, bool) or not isinstance(score_batch_size, int) or score_batch_size <= 0:
            _fail("score_batch_size must be a positive integer")
        self.model = model
        self.objective = objective
        self.targets = targets.detach().clone()
        self.reference = reference.detach().clone()
        self.accounting = EditAccounting(self.reference, content_mask=content_mask)
        self.fixed_reference = self.reference.clone()
        if initialization is not None:
            self.accounting.edit_counts(initialization)  # validate shape/device before indexing
        self.score_batch_size = score_batch_size
        indices = EditAccounting.discrete_indices(self.reference)[0]
        self.reference_sequence = "".join(IDX_TO_NUC[index] for index in indices.tolist())
        mutable = self.accounting.valid_position_mask & (indices != N_INDEX)
        for position in protected_positions:
            if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < len(indices):
                _fail(f"Protected position {position!r} is outside the design or is not an integer")
        protected = torch.zeros_like(mutable)
        protected[list(protected_positions)] = True
        # Only stage-protected bases take their frozen value from B. Reference
        # N/fill stay unchanged; vectorization avoids a GPU sync per position.
        if initialization is not None:
            self.fixed_reference = torch.where(
                (protected & mutable)[None, None, :], initialization.detach(), self.reference
            )
        mutable &= ~protected
        self.mutable_positions = mutable.nonzero(as_tuple=False).flatten().tolist()
        # Strings arrive on the host. Keep immutable validation/encoding metadata
        # there too, avoiding GPU kernels and synchronizations for discrete input.
        self._encoding_reference = self.fixed_reference.cpu()
        self._encoding_mutable = mutable.cpu()
        self._mutable_columns = self._encoding_mutable.numpy()
        self._fixed_indices = EditAccounting.discrete_indices(self._encoding_reference)[0].numpy()
        self._mutable_positions_set = frozenset(self.mutable_positions)
        self.vocab = IDX_TO_NUC[:NUM_BASES]
        self.vocab_array = np.array(self.vocab)
        self.vocab_to_idx = {base: index for index, base in enumerate(self.vocab)}

    def encode(self, sequences: Sequence[str]) -> torch.Tensor:
        """Encode candidates as ``(B, 4, L)``, preserving stage-fixed vectors and reference N/fill."""
        if not sequences:
            _fail("GrAdaBeam requires at least one candidate sequence")
        for sequence in sequences:
            if len(sequence) != self.accounting.design_length:
                _fail("GrAdaBeam candidate length differs from the persistent reference")
            if not set(sequence).issubset(IDX_TO_NUC):
                _fail("GrAdaBeam candidates must use canonical uppercase DNA bases")
        indices = np.stack([seq_to_indices(sequence) for sequence in sequences])
        if np.any(indices[:, ~self._mutable_columns] != self._fixed_indices[~self._mutable_columns]):
            _fail("GrAdaBeam candidate changed a protected, N or fill position")
        if np.any(indices[:, self._mutable_columns] == N_INDEX):
            _fail("GrAdaBeam mutations must produce A, C, G or T")
        onehot = indices_to_onehot(torch.from_numpy(indices)).transpose(1, 2).to(self.reference.dtype)
        encoded = torch.where(self._encoding_mutable[None, None, :], onehot, self._encoding_reference)
        return encoded.to(self.reference.device)

    def inference_on_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """Return differentiable minimized losses of shape ``(B,)``."""
        predictions = self.model(x)
        losses = self.objective.per_sequence_loss(predictions, self.targets)
        if losses.shape != (x.shape[0],):
            _fail(f"GrAdaBeam objective must return one loss per sequence, got {tuple(losses.shape)}")
        return losses

    def __call__(self, sequences: list[str]) -> list[float]:
        """Score chunks in input order, with no cache outside upstream ModelWrapper."""
        values: list[float] = []
        with torch.no_grad():
            for start in range(0, len(sequences), self.score_batch_size):
                losses = self.inference_on_tensor(self.encode(sequences[start : start + self.score_batch_size]))
                losses_cpu = losses.detach().cpu()
                if not torch.isfinite(losses_cpu).all():
                    _fail("GrAdaBeam objective returned a non-finite loss; check the model and objective")
                values.extend(losses_cpu.tolist())
        return values

    def _positions(self, idxs: list[int] | None) -> list[int]:
        positions = self.mutable_positions if idxs is None else list(idxs)
        if len(set(positions)) != len(positions) or any(
            position not in self._mutable_positions_set for position in positions
        ):
            _fail("GrAdaBeam gradient positions must be distinct mutable design positions")
        return positions

    def tism_torch(self, sequence: str, idxs: list[int] | None = None) -> torch.Tensor:
        """Return loss derivatives for substitutions, shape ``(4, len(idxs))``.

        Absolute design positions survive restricted or reordered index lists.
        Autograd computes input gradients without accumulating parameter gradients.
        """
        positions = self._positions(idxs)
        if not positions:
            return torch.empty(NUM_BASES, 0)
        with torch.inference_mode(False), torch.enable_grad():
            x = self.encode([sequence]).detach().clone().requires_grad_(True)
            losses = self.inference_on_tensor(x)
            gradients = torch.autograd.grad(losses.sum(), x)[0][0, :, positions]
        gradients_cpu = gradients.detach().cpu()
        if not torch.isfinite(gradients_cpu).all():
            _fail("GrAdaBeam objective returned a non-finite mutation gradient")
        current = torch.as_tensor([self.vocab_to_idx[sequence[position]] for position in positions])
        return grad_torch_to_tism_torch(gradients_cpu, current)

    def get_tism(self, sequence: str, idxs: list[int] | None = None) -> tuple[list[tuple[int, str]], np.ndarray]:
        """Use upstream action enumeration with RegRex's canonical derivatives."""
        positions = self._positions(idxs)
        if not positions:
            return [], np.empty(0, dtype=np.float32)
        return super().get_tism(sequence, positions)


def _fail(message: str) -> NoReturn:
    logger.error(message)
    raise ValueError(message)


def validate_context(oracle: torch.nn.Module) -> None:
    """Reject unsupported oracle behavior before constructing an upstream cache."""
    from regrex.generating.generator import DesignOracle, MultiModelDesignOracle
    from regrex.models.dilated_cnn import DilatedCNN

    oracles = list(oracle.oracles) if isinstance(oracle, MultiModelDesignOracle) else [oracle]
    for item in oracles:
        if not isinstance(item, DesignOracle) or type(item.model) is not DilatedCNN:
            _fail("GrAdaBeam currently supports DilatedCNN design oracles; choose Ledidi for other architectures")
        if item.fill is None or item.fill.resample_each_call:
            _fail("GrAdaBeam requires an explicit fixed FillConfig with resample_each_call=False")
        if item.fill.seed is None and item.fill.strategy in {"random", "dinucleotide_shuffle", "quiet_locus"}:
            _fail("GrAdaBeam requires a seed for stochastic fill strategies")
        if any(parameter.dtype != torch.float32 for parameter in item.model.parameters()):
            _fail("GrAdaBeam currently supports float32 CNN parameters; use a float32 oracle")
        if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
            _fail("GrAdaBeam requires a fixed float32 scoring context; disable autocast")
        if any(module.training for module in item.model.modules()):
            _fail("GrAdaBeam requires every oracle module in evaluation mode")
        for module in item.model.modules():
            if module is not item.model and not type(module).__module__.startswith("torch.nn."):
                _fail(
                    "GrAdaBeam currently requires standard PyTorch CNN layers; custom layer determinism is unsupported"
                )
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and not module.track_running_stats:
                _fail("GrAdaBeam does not support batch-dependent normalization without running statistics")


def optimize_gradabeam(
    oracle: torch.nn.Module,
    initialization: torch.Tensor,
    targets: torch.Tensor,
    *,
    objective: ScorableObjective,
    reference: torch.Tensor,
    content_mask: torch.Tensor,
    protected_positions: Sequence[int],
    seed: int | None,
    max_edits: int | None,
    max_edit_fraction: float | None,
    parameters: dict[str, Any],
    callback: Callable[[int, float, float, float, float, int], None] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run upstream search with feasibility enforced before each expansion.

    Inputs use ``(1, 4, L)``. Returns candidates ``(B, 4, L)`` and the common
    scalar history. Upstream continues to own sampling, rollout, PBT and caching.
    """
    from gradabeam.gradabeam_optimizer import GradaBeam

    from regrex.generating.edit_policy import resolve_edit_allowance
    from regrex.generating.generator import _PreparedObjectiveLoss
    from regrex.generating.objectives import AllOn, MeanOnStrength, MinGap, QuietOff, WeightedCompositeObjective

    validate_context(oracle)
    if (
        type(objective) is not _PreparedObjectiveLoss
        or type(objective.objective) is not WeightedCompositeObjective
        or any(
            type(component) not in {AllOn, MeanOnStrength, MinGap, QuietOff}
            for component in objective.objective.components
        )
    ):
        _fail("GrAdaBeam currently supports built-in generation objectives; use Ledidi for custom objectives")
    settings = dict(parameters)
    score_batch_size = settings.pop("batch_size", 16)
    settings.pop("device", None)
    settings.pop("input_mask", None)
    n_candidates = settings.pop("n_samples", None)
    max_iter = settings.pop("max_iter", 10)
    defaults = {
        "mutations_per_sequence": 1.0,
        "beam_size": 8,
        "n_rollouts_per_root": 2,
        "exploration_alpha": 0.05,
        "use_pbt": True,
        "max_rollout_len": 10,
        "gradient_prob_cap": 0.1,
        "max_logit": 3.0,
    }
    unknown = set(settings) - defaults.keys()
    if unknown:
        _fail(f"Unknown GrAdaBeam parameters: {sorted(unknown)}; use the parameters of the selected method")
    defaults.update(settings)
    for name, value in [
        ("max_iter", max_iter),
        *[(key, defaults[key]) for key in ("beam_size", "n_rollouts_per_root", "max_rollout_len")],
    ]:
        if isinstance(value, bool) or not isinstance(value, int) or value < (0 if name == "max_iter" else 1):
            _fail(f"GrAdaBeam {name} must be {'nonnegative' if name == 'max_iter' else 'positive'} integer")
    for name in ("mutations_per_sequence", "max_logit"):
        if (
            isinstance(defaults[name], bool)
            or not isinstance(defaults[name], (int, float))
            or not np.isfinite(defaults[name])
            or defaults[name] <= 0
        ):
            _fail(f"GrAdaBeam {name} must be finite and positive")
    for name in ("exploration_alpha", "gradient_prob_cap"):
        if (
            isinstance(defaults[name], bool)
            or not isinstance(defaults[name], (int, float))
            or not np.isfinite(defaults[name])
            or not 0 <= defaults[name] <= 1
        ):
            _fail(f"GrAdaBeam {name} must be a finite fraction in [0, 1]")
    if defaults["gradient_prob_cap"] == 0:
        _fail("GrAdaBeam gradient_prob_cap must be greater than zero")
    if not isinstance(defaults["use_pbt"], bool):
        _fail("GrAdaBeam use_pbt must be boolean")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        _fail("GrAdaBeam requires an explicit nonnegative experiment seed")
    if n_candidates is not None and (
        isinstance(n_candidates, bool)
        or not isinstance(n_candidates, int)
        or not 1 <= n_candidates <= defaults["beam_size"]
    ):
        _fail("GrAdaBeam n_candidates must be between 1 and beam_size; it returns retained designs")
    adapter = GrAdaBeamOracle(
        oracle,
        objective,
        targets,
        reference,
        content_mask=content_mask,
        initialization=initialization,
        protected_positions=protected_positions,
        score_batch_size=score_batch_size,
    )
    allowance = resolve_edit_allowance(reference.shape[-1], max_edits=max_edits, max_edit_fraction=max_edit_fraction)
    initial_indices = EditAccounting.discrete_indices(initialization)[0]
    initial_text = "".join(IDX_TO_NUC[index] for index in initial_indices.tolist())
    adapter.encode([initial_text])
    counts = adapter.accounting.edit_counts(initialization)
    if allowance is not None and adapter.accounting.edit_counts(adapter.fixed_reference).item() > allowance:
        _fail(
            "GrAdaBeam protected initialization exceeds the persistent edit budget; "
            "increase the budget or change protected positions"
        )
    if allowance is not None and counts.item() > allowance and allowance != 0:
        _fail("GrAdaBeam initialization exceeds the persistent edit budget; use a feasible starting sequence")

    history: dict[str, Any] = {
        "parameters": {
            **defaults,
            "max_iter": max_iter,
            "batch_size": score_batch_size,
            "n_samples": n_candidates,
            "device": str(reference.device),
            "input_mask": list(protected_positions),
        },
        "input_loss": [],
        "output_loss": [],
        "total_loss": [],
        "mean_edits": [],
        "component_losses": {},
    }

    def record(sequences: list[str]) -> None:
        with torch.no_grad():
            encoded = adapter.encode(sequences)
            scored = [score_candidates(objective, oracle(chunk), targets) for chunk in encoded.split(score_batch_size)]
            losses = torch.cat([chunk.objective_losses for chunk in scored])
            components = {
                name: torch.cat([chunk.component_losses[name] for chunk in scored])
                for name in scored[0].component_losses
            }
            edit_counts = adapter.accounting.edit_counts(encoded)
            output_loss = float(losses.mean())
            edit_fraction = float(edit_counts.float().mean() / reference.shape[-1])
            mean_edits = float(edit_counts.float().mean())
        history.setdefault("beam_iteration", []).append(len(history["total_loss"]))
        history["input_loss"].append(edit_fraction)
        history["output_loss"].append(output_loss)
        history["total_loss"].append(output_loss)
        history["mean_edits"].append(mean_edits)
        for name, values in components.items():
            history["component_losses"].setdefault(name, []).append(float(values.mean()))
        if callback is not None:
            callback(len(history["total_loss"]), edit_fraction, output_loss, output_loss, mean_edits, 0)

    # At the cap, only changed mutable positions can be substituted or reverted.
    budget_locked = (
        allowance is not None
        and counts.item() == allowance
        and not any(
            initial_text[position] != adapter.reference_sequence[position] for position in adapter.mutable_positions
        )
    )
    # Upstream interprets an empty mutation list as unrestricted mutation.
    if allowance == 0 or not adapter.mutable_positions or max_iter == 0 or budget_locked:
        unchanged = adapter.reference_sequence if allowance == 0 else initial_text
        record([unchanged])
        history["stop_reason"] = (
            "zero_budget"
            if allowance == 0
            else "no_mutable_positions"
            if not adapter.mutable_positions
            else "zero_iterations"
            if max_iter == 0
            else "no_feasible_mutations"
        )
        return adapter.encode([unchanged]), history

    mutable_count = len(adapter.mutable_positions)
    rate = defaults["mutations_per_sequence"]
    if not 0 < round(rate, 4) <= mutable_count:
        _fail(
            f"GrAdaBeam mutations_per_sequence={rate} is unsupported with {mutable_count} mutable position(s); "
            f"use a rate that rounds to a value in (0, {mutable_count}] at four decimals"
        )

    # ``GradaBeam`` is upstream's spelling of the class. The authors spell the method
    # GrAdaBeam — gradient-guided AdaBeam — which is the spelling used everywhere else.
    class GrAdaBeamWithBudget(GradaBeam):
        rng: np.random.Generator | _BudgetedChoiceRNG

        def __init__(self, *args, **kwargs):
            # Upstream initialization retains the configured rate; only rollout
            # PBT snaps the rate to the sampled action count.
            self._initializing = True
            super().__init__(*args, **kwargs)
            self._initializing = False

        def mutate_nodes_gradabeam(self, nodes, num_edit_locs, new_rates):
            feasible_nodes, bounded_edits, bounded_rates, masks = [], [], [], []
            for node, requested, new_rate in zip(nodes, num_edit_locs, new_rates, strict=True):
                remaining = None
                if allowance is not None:
                    current_count = int(adapter.accounting.edit_counts(adapter.encode([node.seq]))[0])
                    remaining = allowance - current_count
                allowed = None
                bound = requested if remaining is None or remaining == 0 else min(requested, remaining)
                if remaining == 0:
                    allowed = np.array(
                        [
                            node.seq[position] != adapter.reference_sequence[position]
                            for position, _ in node.pos_and_chars
                        ]
                    )
                    if not np.any(node.probs[allowed] > 0):
                        node = self.initialize_roots_with_gradients([node])[0]
                        allowed = np.array(
                            [
                                node.seq[position] != adapter.reference_sequence[position]
                                for position, _ in node.pos_and_chars
                            ]
                        )
                    available = int(np.count_nonzero(node.probs[allowed] > 0))
                    if available == 0:
                        _fail(
                            "No feasible GrAdaBeam mutation has probability mass; check the mutable window and budget"
                        )
                    bound = min(bound, available)
                if self.use_pbt and not self._initializing and bound != requested:
                    new_rate = float(bound)
                feasible_nodes.append(node)
                bounded_edits.append(bound)
                bounded_rates.append(new_rate)
                masks.append(allowed)
            rng = cast(np.random.Generator, self.rng)
            try:
                self.rng = _BudgetedChoiceRNG(rng, masks)
                children = super().mutate_nodes_gradabeam(feasible_nodes, bounded_edits, bounded_rates)
            finally:
                self.rng = rng
            if allowance is not None:
                child_counts = adapter.accounting.edit_counts(adapter.encode([child.seq for child in children]))
                if torch.any(child_counts > allowance):
                    _fail("GrAdaBeam produced an infeasible candidate during expansion")
            return [_StableRolloutNode(**vars(child)) for child in children]

    # Warm one fixed context and verify repeat scoring before the cache sees it.
    first, second = adapter([initial_text]), adapter([initial_text])
    if first != second:
        _fail("GrAdaBeam oracle is stochastic under the configured context; use deterministic evaluation")
    search = GrAdaBeamWithBudget(
        adapter,
        initial_text,
        positions_to_mutate=adapter.mutable_positions,
        rng_seed=seed,
        eval_batch_size=1,
        **defaults,
    )
    record([node.seq for node in search.current_nodes])
    for _ in range(max_iter):
        search.run(1)
        record([node.seq for node in search.current_nodes])
    sequences = search.get_samples(defaults["beam_size"] if n_candidates is None else n_candidates)
    candidates = adapter.encode(sequences)
    candidates, _ = adapter.accounting.apply_hard_budget(candidates, max_edit_fraction, max_edits=max_edits)
    history["stop_reason"] = "iteration_limit"
    return candidates, history


class GrAdaBeamAdapter:
    """GrAdaBeam's parameters, restrictions, execution and replay."""

    name = "gradabeam"
    display_name = "GrAdaBeam"
    #: GrAdaBeam scores the generation objective; it takes no input loss.
    default_input_loss: str | None = None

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
        """Build GrAdaBeam's parameters from the common design arguments."""
        if input_loss is not None or output_loss is not None:
            _fail("GrAdaBeam scores the generation objective; omit input_loss and output_loss")
        if trajectory is not None:
            _fail("GrAdaBeam records scalar loss history; per-position trajectory capture is not supported")
        params: dict[str, Any] = dict(extra or {})
        params["n_samples"] = n_candidates
        if design_window is not None:
            params["input_mask"] = frozen_positions(design_window, design_length)
        return params

    def check_configuration(
        self,
        *,
        method_params: Mapping[str, Any],
        generation_objective: Any,
        loss_balance: Any,
    ) -> None:
        """GrAdaBeam optimizes a generation objective and has no loss composition."""
        if generation_objective is None or loss_balance is not None:
            _fail("GrAdaBeam requires generation_objective and currently does not support loss_balance")

    def check_oracle(self, oracle: torch.nn.Module) -> None:
        """Refuse oracles whose context is not fixed; see :func:`validate_context`."""
        validate_context(oracle)

    def run(self, setup: GeneratorSetup) -> GeneratorResult:
        """Search with the persistent budget enforced; the recorded parameters are the resolved defaults."""
        if setup.objective is None:
            _fail("GrAdaBeam requires generation_objective and currently does not support loss_balance")
        candidates, history = optimize_gradabeam(
            setup.oracle,
            setup.initialization,
            setup.targets,
            objective=cast(ScorableObjective, setup.objective),
            reference=setup.reference,
            content_mask=setup.content_mask,
            protected_positions=list(setup.protected_positions),
            seed=setup.seed,
            max_edits=setup.max_edits,
            max_edit_fraction=setup.max_edit_fraction,
            parameters=dict(setup.parameters),
            callback=setup.callback,
        )
        return GeneratorResult(candidates=candidates, history=history, effective_parameters=history["parameters"])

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
        """Read GrAdaBeam's recorded parameters back: plain values, no loss modules."""
        method_params = {
            name: replayable_setting(f"method_params[{name!r}]", value, path)
            for name, value in recorded.items()
            if name not in OWNED_METHOD_KEYS
        }
        return method_params, {}
