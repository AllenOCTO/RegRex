"""
Sequence generation with interchangeable optimization methods.

This module contains the main generator class that orchestrates the sequence
design workflow using any model as an oracle and various sequence providers.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
import wandb
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf

from regrex.api._contracts import _OMITTED, _Omitted
from regrex.data.inputs.sequences import SequenceDataProvider, SequenceProvider
from regrex.generating._artifacts import RunOutputContext, flat_paths, save_sequences
from regrex.generating._method_config import compose_method
from regrex.generating._methods import GeneratorSetup, history_runs, method_adapter
from regrex.generating._randomness import content_fingerprint, execution_randomness, provider_sequences, stream_seed
from regrex.generating._record import (
    FILL_CONTEXT_KEY,
    build_candidate_table,
    build_loss_history,
    run_id_for,
    write_run_record,
)
from regrex.generating._reporting import (
    LoggingWrapper,
    log_optimization_history,
)
from regrex.generating._reporting import (
    log_results as report_run_to_wandb,
)
from regrex.generating._settings import SETTINGS_KEY, composed_settings, oracle_track_names
from regrex.generating._upload_consent import checked_upload_sequences, sequence_upload_notice
from regrex.generating.edit_policy import (
    EditAccounting,
    HardEditBudget,
    resolve_input_mask,
    validate_edit_budget,
    validate_edit_fraction,
    validate_protected_positions,
)
from regrex.generating.evaluation import (
    CANDIDATE_ORDER_RANK,
    CANDIDATE_ORDER_SAMPLE,
    rank_candidates,
    reorder,
    score_candidates,
)
from regrex.generating.loss_composition import NormalizedLossComposition
from regrex.generating.objectives import WeightedCompositeObjective
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.utils.fill_strategies import FillConfig
from regrex.utils.sequence_encoding import PADDING_INDEX, one_hot_to_indices
from regrex.utils.sequence_utils import compute_sequence_stats
from regrex.utils.track_utils import (
    create_target_vector,
)

logger = setup_logger(__name__)


class _PreparedObjectiveLoss(torch.nn.Module):
    """Adapt a prepared generation objective to Ledidi's two-input loss API.

    Both methods optimize and score through this module. It stays in this module
    because its import path is recorded in run settings (``method_params.output_loss``)
    and digested into run ids; moving it would change candidate identity.
    """

    def __init__(
        self,
        objective: WeightedCompositeObjective,
        baseline: torch.Tensor,
        on_target_indices: list[int],
    ) -> None:
        super().__init__()
        self.objective = objective
        self.reduction = "mean"
        self.objective.prepare(baseline, on_target_indices)

    def per_sequence_loss(self, predictions: torch.Tensor, _targets: torch.Tensor) -> torch.Tensor:
        """Return composite loss per sequence; Ledidi targets are unused."""
        return self.objective.per_sequence_loss(predictions)

    def component_per_sequence_losses(
        self,
        predictions: torch.Tensor,
        _targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return named objective components; Ledidi targets are unused."""
        return self.objective.component_per_sequence_losses(predictions)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return mean composite loss using Ledidi's loss signature."""
        return self.per_sequence_loss(predictions, targets).mean()


def _coerce_fill_config(raw: "Any") -> "FillConfig | None":
    """Build a :class:`FillConfig` from a config value (mapping, FillConfig, or None)."""
    from regrex.utils.fill_strategies import FillConfig

    if raw is None or isinstance(raw, FillConfig):
        return raw
    if isinstance(raw, DictConfig):
        raw = OmegaConf.to_container(raw, resolve=True)
    if isinstance(raw, dict):
        return FillConfig(**{str(k): v for k, v in raw.items()})
    msg = f"`fill` must be a mapping or FillConfig, got {type(raw).__name__}."
    logger.error(msg)
    raise ValueError(msg)


class DesignOracle(torch.nn.Module):
    """
    Model-agnostic oracle for Ledidi sequence optimization.

    Wraps any model that implements ``predict_on_design()`` (i.e. any
    :class:`~regrex.models.base.BaseModel` subclass or
    :class:`~regrex.models.enformer.EnformerWrapper`).

    The model handles its own padding, forward pass, bin extraction,
    and species selection internally.  This wrapper just freezes the
    model and delegates.
    """

    def __init__(
        self,
        model: BaseModel,
        target_tracks: list[int] | None = None,
        reduce: str | None = "mean",
        padding_mode: str = "random",
        species: str = "human",
        fill: "FillConfig | None" = None,
        source_mask: torch.Tensor | None = None,
    ):
        super().__init__()
        self.model = model
        self.target_tracks = target_tracks
        self.reduce = reduce
        self.padding_mode = padding_mode
        self.species = species
        self.fill = fill
        self.source_mask: torch.Tensor | None
        self.register_buffer("source_mask", source_mask, persistent=False)
        self._fill_call_index = 0
        self._fill_seed = fill.seed if fill is not None else None
        if fill is not None and fill.resample_each_call and self._fill_seed is None:
            # Engines resolve this seed before construction. Standalone oracles
            # inherit the caller's Torch state without consuming global randomness.
            self._fill_seed = stream_seed({"initial_state": content_fingerprint(torch.get_rng_state())}, "oracle-fill")
        self._fill_template: torch.Tensor | None
        self.register_buffer("_fill_template", None, persistent=False)

        # Freeze model parameters
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        # Log configuration
        n_tracks = len(target_tracks) if target_tracks is not None else "all"
        logger.info("DesignOracle configuration:")
        logger.info(f"  Model: {model.__class__.__name__}")
        logger.info(f"  Target tracks: {n_tracks}")
        logger.info(f"  Reduce mode: {reduce}")
        logger.info(f"  Fill: {fill if fill is not None else f'padding_mode={padding_mode}'}")
        logger.info(f"  Species: {species}")
        if fill is not None and fill.resample_each_call:
            logger.warning(
                "FillConfig.resample_each_call=True: context changes may contribute to the "
                "optimization signal alongside insert edits. Prefer separate fixed-context "
                "runs with different seeds or loci for context-sensitivity analysis."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: delegates to model.predict_on_design().

        Args:
            x: ``(B, 4, design_length)`` — channels-first one-hot sequence.

        Returns:
            ``(B, n_tracks)`` if reduce is set, else ``(B, design_bins, n_tracks)``.
        """
        # Preserve the legacy call signature when no fill config is set, so
        # implementations that predate the `fill` parameter keep working.
        # `return_content_mask` is left False here, so the result is a Tensor.
        mask_kwargs: dict[str, Any] = {} if self.source_mask is None else {"source_mask": self.source_mask}
        if self.fill is not None:
            fill = self.fill
            if fill.resample_each_call:
                # Every strategy receives the advancing seed, including shuffles
                # that consume a seed directly rather than the fill's Torch RNG.
                seed = self._fill_seed
                if self._fill_call_index:
                    seed = stream_seed({"initial_state": seed}, f"fill-call-{self._fill_call_index}")
                fill = replace(fill, seed=seed)
                self._fill_call_index += 1
            if isinstance(self.model, BaseModel) and not fill.resample_each_call:
                if self._fill_template is None:
                    from regrex.utils.fill_strategies import fill_design_to_length

                    template, _ = fill_design_to_length(
                        x.permute(0, 2, 1),
                        self.model.input_length,
                        self.model.bin_size,
                        fill,
                    )
                    self._fill_template = template.detach()
                out = self.model.predict_on_design(
                    x,
                    reduce=self.reduce,
                    target_tracks=self.target_tracks,
                    species=self.species,
                    fill=fill,
                    fill_template=self._fill_template,
                    **mask_kwargs,
                )
            else:
                if not isinstance(self.model, BaseModel) and not self.fill.resample_each_call:
                    logger.warning(
                        "Fixed generation context requires BaseModel; this custom model will "
                        "materialize its fill on each predict_on_design call."
                    )
                out = self.model.predict_on_design(
                    x,
                    reduce=self.reduce,
                    target_tracks=self.target_tracks,
                    species=self.species,
                    fill=fill,
                    **mask_kwargs,
                )
        else:
            out = self.model.predict_on_design(
                x,
                padding_mode=self.padding_mode,
                reduce=self.reduce,
                target_tracks=self.target_tracks,
                species=self.species,
                **mask_kwargs,
            )
        return cast(torch.Tensor, out)


class MultiModelDesignOracle(torch.nn.Module):
    """Wraps multiple :class:`DesignOracle` instances, concatenating outputs along the last dim.

    Each oracle retains its own padding, species, and track-reduction config.

    Parameters
    ----------
    oracles:
        One :class:`DesignOracle` per model.
    """

    def __init__(self, oracles: list[DesignOracle]):
        super().__init__()
        self.oracles = torch.nn.ModuleList(oracles)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: concatenate oracle outputs along the last dimension.

        Args:
            x: ``(B, 4, design_length)`` — channels-first one-hot sequence.

        Returns:
            ``(B, sum_of_n_tracks)`` — predictions from all oracles concatenated.
        """
        return torch.cat([oracle(x) for oracle in self.oracles], dim=-1)

    def fill_context(self) -> dict[str, torch.Tensor]:
        """The window each oracle filled around the design, keyed by position.

        Only a *fixed* context can be returned, and only a fixed context is worth
        returning: it is the single window the whole optimization ran against, so
        recording it makes a later re-prediction a replay rather than a fresh
        draw. An oracle that redraws its flanks on every forward pass has no such
        window, and reporting one arbitrary draw as "the" context would be a lie,
        so this raises instead.

        Raises:
            ValueError: An oracle holds no fixed context, naming which one and why.
        """
        context: dict[str, torch.Tensor] = {}
        for index, oracle in enumerate(self.oracles):
            template = getattr(oracle, "_fill_template", None)
            if template is None:
                model_name = type(getattr(oracle, "model", oracle)).__name__
                reason = (
                    "it resamples its fill on every call"
                    if getattr(getattr(oracle, "fill", None), "resample_each_call", False)
                    else "it was given no fill strategy, so it fills its window afresh on every call"
                )
                msg = (
                    f"Oracle {index} ({model_name}) filled no fixed window: {reason}. "
                    "Give the target configuration a fill (for example fill=random, which is "
                    "seeded and fixed for the run), or leave record_fill_context off."
                )
                logger.error(msg)
                raise ValueError(msg)
            if template.shape[0] != 1:
                msg = (
                    f"Oracle {index} holds one context per batch row ({template.shape[0]} of them), "
                    "which cannot be recorded: ranking reorders the candidates and the hard edit "
                    "budget drops some, so a row of this window no longer names a candidate. "
                    "A context materialized from the starting sequence is shared by all of them."
                )
                logger.error(msg)
                raise ValueError(msg)
            context[FILL_CONTEXT_KEY.format(index=index)] = template.detach().cpu()
        return context


def _tensors_on_cpu(value: Any) -> Any:
    """Return *value* with every tensor in dicts, lists and tuples detached and moved to the CPU.

    Detaching releases the optimization graph, which would otherwise keep
    accelerator memory alive for as long as the result is held. Named tuples and
    PyTorch's named results (``torch.return_types``) keep their type and field
    names. Other objects, such as live losses or a provider's own dataclasses,
    are returned unchanged with their tensors where they were.
    """
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _tensors_on_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_tensors_on_cpu(item) for item in value]
    if isinstance(value, tuple):
        items = [_tensors_on_cpu(item) for item in value]
        if hasattr(value, "_fields"):  # collections.namedtuple / typing.NamedTuple
            return type(value)(*items)
        if hasattr(type(value), "n_sequence_fields"):  # torch.return_types structseq
            return type(value)(items)
        return tuple(items)
    return value


class SequenceGenerator:
    """Optimizes short sequences using a selected method and one or more oracle models.

    Multiple models are wrapped in a :class:`MultiModelDesignOracle` that
    concatenates their predictions before computing the loss.

    ``upload_sequences`` is the run's consent to upload its sequence files to an
    active W&B run (default ``False``); metrics, tables and heatmaps are reported
    either way. See :func:`regrex.generating._upload_consent.sequence_upload_notice`.
    """

    def __init__(
        self,
        models: list[BaseModel],
        sequence_provider,
        target_configs: list[dict],
        method_params: dict | None = None,
        logging_config: dict | None = None,
        output_path: str = "generated_sequences",
        log_all_predictions: bool = False,
        generation_objective: WeightedCompositeObjective | None = None,
        loss_balance: NormalizedLossComposition | None = None,
        initialization_sequence_provider: SequenceProvider | None = None,
        hard_edit_budget_fraction: float | None = None,
        run_config: Mapping[str, Any] | None = None,
        record_fill_context: bool = False,
        *,
        method: str = "ledidi",
        max_iter: int | _Omitted = _OMITTED,
        device: str | torch.device | None | _Omitted = _OMITTED,
        max_edits: int | None = None,
        seed: int | None = None,
        upload_sequences: bool = False,
    ):
        # Convert Hydra ListConfig/DictConfig to plain Python types
        if isinstance(models, ListConfig):
            models = list(models)
        if isinstance(target_configs, (ListConfig, DictConfig)):
            target_configs = OmegaConf.to_container(target_configs, resolve=True)

        self.models: list[BaseModel] = models
        self.sequence_provider = sequence_provider
        self.initialization_sequence_provider = initialization_sequence_provider

        # Normalise target_configs to list[dict] (one per model).
        if isinstance(target_configs, list):
            self.target_configs: list[dict] = target_configs
        else:
            self.target_configs = [target_configs] * len(self.models)

        # Keep Ledidi parameters in a plain dict. generate() puts live objects in here
        # (the prepared objective loss, the loss composition), and assigning a dataclass
        # such as NormalizedLossComposition into a DictConfig silently turns it back into
        # a config node, which the designer then rejects.
        if isinstance(method_params, DictConfig):
            method_params = dict(method_params)
        configured = compose_method(method, max_iter=max_iter, device=device, parameters=method_params)
        self.max_iter = configured["max_iter"]
        self.device = configured["device"]
        self.method_params = dict(configured["method_params"])
        for name in ("input_loss", "output_loss"):
            value = self.method_params.get(name)
            if isinstance(value, Mapping):
                self.method_params[name] = instantiate(value)
            elif isinstance(value, str):
                from regrex.generating._composition import resolve_loss

                self.method_params[name] = resolve_loss(value)
        self._method = method_adapter(method)
        self.method = method
        self.max_edits = max_edits
        validate_edit_budget(max_edits=max_edits, max_edit_fraction=hard_edit_budget_fraction)
        self._method.check_configuration(
            method_params=self.method_params, generation_objective=generation_objective, loss_balance=loss_balance
        )
        if initialization_sequence_provider is not None and self.method_params.get("initial_weights") is not None:
            msg = "initialization_sequence_provider and method_params.initial_weights cannot both be configured"
            logger.error(msg)
            raise ValueError(msg)
        self.hard_edit_budget_fraction = (
            None
            if hard_edit_budget_fraction is None
            else validate_edit_fraction(hard_edit_budget_fraction, "hard_edit_budget_fraction")
        )
        self.generation_objective = generation_objective
        if loss_balance is not None and not isinstance(loss_balance, NormalizedLossComposition):
            msg = f"loss_balance must be NormalizedLossComposition or null, got {type(loss_balance).__name__}"
            logger.error(msg)
            raise TypeError(msg)
        if loss_balance is not None and generation_objective is None:
            msg = "loss_balance requires generation_objective"
            logger.error(msg)
            raise ValueError(msg)
        self.loss_balance = loss_balance
        self.logging_config = logging_config or {}
        # The replayable configuration belongs to whoever composed the run: the CLI
        # passes its Hydra config, the Python API passes what it composed. Falling
        # back to this generator's own parameters keeps the record honest about what
        # it actually knows, rather than inventing a config that was never composed.
        # Stored as given; the record canonicalises it when writing.
        self.run_config: Mapping[str, Any] | None = run_config
        self.seed = seed
        self.output_path = Path(output_path)
        self.log_all_predictions = log_all_predictions
        # Off by default: the context is the largest thing a run can write, and most
        # designs fill their window deterministically or fill nothing at all.
        self.record_fill_context = record_fill_context
        # Off by default: an active W&B run is not consent to publish the sequences.
        self.upload_sequences = checked_upload_sequences(upload_sequences)

        # Resolve range-based input_mask early so downstream code sees a plain list
        if self.method_params.get("input_mask") is not None:
            self.method_params["input_mask"] = resolve_input_mask(self.method_params["input_mask"])

        logger.debug("Initialized SequenceGenerator")
        for m in self.models:
            m.eval()

    def _prepare_target_from_names(
        self,
        device: torch.device,
        model: BaseModel,
        config: dict,
    ) -> tuple[list[int], torch.Tensor, dict]:
        """
        Prepare target configuration using track names.

        Args:
            device: Target device for tensors.
            model: Oracle model with ``target_names`` attribute.
            config: Target config dict.

        Returns:
            Tuple of (target_tracks, y_bar, metadata)
        """

        # Get model's track names
        if not hasattr(model, "target_names"):
            msg = (
                "Model does not have 'target_names' attribute. "
                "Track name-based configuration requires models trained with lightning "
                "or manually configured with target names."
            )
            logger.error(msg)
            raise ValueError(msg)

        all_track_names = model.target_names
        if isinstance(all_track_names, dict):
            # Multi-species model - use specified species
            species = config.get("species", "human")
            if species not in all_track_names:
                msg = f"Species '{species}' not found in model. Available: {list(all_track_names.keys())}"
                logger.error(msg)
                raise ValueError(msg)
            all_track_names = all_track_names[species]

        logger.info(f"Model has {len(all_track_names)} tracks")

        track_targets = config.get("track_targets")
        target_names = config.get("target_names")
        if track_targets is not None and target_names is not None:
            msg = "Specify either track_targets or target_names, not both"
            logger.error(msg)
            raise ValueError(msg)

        targets_derived_from_model = target_names is not None
        if targets_derived_from_model:
            if self.generation_objective is None:
                msg = "target_names requires generation_objective because no target values are supplied"
                logger.error(msg)
                raise ValueError(msg)
            if not isinstance(target_names, (list, tuple)) or not target_names:
                msg = "target_names must be a non-empty list of track names"
                logger.error(msg)
                raise ValueError(msg)
            if any(not isinstance(name, str) or not name for name in target_names):
                msg = "target_names entries must be non-empty strings"
                logger.error(msg)
                raise ValueError(msg)
            if len(set(target_names)) != len(target_names):
                msg = "target_names must be unique"
                logger.error(msg)
                raise ValueError(msg)
            track_targets = {str(name): 0.0 for name in target_names}
        elif not track_targets:
            msg = "Specify track_targets or target_names in target_config"
            logger.error(msg)
            raise ValueError(msg)

        sparsity_mode = config.get("sparsity_mode", "ignore")
        default_value = config.get("default_value", 0.0)
        fuzzy_match = config.get("fuzzy_match", True)

        # Explicit competitors select a prediction axis while retaining original
        # model indices separately for records and subsequent oracle queries.
        selected_model_indices = None
        objective_track_names = all_track_names
        if "off_target_names" in config:
            from regrex.generating._composition import _named_competitors

            if not targets_derived_from_model or sparsity_mode != "zero" or fuzzy_match:
                msg = "off_target_names requires target_names, sparsity_mode='zero' and fuzzy_match=False"
                logger.error(msg)
                raise ValueError(msg)
            competitors = _named_competitors(target_names, config["off_target_names"], all_track_names)
            included = set(target_names) | set(competitors)
            selected_model_indices = [index for index, name in enumerate(all_track_names) if name in included]
            objective_track_names = [all_track_names[index] for index in selected_model_indices]

        # Create target vector
        assert isinstance(objective_track_names, list)
        y_bar, metadata = create_target_vector(
            track_spec=track_targets,
            all_track_names=objective_track_names,
            sparsity_mode=sparsity_mode,
            default_value=default_value,
            fuzzy_match=fuzzy_match,
        )

        resolved_indices = metadata["track_indices"]
        if len(set(resolved_indices)) != len(resolved_indices):
            collisions: dict[int, list[tuple[str, str]]] = {}
            requested_names = list(track_targets)
            resolved_names = metadata["track_names_resolved"]
            for requested, resolved, index in zip(requested_names, resolved_names, resolved_indices, strict=True):
                collisions.setdefault(index, []).append((requested, resolved))
            colliding_names = "; ".join(
                f"{requested!r} -> {resolved!r}"
                for matches in collisions.values()
                if len(matches) > 1
                for requested, resolved in matches
            )
            msg = (
                "Track names must resolve to distinct model tracks. "
                f"Colliding requested/resolved names: {colliding_names}"
            )
            logger.error(msg)
            raise ValueError(msg)

        # Move to device and add batch dimension
        y_bar = y_bar.to(device).unsqueeze(0)  # (1, n_tracks)

        target_tracks = metadata["selected_tracks"]
        metadata["on_target_prediction_indices"] = (
            list(range(len(resolved_indices))) if sparsity_mode == "ignore" else list(resolved_indices)
        )
        if selected_model_indices is not None:
            target_tracks = selected_model_indices
            metadata["selected_tracks"] = selected_model_indices
            metadata["track_indices"] = [selected_model_indices[index] for index in resolved_indices]
            metadata["n_total_tracks"] = len(all_track_names)
        if self.generation_objective is not None:
            metadata["targets_derived_from_model"] = targets_derived_from_model
            metadata["n_objective_tracks"] = y_bar.shape[1]

        if targets_derived_from_model:
            metadata["track_spec"] = {}
            metadata["signal_values"] = []
            logger.info(f"Selected {metadata['n_specified_tracks']} threshold-free objective tracks")
        else:
            logger.info(f"Configured targets for {metadata['n_specified_tracks']} tracks:")
            for name, value in track_targets.items():
                logger.info(f"  {name}: {value}")

        if sparsity_mode != "ignore":
            logger.info(f"Sparsity mode: {sparsity_mode} (default value: {default_value})")

        return target_tracks, y_bar, metadata

    def _prepare_target_from_indices(
        self, device: torch.device, config: dict, model: BaseModel
    ) -> tuple[list[int], torch.Tensor, dict]:
        """Resolve original-oracle indices, preserving their selected prediction order."""
        target_tracks = config.get("tracks")
        signals = config.get("signals")
        if target_tracks is None or signals is None:
            message = "Index-based targets require both tracks and signals."
            logger.error(message)
            raise ValueError(message)
        names = oracle_track_names(model, config.get("species", "human"))
        if isinstance(target_tracks, int) and not isinstance(target_tracks, bool):
            selected = list(range(target_tracks))
        else:
            selected = target_tracks

        error = None
        if not isinstance(selected, (list, tuple)) or not selected:
            error = "tracks must be a positive count or a nonempty list of oracle indices."
        elif any(isinstance(index, bool) or not isinstance(index, int) for index in selected):
            error = "Track indices must be integers; booleans are not track indices."
        elif any(index < 0 or index >= len(names) for index in selected):
            error = f"Track indices must be within [0, {len(names)})."
        elif len(set(selected)) != len(selected):
            error = "Track indices must be distinct."
        if error is not None:
            logger.error(error)
            raise ValueError(error)
        selected = list(selected)
        if len(signals) != len(selected):
            message = "signals must contain one value per selected oracle track, in the same order."
            logger.error(message)
            raise ValueError(message)
        resolved = [names[index] for index in selected]
        y_bar = torch.tensor(signals, device=device, dtype=torch.float32).unsqueeze(0)
        metadata = {
            "track_spec": dict(zip(resolved, signals, strict=True)),
            "track_indices": selected,
            "signal_values": signals,
            "selected_tracks": selected,
            "sparsity_mode": "ignore",
            "n_specified_tracks": len(selected),
            "n_total_tracks": len(names),
            "track_names_resolved": resolved,
            "on_target_prediction_indices": list(range(len(selected))),
        }
        if self.generation_objective is not None:
            metadata["targets_derived_from_model"] = False
            metadata["n_objective_tracks"] = len(selected)
        return selected, y_bar, metadata

    @staticmethod
    def _objective_on_target_indices(metadata: list[dict]) -> list[int]:
        """Resolve on-target positions in the concatenated oracle output."""
        on_target_indices: list[int] = []
        offset = 0
        for item in metadata:
            num_outputs = int(item["n_objective_tracks"])
            sparsity_mode = item.get("sparsity_mode", "ignore")
            if sparsity_mode == "ignore":
                local_indices = list(range(num_outputs))
            elif sparsity_mode == "zero":
                local_indices = [
                    int(index) for index in item.get("on_target_prediction_indices", item.get("track_indices", []))
                ]
            else:
                msg = f"generation_objective does not support sparsity_mode={sparsity_mode!r}"
                logger.error(msg)
                raise ValueError(msg)
            if any(index < 0 or index >= num_outputs for index in local_indices):
                msg = f"objective track indices must be within [0, {num_outputs - 1}]"
                logger.error(msg)
                raise ValueError(msg)
            on_target_indices.extend(offset + index for index in local_indices)
            offset += num_outputs
        return on_target_indices

    def generate(self, target_indices: int | list | None = None) -> dict[str, Any]:
        """Run the full Ledidi sequence-design workflow.

        Returns:
            Dict with original/designed sequences, predictions, history, etc.
            ``candidate_order`` says how ``designed_sequences`` is ordered:
            :data:`CANDIDATE_ORDER_RANK` when ``generation_objective`` scored every
            candidate and they are sorted best first, otherwise
            :data:`CANDIDATE_ORDER_SAMPLE` for draws in the order they were taken.
            The saved filenames and headers use the same word.
            Tensors the generator returns, directly or inside dicts, lists and
            tuples, are detached and on the CPU whichever device ran the search;
            ``generation_params["device"]`` names that device, including its
            index. Other objects keep their tensors where they are: optimizer
            components in ``generation_params["method_params"]``, such as a live
            output loss, stay on that device, and custom objects in provider
            metadata are returned as the provider supplied them.
        """
        configured_device = self.device
        device = torch.device(
            configured_device if configured_device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if device.type == "cuda" and device.index is None:
            # Record the GPU that actually runs the search, not whichever is current later.
            device = torch.device("cuda", torch.cuda.current_device())
        logger.info("Device: %s", device)
        with execution_randomness(self.seed, device) as randomness:
            return self._generate(target_indices, randomness, device)

    def _generate(
        self, target_indices: int | list | None, randomness: dict[str, Any], device: torch.device
    ) -> dict[str, Any]:
        """Execute after the randomness contract has been captured."""
        logger.info("Starting sequence generation workflow...")
        if wandb.run:
            logger.info(sequence_upload_notice(self.upload_sequences))
        elif self.upload_sequences:
            logger.warning("upload_sequences is true but no W&B run is active; nothing will be uploaded.")

        # self.models and self.target_configs are already normalised to lists
        models = self.models
        configs = [dict(config) for config in self.target_configs]

        if len(models) != len(configs):
            msg = (
                f"Number of models ({len(models)}) must match number of target_configs ({len(configs)}). "
                "Pass either a single target_config (shared by all models) or one per model."
            )
            logger.error(msg)
            raise ValueError(msg)

        # Resolve stochastic fill before the first oracle call. BaseModel's implicit
        # fill otherwise seeds from entropy, independently of the experiment streams.
        from regrex.utils.fill_strategies import FillConfig

        for index, (model, config) in enumerate(zip(models, configs, strict=True)):
            fill = _coerce_fill_config(config.get("fill"))
            if fill is None and isinstance(model, BaseModel):
                fill = FillConfig(strategy=config.get("padding_mode", "random"))
                config["padding_mode"] = "random"
            if fill is not None:
                config["fill"] = (
                    replace(fill, seed=stream_seed(randomness, f"oracle-{index}-fill")) if fill.seed is None else fill
                )

        # Move all models to device
        for i, m in enumerate(models):
            models[i] = m.to(device)
            models[i].eval()

        # Log GPU info
        if device.type == "cuda":
            n_gpus = torch.cuda.device_count()
            logger.info(f"Available GPUs: {n_gpus}")
            if n_gpus > 1:
                logger.info("Multi-GPU support will be enabled for oracle")
                # Suggest batch size for multi-GPU
                current_batch_size = self.method_params.get("batch_size", 16)
                if current_batch_size < n_gpus * 8:
                    suggested_batch_size = n_gpus * 16
                    logger.warning(
                        f"Current batch_size ({current_batch_size}) may be too small for {n_gpus} GPUs. "
                        f"Consider increasing to {suggested_batch_size} for better GPU utilization."
                    )

        X = provider_sequences(self.sequence_provider, randomness, "reference").to(device)  # natural sequence A
        source_mask = self.sequence_provider.get_content_mask()
        if source_mask is None:
            encoded_mask = torch.as_tensor(one_hot_to_indices(X.permute(0, 2, 1)) != PADDING_INDEX, device=device)
            if not encoded_mask.all():
                source_mask = encoded_mask
        if source_mask is not None:
            source_mask = source_mask.to(device)
        initialization = (
            X
            if self.initialization_sequence_provider is None
            else provider_sequences(self.initialization_sequence_provider, randomness, "initialization").to(device)
        )
        edit_accounting = EditAccounting(X, content_mask=source_mask)
        content_mask = edit_accounting.valid_position_mask.unsqueeze(0)
        edit_accounting.diagnostics(initialization, initialization)
        initialization.requires_grad = True

        design_length = X.shape[2]
        logger.info(f"Design sequence length: {design_length} bp")

        # Validate input_mask indices against actual sequence length
        input_mask = self.method_params.get("input_mask")
        if input_mask:
            validate_protected_positions(input_mask, design_length)

        # Build per-model oracles and prepare combined target
        per_model_oracles: list[DesignOracle] = []
        all_y_bars: list[torch.Tensor] = []
        all_metadata: list[dict] = []

        for model_i, config_i in zip(models, configs, strict=True):
            if "track_targets" in config_i or "target_names" in config_i:
                tracks_i, y_bar_i, meta_i = self._prepare_target_from_names(device, model=model_i, config=config_i)
            else:
                tracks_i, y_bar_i, meta_i = self._prepare_target_from_indices(device, config=config_i, model=model_i)

            per_model_oracles.append(
                DesignOracle(
                    model=model_i,
                    target_tracks=tracks_i,
                    reduce=config_i.get("reduce", "mean"),
                    padding_mode=config_i.get("padding_mode", "random"),
                    species=config_i.get("species", "human"),
                    fill=_coerce_fill_config(config_i.get("fill")),
                    source_mask=source_mask,
                )
            )
            all_y_bars.append(y_bar_i)
            all_metadata.append(meta_i)

        threshold_free_modes = [bool(metadata.get("targets_derived_from_model", False)) for metadata in all_metadata]
        if any(threshold_free_modes) and not all(threshold_free_modes):
            msg = (
                "generation_objective does not support mixing threshold-free target_names "
                "with valued target configurations across models"
            )
            logger.error(msg)
            raise ValueError(msg)

        sparsity_modes = {metadata.get("sparsity_mode", "ignore") for metadata in all_metadata}
        if self.generation_objective is not None and len(sparsity_modes) > 1:
            msg = "generation_objective does not support mixing sparsity_mode='ignore' and 'zero' across models"
            logger.error(msg)
            raise ValueError(msg)

        # Always wrap in MultiModelDesignOracle for uniform handling
        # (single model is just a list of length 1)
        if len(per_model_oracles) > 1:
            logger.info(f"Using {len(models)} models for multi-model oracle")
        oracle = MultiModelDesignOracle(per_model_oracles)
        self._method.check_oracle(oracle)
        y_bar = torch.cat(all_y_bars, dim=1)  # (1, total_n_tracks)
        target_metadata: list[dict] = all_metadata

        # Wrap oracle with logging for real-time tracking
        oracle_wrapped: torch.nn.Module = oracle
        if wandb.run:
            oracle_wrapped = LoggingWrapper(
                oracle=oracle,
                original_sequence=X,
                content_mask=content_mask,
                log_every_n=10,  # Log every 10 forward passes
                log_sequences=True,
            )
            logger.info("Enabled real-time optimization logging")

        # Get original predictions (oracle handles padding)
        with torch.no_grad():
            y_orig = oracle(X).to(device)  # (1, n_tracks)
            y_initial = y_orig if self.initialization_sequence_provider is None else oracle(initialization).to(device)

        logger.info(f"Original predictions: {y_orig.squeeze().cpu().numpy()}")
        if self.initialization_sequence_provider is not None:
            logger.info(f"Initialization predictions: {y_initial.squeeze().cpu().numpy()}")

        # make sure y_bar is same shape as y_orig
        if y_bar.shape[1] != y_orig.shape[1]:
            msg = (
                f"Target shape {y_bar.shape} does not match oracle output shape {y_orig.shape}. "
                f"Check track specification."
            )
            logger.error(msg)
            raise ValueError(msg)

        objective = self.generation_objective
        targets_derived_from_model = False
        prepared_objective_loss = None
        if objective is not None:
            objective = objective.to(device)
            prepared_objective_loss = _PreparedObjectiveLoss(
                objective,
                baseline=y_initial,
                on_target_indices=self._objective_on_target_indices(target_metadata),
            )
            targets_derived_from_model = any(item.get("targets_derived_from_model", False) for item in target_metadata)

        if not targets_derived_from_model:
            logger.info(f"Target predictions: {y_bar.squeeze().cpu().numpy()}")

        # The method's own adapter adds what only it needs; these two belong to the run.
        parameters = dict(self.method_params)
        parameters.update(max_iter=self.max_iter, device=device)

        # Keep optimizer iterations separate from W&B's monotonically increasing step.
        if wandb.run:
            wandb.run.define_metric("generation_realtime__*", step_metric="generation_realtime__iteration")

        # Create callback for real-time loss logging
        def loss_callback(
            iteration,
            input_loss,
            output_loss,
            total_loss,
            mean_edits,
            n_iter_wo_improvement,
            loss_diagnostics=None,
        ):
            """Callback to log losses and edit count in real-time during optimization."""
            if wandb.run:
                metrics = {
                    "generation_realtime__iteration": iteration,
                    "generation_realtime__input_loss": input_loss,
                    "generation_realtime__output_loss": output_loss,
                    "generation_realtime__total_loss": total_loss,
                    "generation_realtime__mean_edits": mean_edits,
                    "generation_realtime__patience_used": n_iter_wo_improvement,
                }
                if loss_diagnostics is not None:
                    metrics.update({f"generation_realtime__{name}": value for name, value in loss_diagnostics.items()})
                wandb.log(metrics)

        outcome = self._method.run(
            GeneratorSetup(
                oracle=oracle,
                logged_oracle=oracle_wrapped,
                initialization=initialization,
                reference=X,
                targets=y_bar,
                objective=prepared_objective_loss,
                loss_balance=self.loss_balance,
                content_mask=content_mask,
                protected_positions=input_mask or [],
                seed=self.seed,
                max_edits=self.max_edits,
                max_edit_fraction=self.hard_edit_budget_fraction,
                parameters=parameters,
                device=device,
                staged=self.initialization_sequence_provider is not None,
                callback=loss_callback,
            )
        )
        X_bar = outcome.candidates.to(device)
        history = outcome.history
        # What the method actually ran with, recorded as this run's method_params.
        method_params_with_history = outcome.effective_parameters
        hard_budget: HardEditBudget | None
        X_bar, hard_budget = edit_accounting.apply_hard_budget(
            X_bar,
            self.hard_edit_budget_fraction,
            max_edits=self.max_edits,
        )

        # Log how many sequences were generated
        n_sequences = X_bar.shape[0]
        if n_sequences > 1:
            logger.info(f"Generated {n_sequences} sequences (keeping all)")

        logger.info(f"Optimized sequence shape: {X_bar.shape}")

        # Get final predictions in batches to avoid OOM for large models/many sequences
        inference_batch_size = self.method_params.get("batch_size", 16)
        if not isinstance(inference_batch_size, int) or inference_batch_size <= 0:
            msg = f"method_params.batch_size must be a positive int, got {inference_batch_size!r}"
            logger.error(msg)
            raise ValueError(msg)

        with torch.inference_mode():
            y_hat = torch.cat(
                [oracle(chunk).to(device) for chunk in torch.split(X_bar, inference_batch_size)],
                dim=0,
            )

        # Scoring finished candidates and putting them in an order live in
        # regrex.generating.evaluation. The objective stays here because it is what
        # Ledidi optimized; judging the result of that optimization is a separate job.
        scores = None
        # Without an objective nothing scores the candidates, so they stay in draw order.
        candidate_order = CANDIDATE_ORDER_SAMPLE
        candidate_ranking = None
        if prepared_objective_loss is not None:
            scores = score_candidates(
                prepared_objective_loss,
                y_hat,
                y_bar,
                loss_balance=self.loss_balance,
                edit_fractions=(
                    None
                    if self.loss_balance is None
                    else edit_accounting.edit_counts(X_bar).to(y_hat.dtype) / design_length
                ),
            )
            candidate_order = CANDIDATE_ORDER_RANK
            ranking = rank_candidates(scores)
            # Keep the permutation: sorting otherwise discards which draw each
            # candidate came from, and that is the only order that never changes.
            candidate_ranking = ranking.detach().cpu()
            X_bar, y_hat, scores, hard_budget = reorder(
                ranking,
                sequences=X_bar,
                predictions=y_hat,
                scores=scores,
                budget=hard_budget,
            )

        objective_losses = None if scores is None else scores.objective_losses
        objective_component_losses = None if scores is None else scores.component_losses
        candidate_loss_contributions = None if scores is None else scores.contributions

        leader = "best" if candidate_order == CANDIDATE_ORDER_RANK else f"{CANDIDATE_ORDER_SAMPLE} 1"
        logger.info(f"Final predictions ({leader}): {y_hat[0].squeeze().cpu().numpy()}")
        if y_hat.shape[0] > 1:
            logger.info(f"All {y_hat.shape[0]} final predictions, ordered by {candidate_order}:")
            for i in range(y_hat.shape[0]):
                logger.info(f"  {candidate_order} {i + 1}: {y_hat[i].cpu().numpy()}")

        # Package results
        improvements = y_hat - y_orig

        # Compute all-track predictions if needed
        all_predictions_original = None
        all_predictions_designed = None
        if all(oracle.target_tracks is None for oracle in per_model_oracles):
            # Oracles already return all model tracks
            all_predictions_original = y_orig
            all_predictions_designed = y_hat
        elif self.log_all_predictions and len(models) == 1:
            # Need separate oracle call for all tracks (single-model only)
            per_model_track_names = self._get_all_track_names()
            if any(per_model_track_names):
                oracle_all = DesignOracle(
                    model=models[0],
                    target_tracks=None,
                    reduce=configs[0].get("reduce", "mean"),
                    padding_mode=configs[0].get("padding_mode", "random"),
                    species=configs[0].get("species", "human"),
                    fill=_coerce_fill_config(configs[0].get("fill")),
                    source_mask=source_mask,
                )
                # Reporting all tracks must use the same experimental context,
                # including unseeded fills captured by the optimization oracle.
                oracle_all._fill_template = per_model_oracles[0]._fill_template
                with torch.no_grad():
                    all_predictions_original = oracle_all(X).to(device)
                    all_predictions_designed = torch.cat(
                        [oracle_all(chunk).to(device) for chunk in torch.split(X_bar, inference_batch_size)],
                        dim=0,
                    )
                logger.info(f"Computed all-track predictions: {all_predictions_designed.shape}")

        # Report cumulative edits from A and stage-local edits from B.
        n_sequences = X_bar.shape[0]
        edit_diagnostics = edit_accounting.diagnostics(initialization, X_bar)
        edit_counts = edit_diagnostics.cumulative_counts.cpu()
        designed_indices = X_bar.argmax(dim=1).cpu()  # (n_seqs, design_length)
        logger.info(f"Edit counts vs original: {edit_counts.numpy()}")

        # Compute sequence composition
        original_stats = compute_sequence_stats(X)
        designed_stats = [compute_sequence_stats(X_bar[i]) for i in range(n_sequences)]
        logger.info(f"Original GC content: {original_stats['gc_content']:.3f}")
        for i, ds in enumerate(designed_stats):
            logger.info(f"  Designed {i + 1} GC content: {ds['gc_content']:.3f}")

        # Compute pairwise edit counts between designed sequences
        pairwise_edit_counts = None
        if n_sequences > 1:
            pairwise_edit_counts = torch.zeros(n_sequences, n_sequences, dtype=torch.long)
            for i in range(n_sequences):
                for j in range(i + 1, n_sequences):
                    edits = (designed_indices[i] != designed_indices[j]).sum().item()
                    pairwise_edit_counts[i, j] = edits
                    pairwise_edit_counts[j, i] = edits

        # Extract sequence snapshots if logging wrapper was used
        sequence_snapshots = None
        if isinstance(oracle_wrapped, LoggingWrapper):
            sequence_snapshots = oracle_wrapped.sequence_snapshots
            logger.info(f"Captured {len(sequence_snapshots)} sequence snapshots during optimization")

        # Read after the optimization, not before: an oracle materializes its window
        # on the first forward pass, and holds that one for the rest of the run.
        fill_context = oracle.fill_context() if self.record_fill_context else None

        results = {
            "prediction_track_names": self._prediction_track_names(per_model_oracles),
            "original_sequences": X,
            "initialization_sequences": initialization,
            "designed_sequences": X_bar,
            "fill_context": fill_context,
            "candidate_order": candidate_order,
            "candidate_ranking": candidate_ranking,
            "original_predictions": y_orig,
            "initialization_predictions": y_initial,
            "designed_predictions": y_hat,
            "target_predictions": None if targets_derived_from_model else y_bar,
            "improvements": improvements,
            "stage_improvements": y_hat - y_initial,
            "all_predictions_original": all_predictions_original,
            "all_predictions_designed": all_predictions_designed,
            "edit_counts": edit_counts,
            "cumulative_edit_counts": edit_counts,
            "cumulative_edit_fractions": edit_diagnostics.cumulative_fractions.cpu(),
            "stage_edit_counts": edit_diagnostics.stage_counts.cpu(),
            "stage_edit_fractions": edit_diagnostics.stage_fractions.cpu(),
            "pairwise_edit_counts": pairwise_edit_counts,
            "original_stats": original_stats,
            "designed_stats": designed_stats,
            "optimization_history": history,
            "sequence_snapshots": sequence_snapshots,
            "sequence_metadata": self.sequence_provider.get_metadata(),
            "initialization_sequence_metadata": (
                None
                if self.initialization_sequence_provider is None
                else self.initialization_sequence_provider.get_metadata()
            ),
            "target_metadata": target_metadata,
            "model_info": {
                "design_length": design_length,
                "model_class": [m.__class__.__name__ for m in self.models],
            },
            "method": self.method,
            "content_mask": content_mask,
            "method_stop_reason": history.get("stop_reason") if isinstance(history, dict) else None,
            "generation_params": {
                "method": self.method,
                "max_iter": self.max_iter,
                "device": str(device),
                "max_edits": self.max_edits,
                "seed": self.seed,
                "target_configs": configs,
                "randomness": randomness,
                "method_params": {
                    key: value for key, value in method_params_with_history.items() if key not in {"max_iter", "device"}
                },
                "hard_edit_budget_fraction": self.hard_edit_budget_fraction,
            },
        }

        if hard_budget is not None:
            results["hard_edit_budget"] = {
                "fraction": hard_budget.fraction,
                "max_edits": hard_budget.max_edits,
                "allowance": hard_budget.allowance,
                "candidate_counts": hard_budget.candidate_counts.cpu(),
                "feasible": hard_budget.feasible.cpu(),
                "retained_indices": hard_budget.retained_indices.cpu(),
            }
        else:
            results["hard_edit_budget"] = None

        if objective_losses is not None:
            results["targets_derived_from_model"] = targets_derived_from_model
            results["objective_losses"] = objective_losses
            results["objective_component_losses"] = objective_component_losses
            # The number the candidates were actually ordered by. It equals the
            # objective loss only when no composition priced edits in, so it is
            # reported rather than left to be re-derived from the other two.
            results["candidate_ranking_loss"] = scores.ranking_loss
        if candidate_loss_contributions is not None:
            results["candidate_loss_contributions"] = candidate_loss_contributions
        if self.loss_balance is not None:
            results["generation_params"]["loss_balance"] = {
                "output_weight": self.loss_balance.output_weight,
                "edit_budget_fraction": self.loss_balance.edit_budget_fraction,
            }

        logger.info("Generation complete!")
        logger.info(f"  Per-track improvements: {improvements.squeeze().cpu().numpy()}")
        for i in range(n_sequences):
            edit_pct = 100.0 * edit_counts[i].item() / design_length
            logger.info(f"  Seq {i + 1}: {edit_counts[i].item()} edits ({edit_pct:.1f}% of {design_length} bp)")

        # Results leave on the CPU whatever device ran the search, so callers and
        # writers never depend on where the oracle happened to execute.
        results = _tensors_on_cpu(results)

        # The entry-state digest identifies stochastic execution; the realized values
        # also distinguish providers/models with independently owned random generators.
        results["generation_params"]["realization"] = content_fingerprint(
            {
                "sequences": results["designed_sequences"],
                "predictions": results["designed_predictions"],
            }
        )
        # Save sequences to disk
        save_paths = save_sequences(results, self._output_context())
        save_paths.update(self._save_run_record(results, produced=save_paths))
        results["save_paths"] = save_paths
        for run_index, run_history in enumerate(history_runs(history)):
            log_optimization_history(run_history, run_index=run_index)
        if wandb.run:
            self.log_results(results)

        return results

    def _compute_target(
        self, y_orig: torch.Tensor, target_improvement: torch.Tensor, target_indices=None
    ) -> torch.Tensor:
        return y_orig + target_improvement

    def _get_all_track_names(self, *, qualify_duplicates: bool = False) -> list[list[str]]:
        """Get track names from every model for the configured species.

        Returns one inner list per model so that per-model namespaces stay
        separate.  Callers that need a flat list can use
        ``[n for names in result for n in names]``.

        Returns:
            List of per-model track-name lists.

        Raises:
            ValueError: If any model does not expose ``target_names``.
        """
        per_model_names: list[list[str]] = []
        for model, config in zip(self.models, self.target_configs, strict=True):
            if not hasattr(model, "target_names"):
                msg = (
                    f"Model {model.__class__.__name__} does not have 'target_names' attribute. "
                    "All models must expose target_names for track-name resolution."
                )
                logger.error(msg)
                raise ValueError(msg)
            names = model.target_names
            if isinstance(names, dict):
                species = config.get("species", "human")
                names = names.get(species, [])
            per_model_names.append(list(names))
        if qualify_duplicates and any(
            count > 1 for count in Counter(name for names in per_model_names for name in names).values()
        ):
            return [[f"model_{index + 1}/{name}" for name in names] for index, names in enumerate(per_model_names)]
        return per_model_names

    def _prediction_track_names(self, oracles: Sequence[DesignOracle]) -> list[str] | None:
        """Name the prediction axis the way the oracles actually produce it.

        Each oracle contributes the tracks it was *asked* for, in that order —
        not every track its model predicts. A run designing for ``cellC`` alone
        records a one-column prediction, so handing the writer the model's whole
        track list made the count disagree and the column reopen as ``track0``,
        losing the biological label the run was about.

        A name two oracles both predict is qualified with the oracle it came
        from: those are different numbers from different models, and one column
        cannot stand for both.

        Returns ``None`` when a model names no tracks at all, so positional
        labels stay the honest answer rather than a half-invented one.
        """
        per_oracle: list[list[str]] = []
        for oracle, names in zip(oracles, self._get_all_track_names(qualify_duplicates=True), strict=True):
            if not names:
                return None
            selected = names if oracle.target_tracks is None else [names[index] for index in oracle.target_tracks]
            per_oracle.append([str(name) for name in selected])

        return [name for names in per_oracle for name in names]

    def _output_context(self) -> RunOutputContext:
        """What this run's writers and reporting need to know about it."""
        return RunOutputContext(
            output_path=self.output_path,
            per_model_track_names=self._get_all_track_names(),
            qualified_track_names=self._get_all_track_names(qualify_duplicates=True),
            log_all_predictions=self.log_all_predictions,
        )

    def log_results(self, results: dict[str, Any]) -> None:
        """Report this run to W&B when a run is active; see :mod:`regrex.generating._reporting`."""
        report_run_to_wandb(results, self._output_context(), upload_sequences=self.upload_sequences)

    def _record_config(self, results: dict[str, Any]) -> dict[str, Any]:
        """Return the configuration to record for this run.

        A run composed by the CLI records the configuration Hydra composed. A run
        constructed directly has no such document, so what is recorded has to be
        assembled from what decided the design: the generation parameters, the
        objective that ranked the candidates, the sequences the run started from
        and the weights its oracles carried. Descriptive metadata alone is not
        enough — two runs starting from different sequences, or scored by different
        objectives, would otherwise share one identity and merge in a collection.

        ``replay`` states what this record cannot reconstruct, rather than leaving
        a reader to infer that from what is missing.

        Whichever document is recorded, it carries the canonical settings block
        under :data:`SETTINGS_KEY`. That block is what a reader reads: the two
        paths spell their own documents differently, so describing a run from
        either one means describing it from something neither of them invented.
        """
        if self.run_config is not None:
            config = dict(self.run_config)
            if SETTINGS_KEY in config:
                config["generation_provenance"] = config[SETTINGS_KEY]
            config[SETTINGS_KEY] = self._composed_settings(results)
            return config
        config = dict(results["generation_params"])
        config[SETTINGS_KEY] = self._composed_settings(results)
        config["model_info"] = results["model_info"]
        config["sequence_metadata"] = results["sequence_metadata"]
        config["generation_objective"] = self.generation_objective
        config["initialization_sequence_metadata"] = results["initialization_sequence_metadata"]
        config["replay"] = {
            "source": "direct",
            "unavailable": [
                "models: borrowed live modules, identified here by a digest of their weights, not by a "
                "configuration that could rebuild them",
                "sequence_provider: identified by the sequences it served, not by a configuration",
            ],
        }
        return config

    def _composed_settings(self, results: dict[str, Any]) -> dict[str, Any]:
        """The canonical settings block for this run; see :func:`composed_settings`."""
        supplied = (self.run_config or {}).get(SETTINGS_KEY, {})
        declared_oracles = supplied.get("oracles", []) if isinstance(supplied, Mapping) else []
        declarations = [entry.get("checkpoint") for entry in declared_oracles]
        source_index = 0
        content_mask = None
        if isinstance(self.sequence_provider, SequenceDataProvider):
            source_index = self.sequence_provider.index
            content_mask = self.sequence_provider.seq_data[source_index].content_mask[0]
        settings = composed_settings(
            method=self.method,
            models=self.models,
            target_configs=results["generation_params"]["target_configs"],
            target_metadata=results["target_metadata"],
            declarations=declarations,
            objective=self.generation_objective,
            sequences=getattr(self.sequence_provider, "seq_data", results.get("original_sequences")),
            initialization=results.get("initialization_sequences"),
            index=source_index,
            content_mask=content_mask,
        )
        # Persist values, including large track vectors, rather than tensor digests.
        settings["prediction_track_names"] = results["prediction_track_names"]
        settings["original_predictions"] = results["original_predictions"].detach().cpu().tolist()
        settings["initialization_predictions"] = results["initialization_predictions"].detach().cpu().tolist()
        # Reference and initialization digests can use different encodings, so
        # unequal digests alone cannot tell a reader whether this run was staged.
        settings["input"]["separate_initialization"] = self.initialization_sequence_provider is not None
        parameters = results["generation_params"]
        settings["max_iter"] = parameters["max_iter"]
        # Replay follows the request: null keeps automatic selection, so a record
        # written on a GPU host still replays where no GPU is visible.
        settings["device"] = None if self.device is None else str(self.device)
        settings["executed_device"] = parameters["device"]
        settings["method_params"] = parameters["method_params"]
        settings["max_edits"] = parameters["max_edits"]
        settings["hard_edit_budget_fraction"] = parameters["hard_edit_budget_fraction"]
        settings["loss_balance"] = parameters.get("loss_balance")
        settings["randomness"] = parameters["randomness"]
        settings["realization"] = results["generation_params"]["realization"]

        source_selection = getattr(self.sequence_provider, "source_selection", None)
        if source_selection is not None:
            settings["input"]["source_selection"] = source_selection
        return settings

    @staticmethod
    def _wandb_pointer() -> dict[str, Any] | None:
        """Identify the active W&B run, if any, as ids rather than a live object."""
        run = wandb.run
        if run is None:
            return None
        pointer = {"run_id": run.id, "project": run.project, "entity": run.entity}
        url = getattr(run, "url", None)
        if url:
            pointer["url"] = url
        return pointer

    def _save_run_record(self, results: dict[str, Any], *, produced: Mapping[str, Any]) -> dict[str, str]:
        """Write the durable record of this run beside the FASTA report.

        Runs after the sequences are saved, so a failure here cannot cost a
        completed design: the FASTA and candidate files are already on disk. It
        is deliberately not guarded — a reproducibility record that goes missing
        without saying so is worse than a visible failure.
        """
        config = self._record_config(results)
        run_id = run_id_for(config)
        # The names of the axis the run predicted on, which is the tracks each
        # oracle was asked for — not every track the models can predict.
        track_names = results.get("prediction_track_names")

        written = write_run_record(
            self.output_path,
            config=config,
            run_id=run_id,
            candidates=build_candidate_table(results, run_id=run_id, track_names=track_names),
            loss_history=build_loss_history(results),
            wandb_info=self._wandb_pointer(),
            fill_context=results.get("fill_context"),
            also_produced=[str(path) for path in flat_paths(produced)],
        )
        results["run_id"] = run_id
        return {f"record_{name}": str(path) for name, path in written.items()}
