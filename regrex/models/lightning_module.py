"""
Base Lightning module for all sequence-to-function models.

All model architectures (Enformer, DilatedCNN, etc.) use this single
Lightning module.  The underlying ``nn.Module`` is built via
``hydra.utils.instantiate`` on the ``model_config`` dict, which must
contain a ``_target_`` key pointing to the model factory function.

Metrics
-------
Two separate metric lists are instantiated from config
(``conf/metrics/<model>.yaml``):

``train_metrics_config``
    Metrics logged per step during training.  Typically a single Pearson
    correlation variant:
    :class:`~regrex.training.metrics.PearsonCorrPerSequencePerTarget`
    for multi-bin models (Enformer) or
    :class:`~regrex.training.metrics.PearsonCorrMeanAcrossBatchPerTarget`
    for scalar-output models (DilatedCNN with GAP).

``val_metrics_config``
    Full epoch-level metrics logged at the end of every validation epoch.
    Metrics whose ``is_per_target`` attribute is ``True`` (Pearson variants)
    produce a ``(C,)`` tensor; the module logs both the per-target values
    (``val__corr__{name}``) and the scalar mean (``val__corr``).  All other
    metrics are logged as scalars using their ``log_key`` attribute.

For multi-species runs each species gets its own set of metric instances
so that accumulation is independent.  Log keys include the species name,
e.g. ``train__corr__human``, ``val__corr__mouse__track1``.
"""

import copy
from typing import Any, Literal, cast

import hydra
import lightning as L
import torch
import torch.nn as nn
from omegaconf import ListConfig, OmegaConf
from torch.optim.lr_scheduler import ReduceLROnPlateau

from regrex.models.base import BaseModel
from regrex.training.batch_utils import (
    process_multi_batch,
    process_single_batch,
)
from regrex.training.metrics import load_track_label_map, parse_assay_groups
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _to_plain(obj: object) -> Any:
    """Convert OmegaConf containers to plain Python types; pass others through."""
    if OmegaConf.is_config(obj):
        return OmegaConf.to_container(obj, resolve=True)
    return obj


class BaseLightningModule(L.LightningModule):
    """
    Shared Lightning module for training any sequence-to-function model.

    Handles single-species and multi-species modes.
    The underlying ``nn.Module`` is built via ``hydra.utils.instantiate``
    on the ``model_config`` dict, which must contain a ``_target_`` key
    pointing to the model factory function.
    """

    def __init__(
        self,
        mode: Literal["single-species", "multi-species", "cross-species"],
        species: str | list[str],
        target_names: list[str] | dict[str, list[str]],
        model_config: dict,
        optimizer_config: dict,
        scheduler_config: dict,
        loss_fn_config: dict,
        learning_rate: float,
        train_metrics_config: list[dict],
        val_metrics_config: list[dict],
        per_track_logging_threshold: int = 20,
        assay_group_n_tokens: int = 1,
        assay_group_re: str | None = None,
        assay_group_label_table: str | list[str] | None = None,
        finetuning_config: dict | None = None,
    ):
        super().__init__()
        self.save_hyperparameters(
            ignore=[
                "model_config",
                "optimizer_config",
                "scheduler_config",
                "loss_fn_config",
                "train_metrics_config",
                "val_metrics_config",
                "finetuning_config",
                "species",
                "target_names",
            ]
        )
        # Save configs as plain Python dicts so torch.load(weights_only=True) can deserialize them.
        self.hparams.update(
            {
                "model_config": _to_plain(model_config),
                "optimizer_config": _to_plain(optimizer_config),
                "scheduler_config": _to_plain(scheduler_config),
                "loss_fn_config": _to_plain(loss_fn_config),
                "train_metrics_config": _to_plain(train_metrics_config),
                "val_metrics_config": _to_plain(val_metrics_config),
                "finetuning_config": _to_plain(finetuning_config),
                "species": [species] if isinstance(species, str) else list(_to_plain(species)),
                "target_names": _to_plain(target_names),
                "assay_group_label_table": _to_plain(assay_group_label_table),
            }
        )

        self.learning_rate = learning_rate
        self.per_track_logging_threshold = per_track_logging_threshold
        self.assay_group_n_tokens = assay_group_n_tokens
        self.assay_group_re = assay_group_re
        # Paths (not the resolved dict) are the hyperparameter, so checkpoints stay small.
        # Loading is best-effort: if the label table cannot be resolved (e.g. when a
        # checkpoint is loaded on a machine where the original path no longer exists),
        # grouping silently degrades to regex/token fallbacks or a single "all" bucket.
        self.assay_group_label_map: dict[str, str] | None
        if assay_group_label_table is not None:
            try:
                self.assay_group_label_map = load_track_label_map(assay_group_label_table)
            except (FileNotFoundError, OSError) as exc:
                logger.warning(
                    "Could not load assay_group_label_table=%r (%s); assay grouping will fall back to regex/tokens.",
                    assay_group_label_table,
                    exc,
                )
                self.assay_group_label_map = None
        else:
            self.assay_group_label_map = None
        # Assay grouping is resolved once per track-name list; regrouping every step would
        # re-run one regex per track (thousands for Enformer/Borzoi) inside the training loop.
        self._assay_group_cache: dict[str, dict[str, list[int]]] = {}
        self.mode = mode
        self.species = species if isinstance(species, (list, ListConfig)) else [species]

        # Finetuning mode: load pretrained model, optionally adapt it, apply freezing
        if finetuning_config is not None:
            self.model: BaseModel = self._build_finetuning_model(finetuning_config, target_names)
        else:
            # Training from scratch: build model via Hydra instantiate
            # The model_config must contain _target_ pointing to the factory.
            # target_names (and species_list for Enformer) are injected as overrides.
            # _convert_="all" ensures Hydra passes plain Python dicts/lists,
            # not OmegaConf DictConfig/ListConfig, to the factory function.
            # _recursive_=False prevents Hydra from eagerly instantiating nested
            # _target_ dicts (e.g. BatchNorm1d, Dropout configs in DilatedCNN)
            # before the factory can inject required args like num_features.
            self.model = hydra.utils.instantiate(
                model_config,
                target_names=target_names,
                species_list=self.species,
                _convert_="all",
                _recursive_=False,
            )

        # Copy configs so Hydra doesn't mutate them later
        self.optimizer_config = copy.deepcopy(optimizer_config)
        self.scheduler_config = copy.deepcopy(scheduler_config)

        # Instantiate loss function
        self.loss_fn = hydra.utils.instantiate(loss_fn_config)

        # Instantiate metrics — all share the same update(preds, target, mask)
        # signature with (B, L, C) tensors, making them interchangeable.
        if self.mode in ("multi-species", "cross-species"):
            # Separate metric instances per species so each accumulates independently.
            self.train_metrics_per_species = nn.ModuleDict(
                {sp: nn.ModuleList([hydra.utils.instantiate(m) for m in train_metrics_config]) for sp in self.species}
            )
            self.val_metrics_per_species = nn.ModuleDict(
                {sp: nn.ModuleList([hydra.utils.instantiate(m) for m in val_metrics_config]) for sp in self.species}
            )
        else:
            self.train_metrics = nn.ModuleList([hydra.utils.instantiate(m) for m in train_metrics_config])
            self.val_metrics = nn.ModuleList([hydra.utils.instantiate(m) for m in val_metrics_config])

        # Per-step per-target accumulation (used by CorrelationScatterCallback).
        # Collection is gated: it's only populated when a callback opts in via
        # `enable_per_target_history()`, so default training runs don't pay for
        # per-step device→host copies of (C,) tensors.
        self._collect_per_target_history: bool = False
        self._train_step_per_target: dict[str, dict[str, list[torch.Tensor]]] = {sp: {} for sp in self.species}
        self._latest_train_per_target: dict[str, dict[str, torch.Tensor]] = {}
        self._latest_val_per_target: dict[str, dict[str, torch.Tensor]] = {}

    def enable_per_target_history(self) -> None:
        """Opt in to per-step per-target CPU accumulation.

        Callbacks that need the epoch-level per-target correlation vectors
        (see :class:`~regrex.training.callbacks.correlation_scatter.CorrelationScatterCallback`)
        must call this in their ``setup`` hook. Default training runs skip the
        accumulation entirely.
        """
        self._collect_per_target_history = True

    def _build_finetuning_model(
        self,
        finetuning_config: dict,
        target_names: list[str] | dict[str, list[str]],
    ) -> BaseModel:
        """
        Build model for finetuning mode.

        Loads a pretrained model, optionally applies an adapter, and applies freezing.

        Args:
            finetuning_config: Dict with keys:
                - pretrained_model: config for loading pretrained model
                - adapter: optional config for changing the prediction interface
                - freezing: config for freezing (freeze_groups or unfreeze_groups)
            target_names: Target names for the new head

        Returns:
            Model ready for finetuning
        """
        from regrex.models.head_adapters import get_adapter_for_model
        from regrex.training.freezing import apply_freezing_config

        logger.info("Building model for finetuning mode")

        # 1. Load pretrained model
        pretrained_config = finetuning_config.get("pretrained_model", {})
        if not pretrained_config:
            raise ValueError("finetuning_config must contain 'pretrained_model' section")

        # Load via checkpoint utils
        pretrained_model = hydra.utils.instantiate(pretrained_config, _convert_="all")

        if not hasattr(pretrained_model, "forward"):
            raise ValueError(
                f"Pretrained model loading returned {type(pretrained_model)}, expected a model with forward() method"
            )

        logger.info(f"Loaded pretrained model: {type(pretrained_model).__name__}")

        # 2. Validate the single-species output contract
        if isinstance(target_names, dict):
            raise NotImplementedError(
                "Finetuning with mode='multi-species' is not yet supported. "
                "Current adapters (EnformerAdapter, BorzoiAdapter, GenericHeadAdapter) produce a "
                "single tensor output, but process_multi_batch expects model(seq) to return a "
                "dict keyed by species. Use mode='single-species' for finetuning."
            )
        num_tracks = len(target_names)

        # 3. Adapt only when the prediction interface needs to change. With no
        # adapter, preserve the loaded module and every pretrained parameter exactly.
        adapter_config = finetuning_config.get("adapter")
        if adapter_config:
            model_type = adapter_config.get("model_type", "generic")
            adapter_kwargs = {k: v for k, v in adapter_config.items() if k != "model_type"}
            finetuning_model = get_adapter_for_model(
                model=pretrained_model,
                model_type=model_type,
                num_tracks=num_tracks,
                **adapter_kwargs,
            )
            finetuning_model.target_names = target_names
            logger.info(f"Applied {model_type} adapter with {num_tracks} output tracks")
        else:
            pretrained_target_names = pretrained_model.target_names
            if isinstance(pretrained_target_names, dict) or list(pretrained_target_names) != list(target_names):
                pretrained_summary = (
                    pretrained_target_names
                    if isinstance(pretrained_target_names, dict)
                    else list(pretrained_target_names)[:10]
                )
                pretrained_length = (
                    "multi-species" if isinstance(pretrained_target_names, dict) else len(pretrained_target_names)
                )
                msg = (
                    "Finetuning without an adapter requires the pretrained model and dataset "
                    "to have identical target names in the same order. Configure an adapter "
                    "when the prediction interface changes."
                )
                logger.error(
                    f"{msg} Pretrained targets={pretrained_summary} (count={pretrained_length}); "
                    f"dataset targets={list(target_names)[:10]} (count={len(target_names)})."
                )
                raise ValueError(msg)
            finetuning_model = pretrained_model
            logger.info(f"Using pretrained model unchanged with {num_tracks} output tracks")

        # 4. Apply freezing
        freezing_config = finetuning_config.get("freezing")
        if freezing_config:
            apply_freezing_config(finetuning_model, freezing_config)
        else:
            logger.warning("No freezing config provided - all parameters will be trainable")

        return cast(BaseModel, finetuning_model)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, seq: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        """Forward pass through the underlying model.

        Args:
            seq: Integer-encoded input sequence ``(B, L)``.

        Returns:
            Model predictions. Single-species: ``(B, output_bins, C)``.
            Multi-species: ``dict[species, (B, output_bins, C)]``.
        """
        return self.model(seq)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """Run one training step, dispatching by mode.

        Returns:
            Scalar training loss.
        """
        if self.mode == "single-species":
            return self._single_species_step(batch, prefix="train")
        elif self.mode == "multi-species":
            return self._multi_species_step(batch, prefix="train")
        else:
            msg = f"{self.mode} training not yet implemented."
            logger.error(msg)
            raise NotImplementedError(msg)

    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """Run one validation step, dispatching by mode.

        Returns:
            Scalar validation loss.
        """
        if self.mode == "single-species":
            return self._single_species_step(batch, prefix="val")
        elif self.mode == "multi-species":
            return self._multi_species_step(batch, prefix="val")
        else:
            msg = f"{self.mode} validation not yet implemented."
            logger.error(msg)
            raise NotImplementedError(msg)

    def _single_species_step(self, batch: dict, prefix: str) -> torch.Tensor:
        """Shared forward/loss/metric step for single-species mode.

        Args:
            batch: Dict with keys ``"seq"`` and ``"target"``.
            prefix: ``"train"`` or ``"val"``.

        Returns:
            Scalar loss.
        """
        loss, output, target, mask = process_single_batch(batch, self.model, self.loss_fn, self.device)

        is_train = prefix == "train"
        self.log(
            f"{prefix}__loss",
            loss,
            prog_bar=True,
            on_step=is_train,
            on_epoch=True,
            sync_dist=True,
        )

        if is_train:
            # Compute per-step scalar for each train metric, log the scalar value
            # (not the Metric object). Calling update→compute→reset ourselves avoids
            # relying on Lightning's metric-object logging, which interacts poorly with
            # on_step=True and nn.ModuleList-housed metrics.
            names = self.model.target_names
            # ModuleList.__iter__ yields Module; actual items are torchmetrics.Metric.
            for metric in self.train_metrics:
                metric.update(output, target, mask)  # type: ignore[operator]
                value = metric.compute()  # type: ignore[operator]
                metric.reset()  # type: ignore[operator]
                log_key = getattr(metric, "log_key", type(metric).__name__.lower())
                if getattr(metric, "is_per_target", False):
                    # value is (C,); torchmetrics squeezes a size-1 result to 0-dim, so
                    # restore the target axis before indexing (single-track models).
                    value = torch.atleast_1d(value)
                    n_tracks = len(names) if isinstance(names, list) else 0
                    if self._collect_per_target_history and isinstance(value, torch.Tensor) and value.dim() > 0:
                        # Accumulate all per-target metrics for epoch-level scatter callback
                        self._train_step_per_target[self.species[0]].setdefault(log_key, []).append(
                            value.detach().cpu()
                        )
                    if isinstance(names, list) and n_tracks <= self.per_track_logging_threshold:
                        for i, name in enumerate(names):
                            self.log(
                                f"train__{log_key}__{name}",
                                value[i],
                                prog_bar=False,
                                on_step=True,
                                on_epoch=True,
                                sync_dist=True,
                            )
                    elif (
                        isinstance(names, list)
                        and n_tracks > self.per_track_logging_threshold
                        and self.has_assay_grouping
                    ):
                        for assay, indices in self.assay_groups(names).items():
                            self.log(
                                f"train__{log_key}__{assay}",
                                value[torch.tensor(indices, device=value.device)].mean(),
                                prog_bar=False,
                                on_step=True,
                                on_epoch=True,
                                sync_dist=True,
                            )
                    self.log(
                        f"train__{log_key}",
                        value.mean(),
                        prog_bar=True,
                        on_step=True,
                        on_epoch=True,
                        sync_dist=True,
                    )
                else:
                    self.log(
                        f"train__{log_key}",
                        value,
                        prog_bar=True,
                        on_step=True,
                        on_epoch=True,
                        sync_dist=True,
                    )
        else:
            # Accumulate val metrics — logged at epoch end in on_validation_epoch_end.
            for metric in self.val_metrics:
                metric.update(output, target, mask)  # type: ignore[operator]

        return loss

    @property
    def has_assay_grouping(self) -> bool:
        """True when the user explicitly configured assay grouping via regex or label table.

        When False and ``n_tracks > per_track_logging_threshold``, per-track/per-group
        logging is skipped entirely — only the aggregate mean (already logged by every
        branch) survives. This avoids inventing meaningless groups from opaque track names.
        """
        return self.assay_group_re is not None or self.assay_group_label_map is not None

    def assay_groups(self, names: list[str], cache_key: str = "") -> dict[str, list[int]]:
        """Return ``{group_label: track indices}`` for *names*, grouped once and cached.

        Shared by per-assay scalar logging and by plotting callbacks so both group tracks
        identically. Grouping is cached because it runs one regex per track (thousands for
        Enformer/Borzoi) and would otherwise repeat every training step.

        Args:
            names: Ordered track names for one output head.
            cache_key: Identifies the head (species name, or ``""`` for single-species).

        Returns:
            Mapping from group label to the list of track indices in that group.
        """
        cached = self._assay_group_cache.get(cache_key)
        if cached is None:
            cached = parse_assay_groups(
                names, self.assay_group_n_tokens, self.assay_group_re, self.assay_group_label_map
            )
            self._assay_group_cache[cache_key] = cached
            sizes = ", ".join(f"{label}={len(idx)}" for label, idx in sorted(cached.items()))
            logger.info(f"Assay grouping for {len(names)} tracks -> {len(cached)} groups: {sizes}")
        return cached

    def _target_names_for_species(self, sp: str) -> list[str]:
        """Return target names for *sp*, handling both dict and list formats."""
        names = self.model.target_names
        if isinstance(names, dict):
            return names[sp]
        return names

    def _multi_species_step(self, batch: dict, prefix: str) -> torch.Tensor:
        """Shared forward/loss/metric step for multi-species mode.

        Args:
            batch: Dict mapping species name to batch dicts.
            prefix: ``"train"`` or ``"val"``.

        Returns:
            Average loss across species.
        """
        losses, outputs, targets, masks = process_multi_batch(
            batch, self.model, self.loss_fn, self.device, self.species
        )

        is_train = prefix == "train"
        total_loss = torch.tensor(0.0, device=self.device)
        for sp, loss_val in losses.items():
            self.log(
                f"{prefix}__loss__{sp}",
                loss_val,
                prog_bar=False,
                on_step=is_train,
                on_epoch=True,
                sync_dist=True,
            )
            total_loss = total_loss + loss_val

            if is_train:
                names = self._target_names_for_species(sp)
                for metric in cast(nn.ModuleList, self.train_metrics_per_species[sp]):
                    metric.update(outputs[sp], targets[sp], masks[sp])  # type: ignore[operator]
                    value = metric.compute()  # type: ignore[operator]
                    metric.reset()  # type: ignore[operator]
                    log_key = getattr(metric, "log_key", type(metric).__name__.lower())
                    if getattr(metric, "is_per_target", False):
                        value = torch.atleast_1d(value)  # size-1 result is squeezed to 0-dim by torchmetrics
                        n_tracks = len(names) if isinstance(names, list) else 0
                        if self._collect_per_target_history and isinstance(value, torch.Tensor) and value.dim() > 0:
                            self._train_step_per_target[sp].setdefault(log_key, []).append(value.detach().cpu())
                        if isinstance(names, list) and n_tracks <= self.per_track_logging_threshold:
                            for i, name in enumerate(names):
                                self.log(
                                    f"train__{log_key}__{sp}__{name}",
                                    value[i],
                                    prog_bar=False,
                                    on_step=True,
                                    on_epoch=True,
                                    sync_dist=True,
                                )
                        elif (
                            isinstance(names, list)
                            and n_tracks > self.per_track_logging_threshold
                            and self.has_assay_grouping
                        ):
                            for assay, indices in self.assay_groups(names, sp).items():
                                self.log(
                                    f"train__{log_key}__{sp}__{assay}",
                                    value[torch.tensor(indices, device=value.device)].mean(),
                                    prog_bar=False,
                                    on_step=True,
                                    on_epoch=True,
                                    sync_dist=True,
                                )
                        self.log(
                            f"train__{log_key}__{sp}",
                            value.mean(),
                            prog_bar=True,
                            on_step=True,
                            on_epoch=True,
                            sync_dist=True,
                        )
                    else:
                        self.log(
                            f"train__{log_key}__{sp}",
                            value,
                            prog_bar=True,
                            on_step=True,
                            on_epoch=True,
                            sync_dist=True,
                        )
            else:
                for metric in cast(nn.ModuleList, self.val_metrics_per_species[sp]):
                    metric.update(outputs[sp], targets[sp], masks[sp])  # type: ignore[operator]

        avg_loss = total_loss / len(losses)
        self.log(
            f"{prefix}__loss",
            avg_loss,
            prog_bar=True,
            on_step=is_train,
            on_epoch=True,
            sync_dist=True,
        )
        return avg_loss

    # ------------------------------------------------------------------
    # Epoch-end hooks
    # ------------------------------------------------------------------

    def _compute_and_log_metrics(
        self,
        metrics: nn.ModuleList,
        names: list[str],
        prefix: str,
        sp: str | None = None,
    ) -> None:
        """Compute, log, and reset all metrics in *metrics*.

        Shared helper used by :meth:`on_validation_epoch_end`.

        Args:
            metrics: ``nn.ModuleList`` of TorchMetrics.
            names: Target names for per-target logging.
            prefix: Logging prefix (``"val"``).
            sp: Optional species name inserted into the log key for
                multi-species runs.
        """
        for metric in metrics:
            result = metric.compute()  # type: ignore[operator]
            metric.reset()  # type: ignore[operator]

            log_key = getattr(metric, "log_key", type(metric).__name__.lower())
            base = f"{prefix}__{log_key}__{sp}" if sp else f"{prefix}__{log_key}"

            if getattr(metric, "is_per_target", False):
                result = torch.atleast_1d(result)  # size-1 result is squeezed to 0-dim by torchmetrics
                n_tracks = len(names) if isinstance(names, list) else 0
                if isinstance(names, list) and n_tracks <= self.per_track_logging_threshold:
                    for i, name in enumerate(names):
                        self.log(
                            f"{base}__{name}",
                            result[i],
                            prog_bar=False,
                            on_epoch=True,
                            sync_dist=True,
                        )
                elif (
                    isinstance(names, list) and n_tracks > self.per_track_logging_threshold and self.has_assay_grouping
                ):
                    # Log per-assay-group means rather than one key per track
                    for assay, indices in self.assay_groups(names, sp or "").items():
                        self.log(
                            f"{base}__{assay}",
                            result[torch.tensor(indices, device=result.device)].mean(),
                            prog_bar=False,
                            on_epoch=True,
                            sync_dist=True,
                        )
                self.log(
                    base,
                    result.mean(),
                    prog_bar=True,
                    on_epoch=True,
                    sync_dist=True,
                )
                # Store all per-target results for CorrelationScatterCallback
                if isinstance(result, torch.Tensor) and result.dim() > 0:
                    target_key = sp if sp is not None else self.species[0]
                    self._latest_val_per_target.setdefault(target_key, {})[log_key] = result.detach().cpu()
            else:
                self.log(
                    base,
                    result,
                    prog_bar=False,
                    on_epoch=True,
                    sync_dist=True,
                )

    def on_validation_epoch_end(self) -> None:
        """Compute and log all validation metrics accumulated during the epoch.

        Metrics whose ``is_per_target`` attribute is ``True`` return a ``(C,)``
        tensor; the module logs per-target values and the scalar mean.  All
        other metrics are logged as scalars keyed by their ``log_key``.

        For multi-species runs each species gets its own set of metrics,
        with the species name embedded in the log key
        (e.g. ``val__corr__human__track1``).
        """
        if self.mode == "single-species":
            self._compute_and_log_metrics(self.val_metrics, cast(list[str], self.model.target_names), prefix="val")
        else:
            for sp in self.species:
                names = self._target_names_for_species(sp)
                self._compute_and_log_metrics(
                    cast(nn.ModuleList, self.val_metrics_per_species[sp]), names, prefix="val", sp=sp
                )

    def on_train_epoch_end(self) -> None:
        """Average per-step per-target tensors into epoch-level values for the scatter callback.

        Note:
            This averages per-step ``metric.compute()`` outputs, which is exact for
            per-sequence-then-per-target metrics (e.g. ``PearsonCorrPerSequencePerTarget``)
            but only approximates the true epoch value for across-batch metrics
            (e.g. ``PearsonCorrAcrossBatchPerTarget``). The scatter callback treats
            this as a diagnostic view, not a headline metric.
        """
        if not self._collect_per_target_history:
            return
        for sp in self.species:
            sp_steps = self._train_step_per_target.get(sp, {})
            self._latest_train_per_target[sp] = {
                key: torch.stack(steps).mean(dim=0) for key, steps in sp_steps.items() if steps
            }
            self._train_step_per_target[sp] = {}

    # ------------------------------------------------------------------
    # Optimizer / scheduler
    # ------------------------------------------------------------------

    def configure_optimizers(self) -> dict:  # type: ignore[override]
        """Build optimizer and LR scheduler from Hydra configs.

        Returns:
            Dict with ``"optimizer"`` and ``"lr_scheduler"`` entries.
        """
        if isinstance(self.optimizer_config, dict):
            self.optimizer_config["lr"] = self.learning_rate

        trainable_params = [p for p in self.parameters() if p.requires_grad]
        optimizer = hydra.utils.instantiate(self.optimizer_config, params=trainable_params)
        scheduler = hydra.utils.instantiate(self.scheduler_config, optimizer=optimizer)

        if isinstance(scheduler, ReduceLROnPlateau):
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val__loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
