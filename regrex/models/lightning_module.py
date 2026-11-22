"""
Base Lightning module for all sequence-to-function models.

All model architectures (Enformer, DilatedCNN, etc.) use this single
Lightning module.  The underlying ``nn.Module`` is built via
:func:`regrex.models.model_factory.build_model_from_config` on the
``model_config`` dict, which must contain a ``_target_`` key pointing to
the model factory function.

Metrics
-------
Two separate metric lists are instantiated from config
(``conf/metrics/<model>.yaml``):

``train_metrics_config``
    Metrics computed on every training batch.  Typically a single Pearson
    correlation variant:
    :class:`~regrex.training.metrics.PearsonCorrPerSequencePerTarget`
    for multi-bin models (Enformer) or
    :class:`~regrex.training.metrics.PearsonCorrMeanAcrossBatchPerTarget`
    for scalar-output models (DilatedCNN with GAP).  The metric (its mean over
    targets for a per-target metric) is logged per step and per epoch as
    ``train__corr``; per-target values are logged once per epoch only, as
    ``train__corr__{name}_epoch``, through
    :class:`~regrex.training.target_epoch_metrics.TargetEpochSums`.

``val_metrics_config``
    Full epoch-level metrics logged at the end of every validation epoch.
    Metrics whose ``is_per_target`` attribute is ``True`` (Pearson variants)
    produce a ``(C,)`` tensor; the module logs both the per-target values
    (``val__corr__{name}``) and the scalar mean (``val__corr``).  A metric
    whose ``compute`` returns a mapping logs each entry under its own key
    (``val__track_r``).  All other metrics are logged as scalars using their
    ``log_key`` attribute.

    A metric with a ``selection_key`` attribute (``PooledTrackPearsonR2``)
    contributes that entry to the run's selection statistic: the sum over
    species, logged as ``val__<selection_key>`` (``val__weighted_r_r2``), which
    checkpointing and early stopping can monitor.

For multi-species runs each species gets its own set of metric instances
so that accumulation is independent.  Log keys include the species name,
e.g. ``train__corr__human``, ``val__corr__mouse__track1``.
"""

import copy
import re
import warnings
from collections.abc import Mapping
from typing import Any, Literal, cast

import hydra
import lightning as L
import torch
import torch.nn as nn
from lightning.pytorch.utilities.warnings import PossibleUserWarning
from omegaconf import ListConfig, OmegaConf
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchmetrics import Metric

from regrex.data.loading.zarr_dataset import SingleSpecieStepSampler
from regrex.losses.regularization import KernelL2
from regrex.models.base import BaseModel
from regrex.models.model_factory import build_model_from_config
from regrex.training.batch_utils import (
    process_multi_batch,
    process_single_batch,
    supervised_count,
    supervised_rows,
    supervised_weighted_mean,
)
from regrex.training.freezing import set_train_modes
from regrex.training.target_epoch_metrics import TargetEpochSums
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
    The underlying ``nn.Module`` is built via
    :func:`regrex.models.model_factory.build_model_from_config` on the
    ``model_config`` dict, which must contain a ``_target_`` key pointing
    to the model factory function.
    """

    def __init__(
        self,
        mode: Literal["single-species", "multi-species", "cross-species"],
        species: str | list[str],
        target_names: list[str] | dict[str, list[str]],
        model_config: dict,
        optimizer_config: dict,
        scheduler_config: dict | None,
        loss_fn_config: dict | None,
        learning_rate: float,
        train_metrics_config: list[dict],
        val_metrics_config: list[dict],
        finetuning_config: dict | None = None,
        input_length: int | None = None,
        network: BaseModel | None = None,
        loss_fn: nn.Module | None = None,
        regularization_config: Mapping[str, object] | None = None,
    ):
        """
        Args:
            input_length: Effective input length in bp from the training data. Saved in
                the hyperparameters; a finetuning head at a cut point is built for it,
                and a finetuned model must match it. ``None`` when unknown (e.g. a
                checkpoint saved before this argument existed).
            network: A live model to train as is, instead of building one from
                ``model_config`` or loading and adapting ``finetuning_config``. It must
                already predict ``target_names`` in order at ``input_length``;
                ``finetuning_config.freezing`` still applies. The configs are saved
                unchanged, so a checkpoint reloads without it.
            loss_fn: A live loss to train with as is, instead of instantiating
                ``loss_fn_config`` (then ``None``); it is not saved in the hyperparameters.
            regularization_config: Training-owned kernel L2 coefficients, disabled when omitted.
        """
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
                "network",
                "loss_fn",
                "regularization_config",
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
                "regularization_config": _to_plain(regularization_config),
            }
        )

        self.learning_rate = learning_rate
        self.mode = mode
        self.species = species if isinstance(species, (list, ListConfig)) else [species]
        self.regularization = KernelL2(regularization_config)

        if network is not None:
            freezing = (finetuning_config or {}).get("freezing")
            self.model: BaseModel = self._adopt_network(network, target_names, input_length, freezing)
        # Finetuning mode: load pretrained model, optionally adapt it, apply freezing
        elif finetuning_config is not None:
            self.model = self._build_finetuning_model(finetuning_config, target_names, input_length)
        else:
            # Training from scratch: build model via the shared model-config builder.
            # target_names (and species_list for Enformer) are injected as overrides.
            self.model = build_model_from_config(
                model_config,
                target_names=target_names,
                species_list=None if isinstance(target_names, Mapping) else self.species,
            )

        self.regularization.validate(self.model)

        # Copy configs so Hydra doesn't mutate them later
        self.optimizer_config = copy.deepcopy(optimizer_config)
        self.scheduler_config = copy.deepcopy(scheduler_config)

        # Instantiate loss function, unless a live one is supplied
        self.loss_fn = loss_fn if loss_fn is not None else hydra.utils.instantiate(loss_fn_config)
        self._live_loss = loss_fn is not None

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

        # Built from the final targets and metrics at the start of each training epoch.
        self._train_target_sums: TargetEpochSums | None = None
        self._target_sync_advice: warnings.catch_warnings | None = None

        # A loaded checkpoint arrives in eval mode, and Lightning keeps submodule modes.
        self.train()

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Leave a live loss's parameters and buffers out: no config rebuilds that loss on reload."""
        if self._live_loss:
            state = checkpoint["state_dict"]
            checkpoint["state_dict"] = type(state)((k, v) for k, v in state.items() if not k.startswith("loss_fn."))

    def train(self, mode: bool = True) -> "BaseLightningModule":
        """Set the training mode; in training, frozen submodules stay in eval.

        See :func:`~regrex.training.freezing.set_train_modes`. Lightning restores these
        per-module modes after each validation run.
        """
        super().train(mode)
        if mode:
            set_train_modes(self.model)
        return self

    @staticmethod
    def _adopt_network(
        network: BaseModel,
        target_names: list[str] | dict[str, list[str]],
        input_length: int | None,
        freezing_config: dict | None,
    ) -> BaseModel:
        """Check that *network* already fits the data, then apply this run's *freezing_config* to it."""
        problems = []
        if _to_plain(network.target_names) != _to_plain(target_names):
            problems.append(f"target_names {_to_plain(network.target_names)} != data {_to_plain(target_names)}")
        if input_length is not None and network.input_length != input_length:
            problems.append(f"input_length {network.input_length} != data {input_length}")
        if problems:
            msg = f"The supplied {type(network).__name__} does not fit the training data: {'; '.join(problems)}."
            logger.error(msg)
            raise ValueError(msg)
        from regrex.training.freezing import apply_run_freezing

        apply_run_freezing(network, freezing_config)
        return network

    def _build_finetuning_model(
        self,
        finetuning_config: dict,
        target_names: list[str] | dict[str, list[str]],
        input_length: int | None = None,
    ) -> BaseModel:
        """
        Build model for finetuning mode.

        Loads a pretrained model, optionally attaches a new head through the shared
        head builder (:func:`~regrex.models.head_builder.attach_head`) or keeps only the
        learned outputs named in ``output_tracks``
        (:func:`~regrex.models.head_builder.select_outputs`), and applies freezing. The
        resolved head config (``auto`` values filled) replaces
        ``hparams["finetuning_config"]["adapter"]`` so a checkpoint reloads without data;
        ``output_tracks`` is kept as is and reapplied to the same source checkpoint on
        reload, before the saved weights replace the selected rows.

        Args:
            finetuning_config: Dict with keys:
                - pretrained_model: config for loading pretrained model
                - adapter: optional head config (``_target_``, optional ``attach``)
                - output_tracks: optional names of the pretrained model's learned outputs
                  to keep, in order; must equal ``target_names``; excludes ``adapter``
                - freezing: config for freezing (freeze_groups or unfreeze_groups)
            target_names: Target names for the new head
            input_length: Effective input length in bp from the data, or ``None``

        Returns:
            Model ready for finetuning

        Raises:
            ValueError: If ``output_tracks`` is combined with ``adapter`` or differs from
                ``target_names``, if the finetuned model's ``input_length`` differs from
                ``input_length`` (a checkpoint's length is kept unless the head
                attaches at a cut point).
        """
        from regrex.models.head_builder import attach_head, select_outputs
        from regrex.training.freezing import apply_run_freezing

        logger.info("Building model for finetuning mode")

        # 1. Load pretrained model
        pretrained_config = finetuning_config.get("pretrained_model", {})
        if not pretrained_config:
            msg = (
                "finetuning_config has no 'pretrained_model' to load. A model trained from a borrowed "
                "module (Model.from_module) records no architecture, so its checkpoint cannot be rebuilt; "
                "load the weights into a module of the same architecture with load_state_dict."
            )
            logger.error(msg)
            raise ValueError(msg)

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
        output_tracks = finetuning_config.get("output_tracks")
        if output_tracks is not None:
            if adapter_config:
                msg = (
                    "finetuning_config sets both 'adapter' (new outputs) and 'output_tracks' (keep learned "
                    "outputs); use only one."
                )
                logger.error(msg)
                raise ValueError(msg)
            if list(output_tracks) != list(target_names):
                msg = (
                    f"finetuning_config.output_tracks {list(output_tracks)[:10]} must equal the dataset targets "
                    f"{list(target_names)[:10]} in the same order."
                )
                logger.error(msg)
                raise ValueError(msg)
            finetuning_model, _ = select_outputs(pretrained_model, list(output_tracks))
            logger.info(f"Kept {len(target_names)} learned outputs of the pretrained model: {list(target_names)[:10]}")
        elif adapter_config:
            finetuning_model, resolved_head = attach_head(
                pretrained_model,
                adapter_config,
                num_tracks=num_tracks,
                input_length=input_length,
            )
            finetuning_model.target_names = target_names
            # Save the resolved head so reload (BaseLightningModule(**hparams)) needs no data.
            self.hparams["finetuning_config"] = {**self.hparams["finetuning_config"], "adapter": resolved_head}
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
                    "for new outputs, or output_tracks to keep a subset of the learned ones."
                )
                logger.error(
                    f"{msg} Pretrained targets={pretrained_summary} (count={pretrained_length}); "
                    f"dataset targets={list(target_names)[:10]} (count={len(target_names)})."
                )
                raise ValueError(msg)
            finetuning_model = pretrained_model
            logger.info(f"Using pretrained model unchanged with {num_tracks} output tracks")

        if input_length is not None and finetuning_model.input_length != input_length:
            msg = (
                f"The {type(pretrained_model).__name__} checkpoint fixes input_length={finetuning_model.input_length}; "
                f"the data input_length is {input_length}. Use data of length {finetuning_model.input_length}; "
                "adapting a checkpoint to a new length is not supported yet."
            )
            logger.error(msg)
            raise ValueError(msg)

        # 4. Apply this run's freezing, not the flags the loaded checkpoint was saved with
        apply_run_freezing(finetuning_model, finetuning_config.get("freezing"))
        return finetuning_model

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Reject relabelled outputs before Lightning restores weights or optimizer state.

        Full-state resume must preserve each output's identity and order (per species
        for multi-species models). Output adaptation belongs to explicit pretrained
        model loading followed by a fresh optimizer, not training-state resume.
        """
        saved_names = _to_plain(checkpoint.get("hyper_parameters", {}).get("target_names"))
        live_names = _to_plain(self.model.target_names)
        if saved_names is None or saved_names != live_names:
            msg = (
                "Cannot restore checkpoint: saved target_names must match the live model's target_names "
                "in the same order for every species. Restore the original selection to resume, or "
                "adapt the checkpoint explicitly in a new run with a fresh optimizer. "
                "Checkpoints without target_names cannot be safely resumed."
            )
            logger.error(msg)
            raise ValueError(msg)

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
            batch_size=supervised_count(self.loss_fn, mask),
        )

        if is_train:
            # Compute per-step scalar for each train metric, log the scalar value
            # (not the Metric object). Calling update→compute→reset ourselves avoids
            # relying on Lightning's metric-object logging, which interacts poorly with
            # on_step=True and nn.ModuleList-housed metrics.
            names = self.model.target_names
            # Each per-batch value is a mean over the batch's supervised rows, so the epoch
            # mean must weight batches by that count, not by their row count.
            rows = int(supervised_rows(mask).sum().item())
            # ModuleList.__iter__ yields Module; actual items are torchmetrics.Metric.
            for metric in self.train_metrics:
                metric.update(output, target, mask)  # type: ignore[operator]
                value = metric.compute()  # type: ignore[operator]
                metric.reset()  # type: ignore[operator]
                if rows == 0:
                    # No supervised row here. compute() has already synchronised the ranks, so a finite
                    # value is the group's and stays; only an undefined one (NaN when no rank had a
                    # supervised row) is zeroed, because this batch has weight 0 in the epoch mean and
                    # NaN * 0 would still poison the accumulator. The log call itself stays for sync_dist.
                    value = torch.where(torch.isfinite(value), value, torch.zeros_like(value))
                log_key = getattr(metric, "log_key", type(metric).__name__.lower())
                if getattr(metric, "is_per_target", False):
                    # value is (C,); torchmetrics squeezes a size-1 result to 0-dim, so
                    # restore the target axis before indexing (single-track models).
                    value = torch.atleast_1d(value)
                    if isinstance(names, list):
                        self._train_target_epoch_sums().add(f"train__{log_key}", value, rows)
                    self.log(
                        f"train__{log_key}",
                        value.mean(),
                        prog_bar=True,
                        on_step=True,
                        on_epoch=True,
                        sync_dist=True,
                        batch_size=rows,
                    )
                else:
                    self.log(
                        f"train__{log_key}",
                        value,
                        prog_bar=True,
                        on_step=True,
                        on_epoch=True,
                        sync_dist=True,
                        batch_size=rows,
                    )
        else:
            # Accumulate val metrics — logged at epoch end in on_validation_epoch_end.
            for metric in self.val_metrics:
                metric.update(output, target, mask)  # type: ignore[operator]

        return self._regularized_objective(loss, prefix)

    def _regularized_objective(
        self, data_loss: torch.Tensor, prefix: str, *, species: list[str] | None = None
    ) -> torch.Tensor:
        """Add one model penalty after data-only logging in either training mode."""
        penalty = self.regularization(self.model, species=species)
        self.log(
            f"{prefix}__regularization_loss",
            penalty,
            on_step=prefix == "train",
            on_epoch=True,
            sync_dist=True,
            batch_size=1,
        )
        return data_loss + penalty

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
            Average data loss across species plus optional model regularization.
        """
        losses, outputs, targets, masks = process_multi_batch(
            batch, self.model, self.loss_fn, self.device, self.species
        )

        is_train = prefix == "train"
        # Decided once per run from the training loader, never from this batch, so a paired batch
        # that lacks a species keeps the same logging arguments (see on_train_start).
        single_species_steps = is_train and self._single_species_steps
        # One-species steps of several species log per-species values per epoch only: Lightning
        # re-emits a key's last step value on every later step of the epoch, so per-species step
        # columns would repeat stale values on the other species' steps.
        per_species_on_step = not (single_species_steps and len(self.species) > 1)
        total_loss = torch.tensor(0.0, device=self.device)
        counts = {sp: supervised_count(self.loss_fn, masks[sp]) for sp in losses}
        # A one-species DDP step combines its ranks into the one-process loss (see
        # _global_one_species_loss); the species' loss is logged from that global value too, so
        # per-species epoch losses do not depend on the GPU count.
        global_step = None
        if single_species_steps and self.trainer.world_size > 1:
            (one_species,) = losses
            global_step = self._global_one_species_loss(losses[one_species], counts[one_species])
        for sp in self.species:
            if sp not in losses:
                if is_train:
                    continue
                # Every rank must register losses and metric state in the same species order.
                self.log(
                    f"{prefix}__loss__{sp}",
                    total_loss.new_zeros(()),
                    prog_bar=False,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=0,
                )
                example_sp = next(iter(outputs))
                shape = (1, outputs[example_sp].shape[1], len(self._target_names_for_species(sp)))
                for metric_module in cast(nn.ModuleList, self.val_metrics_per_species[sp]):
                    missing_species_metric = cast(Metric, metric_module)
                    if not missing_species_metric.update_called:
                        # A fully masked row initializes metric state without contributing observations.
                        missing_species_metric.update(
                            outputs[example_sp].new_zeros(shape),
                            targets[example_sp].new_zeros(shape),
                            masks[example_sp].new_zeros(shape),
                        )
                continue
            loss_val = losses[sp]
            self.log(
                f"{prefix}__loss__{sp}",
                loss_val if global_step is None else global_step[1],
                prog_bar=False,
                on_step=is_train and per_species_on_step,
                on_epoch=True,
                sync_dist=True,
                batch_size=counts[sp] if global_step is None else global_step[2],
            )
            total_loss = total_loss + loss_val

            if is_train:
                names = self._target_names_for_species(sp)
                rows = int(supervised_rows(masks[sp]).sum().item())
                for metric in cast(nn.ModuleList, self.train_metrics_per_species[sp]):
                    metric.update(outputs[sp], targets[sp], masks[sp])  # type: ignore[operator]
                    value = metric.compute()  # type: ignore[operator]
                    metric.reset()  # type: ignore[operator]
                    if rows == 0:
                        # No supervised row here. compute() has already synchronised the ranks, so a finite
                        # value is the group's and stays; only an undefined one (NaN when no rank had a
                        # supervised row) is zeroed, because this batch has weight 0 in the epoch mean and
                        # NaN * 0 would still poison the accumulator. The log call itself stays for sync_dist.
                        value = torch.where(torch.isfinite(value), value, torch.zeros_like(value))
                    log_key = getattr(metric, "log_key", type(metric).__name__.lower())
                    if getattr(metric, "is_per_target", False):
                        value = torch.atleast_1d(value)  # size-1 result is squeezed to 0-dim by torchmetrics
                        if isinstance(names, list):
                            self._train_target_epoch_sums().add(f"train__{log_key}__{sp}", value, rows)
                        self.log(
                            f"train__{log_key}__{sp}",
                            value.mean(),
                            prog_bar=True,
                            on_step=per_species_on_step,
                            on_epoch=True,
                            sync_dist=True,
                            batch_size=rows,
                        )
                    else:
                        self.log(
                            f"train__{log_key}__{sp}",
                            value,
                            prog_bar=True,
                            on_step=per_species_on_step,
                            on_epoch=True,
                            sync_dist=True,
                            batch_size=rows,
                        )
            else:
                for metric in cast(nn.ModuleList, self.val_metrics_per_species[sp]):
                    metric.update(outputs[sp], targets[sp], masks[sp])  # type: ignore[operator]

        avg_loss = total_loss / len(losses)
        # The optimisation loss stays the plain mean over species. The logged value is
        # weighted by supervised count so that it agrees with its epoch weight. A one-species
        # step under DDP also weights ranks by their supervised units (see below).
        logged_loss = supervised_weighted_mean(losses, counts).detach()
        logged_count = sum(counts.values())
        if global_step is not None:
            avg_loss, logged_loss, logged_count = global_step
        self.log(
            f"{prefix}__loss",
            logged_loss,
            prog_bar=True,
            on_step=is_train,
            on_epoch=True,
            sync_dist=True,
            batch_size=logged_count,
        )
        return self._regularized_objective(avg_loss, prefix, species=list(losses))

    _single_species_steps: bool = False

    def on_train_start(self) -> None:
        """Detect one-species optimizer steps and reject losses their DDP reweighting cannot reproduce.

        Raises:
            ValueError: Distributed one-species steps with a loss whose split-batch value is neither a
                mean nor a sum of per-rank parts: ``loss_fn.depends_on_whole_batch`` (CosineMSELogLoss
                with ``max_weight != 1``) or a ``reduction`` other than ``"mean"`` or ``"sum"``.
        """
        super().on_train_start()
        sampler = getattr(self.trainer.train_dataloader, "sampler", None)
        self._single_species_steps = isinstance(sampler, SingleSpecieStepSampler)
        if not (self._single_species_steps and self.trainer.world_size > 1):
            return
        name = type(self.loss_fn).__name__
        reduction = getattr(self.loss_fn, "reduction", "mean")
        msg = None
        if getattr(self.loss_fn, "depends_on_whole_batch", False):
            msg = (
                f"species_batching='single' on {self.trainer.world_size} ranks reweights each rank's loss as a "
                f"mean over its values, which {name} is not with these settings (for CosineMSELogLoss, "
                "max_weight != 1). Use max_weight=1, one process, or species_batching='paired'."
            )
        elif reduction not in ("mean", "sum"):
            msg = (
                f"species_batching='single' on {self.trainer.world_size} ranks combines rank losses as a mean or "
                f"a sum; {name} has reduction={reduction!r}. Use reduction 'mean' or 'sum', one process, or "
                "species_batching='paired'."
            )
        if msg is not None:
            logger.error(msg)
            raise ValueError(msg)

    def _global_one_species_loss(self, loss: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Reweight this rank's loss in a one-species step so the DDP update is the one-process update.

        DDP averages gradients equally over ranks. Ranks of a one-species step can hold different
        numbers of supervised units ``c_r`` (an uneven last batch, or masks), with ``C`` their sum.
        A mean-reduced loss is scaled by ``c_r * world_size / C``, so the averaged gradient is that
        of the global supervised mean. A sum-reduced loss (``loss_fn.reduction == "sum"``) is scaled
        by ``world_size``, so the averaged gradient is that of the global sum.

        Args:
            loss: This rank's loss over its ``count`` supervised units.
            count: This rank's supervised units (:func:`supervised_count`).

        Returns:
            The scaled loss for backward, the global step loss for logging (equal on every rank:
            ``sum(c_r * loss_r) / C`` for a mean, ``sum(loss_r)`` for a sum), and ``C`` as its
            logging weight.
        """
        local = torch.tensor(float(count), device=loss.device)
        total = self.trainer.strategy.reduce(local.clone(), reduce_op="sum")
        world = self.trainer.world_size
        if getattr(self.loss_fn, "reduction", "mean") == "sum":
            weight = torch.full_like(local, float(world))
        else:
            weight = torch.where(total > 0, local * world / total.clamp(min=1), torch.zeros_like(local))
        scaled = loss * weight
        global_loss = self.trainer.strategy.reduce(scaled.detach().clone(), reduce_op="mean")
        return scaled, global_loss, int(total.item())

    # ------------------------------------------------------------------
    # Epoch-end hooks
    # ------------------------------------------------------------------

    def _train_target_slots(self) -> list[tuple[str, list[str]]]:
        """Per-target training metric keys and target names, in species then metric order.

        The order comes from the configuration alone, so every rank registers the same slots
        whichever species its batches contain.
        """
        groups: list[tuple[str, object, nn.ModuleList]]
        if self.mode in ("multi-species", "cross-species"):
            groups = [
                (f"__{sp}", self._target_names_for_species(sp), cast(nn.ModuleList, self.train_metrics_per_species[sp]))
                for sp in self.species
            ]
        else:
            groups = [("", self.model.target_names, self.train_metrics)]
        slots: list[tuple[str, list[str]]] = []
        for suffix, names, metrics in groups:
            if not isinstance(names, list):
                continue
            for metric in metrics:
                if getattr(metric, "is_per_target", False):
                    log_key = getattr(metric, "log_key", type(metric).__name__.lower())
                    slots.append((f"train__{log_key}{suffix}", names))
        return slots

    def _train_target_epoch_sums(self) -> TargetEpochSums:
        """The current epoch's per-target sums, registered on first use outside a Trainer."""
        if self._train_target_sums is None:
            self._train_target_sums = TargetEpochSums(self._train_target_slots())
        return self._train_target_sums

    def _silence_target_sync_advice(self, keys: list[str]) -> None:
        """Hide Lightning's ``sync_dist=True`` advice for exactly these already-reduced keys.

        The values were reduced across ranks by :class:`TargetEpochSums` before being logged
        with ``sync_dist=False``; Lightning would still advise syncing once per key, thousands
        of lines for a Borzoi head. The advice is emitted after this hook, when Lightning
        collects the epoch's metrics, so the filter stays until the next epoch starts or
        training ends; any other key keeps its warning.
        """
        self._restore_warning_filters()
        context = warnings.catch_warnings()
        context.__enter__()
        names = "|".join(re.escape(key) for key in keys)
        warnings.filterwarnings(
            "ignore", message=rf"It is recommended to use `self\.log\('(?:{names})',", category=PossibleUserWarning
        )
        self._target_sync_advice = context

    def _restore_warning_filters(self) -> None:
        if self._target_sync_advice is not None:
            self._target_sync_advice.__exit__(None, None, None)
            self._target_sync_advice = None

    def on_train_end(self) -> None:
        self._restore_warning_filters()

    def teardown(self, stage: str) -> None:
        self._restore_warning_filters()

    def on_train_epoch_start(self) -> None:
        """Start empty per-target sums for the epoch, in the same layout on every rank."""
        self._restore_warning_filters()
        self._train_target_sums = TargetEpochSums(self._train_target_slots())

    def on_train_epoch_end(self) -> None:
        """Log each target's training metric for the epoch after one all-reduce of all their sums.

        Each value is the supervised-row-weighted mean ``sum(value * rows) / sum(rows)`` of the
        per-batch values over every rank, logged as ``<key>_epoch``.
        """
        sums = self._train_target_epoch_sums()
        epoch = sums.compute(lambda state: self.trainer.strategy.reduce(state, reduce_op="sum"), device=self.device)
        if epoch:
            self._silence_target_sync_advice(list(epoch))
        for key, value in epoch.items():
            self.log(key, value, prog_bar=False, on_step=False, on_epoch=True, sync_dist=False)
        sums.reset()

    def _compute_and_log_metrics(
        self,
        metrics: nn.ModuleList,
        names: list[str],
        prefix: str,
        sp: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute, log, and reset all metrics in *metrics*.

        Shared helper used by :meth:`on_validation_epoch_end`.

        Args:
            metrics: ``nn.ModuleList`` of TorchMetrics.
            names: Target names for per-target logging.
            prefix: Logging prefix (``"val"``).
            sp: Optional species name inserted into the log key for
                multi-species runs.

        Returns:
            Selection scores keyed by each metric's ``selection_key``.
        """
        selection: dict[str, torch.Tensor] = {}
        for metric in metrics:
            result = metric.compute()  # type: ignore[operator]
            metric.reset()  # type: ignore[operator]

            log_key = getattr(metric, "log_key", type(metric).__name__.lower())
            base = f"{prefix}__{log_key}__{sp}" if sp else f"{prefix}__{log_key}"

            if isinstance(result, Mapping):
                for key, value in result.items():
                    self.log(
                        f"{prefix}__{key}__{sp}" if sp else f"{prefix}__{key}",
                        value,
                        prog_bar=False,
                        on_epoch=True,
                        sync_dist=True,
                    )
                selection_key = getattr(metric, "selection_key", None)
                if selection_key is not None:
                    if selection_key in selection:
                        message = f"Two validation metrics provide the selection statistic {selection_key!r}."
                        logger.error(message)
                        raise ValueError(message)
                    selection[selection_key] = result[selection_key]
            elif getattr(metric, "is_per_target", False):
                result = torch.atleast_1d(result)  # size-1 result is squeezed to 0-dim by torchmetrics
                if isinstance(names, list):
                    for i, name in enumerate(names):
                        self.log(
                            f"{base}__{name}",
                            result[i],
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
            else:
                self.log(
                    base,
                    result,
                    prog_bar=False,
                    on_epoch=True,
                    sync_dist=True,
                )
        return selection

    def on_validation_epoch_end(self) -> None:
        """Compute and log all validation metrics accumulated during the epoch.

        Metrics whose ``is_per_target`` attribute is ``True`` return a ``(C,)``
        tensor; the module logs per-target values and the scalar mean.  All
        other metrics are logged as scalars keyed by their ``log_key``.

        For multi-species runs each species gets its own set of metrics,
        with the species name embedded in the log key
        (e.g. ``val__corr__human__track1``).  Multi-species selection
        statistics are summed over species into ``val__<selection_key>``, as
        baskerville sums its stop statistic over datasets; a single-species run
        logs its one species' score under the same key.
        """
        if self.mode == "single-species":
            self._compute_and_log_metrics(self.val_metrics, cast(list[str], self.model.target_names), prefix="val")
        else:
            totals: dict[str, torch.Tensor] = {}
            for sp in self.species:
                names = self._target_names_for_species(sp)
                selection = self._compute_and_log_metrics(
                    cast(nn.ModuleList, self.val_metrics_per_species[sp]), names, prefix="val", sp=sp
                )
                for key, value in selection.items():
                    totals[key] = totals[key] + value if key in totals else value
            for key, value in totals.items():
                self.log(f"val__{key}", value, prog_bar=True, on_epoch=True, sync_dist=True)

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
        if not self.scheduler_config:  # no scheduler: a constant learning rate
            return {"optimizer": optimizer}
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
