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
    :class:`~enhancerdesigner.training.metrics.PearsonCorrPerSamplePerTarget`
    for multi-bin models (Enformer) or
    :class:`~enhancerdesigner.training.metrics.PearsonCorrMeanAcrossBatchPerTarget`
    for scalar-output models (DilatedCNN with GAP).

``val_metrics_config``
    Full epoch-level metrics logged at the end of every validation epoch.
    Metrics whose ``is_per_target`` attribute is ``True`` (Pearson variants)
    produce a ``[C]`` tensor; the module logs both the per-target values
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

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.training.batch_utils import (
    process_multi_batch,
    process_single_batch,
)
from enhancerdesigner.utils.logger import setup_logger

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
            }
        )

        self.learning_rate = learning_rate
        self.mode = mode
        self.species = species if isinstance(species, (list, ListConfig)) else [species]

        # Finetuning mode: load pretrained model, apply adapter, apply freezing
        if finetuning_config is not None:
            self.model: BaseModel = self._build_finetuning_model(finetuning_config, target_names, model_config)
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
        # signature with [B, L, C] tensors, making them interchangeable.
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

    def _build_finetuning_model(
        self,
        finetuning_config: dict,
        target_names: list[str] | dict[str, list[str]],
        model_config: dict,
    ) -> BaseModel:
        """
        Build model for finetuning mode.

        Loads pretrained model, applies adapter, and applies freezing.

        Args:
            finetuning_config: Dict with keys:
                - pretrained_model: config for loading pretrained model
                - adapter: config for adapter (model_type, num_tracks, etc.)
                - freezing: config for freezing (freeze_groups or unfreeze_groups)
            target_names: Target names for the new head
            model_config: Model config (used as fallback for overrides)

        Returns:
            Model ready for finetuning (with adapter and freezing applied)
        """
        from enhancerdesigner.training.freezing import apply_freezing_config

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

        # 2. Build adapted model — dispatch by single-species vs multi-species
        if isinstance(target_names, dict):
            adapted_model = self._build_multi_species_finetuning_model(
                pretrained_model, target_names, finetuning_config, model_config
            )
        else:
            adapted_model = self._build_single_species_finetuning_model(
                pretrained_model, target_names, finetuning_config
            )

        # 3. Apply freezing
        freezing_config = finetuning_config.get("freezing")
        if freezing_config:
            apply_freezing_config(adapted_model, freezing_config)
        else:
            logger.warning("No freezing config provided - all parameters will be trainable")

        return cast(BaseModel, adapted_model)

    def _build_single_species_finetuning_model(
        self,
        pretrained_model: nn.Module,
        target_names: list[str],
        finetuning_config: dict,
    ) -> nn.Module:
        """Build finetuning model for single-species mode using adapter pattern.

        Args:
            pretrained_model: Loaded pretrained model.
            target_names: List of target track names.
            finetuning_config: Full finetuning config dict.

        Returns:
            Adapted model with new output head.
        """
        from enhancerdesigner.models.head_adapters import get_adapter_for_model

        adapter_config = finetuning_config.get("adapter", {})
        if not adapter_config:
            msg = "finetuning_config must contain 'adapter' section"
            logger.error(msg)
            raise ValueError(msg)

        num_tracks = len(target_names)
        model_type = adapter_config.get("model_type", "generic")
        adapter_kwargs = {k: v for k, v in adapter_config.items() if k != "model_type"}

        adapted_model = get_adapter_for_model(
            model=pretrained_model,  # type: ignore[arg-type]
            model_type=model_type,
            num_tracks=num_tracks,
            **adapter_kwargs,
        )

        adapted_model.target_names = target_names
        logger.info(f"Applied {model_type} adapter with {num_tracks} output tracks")
        return adapted_model

    def _build_multi_species_finetuning_model(
        self,
        pretrained_model: nn.Module,
        target_names: dict[str, list[str]],
        finetuning_config: dict,
        model_config: dict,
    ) -> nn.Module:
        """Build finetuning model for multi-species mode.

        Constructs an EnformerWrapper with per-species output heads and copies
        backbone weights from the pretrained model.  The adapter config is
        skipped because adapters produce a single tensor, whereas multi-species
        requires ``dict[str, Tensor]`` output.

        Args:
            pretrained_model: Loaded pretrained EnformerWrapper.
            target_names: Dict mapping species to list of track names.
            finetuning_config: Full finetuning config dict.
            model_config: Model architecture config (provides depth, dim, heads
                as fallback when not available on the pretrained model).

        Returns:
            New EnformerWrapper with per-species heads and pretrained backbone.
        """
        from enhancerdesigner.models.enformer import (
            ENFORMER_DEFAULT_DIM,
            EnformerWrapper,
        )

        if not isinstance(pretrained_model, EnformerWrapper):
            msg = (
                f"Multi-species finetuning requires an EnformerWrapper pretrained model, "
                f"got {type(pretrained_model).__name__}"
            )
            logger.error(msg)
            raise TypeError(msg)

        logger.info(
            "Multi-species finetuning: skipping adapter, constructing EnformerWrapper with per-species heads directly."
        )

        # Build output_heads from target_names
        output_heads = {species: len(tracks) for species, tracks in target_names.items()}
        logger.info(f"Output heads: {output_heads}")

        # Extract architecture params: prefer model_config, fall back to defaults
        # that match the standard pretrained Enformer from HuggingFace.
        depth = model_config.get("depth", 11)
        heads = model_config.get("heads", 8)
        dim = model_config.get("dim", ENFORMER_DEFAULT_DIM)

        # Forward any remaining model_config keys as enformer_kwargs
        # (e.g. target_length, dropout_rate, use_checkpointing)
        consumed_keys = {"depth", "heads", "dim", "_target_", "target_names", "species_list"}
        extra_kwargs = {k: v for k, v in model_config.items() if k not in consumed_keys}

        new_model = EnformerWrapper(
            output_heads=output_heads,
            depth=depth,
            heads=heads,
            dim=dim,
            input_length=pretrained_model.input_length,
            bin_size=pretrained_model.bin_size,
            output_bins=pretrained_model.output_bins,
            **extra_kwargs,
        )

        # Copy backbone weights, skip head weights (different shapes)
        pretrained_state = pretrained_model.state_dict()
        new_state = new_model.state_dict()
        copied_keys = []
        for key in pretrained_state:
            if key.startswith("model._heads."):
                continue
            if key in new_state:
                new_state[key] = pretrained_state[key]
                copied_keys.append(key)

        new_model.load_state_dict(new_state)
        logger.info(f"Copied {len(copied_keys)} parameter tensors from pretrained backbone (skipped head weights)")

        new_model.target_names = target_names
        return new_model

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, seq: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        """Forward pass through the underlying model.

        Args:
            seq: Integer-encoded input sequence ``(B, L)``.

        Returns:
            Model predictions. Single-species: ``(B, T, C)``.
            Multi-species: ``dict[species, (B, T, C)]``.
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
                    # value is [C] — log per-target and mean
                    if isinstance(names, list):
                        for i, name in enumerate(names):
                            self.log(
                                f"train__{log_key}__{name}",
                                value[i],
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
                        if isinstance(names, list):
                            for i, name in enumerate(names):
                                self.log(
                                    f"train__{log_key}__{sp}__{name}",
                                    value[i],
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

    def on_validation_epoch_end(self) -> None:
        """Compute and log all validation metrics accumulated during the epoch.

        Metrics whose ``is_per_target`` attribute is ``True`` return a ``[C]``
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
