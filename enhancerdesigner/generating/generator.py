"""
Sequence generator using ledidi optimization.

This module contains the main generator class that orchestrates the sequence
design workflow using any model as an oracle and various sequence providers.
"""

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import wandb
from ledidi import Ledidi
from omegaconf import DictConfig, ListConfig, OmegaConf

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.track_utils import (
    create_target_vector,
    format_fasta_header,
)

logger = setup_logger(__name__)


class LedidiWithCallback(Ledidi):
    """Extended Ledidi class with callback support for real-time logging."""

    def __init__(self, *args, callback=None, min_improvement=1e-4, **kwargs):
        """
        Initialize Ledidi with optional callback.

        Args:
            callback: Optional callable(iteration, input_loss, output_loss,
                     total_loss, mean_edits, n_iter_wo_improvement)
                     called after each optimization step.
            min_improvement: Minimum relative improvement in total_loss to
                     count as progress and reset early stopping counter.
                     E.g. 1e-4 means loss must drop by 0.01%.
        """
        self.weights: torch.Tensor | None = None  # This will be initialized in the parent class
        super().__init__(*args, **kwargs)
        self.callback = callback
        self.min_improvement = min_improvement

    def fit_transform(self, X, y_bar):
        """Apply the Ledidi procedure with callback support."""
        optimizer = torch.optim.AdamW((self.weights,), lr=self.lr)
        history = {
            "mean_edits": [],
            "input_loss": [],
            "output_loss": [],
            "total_loss": [],
            "batch_size": self.batch_size,
        }

        if self.input_mask is not None:
            self.weights.requires_grad = False
            self.weights[:, :, self.input_mask] = float("-inf")
            self.weights[X.type(torch.bool)] = 0
            self.weights.requires_grad = True

        inpainting_mask = X[0].sum(dim=0) == 1
        # Oracle already returns the correct shape [B, n_tracks], no need for indexing
        y_hat = self.model(X)
        if hasattr(self, "target") and self.target is not None:
            y_hat = y_hat[:, self.target]

        n_iter_wo_improvement = 0
        output_loss_tensor = self.output_loss(y_hat, y_bar)

        output_loss = output_loss_tensor.item()

        best_input_loss = 0.0
        best_output_loss = output_loss
        best_total_loss = output_loss
        best_sequence = X
        best_weights = torch.clone(self.weights)

        X_ = X.expand(self.batch_size, *X.shape[1:])
        y_bar = y_bar.expand(self.batch_size, *y_bar.shape[1:])

        tic = time.time()
        initial_tic = time.time()
        if self.verbose:
            logger.info(
                ("iter=I\tinput_loss=0.0\toutput_loss={:4.4}\t" + "total_loss={:4.4}\ttime=0.0").format(
                    output_loss, best_total_loss
                )
            )

        for i in range(1, self.max_iter + 1):
            X_hat = self(X)
            # Oracle already returns the correct shape [B, n_tracks], no need for indexing
            y_hat = self.model(X_hat)
            if hasattr(self, "target") and self.target is not None:
                y_hat = y_hat[:, self.target]

            # by ledidi default input_loss = torch.nn.L1Loss(reduction='sum')
            input_loss = self.input_loss(X_hat[:, :, inpainting_mask], X_[:, :, inpainting_mask]) / (X_hat.shape[0] * 2)
            output_loss = self.output_loss(y_hat, y_bar)

            total_loss = output_loss + self.l * input_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            input_loss_val = input_loss.item()
            output_loss_val = output_loss.item()
            total_loss_val = total_loss.item()
            mean_edits_val = (X_hat.argmax(dim=1) != X_.argmax(dim=1)).float().sum(dim=1).mean().item()

            # Call callback for real-time logging
            if self.callback is not None:
                self.callback(i, input_loss_val, output_loss_val, total_loss_val, mean_edits_val, n_iter_wo_improvement)

            if self.verbose and i % self.report_iter == 0:
                logger.info(
                    f"iter={i}\tmean_edits={mean_edits_val:4.1f}\tinput_loss={input_loss_val:4.4}\toutput_loss={output_loss_val:4.4}\t"
                    f"total_loss={total_loss_val:4.4}\tpatience={n_iter_wo_improvement}/{self.early_stopping_iter}\ttime={time.time() - tic:4.4}"
                )

                tic = time.time()

            if self.return_history:
                history["mean_edits"].append(mean_edits_val)
                history["input_loss"].append(input_loss_val)
                history["output_loss"].append(output_loss_val)
                history["total_loss"].append(total_loss_val)

            if total_loss_val < best_total_loss * (1 - self.min_improvement):
                best_input_loss = input_loss_val
                best_output_loss = output_loss_val
                best_total_loss = total_loss_val

                best_sequence = torch.clone(X_hat)
                best_weights = torch.clone(self.weights)

                n_iter_wo_improvement = 0
            else:
                n_iter_wo_improvement += 1
                if n_iter_wo_improvement == self.early_stopping_iter:
                    break

        optimizer.zero_grad()
        self.weights = torch.nn.Parameter(best_weights)

        if self.verbose:
            logger.info(
                ("iter=F\tinput_loss={:4.4}\toutput_loss={:4.4}\t" + "total_loss={:4.4}\ttime={:4.4}").format(
                    best_input_loss, best_output_loss, best_total_loss, time.time() - initial_tic
                )
            )

        if self.return_history:
            return best_sequence, history
        return best_sequence


def ledidi_with_callback(model, X, y_bar, callback=None, **kwargs):
    """
    Wrapper around ledidi that uses LedidiWithCallback for real-time logging.

    Args:
        callback: Optional callable(iteration, input_loss, output_loss, total_loss)
    """
    return_designer = kwargs.pop("return_designer", False)
    return_history = kwargs.pop("return_history", False)
    n_repeats = kwargs.pop("n_repeats", 1)
    n_samples = kwargs.pop("n_samples", None)
    device = kwargs.pop("device", "cuda")

    if not isinstance(n_repeats, int) or n_repeats <= 0:
        raise ValueError(f"n_repeats must be a positive integer, not `{n_repeats}`")

    if n_samples is not None and (not isinstance(n_samples, int) or n_samples <= 0):
        raise ValueError(f"n_samples must be a positive integer, not `{n_samples}`")

    if not isinstance(y_bar, list):
        y_bar = [y_bar]

    ny = len(y_bar)

    X = X.to(device)
    X_bar: list[Any] = [[] for _ in range(ny)]
    designers: list[Any] = [[] for _ in range(ny)]
    histories: list[Any] = [[] for _ in range(ny)]

    for i, y_bar_i in enumerate(y_bar):
        y_bar_i = y_bar_i.to(device)

        for _j in range(n_repeats):
            designer = LedidiWithCallback(
                model, shape=X.shape[-2:], return_history=return_history, callback=callback, **kwargs
            ).to(device)
            X_bar_ = designer.fit_transform(X, y_bar_i)

            if return_history:
                X_bar_, history = X_bar_
                histories[i].append(history)

            designers[i].append(designer)

            if n_samples is not None:
                n_iter = n_samples // designer.batch_size + 1
                X_bar_ = torch.cat([designer(X) for _ in range(n_iter)], dim=0)[:n_samples]

            X_bar[i].append(X_bar_)

        X_bar[i] = torch.stack(X_bar[i])

    X_bar = torch.stack(X_bar)  # type: ignore[assignment]

    if n_repeats == 1:
        X_bar = X_bar[:, 0]  # type: ignore[call-overload]
        designers = [d[0] for d in designers]
        histories = None if not return_history else [h[0] for h in histories]

    if len(y_bar) == 1:
        X_bar = X_bar[0]
        designers = designers[0]
        histories = None if not return_history else histories[0]

    ledidi_output = [X_bar]

    if return_designer:
        ledidi_output.append(designers)

    if return_history:
        ledidi_output.append(histories)

    return ledidi_output[0] if len(ledidi_output) == 1 else ledidi_output


def compute_sequence_stats(x: torch.Tensor) -> dict[str, float]:
    """Compute GC content and nucleotide composition from a one-hot tensor.

    Args:
        x: One-hot encoded sequence tensor of shape ``(4, L)`` or ``(B, 4, L)``.
           Channels are ordered A, C, G, T.
           If batched, stats are computed for the first sequence only.

    Returns:
        Dict with keys ``gc_content``, ``frac_A``, ``frac_C``, ``frac_G``, ``frac_T``.
        All values are fractions in [0, 1].
    """
    if x.dim() == 3:
        x = x[0]
    # x: (4, L) — channels are A=0, C=1, G=2, T=3
    indices = x.argmax(dim=0)  # (L,)
    length = indices.shape[0]
    counts_A = (indices == 0).sum().item()
    counts_C = (indices == 1).sum().item()
    counts_G = (indices == 2).sum().item()
    counts_T = (indices == 3).sum().item()
    gc = (counts_G + counts_C) / length if length > 0 else 0.0
    return {
        "gc_content": gc,
        "frac_A": counts_A / length if length > 0 else 0.0,
        "frac_C": counts_C / length if length > 0 else 0.0,
        "frac_G": counts_G / length if length > 0 else 0.0,
        "frac_T": counts_T / length if length > 0 else 0.0,
    }


class LoggingWrapper(torch.nn.Module):
    """Wrapper that logs oracle calls in real-time during optimization."""

    def __init__(self, oracle, original_sequence, log_every_n=10, log_sequences=True):
        super().__init__()
        self.oracle = oracle
        self.original_sequence = original_sequence
        self.log_every_n = log_every_n
        self.log_sequences = log_sequences
        self.call_count = 0
        self.iteration = 0
        self.sequence_snapshots = []  # Store sequences at intervals

        # Check if oracle or its inner model uses DataParallel
        self.is_data_parallel = isinstance(oracle, torch.nn.DataParallel) or (
            hasattr(oracle, "model") and isinstance(oracle.model, torch.nn.DataParallel)
        )

    def forward(self, x):
        """Forward pass with logging."""
        self.call_count += 1

        # Log periodically during optimization
        if self.call_count % self.log_every_n == 0:
            if wandb.run:
                with torch.no_grad():
                    # Calculate number of edits from original
                    batch_size = x.shape[0]
                    seq_len = self.original_sequence.shape[1]
                    num_channels = self.original_sequence.shape[2]
                    orig_expanded = self.original_sequence.expand(batch_size, seq_len, num_channels)
                    n_edits = (x.argmax(dim=1) != orig_expanded.argmax(dim=1)).float().sum(dim=1)

                    # Get predictions
                    y = self.oracle(x)  # [B, n_tracks]

                    # Compute sequence composition for first sample in batch
                    stats = compute_sequence_stats(x[0])

                    # Log metrics
                    wandb.log(
                        {
                            "ledidi_realtime/call_count": self.call_count,
                            "ledidi_realtime/mean_edits": n_edits.mean().item(),
                            "ledidi_realtime/min_edits": n_edits.min().item(),
                            "ledidi_realtime/max_edits": n_edits.max().item(),
                            "ledidi_realtime/mean_prediction": y.mean().item(),
                            "ledidi_realtime/std_prediction": y.std().item(),
                            "ledidi_realtime/gc_content": stats["gc_content"],
                            "ledidi_realtime/frac_A": stats["frac_A"],
                            "ledidi_realtime/frac_C": stats["frac_C"],
                            "ledidi_realtime/frac_G": stats["frac_G"],
                            "ledidi_realtime/frac_T": stats["frac_T"],
                        }
                    )

                    # Store sequence snapshot (just the first in batch)
                    if self.log_sequences:
                        # Handle both single-track [B, 1] and multi-track [B, n_tracks]
                        pred_value = y[0].mean().item() if y[0].numel() > 1 else y[0].item()
                        self.sequence_snapshots.append(
                            {
                                "call_count": self.call_count,
                                "sequence": x[0].detach().cpu().clone(),
                                "prediction": pred_value,  # Mean across tracks for multi-track
                                "n_edits": n_edits[0].item(),
                            }
                        )

        # Always call oracle
        return self.oracle(x)


class DesignOracle(torch.nn.Module):
    """
    Model-agnostic oracle for Ledidi sequence optimization.

    Wraps any model that implements ``predict_on_design()`` (i.e. any
    :class:`~enhancerdesigner.models.base.BaseModel` subclass or
    :class:`~enhancerdesigner.models.enformer.EnformerWrapper`).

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
    ):
        super().__init__()
        self.model = model
        self.target_tracks = target_tracks
        self.reduce = reduce
        self.padding_mode = padding_mode
        self.species = species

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
        logger.info(f"  Padding mode: {padding_mode}")
        logger.info(f"  Species: {species}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: delegates to model.predict_on_design().

        Args:
            x: ``(B, 4, design_length)`` — channels-first one-hot sequence.

        Returns:
            ``(B, n_tracks)`` if reduce is set, else ``(B, design_bins, n_tracks)``.
        """
        return self.model.predict_on_design(
            x,
            padding_mode=self.padding_mode,
            reduce=self.reduce,
            target_tracks=self.target_tracks,
            species=self.species,
        )


class MultiModelDesignOracle(torch.nn.Module):
    """Wraps multiple :class:`DesignOracle` instances, concatenating their outputs.

    Mirrors the behaviour of ``ledidi.DesignWrapper`` but operates on
    :class:`DesignOracle` objects so that each constituent model retains its own
    padding, species, and track-reduction configuration.

    The outputs of every oracle are concatenated along the last dimension, so
    if two oracles each return ``(B, k)`` tensors the result is ``(B, 2k)``.
    This concatenated tensor is then compared against a combined target
    ``y_bar`` built by concatenating the per-model targets in the same order.


    Parameters
    ----------
    oracles:
        A sequence of :class:`DesignOracle` instances, one per model.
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


class LedidiGenerator:
    """Generator that optimizes SHORT sequences with one or more oracle models.

    When a list of models (and optionally a list of matching
    ``target_config`` dicts) is provided, the generator builds a
    :class:`MultiModelDesignOracle` that concatenates predictions from every
    model before computing the Ledidi loss.  This mirrors the behaviour of
    ``ledidi.DesignWrapper`` while preserving each model's individual padding,
    species, and track-reduction settings.

    A single model can still be supplied, in which case behaviour is identical
    to the previous single-model API.
    """

    def __init__(
        self,
        model: BaseModel | list[BaseModel],
        sequence_provider,
        target_config: dict | list[dict],
        ledidi_params: dict | None = None,
        logging_config: dict | None = None,
        output_path: str = "generated_sequences",
        log_all_predictions: bool = False,
    ):
        # Hydra wraps Python list kwargs as ListConfig and DictConfig kwargs as
        # DictConfig; normalise to plain Python types here so all isinstance(…, list)
        # guards throughout this class (and generate()) behave correctly regardless
        # of whether the constructor was called directly or via hydra.utils.instantiate.
        # After normalisation: model is BaseModel | list[BaseModel],
        #                      target_config is dict | list[dict].
        if isinstance(model, ListConfig):
            model = list(model)
        if isinstance(target_config, (ListConfig, DictConfig)):
            target_config = OmegaConf.to_container(target_config, resolve=True)

        self.model = model
        self.sequence_provider = sequence_provider
        self.target_config = target_config
        self.ledidi_params = ledidi_params or {}
        self.logging_config = logging_config or {}
        self.output_path = Path(output_path)
        self.log_all_predictions = log_all_predictions

        logger.debug("Initialized LedidiGenerator")
        if isinstance(model, list):
            for m in model:
                m.eval()
        else:
            model.eval()

    def _prepare_target_from_names(
        self,
        device: torch.device,
        model: BaseModel | None = None,
        config: dict | None = None,
    ) -> tuple[list[int], torch.Tensor, dict]:
        """
        Prepare target configuration using track names.

        Args:
            device: Target device for tensors.
            model: Model to use. Defaults to ``self.model`` (single-model case).
            config: Target config dict. Defaults to ``self.target_config``.

        Returns:
            Tuple of (target_tracks, y_bar, metadata)
        """
        model = model if model is not None else self.model  # type: ignore[assignment]
        config = config if config is not None else self.target_config  # type: ignore[assignment]

        # Get model's track names
        if not hasattr(model, "target_names"):
            raise ValueError(
                "Model does not have 'target_names' attribute. "
                "Track name-based configuration requires models trained with lightning "
                "or manually configured with target names."
            )

        all_track_names = model.target_names  # type: ignore[union-attr]
        if isinstance(all_track_names, dict):
            # Multi-species model - use specified species
            species = config.get("species", "human")
            if species not in all_track_names:
                raise ValueError(f"Species '{species}' not found in model. Available: {list(all_track_names.keys())}")
            all_track_names = all_track_names[species]

        logger.info(f"Model has {len(all_track_names)} tracks")

        # Get track specification
        track_targets = config.get("track_targets", {})
        if not track_targets:
            raise ValueError(
                "track_targets not specified in target_config. Expected dict mapping track names to target values."
            )

        # Get sparsity settings
        sparsity_mode = config.get("sparsity_mode", "ignore")
        default_value = config.get("default_value", 0.0)
        fuzzy_match = config.get("fuzzy_match", True)

        # Create target vector
        assert isinstance(all_track_names, list)
        y_bar, metadata = create_target_vector(
            track_spec=track_targets,
            all_track_names=all_track_names,
            sparsity_mode=sparsity_mode,
            default_value=default_value,
            fuzzy_match=fuzzy_match,
        )

        # Move to device and add batch dimension
        y_bar = y_bar.to(device).unsqueeze(0)  # [1, n_tracks]

        # Get target tracks for oracle
        target_tracks = metadata["selected_tracks"]

        logger.info(f"Configured targets for {metadata['n_specified_tracks']} tracks:")
        for name, value in track_targets.items():
            logger.info(f"  {name}: {value}")

        if sparsity_mode != "ignore":
            logger.info(f"Sparsity mode: {sparsity_mode} (default value: {default_value})")

        return target_tracks, y_bar, metadata

    def _prepare_target_from_indices(
        self,
        device: torch.device,
        config: dict | None = None,
    ) -> tuple[list[int], torch.Tensor, dict]:
        """
        Prepare target configuration using legacy track indices.

        Args:
            device: Target device for tensors.
            config: Target config dict. Defaults to ``self.target_config``.

        Returns:
            Tuple of (target_tracks, y_bar, metadata)
        """
        config = config if config is not None else self.target_config  # type: ignore[assignment]

        target_tracks = config.get("tracks")
        if target_tracks is None:
            raise ValueError("'tracks' not specified in target_config")

        signals = config.get("signals")
        if signals is None:
            raise ValueError("'signals' not specified in target_config")

        # Convert to tensor
        y_bar = torch.tensor(signals, device=device, dtype=torch.float32).unsqueeze(0)  # [1, n_tracks]

        # Create minimal metadata for compatibility
        metadata = {
            "track_spec": {f"track_{i}": v for i, v in enumerate(signals)},
            "track_indices": list(range(len(signals))),
            "signal_values": signals,
            "selected_tracks": list(target_tracks)
            if not isinstance(target_tracks, int)
            else list(range(target_tracks)),
            "sparsity_mode": "ignore",
            "n_specified_tracks": len(signals),
            "n_total_tracks": len(signals),
            "track_names_resolved": None,
        }

        logger.info(f"Using legacy index-based configuration with {len(signals)} tracks")

        return target_tracks, y_bar, metadata

    def generate(self, target_indices: int | list | None = None) -> dict[str, Any]:
        """Run sequence generation workflow."""
        logger.info("Starting sequence generation workflow...")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Normalise model(s) and config(s) to lists for uniform handling
        models: list[BaseModel] = self.model if isinstance(self.model, list) else [self.model]  # type: ignore[assignment]
        configs: list[dict] = (
            self.target_config
            if isinstance(self.target_config, list)
            else [self.target_config] * len(models)
        )

        if len(models) != len(configs):
            raise ValueError(
                f"Number of models ({len(models)}) must match number of target_configs ({len(configs)}). "
                "Pass either a single target_config (shared by all models) or one per model."
            )

        # Move all models to device
        for i, m in enumerate(models):
            models[i] = m.to(device)
            models[i].eval()

        # Keep self.model in sync (single-model compat)
        self.model = models[0] if len(models) == 1 else models  # type: ignore[assignment]

        # Log GPU info
        if torch.cuda.is_available():
            n_gpus = torch.cuda.device_count()
            logger.info(f"Available GPUs: {n_gpus}")
            if n_gpus > 1:
                logger.info("Multi-GPU support will be enabled for oracle")
                # Suggest batch size for multi-GPU
                current_batch_size = self.ledidi_params.get("batch_size", 16)
                if current_batch_size < n_gpus * 8:
                    suggested_batch_size = n_gpus * 16
                    logger.warning(
                        f"Current batch_size ({current_batch_size}) may be too small for {n_gpus} GPUs. "
                        f"Consider increasing to {suggested_batch_size} for better GPU utilization."
                    )

        X = self.sequence_provider.get_sequences(1)  # [1, 4, design_length]
        X = X.to(device)
        X.requires_grad = True

        design_length = X.shape[2]
        logger.info(f"Design sequence length: {design_length} bp")

        # Build per-model oracles and prepare combined target
        if len(models) == 1:
            # Single model — original code path, keeps full backward compatibility
            config = configs[0]
            use_track_names = "track_targets" in config

            if use_track_names:
                target_tracks, y_bar, target_metadata = self._prepare_target_from_names(
                    device, model=models[0], config=config
                )
            else:
                target_tracks, y_bar, target_metadata = self._prepare_target_from_indices(
                    device, config=config
                )

            oracle: torch.nn.Module = DesignOracle(
                model=models[0],
                target_tracks=target_tracks,
                reduce=config.get("reduce", "mean"),
                padding_mode=config.get("padding_mode", "random"),
                species=config.get("species", "human"),
            )
        else:
            # Multiple models — build one DesignOracle per model and combine
            logger.info(f"Using {len(models)} models for multi-model oracle")
            per_model_oracles: list[DesignOracle] = []
            all_y_bars: list[torch.Tensor] = []
            all_metadata: list[dict] = []

            for model_i, config_i in zip(models, configs, strict=True):
                use_track_names = "track_targets" in config_i

                if use_track_names:
                    target_tracks_i, y_bar_i, metadata_i = self._prepare_target_from_names(
                        device, model=model_i, config=config_i
                    )
                else:
                    target_tracks_i, y_bar_i, metadata_i = self._prepare_target_from_indices(
                        device, config=config_i
                    )

                per_model_oracles.append(
                    DesignOracle(
                        model=model_i,
                        target_tracks=target_tracks_i,
                        reduce=config_i.get("reduce", "mean"),
                        padding_mode=config_i.get("padding_mode", "random"),
                        species=config_i.get("species", "human"),
                    )
                )
                all_y_bars.append(y_bar_i)
                all_metadata.append(metadata_i)

            oracle = MultiModelDesignOracle(per_model_oracles)
            y_bar = torch.cat(all_y_bars, dim=1)  # [1, total_n_tracks]
            target_metadata = all_metadata  # list of per-model metadata dicts

        # Wrap oracle with logging for real-time tracking
        oracle_wrapped: torch.nn.Module = oracle
        if wandb.run:
            oracle_wrapped = LoggingWrapper(
                oracle=oracle,
                original_sequence=X,
                log_every_n=10,  # Log every 10 forward passes
                log_sequences=True,
            )
            logger.info("Enabled real-time optimization logging")

        # Get original predictions (oracle handles padding)
        with torch.no_grad():
            y_orig = oracle(X).to(device)  # [1, n_tracks]

        logger.info(f"Original predictions: {y_orig.squeeze().cpu().numpy()}")

        # y_bar already prepared and moved to device

        # make sure y_bar is same shape as y_orig
        if y_bar.shape[1] != y_orig.shape[1]:
            raise ValueError(
                f"Target shape {y_bar.shape} does not match oracle output shape {y_orig.shape}. "
                f"Check track specification."
            )

        logger.info(f"Target predictions: {y_bar.squeeze().cpu().numpy()}")

        # Ensure return_history is enabled for logging and instantiate loss functions
        ledidi_params_with_history = self.ledidi_params.copy()
        ledidi_params_with_history["return_history"] = True

        # Create callback for real-time loss logging
        def loss_callback(iteration, input_loss, output_loss, total_loss, mean_edits, n_iter_wo_improvement):
            """Callback to log losses and edit count in real-time during optimization."""
            if wandb.run:
                wandb.log(
                    {
                        "ledidi_realtime/iteration": iteration,
                        "ledidi_realtime/input_loss": input_loss,
                        "ledidi_realtime/output_loss": output_loss,
                        "ledidi_realtime/total_loss": total_loss,
                        "ledidi_realtime/mean_edits": mean_edits,
                        "ledidi_realtime/patience_used": n_iter_wo_improvement,
                    },
                    step=iteration,
                )

        logger.info(f"Running ledidi optimization on {design_length} bp sequence...")
        result = ledidi_with_callback(oracle_wrapped, X, y_bar, callback=loss_callback, **ledidi_params_with_history)

        # Handle result - ledidi (history is always returned now)
        if isinstance(result, list):
            # List format: check what's included based on params
            if self.ledidi_params.get("return_designer", False):
                X_bar, _, history = result  # X_bar, designers, history // not used atm tho
            else:
                X_bar, history = result
        else:
            # Single tensor returned (shouldn't happen since we force return_history)
            X_bar = result
            history = None

        # Log how many sequences were generated
        n_sequences = X_bar.shape[0]
        if n_sequences > 1:
            logger.info(f"Generated {n_sequences} sequences (keeping all)")

        logger.info(f"Optimized sequence shape: {X_bar.shape}")

        # Get final predictions (for all kept sequences)
        with torch.no_grad():
            y_hat = oracle(X_bar).to(device)  # All kept sequences
        logger.info(f"Final predictions (best): {y_hat[0].squeeze().cpu().numpy()}")
        if y_hat.shape[0] > 1:
            logger.info(f"All {y_hat.shape[0]} final predictions:")
            for i in range(y_hat.shape[0]):
                logger.info(f"  Seq {i + 1}: {y_hat[i].cpu().numpy()}")

        # Package results
        improvements = y_hat - y_orig

        # Compute all-track predictions if needed
        all_predictions_original = None
        all_predictions_designed = None
        # For multi-model case (target_metadata is a list) skip per-sparsity shortcut
        if isinstance(target_metadata, dict):
            sparsity_mode = target_metadata.get("sparsity_mode", "ignore")
        else:
            sparsity_mode = "ignore"

        if sparsity_mode == "zero":
            # Oracle already returns all tracks
            all_predictions_original = y_orig
            all_predictions_designed = y_hat
        elif self.log_all_predictions and isinstance(target_metadata, dict):
            # Need separate oracle call for all tracks (single-model only)
            all_track_names = self._get_all_track_names()
            if all_track_names:
                oracle_all = DesignOracle(
                    model=models[0],
                    target_tracks=None,
                    reduce=configs[0].get("reduce", "mean"),
                    padding_mode=configs[0].get("padding_mode", "random"),
                    species=configs[0].get("species", "human"),
                )
                with torch.no_grad():
                    all_predictions_original = oracle_all(X).to(device)
                    all_predictions_designed = oracle_all(X_bar).to(device)
                logger.info(f"Computed all-track predictions: {all_predictions_designed.shape}")

        # Compute edit counts vs original
        n_sequences = X_bar.shape[0]
        orig_indices = X.argmax(dim=1).cpu()  # [1, design_length]
        designed_indices = X_bar.argmax(dim=1).cpu()  # [n_seqs, design_length]
        edit_counts = (designed_indices != orig_indices.expand_as(designed_indices)).sum(dim=1)  # [n_seqs]
        logger.info(f"Edit counts vs original: {edit_counts.cpu().numpy()}")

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

        results = {
            "original_sequences": X,
            "designed_sequences": X_bar,
            "original_predictions": y_orig,
            "designed_predictions": y_hat,
            "target_predictions": y_bar,
            "improvements": improvements,
            "all_predictions_original": all_predictions_original,
            "all_predictions_designed": all_predictions_designed,
            "edit_counts": edit_counts,
            "pairwise_edit_counts": pairwise_edit_counts,
            "original_stats": original_stats,
            "designed_stats": designed_stats,
            "optimization_history": history,
            "sequence_snapshots": sequence_snapshots,
            "sequence_metadata": self.sequence_provider.get_metadata(),
            "target_metadata": target_metadata,
            "model_info": {
                "design_length": design_length,
                "model_class": (
                    [m.__class__.__name__ for m in self.model]
                    if isinstance(self.model, list)
                    else self.model.__class__.__name__
                ),
            },
            "generation_params": {
                "target_config": self.target_config,
                "ledidi_params": self.ledidi_params,
            },
        }

        logger.info("Generation complete!")
        logger.info(f"  Per-track improvements: {improvements.squeeze().cpu().numpy()}")
        for i in range(n_sequences):
            edit_pct = 100.0 * edit_counts[i].item() / design_length
            logger.info(f"  Seq {i + 1}: {edit_counts[i].item()} edits ({edit_pct:.1f}% of {design_length} bp)")

        # Save sequences to disk
        save_paths = self._save_sequences(results)
        results["save_paths"] = save_paths

        return results

    def _compute_target(
        self, y_orig: torch.Tensor, target_improvement: torch.Tensor, target_indices=None
    ) -> torch.Tensor:
        return y_orig + target_improvement

    def _one_hot_to_sequence(self, one_hot_tensor: torch.Tensor) -> str:
        """Convert one-hot encoded tensor to nucleotide string(s).

        Args:
            one_hot_tensor: [4, length], [1, 4, length], or [k, 4, length] tensor

        Returns:
            Nucleotide sequence string if single sequence, list of strings if multiple
        """
        if one_hot_tensor.dim() == 3:
            one_hot_tensor = one_hot_tensor[0]

        nt_map = {0: "A", 1: "C", 2: "G", 3: "T"}
        indices = one_hot_tensor.argmax(dim=0).cpu().numpy()
        return "".join(nt_map[idx] for idx in indices)

    def _one_hot_to_sequences(self, one_hot_tensor: torch.Tensor) -> list[str]:
        """Convert batch of one-hot tensors to list of nucleotide strings.

        Args:
            one_hot_tensor: [B, 4, length] tensor

        Returns:
            List of nucleotide sequence strings
        """
        if one_hot_tensor.dim() == 2:
            return [self._one_hot_to_sequence(one_hot_tensor)]
        return [self._one_hot_to_sequence(one_hot_tensor[i]) for i in range(one_hot_tensor.shape[0])]

    def _get_all_track_names(self) -> list[str]:
        """Get all track names from the model for the configured species.

        For multi-model generators, returns track names from the first model only.

        Returns:
            List of all track names, or empty list if model has no target_names.
        """
        model = self.model[0] if isinstance(self.model, list) else self.model  # type: ignore[index]
        config = self.target_config[0] if isinstance(self.target_config, list) else self.target_config  # type: ignore[index]
        if hasattr(model, "target_names"):
            names = model.target_names
            if isinstance(names, dict):
                species = config.get("species", "human")
                return names.get(species, [])
            return list(names)
        return []

    def _save_sequences(
        self,
        results: dict[str, Any],
    ):
        """Save designed sequences to simple text files.

        Args:
            results: Results dictionary from generate()
        """

        self.output_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving sequences to {self.output_path}...")

        # Convert sequences to strings
        original_seq = self._one_hot_to_sequence(results["original_sequences"])
        designed_seqs = self._one_hot_to_sequences(results["designed_sequences"])
        n_designed = len(designed_seqs)

        # Save original sequence
        original_path = self.output_path / "original_sequence.txt"
        with open(original_path, "w") as f:
            orig_pred = results["original_predictions"].squeeze().cpu().numpy()
            f.write(f"# Original Sequence (prediction: {orig_pred})\n")
            f.write(original_seq + "\n")

        logger.info(f"Saved original sequence to {original_path}")

        # Save designed sequences (one file per sequence if multiple)
        designed_paths = []
        for i, designed_seq in enumerate(designed_seqs):
            suffix = "" if n_designed == 1 else f"_rank{i + 1}"
            designed_path = self.output_path / f"designed_sequence{suffix}.txt"

            with open(designed_path, "w") as f:
                des_pred = (
                    results["designed_predictions"][i].cpu().numpy()
                    if n_designed > 1
                    else results["designed_predictions"].squeeze().cpu().numpy()
                )
                target_pred = results["target_predictions"].squeeze().cpu().numpy()
                improvements = (
                    results["improvements"][i].cpu().numpy()
                    if n_designed > 1
                    else results["improvements"].squeeze().cpu().numpy()
                )

                f.write(f"# Designed Sequence (Rank {i + 1}/{n_designed})\n")
                f.write(f"# Prediction: {des_pred}\n")
                f.write(f"# Target: {target_pred}\n")
                f.write(f"# Improvement: {improvements}\n")
                f.write(designed_seq + "\n")

            designed_paths.append(designed_path)
            logger.info(f"Saved designed sequence {i + 1}/{n_designed} to {designed_path}")

        # Save sequence evolution if snapshots available
        if results.get("sequence_snapshots"):
            evolution_path = self.output_path / "sequence_evolution.txt"
            with open(evolution_path, "w") as f:
                f.write("# Sequence Evolution Throughout Optimization\n")
                f.write("# Format: [call_count] [n_edits] [prediction] sequence\n\n")

                for snapshot in results["sequence_snapshots"]:
                    seq = self._one_hot_to_sequence(snapshot["sequence"])
                    f.write(f"[{snapshot['call_count']}] ")
                    f.write(f"[edits: {int(snapshot['n_edits'])}] ")
                    f.write(f"[pred: {snapshot['prediction']:.4f}] ")
                    f.write(seq + "\n")

            logger.info(f"Saved {len(results['sequence_snapshots'])} sequence snapshots to {evolution_path}")

        # Also save as FASTA for convenience
        target_metadata = results.get("target_metadata", {})
        # For multi-model case target_metadata is a list — fall back to legacy format
        if isinstance(target_metadata, list):
            track_spec = {}
            track_names_resolved = None
            track_indices = []
            sparsity_mode = "ignore"
        else:
            track_spec = target_metadata.get("track_spec", {})
            track_names_resolved = target_metadata.get("track_names_resolved")
            track_indices = target_metadata.get("track_indices", [])
            sparsity_mode = target_metadata.get("sparsity_mode", "ignore")
        all_track_names = self._get_all_track_names()

        fasta_path = self.output_path / "sequences.fasta"
        with open(fasta_path, "w") as f:
            # Header: all target names from the oracle model
            if all_track_names:
                f.write(f">target names: {', '.join(all_track_names)}\n")

            # Original sequence
            f.write(">original sequence\n")
            f.write(original_seq + "\n")

            # Write all designed sequences with predictions
            for i, designed_seq in enumerate(designed_seqs):
                des_pred = np.atleast_1d(
                    results["designed_predictions"][i].cpu().numpy()
                    if n_designed > 1
                    else results["designed_predictions"].squeeze().cpu().numpy()
                )

                # Use track-aware header formatting if metadata available
                if track_spec and track_names_resolved:
                    # Main header with targeted tracks
                    header = format_fasta_header(
                        seq_id=i + 1,
                        track_spec=track_spec,
                        track_names_resolved=track_names_resolved,
                        sparsity_mode=sparsity_mode,
                    )
                    f.write(f">{header}\n")

                    # Optimized predictions: actual predictions for targeted tracks
                    opt_preds_parts = []
                    for j, name in enumerate(track_names_resolved):
                        if sparsity_mode == "zero" and track_indices:
                            pred_val = float(des_pred[track_indices[j]])
                        else:
                            pred_val = float(des_pred[j])
                        opt_preds_parts.append(f"{name}: {pred_val:.2f}")
                    f.write(f">optimized_predictions: {', '.join(opt_preds_parts)}\n")

                    # All predictions (optional, controlled by log_all_predictions)
                    if self.log_all_predictions and results.get("all_predictions_designed") is not None:
                        all_preds = results["all_predictions_designed"]
                        all_preds_vec = (
                            all_preds[i].cpu().numpy() if all_preds.shape[0] > 1 else all_preds.squeeze().cpu().numpy()
                        )
                        all_preds_str = ", ".join(f"{v:.2f}" for v in all_preds_vec)
                        f.write(f">all_predictions: {all_preds_str}\n")

                    # Edit count
                    if results.get("edit_counts") is not None:
                        edit_count = results["edit_counts"][i].item()
                        seq_len = len(designed_seq)
                        edit_pct = 100.0 * edit_count / seq_len
                        f.write(f">edits: {int(edit_count)} ({edit_pct:.1f}% of {seq_len} bp)\n")

                else:
                    # Legacy format
                    improvements_vec = (
                        results["improvements"][i].cpu() if n_designed > 1 else results["improvements"].squeeze().cpu()
                    )
                    rank_suffix = f" | rank={i + 1}/{n_designed}" if n_designed > 1 else ""
                    header = f"designed{rank_suffix} | prediction={des_pred} | improvement={improvements_vec.numpy()}"
                    f.write(f">{header}\n")

                f.write(designed_seq + "\n")

        logger.info(f"Saved FASTA to {fasta_path}")
        logger.info("Sequence saving complete!")

        return {
            "original": str(original_path),
            "designed": [str(p) for p in designed_paths],
            "fasta": str(fasta_path),
            "evolution": str(self.output_path / "sequence_evolution.txt")
            if results.get("sequence_snapshots")
            else None,
        }

    def _log_summary_stats(self, results: dict[str, Any]):
        improvements = results["improvements"].squeeze().cpu().numpy()
        logger.info("Generation Summary:")
        logger.info(f"  Improvement: {improvements}")

    def _log_optimization_history(self, history: dict[str, Any]):
        """Log the complete optimization trajectory to wandb."""

        if not wandb.run or not history:
            return

        logger.info("Logging optimization history to W&B...")

        # Log each iteration's metrics
        mean_edits_list = history.get("mean_edits", [])
        for i, (input_loss, output_loss, total_loss) in enumerate(
            zip(history["input_loss"], history["output_loss"], history["total_loss"], strict=False)
        ):
            entry = {
                "ledidi/iteration": i + 1,
                "ledidi/input_loss": input_loss,
                "ledidi/output_loss": output_loss,
                "ledidi/total_loss": total_loss,
            }
            if i < len(mean_edits_list):
                entry["ledidi/mean_edits"] = mean_edits_list[i]
            wandb.log(entry, step=i + 1)

        logger.info(f"Logged {len(history['input_loss'])} optimization steps")

    def _analyze_sequence_changes(self, original_seq, designed_seq, sequence_snapshots=None):
        """Analyze which positions changed during optimization."""

        # Convert to nucleotide indices
        orig_indices = original_seq.argmax(dim=1).cpu().numpy()[0]  # [length]
        designed_indices = designed_seq.argmax(dim=1).cpu().numpy()[0]  # [length]

        # Find changed positions
        changed_mask = orig_indices != designed_indices
        changed_positions = np.where(changed_mask)[0]

        # Nucleotide map

        # Create change summary
        changes = {
            "n_changes": len(changed_positions),
            "positions": changed_positions.tolist(),
            "changes_per_position": changed_mask.astype(int).tolist(),
        }

        # If we have snapshots, track mutation frequency across time
        if sequence_snapshots:
            mutation_frequency = np.zeros(len(orig_indices))
            for snapshot in sequence_snapshots:
                snap_indices = snapshot["sequence"].argmax(dim=0).cpu().numpy()
                mutation_frequency += (snap_indices != orig_indices).astype(int)

            changes["mutation_frequency"] = mutation_frequency.tolist()
            changes["most_mutated_positions"] = np.argsort(mutation_frequency)[-10:].tolist()

        return changes

    def _log_sequence_analysis(self, results: dict[str, Any], sequence_snapshots=None):
        """Log signal heatmaps comparing original, target, and designed sequences."""

        if not wandb.run:
            return

        logger.info("Creating signal heatmaps for W&B...")

        import matplotlib.pyplot as plt
        import seaborn as sns

        # Get predictions — ensure at least 1-D after squeeze for single-track cases
        original_pred = np.atleast_1d(results["original_predictions"].squeeze().cpu().numpy())  # [n_tracks]
        target_pred = np.atleast_1d(results["target_predictions"].squeeze().cpu().numpy())  # [n_tracks]
        designed_preds = results["designed_predictions"].cpu().numpy()  # [n_seqs, n_tracks] or [n_tracks]

        # Handle single vs multiple sequences
        if designed_preds.ndim == 1:
            designed_preds = designed_preds[np.newaxis, :]  # [1, n_tracks]

        # Get track names if available
        target_metadata = results.get("target_metadata", {})
        # In the multi-model case target_metadata is a list of per-model dicts;
        # fall back to safe defaults so the heatmaps are still produced.
        if isinstance(target_metadata, list):
            track_names_resolved = None
            sparsity_mode = "ignore"
        else:
            track_names_resolved = target_metadata.get("track_names_resolved")
            sparsity_mode = target_metadata.get("sparsity_mode", "ignore")

        # Use model track names if available
        all_track_names: list[str]
        if hasattr(self.model, "target_names"):
            _names = self.model.target_names
            if isinstance(_names, dict):
                # Multi-species model
                species = self.target_config.get("species", "human")
                all_track_names = _names.get(species, [])
            else:
                all_track_names = list(_names)
        else:
            all_track_names = [f"Track_{i}" for i in range(len(original_pred))]

        # Decide which tracks to display based on sparsity mode
        # If sparsity_mode="ignore", only show selected tracks
        # If sparsity_mode="zero", show all tracks
        if sparsity_mode == "ignore" and track_names_resolved:
            display_track_names = track_names_resolved
        else:
            display_track_names = all_track_names

        # Create comparison data for heatmap
        n_tracks = len(original_pred)
        n_seqs = designed_preds.shape[0]

        # Build data matrix: rows are [Original, Target, Designed_1, Designed_2, ...]
        data_matrix = np.vstack(
            [
                original_pred[np.newaxis, :],  # [1, n_tracks]
                target_pred[np.newaxis, :],  # [1, n_tracks]
                designed_preds[: min(5, n_seqs)],  # Top 5 designed sequences max
            ]
        )

        # Create row labels
        n_shown = min(5, n_seqs)
        row_labels = ["Original", "Target"] + [f"Designed_{i + 1}" for i in range(n_shown)]

        # Create heatmap
        heatmap_title = (
            "Signal Comparison: All Tracks"
            if sparsity_mode == "zero"
            else f"Signal Comparison: Selected Tracks ({len(display_track_names)})"
        )
        fig, ax = plt.subplots(figsize=(max(12, len(display_track_names) * 0.3), len(row_labels) * 0.8))
        sns.heatmap(
            data_matrix,
            xticklabels=display_track_names,
            yticklabels=row_labels,
            cmap="RdYlBu_r",
            center=0,
            cbar_kws={"label": "Signal Value"},
            ax=ax,
        )
        ax.set_xlabel("Tracks", fontsize=10)
        ax.set_ylabel("Sequence", fontsize=10)
        ax.set_title(heatmap_title, fontsize=12, fontweight="bold")
        plt.xticks(rotation=90, ha="right", fontsize=8)
        plt.yticks(rotation=0, fontsize=10)
        plt.tight_layout()

        wandb.log({"signals/heatmap_all_tracks": wandb.Image(fig)})
        plt.close(fig)

        # Create normalized version (per-sequence scaling)
        data_matrix_norm = data_matrix.copy()
        for i in range(data_matrix_norm.shape[0]):
            row = data_matrix_norm[i]
            row_min, row_max = row.min(), row.max()
            if row_max - row_min > 1e-10:  # Avoid division by zero
                data_matrix_norm[i] = (row - row_min) / (row_max - row_min)

        normalized_title = (
            "Normalized Signal: All Tracks (Per-Sequence Scaling)"
            if sparsity_mode == "zero"
            else "Normalized Signal: Selected Tracks (Per-Sequence Scaling)"
        )
        fig, ax = plt.subplots(figsize=(max(12, len(display_track_names) * 0.3), len(row_labels) * 0.8))
        sns.heatmap(
            data_matrix_norm,
            xticklabels=display_track_names,
            yticklabels=row_labels,
            cmap="viridis",
            vmin=0,
            vmax=1,
            cbar_kws={"label": "Normalized Signal (0-1 per sequence)"},
            ax=ax,
        )
        ax.set_xlabel("Tracks", fontsize=10)
        ax.set_ylabel("Sequence", fontsize=10)
        ax.set_title(normalized_title, fontsize=12, fontweight="bold")
        plt.xticks(rotation=90, ha="right", fontsize=8)
        plt.yticks(rotation=0, fontsize=10)
        plt.tight_layout()

        wandb.log({"signals/heatmap_all_tracks_normalized": wandb.Image(fig)})
        plt.close(fig)

        # If sparsity_mode="zero", create focused heatmaps for just the targeted tracks
        # (Main heatmaps above already show only selected tracks when sparsity_mode="ignore")
        if sparsity_mode == "zero" and track_names_resolved and len(track_names_resolved) < n_tracks:
            # Extract only the targeted track columns from the full data matrix
            track_indices = target_metadata.get("track_indices", [])
            if track_indices:
                data_matrix_focused = data_matrix[:, track_indices]
            else:
                data_matrix_focused = data_matrix
            targeted_track_names = track_names_resolved
            signal_values = target_metadata.get("signal_values", [])
            center_val = float(np.mean(signal_values)) if signal_values else 0.0

            fig, ax = plt.subplots(figsize=(max(8, len(targeted_track_names) * 0.8), len(row_labels) * 0.8))
            sns.heatmap(
                data_matrix_focused,
                xticklabels=targeted_track_names,
                yticklabels=row_labels,
                cmap="RdYlBu_r",
                center=center_val,
                cbar_kws={"label": "Signal Value"},
                ax=ax,
            )
            ax.set_xlabel("Targeted Tracks", fontsize=10)
            ax.set_ylabel("Sequence", fontsize=10)
            ax.set_title("Signal Comparison: Targeted Tracks", fontsize=12, fontweight="bold")
            plt.xticks(rotation=45, ha="right", fontsize=9)
            plt.yticks(rotation=0, fontsize=10)
            plt.tight_layout()

            wandb.log({"signals/heatmap_targeted_tracks": wandb.Image(fig)})
            plt.close(fig)

            # Create normalized version for targeted tracks
            data_matrix_focused_norm = data_matrix_focused.copy()
            for i in range(data_matrix_focused_norm.shape[0]):
                row = data_matrix_focused_norm[i]
                row_min, row_max = row.min(), row.max()
                if row_max - row_min > 1e-10:
                    data_matrix_focused_norm[i] = (row - row_min) / (row_max - row_min)

            fig, ax = plt.subplots(figsize=(max(8, len(targeted_track_names) * 0.8), len(row_labels) * 0.8))
            sns.heatmap(
                data_matrix_focused_norm,
                xticklabels=targeted_track_names,
                yticklabels=row_labels,
                cmap="viridis",
                vmin=0,
                vmax=1,
                cbar_kws={"label": "Normalized Signal (0-1 per sequence)"},
                ax=ax,
            )
            ax.set_xlabel("Targeted Tracks", fontsize=10)
            ax.set_ylabel("Sequence", fontsize=10)
            ax.set_title("Normalized Signal: Targeted Tracks (Per-Sequence Scaling)", fontsize=12, fontweight="bold")
            plt.xticks(rotation=45, ha="right", fontsize=9)
            plt.yticks(rotation=0, fontsize=10)
            plt.tight_layout()

            wandb.log({"signals/heatmap_targeted_tracks_normalized": wandb.Image(fig)})
            plt.close(fig)

            # Log per-track comparison as table for targeted tracks
            comparison_data = []
            for j, track_name in enumerate(targeted_track_names):
                idx = track_indices[j] if track_indices else j
                orig_val = original_pred[idx]
                target_val = target_pred[idx]
                best_designed_val = designed_preds[0, idx]
                improvement = best_designed_val - orig_val

                comparison_data.append(
                    [
                        track_name,
                        f"{orig_val:.4f}",
                        f"{target_val:.4f}",
                        f"{best_designed_val:.4f}",
                        f"{improvement:+.4f}",
                    ]
                )

            wandb.log(
                {
                    "signals/track_comparison_table": wandb.Table(
                        columns=["Track", "Original", "Target", "Designed (Best)", "Improvement"], data=comparison_data
                    )
                }
            )

        logger.info("Signal heatmaps logged to W&B")

    def log_results(self, results: dict[str, Any]):
        """Log results to wandb as tables and summary metrics."""

        if not wandb.run:  # Check if wandb is initialized
            logger.info("W&B not initialized, skipping logging")
            return

        logger.info("Logging results to W&B...")

        # Log sequence analysis and changes
        self._log_sequence_analysis(results, results.get("sequence_snapshots"))

        # --- Design summary table ---
        history = results["optimization_history"]
        improvements = results["improvements"]
        orig_pred = results["original_predictions"]
        des_pred = results["designed_predictions"]
        target_pred = results["target_predictions"]

        target_metadata = results.get("target_metadata", {})
        # In the multi-model case target_metadata is a list of per-model dicts;
        # fall back to safe defaults (skip the per-track W&B table).
        if isinstance(target_metadata, list):
            track_names_resolved = []
            track_indices = []
            sparsity_mode = "ignore"
        else:
            track_names_resolved = target_metadata.get("track_names_resolved", [])
            track_indices = target_metadata.get("track_indices", [])
            sparsity_mode = target_metadata.get("sparsity_mode", "ignore")

        # Per-track design table
        design_per_track_rows = []
        if track_names_resolved:
            for j, name in enumerate(track_names_resolved):
                if sparsity_mode == "zero" and track_indices:
                    idx = track_indices[j]
                else:
                    idx = j
                o_val = orig_pred[0, idx].item()
                t_val = target_pred[0, idx].item()
                d_val = des_pred[0, idx].item()
                imp_val = d_val - o_val
                design_per_track_rows.append([name, f"{o_val:.4f}", f"{t_val:.4f}", f"{d_val:.4f}", f"{imp_val:+.4f}"])

        # Design aggregate summary
        mean_improvement = improvements.mean().item()
        design_summary_rows = [
            ["improvement (mean)", f"{mean_improvement:.4f}"],
            ["original_prediction (mean)", f"{orig_pred.mean().item():.4f}"],
            ["designed_prediction (mean)", f"{des_pred.mean().item():.4f}"],
            ["target_prediction (mean)", f"{target_pred.mean().item():.4f}"],
            ["design_length", str(results["model_info"]["design_length"])],
        ]

        # Add sequence composition to summary
        orig_stats = results.get("original_stats", {})
        des_stats_list = results.get("designed_stats", [])
        if orig_stats:
            design_summary_rows.append(["original_gc_content", f"{orig_stats['gc_content']:.4f}"])
            design_summary_rows.append(
                [
                    "original_composition",
                    f"A={orig_stats['frac_A']:.3f} C={orig_stats['frac_C']:.3f} "
                    f"G={orig_stats['frac_G']:.3f} T={orig_stats['frac_T']:.3f}",
                ]
            )
        if des_stats_list:
            best_stats = des_stats_list[0]
            design_summary_rows.append(["designed_gc_content", f"{best_stats['gc_content']:.4f}"])
            design_summary_rows.append(
                [
                    "designed_composition",
                    f"A={best_stats['frac_A']:.3f} C={best_stats['frac_C']:.3f} "
                    f"G={best_stats['frac_G']:.3f} T={best_stats['frac_T']:.3f}",
                ]
            )
            design_summary_rows.append(
                ["gc_content_delta", f"{best_stats['gc_content'] - orig_stats['gc_content']:+.4f}"]
            )

        # --- Ledidi optimization summary table ---
        ledidi_rows = []
        if history and "input_loss" in history:
            ledidi_rows.extend(
                [
                    ["num_iterations", str(len(history["input_loss"]))],
                    ["initial_input_loss", f"{history['input_loss'][0]:.6f}"],
                    ["initial_output_loss", f"{history['output_loss'][0]:.6f}"],
                    ["initial_total_loss", f"{history['total_loss'][0]:.6f}"],
                    ["final_input_loss", f"{history['input_loss'][-1]:.6f}"],
                    ["final_output_loss", f"{history['output_loss'][-1]:.6f}"],
                    ["final_total_loss", f"{history['total_loss'][-1]:.6f}"],
                ]
            )
        if history and "mean_edits" in history and history["mean_edits"]:
            ledidi_rows.extend(
                [
                    ["final_mean_edits", f"{history['mean_edits'][-1]:.1f}"],
                    ["max_mean_edits", f"{max(history['mean_edits']):.1f}"],
                ]
            )

        # --- Edit count table ---
        edit_count_rows = []
        seq_len = results["model_info"]["design_length"]
        if results.get("edit_counts") is not None:
            edit_counts = results["edit_counts"]
            for i in range(edit_counts.shape[0]):
                n_edits = int(edit_counts[i].item())
                edit_pct = 100.0 * n_edits / seq_len
                edit_count_rows.append([f"Original vs Designed_{i + 1}", n_edits, f"{edit_pct:.1f}%"])

        if results.get("pairwise_edit_counts") is not None:
            pairwise = results["pairwise_edit_counts"]
            n_seqs = pairwise.shape[0]
            for i in range(n_seqs):
                for j in range(i + 1, n_seqs):
                    n_edits = int(pairwise[i, j].item())
                    edit_pct = 100.0 * n_edits / seq_len
                    edit_count_rows.append([f"Designed_{i + 1} vs Designed_{j + 1}", n_edits, f"{edit_pct:.1f}%"])

        # Log all tables
        tables_to_log = {
            "design/summary": wandb.Table(columns=["Metric", "Value"], data=design_summary_rows),
            "ledidi/summary": wandb.Table(columns=["Metric", "Value"], data=ledidi_rows),
        }
        if design_per_track_rows:
            tables_to_log["design/per_track"] = wandb.Table(
                columns=["Track", "Original", "Target", "Designed (Best)", "Improvement"],
                data=design_per_track_rows,
            )
        if edit_count_rows:
            tables_to_log["design/edit_counts"] = wandb.Table(
                columns=["Comparison", "Edit Count", "Edit %"], data=edit_count_rows
            )

        wandb.log(tables_to_log)

        # Set key metrics as run summary for cross-run comparison
        wandb.run.summary["design/improvement"] = mean_improvement
        wandb.run.summary["design/design_length"] = results["model_info"]["design_length"]
        if history and "input_loss" in history:
            wandb.run.summary["ledidi/num_iterations"] = len(history["input_loss"])
            wandb.run.summary["ledidi/final_total_loss"] = history["total_loss"][-1]
        if results.get("edit_counts") is not None:
            wandb.run.summary["design/total_edits"] = int(results["edit_counts"][0].item())
            wandb.run.summary["design/edit_fraction"] = results["edit_counts"][0].item() / seq_len
        if orig_stats:
            wandb.run.summary["design/original_gc_content"] = orig_stats["gc_content"]
        if des_stats_list:
            wandb.run.summary["design/designed_gc_content"] = des_stats_list[0]["gc_content"]

        # Log saved files as artifacts if available
        if results.get("save_paths"):
            try:
                artifact = wandb.Artifact("designed_sequences", type="sequences")
                save_paths = results["save_paths"]

                # Add original sequence
                if save_paths.get("original") and os.path.exists(save_paths["original"]):
                    artifact.add_file(save_paths["original"])

                # Add designed sequences (handle list)
                if save_paths.get("designed"):
                    designed_paths = save_paths["designed"]
                    if isinstance(designed_paths, list):
                        for path in designed_paths:
                            if path and os.path.exists(path):
                                artifact.add_file(path)
                    elif os.path.exists(designed_paths):
                        artifact.add_file(designed_paths)

                # Add FASTA
                if save_paths.get("fasta") and os.path.exists(save_paths["fasta"]):
                    artifact.add_file(save_paths["fasta"])

                # Add evolution if exists
                if save_paths.get("evolution") and save_paths["evolution"] and os.path.exists(save_paths["evolution"]):
                    artifact.add_file(save_paths["evolution"])

                wandb.log_artifact(artifact)
                logger.info("Uploaded sequence files as W&B artifacts")
            except Exception as e:
                logger.warning(f"Could not upload artifacts to W&B: {e}")

        logger.info("W&B logging complete")
