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
from ledidi import Ledidi

import wandb
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.track_utils import (
    create_target_vector,
    format_fasta_header,
)

logger = setup_logger(__name__)


class LedidiWithCallback(Ledidi):
    """Extended Ledidi class with callback support for real-time logging."""

    def __init__(self, *args, callback=None, **kwargs):
        """
        Initialize Ledidi with optional callback.

        Args:
            callback: Optional callable(iteration, input_loss, output_loss, total_loss)
                     called after each optimization step.
        """
        self.weights: torch.Tensor | None = None  # This will be initialized in the parent class
        super().__init__(*args, **kwargs)
        self.callback = callback

    def fit_transform(self, X, y_bar):
        """Apply the Ledidi procedure with callback support."""
        optimizer = torch.optim.AdamW((self.weights,), lr=self.lr)
        history = {"edits": [], "input_loss": [], "output_loss": [], "total_loss": [], "batch_size": self.batch_size}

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

            # Call callback for real-time logging
            if self.callback is not None:
                self.callback(i, input_loss_val, output_loss_val, total_loss_val)

            if self.verbose and i % self.report_iter == 0:
                logger.info(
                    ("iter={}\tinput_loss={:4.4}\toutput_loss={:4.4}\t" + "total_loss={:4.4}\ttime={:4.4}").format(
                        i, input_loss_val, output_loss_val, total_loss_val, time.time() - tic
                    )
                )

                tic = time.time()

            if self.return_history:
                history["edits"].append(torch.where(X_hat != X_))
                history["input_loss"].append(input_loss_val)
                history["output_loss"].append(output_loss_val)
                history["total_loss"].append(total_loss_val)

            if total_loss_val < best_total_loss:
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

        # Check if oracle uses DataParallel
        self.is_data_parallel = isinstance(oracle, torch.nn.DataParallel) or (
            hasattr(oracle, "enformer") and isinstance(oracle.enformer, torch.nn.DataParallel)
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

                    # Log metrics
                    wandb.log(
                        {
                            "ledidi_realtime/call_count": self.call_count,
                            "ledidi_realtime/mean_edits": n_edits.mean().item(),
                            "ledidi_realtime/min_edits": n_edits.min().item(),
                            "ledidi_realtime/max_edits": n_edits.max().item(),
                            "ledidi_realtime/mean_prediction": y.mean().item(),
                            "ledidi_realtime/std_prediction": y.std().item(),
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


class EnformerOracleWithPadding(torch.nn.Module):
    """
    Oracle that takes SHORT sequence, pads it, runs Enformer, extracts signal.

    .. deprecated::
        Use :class:`DesignOracle` instead, which works with any model that
        implements ``predict_on_design()``.  This class is kept for backward
        compatibility.
    """

    def __init__(
        self,
        enformer,
        design_length: int,  # Length of sequence to optimize (e.g., 2048)
        target_tracks: list[int] | int,  # Track indices to optimize
        species: str = "human",
        reduce: str = "mean",  # 'mean', 'sum', 'max', or None (keep bins)
        padding_mode: str = "random",  # 'random', 'N', or 'genomic'
        use_multi_gpu: bool = True,  # Enable DataParallel if multiple GPUs available
    ):
        super().__init__()
        from enhancerdesigner.utils.sequence_utils import calculate_padding

        self.enformer = enformer
        self.use_multi_gpu = use_multi_gpu

        if isinstance(target_tracks, int):
            target_tracks = [target_tracks]
        elif isinstance(target_tracks, range):
            target_tracks = list(target_tracks)

        self.target_tracks = target_tracks
        self.n_tracks = len(target_tracks)

        # Get model specifications
        if not hasattr(enformer, "input_length"):
            from enhancerdesigner.models.enformer import (
                ENFORMER_DEFAULT_BIN_SIZE,
                ENFORMER_DEFAULT_INPUT_LENGTH,
                ENFORMER_DEFAULT_OUTPUT_BINS,
            )

            logger.warning(
                "Model does not expose input_length, bin_size, output_bins properties. "
                f"Using default Enformer values ({ENFORMER_DEFAULT_INPUT_LENGTH}, "
                f"{ENFORMER_DEFAULT_BIN_SIZE}, {ENFORMER_DEFAULT_OUTPUT_BINS})."
            )
            model_input_length = ENFORMER_DEFAULT_INPUT_LENGTH
            model_bin_size = ENFORMER_DEFAULT_BIN_SIZE
            model_output_bins = ENFORMER_DEFAULT_OUTPUT_BINS
        else:
            model_input_length = enformer.input_length
            model_bin_size = enformer.bin_size
            model_output_bins = enformer.output_bins

        # Calculate padding and adjust design length
        adjusted_design_length, left_pad, right_pad = calculate_padding(
            design_length, model_input_length, model_bin_size, align_to_bins=True
        )

        self.design_length = adjusted_design_length
        self.model_input_length = model_input_length
        self.bin_size = model_bin_size
        self.left_pad = left_pad
        self.right_pad = right_pad

        # Calculate which output bins correspond to design region
        design_length_bins = adjusted_design_length // model_bin_size
        center_bin = model_output_bins // 2
        self.bin_start = center_bin - (design_length_bins // 2)
        self.bin_end = self.bin_start + design_length_bins

        self.species = species
        self.reduce = reduce
        self.padding_mode = padding_mode

        logger.info("Oracle configuration:")
        logger.info(f"  Design length: {adjusted_design_length} bp")
        logger.info(f"  Padding: {left_pad} bp left, {right_pad} bp right")
        logger.info(f"  Output bins: {self.bin_start} to {self.bin_end} (of {model_output_bins})")
        logger.info(f"  Target tracks: {self.target_tracks} ({self.n_tracks} tracks)")
        logger.info(f"  Reduce mode: {self.reduce}")

        self.enformer.eval()
        for param in self.enformer.parameters():
            param.requires_grad = False

        if hasattr(self.enformer, "model") and hasattr(self.enformer.model, "use_checkpointing"):
            self.enformer.model.use_checkpointing = True
            logger.info("Enabled gradient checkpointing")

        # Enable multi-GPU support if available and model is on CUDA
        # Check if model is on CUDA by inspecting its parameters
        model_on_cuda = next(iter(self.enformer.parameters()), torch.tensor([0.0])).is_cuda
        if self.use_multi_gpu and model_on_cuda and torch.cuda.device_count() > 1:
            logger.info(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
            self.enformer = torch.nn.DataParallel(self.enformer)
            self.is_data_parallel = True
        else:
            self.is_data_parallel = False
            if model_on_cuda:
                logger.info(f"Using single GPU: {torch.cuda.get_device_name(0)}")

    def _pad_sequence(self, x):
        """
        Pad short sequence to model input length.

        Args:
            x: [B, 4, design_length] - short sequence to optimize

        Returns:
            x_padded: [B, model_input_length, 4] - padded sequence
        """
        from enhancerdesigner.utils.sequence_utils import pad_sequence

        # Use shared padding utility
        x_padded = pad_sequence(
            x,
            self.left_pad,
            self.right_pad,
            mode=self.padding_mode,
        )
        x_padded.requires_grad_(True)
        return x_padded

    def forward(self, x):
        """
        Forward pass: pad -> Enformer -> extract central bins.

        Args:
            x: [B, 4, design_length] - SHORT sequence being optimized

        Returns:
            y: [B, n_tracks] if reduce is not None
               [B, design_bins, n_tracks] if reduce is None (keep all bins)
        """
        # Pad to full model input length
        x_padded = self._pad_sequence(x)  # [B, model_input_length, 4]

        # Run Enformer
        out = self.enformer(
            x_padded
        )  # Single-head: [B, output_bins, tracks] OR Multi-head: dict{species: [B, output_bins, tracks]}

        # Handle both single-species (direct tensor) and multi-species (dict) models
        if isinstance(out, dict):
            # Multi-species model - extract the specified species
            out = out[self.species]  # [B, output_bins, tracks]
        # else: out is already [B, output_bins, tracks] for single-species

        # Extract signal from central bins for target tracks
        # out[:, bins, tracks] -> select specific bins and tracks
        y = out[:, self.bin_start : self.bin_end, self.target_tracks]  # [B, design_bins, n_tracks]

        # Reduce across bins if requested
        if self.reduce is None:
            # Return full bins: [B, design_bins, n_tracks]
            return y
        elif self.reduce == "mean":
            y = y.mean(dim=1)  # [B, n_tracks]
        elif self.reduce == "sum":
            y = y.sum(dim=1)  # [B, n_tracks]
        elif self.reduce == "max":
            y = y.max(dim=1).values  # [B, n_tracks]
        else:
            raise ValueError(f"Unknown reduce mode: {self.reduce}")

        return y  # [B, n_tracks]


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
        model: torch.nn.Module,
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
        # Build kwargs — EnformerWrapper accepts `species`, BaseModel does not
        kwargs: dict = {
            "padding_mode": self.padding_mode,
            "reduce": self.reduce,
            "target_tracks": self.target_tracks,
        }
        if hasattr(self.model, "is_single_head"):
            # EnformerWrapper — pass species
            kwargs["species"] = self.species

        return self.model.predict_on_design(x, **kwargs)


class LedidiGenerator:
    """Generator that optimizes SHORT sequences with Enformer oracle."""

    def __init__(
        self,
        model: torch.nn.Module,
        sequence_provider,
        target_config: dict,
        ledidi_params: dict | None = None,
        logging_config: dict | None = None,
        output_path: str = "generated_sequences",
    ):
        self.model = model
        self.sequence_provider = sequence_provider
        self.target_config = target_config
        self.ledidi_params = ledidi_params or {}
        self.logging_config = logging_config or {}
        self.output_path = Path(output_path)

        logger.debug("Initialized LedidiGenerator")
        self.model.eval()

    def _prepare_target_from_names(self, device: torch.device) -> tuple[list[int], torch.Tensor, dict]:
        """
        Prepare target configuration using track names.

        Returns:
            Tuple of (target_tracks, y_bar, metadata)
        """
        # Get model's track names
        if not hasattr(self.model, "target_names"):
            raise ValueError(
                "Model does not have 'target_names' attribute. "
                "Track name-based configuration requires models trained with lightning "
                "or manually configured with target names."
            )

        all_track_names = self.model.target_names
        if isinstance(all_track_names, dict):
            # Multi-species model - use specified species
            species = self.target_config.get("species", "human")
            if species not in all_track_names:
                raise ValueError(f"Species '{species}' not found in model. Available: {list(all_track_names.keys())}")
            all_track_names = all_track_names[species]

        logger.info(f"Model has {len(all_track_names)} tracks")  # type: ignore[arg-type]

        # Get track specification
        track_targets = self.target_config.get("track_targets", {})
        if not track_targets:
            raise ValueError(
                "track_targets not specified in target_config. Expected dict mapping track names to target values."
            )

        # Get sparsity settings
        sparsity_mode = self.target_config.get("sparsity_mode", "ignore")
        default_value = self.target_config.get("default_value", 0.0)
        fuzzy_match = self.target_config.get("fuzzy_match", True)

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

    def _prepare_target_from_indices(self, device: torch.device) -> tuple[list[int], torch.Tensor, dict]:
        """
        Prepare target configuration using legacy track indices.

        Returns:
            Tuple of (target_tracks, y_bar, metadata)
        """
        target_tracks = self.target_config.get("tracks")
        if target_tracks is None:
            raise ValueError("'tracks' not specified in target_config")

        signals = self.target_config.get("signals")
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
        self.model = self.model.to(device)
        self.model.eval()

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

        # Determine if using track names or indices
        use_track_names = "track_targets" in self.target_config

        if use_track_names:
            # New track name-based configuration
            target_tracks, y_bar, target_metadata = self._prepare_target_from_names(device)
        else:
            # Legacy index-based configuration
            target_tracks, y_bar, target_metadata = self._prepare_target_from_indices(device)

        oracle = EnformerOracleWithPadding(
            enformer=self.model,
            design_length=design_length,
            target_tracks=target_tracks,
            species=self.target_config.get("species", "human"),
            reduce=self.target_config.get("reduce", "mean"),
            padding_mode=self.target_config.get("padding_mode", "random"),
        )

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
        def loss_callback(iteration, input_loss, output_loss, total_loss):
            """Callback to log losses in real-time during optimization."""
            if wandb.run:
                wandb.log(
                    {
                        "ledidi_realtime/iteration": iteration,
                        "ledidi_realtime/input_loss": input_loss,
                        "ledidi_realtime/output_loss": output_loss,
                        "ledidi_realtime/total_loss": total_loss,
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

        # Extract sequence snapshots if logging wrapper was used
        sequence_snapshots = None
        if isinstance(oracle, LoggingWrapper):
            sequence_snapshots = oracle.sequence_snapshots
            logger.info(f"Captured {len(sequence_snapshots)} sequence snapshots during optimization")

        results = {
            "original_sequences": X,
            "designed_sequences": X_bar,
            "original_predictions": y_orig,
            "designed_predictions": y_hat,
            "target_predictions": y_bar,
            "improvements": improvements,
            "optimization_history": history,
            "sequence_snapshots": sequence_snapshots,
            "sequence_metadata": self.sequence_provider.get_metadata(),
            "target_metadata": target_metadata,
            "model_info": {
                "design_length": design_length,
                "model_class": self.model.__class__.__name__,
            },
            "generation_params": {
                "target_config": self.target_config,
                "ledidi_params": self.ledidi_params,
            },
        }

        logger.info("Generation complete!")
        logger.info(f"  Per-track improvements: {improvements.squeeze().cpu().numpy()}")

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
        track_spec = target_metadata.get("track_spec", {})
        track_names_resolved = target_metadata.get("track_names_resolved")
        sparsity_mode = target_metadata.get("sparsity_mode", "ignore")

        fasta_path = self.output_path / "sequences.fasta"
        with open(fasta_path, "w") as f:
            # Original sequence
            orig_pred = results["original_predictions"].squeeze().cpu().numpy()
            f.write(">original sequence\n")
            f.write(original_seq + "\n")

            # Write all designed sequences with detailed track information
            for i, designed_seq in enumerate(designed_seqs):
                des_pred = (
                    results["designed_predictions"][i].cpu().numpy()
                    if n_designed > 1
                    else results["designed_predictions"].squeeze().cpu().numpy()
                )
                improvements_vec = (
                    results["improvements"][i].cpu() if n_designed > 1 else results["improvements"].squeeze().cpu()
                )

                # Use track-aware header formatting if metadata available
                if track_spec and track_names_resolved:
                    # Main header with targeted tracks
                    header = format_fasta_header(
                        seq_id=i + 1,
                        track_spec=track_spec,
                        improvements=None,  # We'll add improvements separately
                        track_names_resolved=track_names_resolved,
                        sparsity_mode=sparsity_mode,
                    )
                    f.write(f">{header}\n")

                    # Additional info lines
                    _ = target_metadata.get("track_indices", [])

                    # Line 2: Track names that were optimized
                    if track_names_resolved:
                        tracks_line = ", ".join(track_names_resolved)
                        if sparsity_mode == "zero":
                            tracks_line += " (+ all others for sparsity)"
                        f.write(f">tracks: {tracks_line}\n")

                    # Line 3: Signal values (targets)
                    signal_values = target_metadata.get("signal_values", [])
                    signals_str = ", ".join(f"{v:.1f}" for v in signal_values)
                    f.write(f">signals: {signals_str}\n")

                    # Line 4: Improvements achieved
                    # NOTE: improvements_vec is already filtered to target tracks when using sparsity_mode="ignore"
                    # So we use it directly instead of indexing with track_indices
                    if len(track_names_resolved) > 0:
                        improvements_str = ", ".join(f"{v:+.2f}" for v in improvements_vec.tolist())
                        f.write(f">improvements: {improvements_str}\n")

                else:
                    # Legacy format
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
        for i, (input_loss, output_loss, total_loss) in enumerate(
            zip(history["input_loss"], history["output_loss"], history["total_loss"], strict=False)
        ):
            wandb.log(
                {
                    "ledidi/iteration": i + 1,
                    "ledidi/input_loss": input_loss,
                    "ledidi/output_loss": output_loss,
                    "ledidi/total_loss": total_loss,
                },
                step=i + 1,
            )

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
                all_track_names = list(_names)  # type: ignore[arg-type]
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

        # If sparsity_mode="zero", create additional focused heatmaps for just the targeted tracks
        # (Main heatmaps above already show only selected tracks when sparsity_mode="ignore")
        if sparsity_mode == "zero" and track_names_resolved and len(track_names_resolved) < n_tracks:
            # NOTE: Oracle already returns only target tracks, so data_matrix is already filtered!
            # We don't need to re-index, just use the resolved track names
            data_matrix_focused = data_matrix  # Already contains only target tracks
            targeted_track_names = track_names_resolved  # Already resolved names

            fig, ax = plt.subplots(figsize=(max(8, len(targeted_track_names) * 0.8), len(row_labels) * 0.8))
            sns.heatmap(
                data_matrix_focused,
                xticklabels=targeted_track_names,
                yticklabels=row_labels,
                cmap="RdYlBu_r",
                center=target_pred.mean(),  # Target predictions are already filtered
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
            for i, track_name in enumerate(targeted_track_names):
                # Predictions are already filtered to target tracks, so index by position
                orig_val = original_pred[i]
                target_val = target_pred[i]
                # Best designed sequence
                best_designed_val = designed_preds[0, i]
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
        """Log results to wandb."""

        if not wandb.run:  # Check if wandb is initialized
            logger.info("W&B not initialized, skipping logging")
            return

        logger.info("Logging results to W&B...")

        # Log sequence analysis and changes
        self._log_sequence_analysis(results, results.get("sequence_snapshots"))

        # Log summary metrics (final results)
        history = results["optimization_history"]

        # Handle multi-track predictions by taking mean
        improvements = results["improvements"].mean().item()
        orig_pred = results["original_predictions"].mean().item()
        des_pred = results["designed_predictions"].mean().item()
        target_pred = results["target_predictions"].mean().item()

        summary_metrics = {
            "design/improvement": improvements,
            "design/original_prediction": orig_pred,
            "design/designed_prediction": des_pred,
            "design/target_prediction": target_pred,
            "design/design_length": results["model_info"]["design_length"],
        }

        # Add final history metrics if available
        if history and "input_loss" in history:
            summary_metrics.update(
                {
                    "ledidi/final_input_loss": history["input_loss"][-1],
                    "ledidi/final_output_loss": history["output_loss"][-1],
                    "ledidi/final_total_loss": history["total_loss"][-1],
                    "ledidi/num_iterations": len(history["input_loss"]),
                    "ledidi/initial_input_loss": history["input_loss"][0],
                    "ledidi/initial_output_loss": history["output_loss"][0],
                    "ledidi/initial_total_loss": history["total_loss"][0],
                }
            )

        wandb.log(summary_metrics)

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
