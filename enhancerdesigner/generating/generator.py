"""
Sequence generator using ledidi optimization.

This module contains the main generator class that orchestrates the sequence
design workflow using any model as an oracle and various sequence providers.
"""

from typing import Any

import torch
from ledidi import ledidi

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class EnformerOracleWithPadding(torch.nn.Module):
    """
    Oracle that takes SHORT sequence, pads it, runs Enformer, extracts signal.

    This ensures ledidi only optimizes the central region, not the padding.
    """

    def __init__(
        self,
        enformer,
        design_length: int,  # Length of sequence to optimize (e.g., 2048)
        enformer_input_length: int = 196_608,  # Default Enformer input length (bp). TODO: derive from model if exposed.
        bin_size: int = 128,  # Enformer output bin size (bp per bin).
        target_length: int = 896,  # Number of output bins used for the design region.
        track_idx: int = 511,
        species: str = "human",
        reduce: str = "mean",
        padding_mode: str = "random",  # 'random' or 'zero'
    ):
        super().__init__()
        self.enformer = enformer

        # make design length closest to multiple of 128
        old_design_length = design_length
        design_length = (design_length // bin_size) * bin_size
        if design_length != old_design_length:
            logger.warning(
                f"Adjusted design length from {old_design_length} to {design_length} to be multiple of {bin_size}"
            )
        # max design length check (although too generous since this is too big?)
        if design_length > target_length * bin_size:
            raise ValueError(f"Design length {design_length} exceeds max {target_length * bin_size} bp")

        design_length_bins = design_length // bin_size
        # Calculate central bins corresponding to design region
        center_bin = target_length // 2
        self.bin_start = center_bin - (design_length_bins // 2)
        self.bin_end = self.bin_start + design_length_bins

        self.design_length = design_length
        self.enformer_input_length = enformer_input_length
        self.track_idx = track_idx
        self.species = species
        self.reduce = reduce
        self.padding_mode = padding_mode

        # Calculate padding needed
        self.total_pad = enformer_input_length - design_length
        self.left_pad = self.total_pad // 2
        self.right_pad = self.total_pad - self.left_pad

        logger.info(f"Oracle will optimize {design_length} bp sequence")
        logger.info(f"Padding: {self.left_pad} bp left, {self.right_pad} bp right")

        self.enformer.eval()
        for param in self.enformer.parameters():
            param.requires_grad = False

        if hasattr(self.enformer, "model") and hasattr(self.enformer.model, "use_checkpointing"):
            self.enformer.model.use_checkpointing = True
            logger.info("Enabled gradient checkpointing")

    def _pad_sequence(self, x):
        """
        Pad short sequence to Enformer input length.

        Args:
            x: [B, 4, design_length] - short sequence to optimize

        Returns:
            x_padded: [B, enformer_input_length, 4] - padded sequence
        """
        batch_size = x.shape[0]
        device = x.device

        if self.padding_mode == "random":
            # Random DNA padding
            left_padding = torch.nn.functional.one_hot(
                torch.randint(0, 4, (batch_size, self.left_pad), device=device), num_classes=4
            ).float()

            right_padding = torch.nn.functional.one_hot(
                torch.randint(0, 4, (batch_size, self.right_pad), device=device), num_classes=4
            ).float()
        else:  # zero padding
            left_padding = torch.zeros(batch_size, self.left_pad, 4, device=device)
            right_padding = torch.zeros(batch_size, self.right_pad, 4, device=device)

        x_transposed = x.permute(0, 2, 1)  # [B, design_length, 4]
        # Concatenate: [padding | design_seq | padding]
        x_padded = torch.cat([left_padding, x_transposed, right_padding], dim=1)
        x_padded.requires_grad_(True)
        return x_padded

    def forward(self, x):
        """
        Forward pass: pad -> Enformer -> extract central bins.

        Args:
            x: [B, 4, design_length] - SHORT sequence being optimized

        Returns:
            y: [B, 1] - prediction for central region
        """
        # Pad to full Enformer input length
        x_padded = self._pad_sequence(x)  # [B, 196608, 4]

        # Run Enformer
        out = self.enformer(x_padded)[self.species]  # [B, 896, 5313]

        # Extract signal from central bins corresponding to design region
        y = out[:, self.bin_start : self.bin_end, self.track_idx]  # [B, bins_window]

        # Reduce
        if self.reduce == "mean":
            y = y.mean(dim=-1)
        elif self.reduce == "sum":
            y = y.sum(dim=-1)
        elif self.reduce == "max":
            y = y.max(dim=-1).values

        return y.unsqueeze(-1)  # [B, 1]


class LedidiGenerator:
    """Generator that optimizes SHORT sequences with Enformer oracle."""

    def __init__(
        self,
        model: torch.nn.Module,
        sequence_provider,
        target_improvement: float = 4.0,
        ledidi_params: dict | None = None,
        logging_config: dict | None = None,
    ):
        self.model = model
        self.sequence_provider = sequence_provider
        self.target_improvement = target_improvement
        self.ledidi_params = ledidi_params or {}
        self.logging_config = logging_config or {}

        logger.debug("Initialized LedidiGenerator")
        self.model.eval()

    def generate(
        self, target_indices: int | list | None = None, custom_target: torch.Tensor | None = None
    ) -> dict[str, Any]:
        """Run sequence generation workflow."""
        logger.info("Starting sequence generation workflow...")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(device)
        self.model.eval()

        X = self.sequence_provider.get_sequences(1)  # [1, 4, design_length]
        X = X.to(device)
        X.requires_grad = True

        design_length = X.shape[2]
        logger.info(f"Design sequence length: {design_length} bp")

        oracle = EnformerOracleWithPadding(
            enformer=self.model,
            design_length=design_length,
            track_idx=511,
            species="human",
            reduce="mean",
            padding_mode="random",
        )

        # Get original predictions (oracle handles padding)
        with torch.no_grad():
            y_orig = oracle(X)
        logger.info(f"Original prediction: {y_orig.item():.4f}")

        # Set target
        if custom_target is not None:
            y_bar = custom_target
        else:
            y_bar = y_orig + self.target_improvement
        logger.info(f"Target prediction: {y_bar.item():.4f}")

        # Ensure return_history is enabled for logging
        ledidi_params_with_history = self.ledidi_params.copy()
        ledidi_params_with_history['return_history'] = True

        logger.info(f"Running ledidi optimization on {design_length} bp sequence...")
        result = ledidi(oracle, X, y_bar, **ledidi_params_with_history)

        # Handle result - ledidi (history is always returned now)
        if isinstance(result, list):
            # List format: check what's included based on params
            if self.ledidi_params.get("return_designer", False):
                X_bar, designers, history = result
            else:
                X_bar, history = result
        else:
            # Single tensor returned (shouldn't happen since we force return_history)
            X_bar = result
            history = None

        if X_bar.shape[0] > 1:
            logger.info(f"Ledidi returned {X_bar.shape[0]} sequences, taking the best one")
            # The best sequence is the one that ledidi optimized - typically the first
            # Or we can evaluate all and pick the best
            with torch.no_grad():
                y_hats = oracle(X_bar)  # Evaluate all sequences
                best_idx = torch.argmin(torch.abs(y_hats - y_bar.expand_as(y_hats)))
                X_bar = X_bar[best_idx : best_idx + 1]  # Keep batch dimension [1, 4, design_length]
                logger.info(f"Selected sequence {best_idx.item()} as best")
        else:
            # Already single sequence [1, 4, design_length]
            pass

        logger.info(f"Optimized sequence shape: {X_bar.shape}")

        # Get final predictions
        with torch.no_grad():
            y_hat = oracle(X_bar)
        logger.info(f"Final prediction: {y_hat.item():.4f}")

        # Package results
        improvements = y_hat - y_orig

        results = {
            "original_sequences": X,
            "designed_sequences": X_bar,
            "original_predictions": y_orig,
            "designed_predictions": y_hat,
            "target_predictions": y_bar,
            "improvements": improvements,
            "optimization_history": history,
            "sequence_metadata": self.sequence_provider.get_metadata(),
            "model_info": {
                "design_length": design_length,
                "model_class": self.model.__class__.__name__,
            },
            "generation_params": {
                "target_improvement": self.target_improvement,
                "ledidi_params": self.ledidi_params,
            },
        }

        logger.info("Generation complete!")
        logger.info(f"  Improvement: {improvements.item():.4f}")

        return results

    def _compute_target(self, y_orig: torch.Tensor, target_indices=None) -> torch.Tensor:
        return y_orig + self.target_improvement

    def _log_summary_stats(self, results: dict[str, Any]):
        improvements = results["improvements"]
        logger.info("Generation Summary:")
        logger.info(f"  Improvement: {improvements.item():.4f}")

    def _log_optimization_history(self, history: dict[str, Any]):
        """Log the complete optimization trajectory to wandb."""
        import wandb

        if not wandb.run or not history:
            return

        logger.info("Logging optimization history to W&B...")

        # Log each iteration's metrics
        for i, (input_loss, output_loss, total_loss) in enumerate(
            zip(history["input_loss"], history["output_loss"], history["total_loss"])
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

    def log_results(self, results: dict[str, Any]):
        """Log results to wandb."""
        import wandb

        if not wandb.run:  # Check if wandb is initialized
            logger.info("W&B not initialized, skipping logging")
            return

        logger.info("Logging results to W&B...")

        # Log optimization history throughout the process (step-by-step)
        if results["optimization_history"]:
            self._log_optimization_history(results["optimization_history"])

        # Log summary metrics (final results)
        history = results["optimization_history"]
        summary_metrics = {
            "design/improvement": results["improvements"].item(),
            "design/original_prediction": results["original_predictions"].item(),
            "design/designed_prediction": results["designed_predictions"].item(),
            "design/target_prediction": results["target_predictions"].item(),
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

        logger.info("W&B logging complete")
