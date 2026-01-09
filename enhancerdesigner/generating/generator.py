"""
Sequence generator using ledidi optimization.

This module contains the main generator class that orchestrates the sequence
design workflow using any model as an oracle and various sequence providers.
"""

import io
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from ledidi import ledidi
from ledidi.plot import plot_history
from tangermeme.predict import predict

import wandb
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

class EnformerOracle(torch.nn.Module):
    def __init__(
        self,
        enformer,
        track_idx: int,
        bin_start: int,
        bin_end: int,
        species: str = "human",
        reduce: str = "mean",
    ):
        super().__init__()
        self.enformer = enformer
        self.track_idx = track_idx
        self.bin_start = bin_start
        self.bin_end = bin_end
        self.species = species
        self.reduce = reduce

    def forward(self, x):
        # Enformer output: dict[str, Tensor]
        out = self.enformer(x)[self.species]
        # out: [B, tracks, bins]

        # select track and bins
        ## Pull a single track to try to reduce memory use
        ## Can remove later and input :
        y = out[:, self.track_idx, self.bin_start:self.bin_end]
        # y: [B, bins_window]

        if self.reduce == "mean":
            y = y.mean(dim=-1) #[B]
        elif self.reduce == "sum":
            y = y.sum(dim=-1)
        elif self.reduce == "max":
            y = y.max(dim=-1).values

        y = y.unsqueeze(-1) # [B, 1]

        return y  # [B, 1]


class LedidiGenerator:
    """
    Generator class that orchestrates sequence design using ledidi.

    This class takes any model as an oracle and uses ledidi optimization
    to design sequences that achieve desired model outputs.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        sequence_provider,
        target_improvement: float = 4.0,
        ledidi_params: dict | None = None,
        logging_config: dict | None = None,
    ):
        """
        Initialize the generator.

        Args:
            model: The oracle model for predictions
            sequence_provider: Provider for starter sequences
            target_improvement: Improvement target for predictions
            ledidi_params: Parameters for ledidi optimization
            logging_config: Configuration for logging
        """
        self.model = model
        self.sequence_provider = sequence_provider
        self.target_improvement = target_improvement
        self.ledidi_params = ledidi_params
        self.logging_config = logging_config or {}

        logger.debug(f"Initialized LedidiGenerator with model: {model.__class__.__name__}")
        logger.debug(f"Target improvement: {target_improvement}")
        logger.debug(f"Ledidi parameters: {self.ledidi_params}")

        # Ensure model is in eval mode
        self.model.eval()

    def generate(
        self, target_indices: int | list | None = None, custom_target: torch.Tensor | None = None
    ) -> dict[str, Any]:
        """
        Run the complete generation workflow.

        Args:
            target_indices: Which model outputs to optimize (default: all)
            custom_target: Custom target values (overrides target_improvement)

        Returns:
            Dictionary containing all generation results
        """
        logger.info("Starting sequence generation workflow...")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(device)
        self.model.eval()

        # Get starter sequences
        X = self.sequence_provider.get_sequences(1)
        X2 = self.sequence_provider.get_padded_sequence(batch_size=1, sequence=X)

        X2 = X2.permute(0, 2, 1)  # Ensure shape is (batch, channels, length)
        seq_metadata = self.sequence_provider.get_metadata()
        X2 = X2.to(device)

        logger.info(f"Generated {X.shape[0]} starter sequences of length {X.shape[2]}")

        #Track idx is randomly chosen for dev.
        oracle = EnformerOracle(self.model, track_idx=511, bin_start=440, bin_end=457, species="human")
        
        # Get original predictions
        y_orig = predict(oracle, X2)
        #y_orig = predict(self.model, X2)s
        logger.info(f"Original predictions shape: {y_orig.shape}")

        # Set optimization target
        if custom_target is not None:
            y_bar = custom_target
            logger.info("Using custom target values")
        else:
            y_bar = self._compute_target(y_orig, target_indices)
            logger.info(f"Computed target with improvement: {self.target_improvement}")

        # Run ledidi optimization
        logger.info("Running ledidi optimization...")
        #result = ledidi(self.model, X2, y_bar, **self.ledidi_params)
        breakpoint()
        result = ledidi(oracle, X2, y_bar, **self.ledidi_params)

        # Handle ledidi return format
        if isinstance(result, tuple):
            X_bar, history = result
        else:
            X_bar = result
            history = None

        # Get final predictions
        y_hat = predict(self.model, X_bar)
        logger.info(f"Final predictions shape: {y_hat.shape}")

        # Compute improvements
        improvements = y_hat - y_orig

        # Package results
        results = {
            "original_sequences": X,
            "designed_sequences": X_bar,
            "original_predictions": y_orig,
            "designed_predictions": y_hat,
            "target_predictions": y_bar,
            "improvements": improvements,
            "optimization_history": history,
            "sequence_metadata": seq_metadata,
            "model_info": {
                "target_names": getattr(self.model, "target_names", None),
                "model_class": self.model.__class__.__name__,
                "num_targets": y_orig.shape[-1] if len(y_orig.shape) > 1 else 1,
            },
            "generation_params": {
                "target_improvement": self.target_improvement,
                "ledidi_params": self.ledidi_params,
            },
        }

        logger.info("Generation workflow complete!")
        self._log_summary_stats(results)

        return results

    def _compute_target(self, y_orig: torch.Tensor, target_indices: int | list | None = None) -> torch.Tensor:
        """
        Compute target predictions based on original predictions.

        Args:
            y_orig: Original model predictions
            target_indices: Which outputs to improve

        Returns:
            Target predictions tensor
        """
        y_bar = y_orig.clone()

        if target_indices is None:
            # Improve all outputs
            y_bar = y_orig + self.target_improvement
        else:
            # Improve specific outputs
            if isinstance(target_indices, int):
                target_indices = [target_indices]

            for idx in target_indices:
                if len(y_orig.shape) > 1:
                    y_bar[:, idx] = y_orig[:, idx] + self.target_improvement
                else:
                    y_bar[idx] = y_orig[idx] + self.target_improvement

        return y_bar

    def _log_summary_stats(self, results: dict[str, Any]):
        """Log summary statistics about the generation."""
        improvements = results["improvements"]

        logger.info("Generation Summary:")
        logger.info(f"  Mean improvement: {improvements.mean().item():.4f}")
        logger.info(f"  Max improvement: {improvements.max().item():.4f}")
        logger.info(f"  Min improvement: {improvements.min().item():.4f}")
        logger.info(f"  Std improvement: {improvements.std().item():.4f}")

    def log_results(self, results: dict[str, Any], logger_instance: Any | None = None):
        """
        Log results to wandb or other logging service.

        Args:
            results: Generation results dictionary
            logger_instance: Logging service instance (e.g., wandb)
        """
        if logger_instance is None:
            logger.info("No logger instance provided, skipping detailed logging")
            return

        logger.info("Logging results to external service...")

        # Log metrics
        self._log_metrics(results, logger_instance)

        # Log visualizations
        self._log_visualizations(results, logger_instance)

        # Log sequences as artifacts
        self._log_sequences(results, logger_instance)

        logger.info("Results logging complete")

    def _log_metrics(self, results: dict[str, Any], logger_instance):
        """Log numeric metrics."""
        y_orig = results["original_predictions"]
        y_hat = results["designed_predictions"]
        improvements = results["improvements"]

        # Handle different tensor shapes
        if len(y_orig.shape) == 1:
            y_orig = y_orig.unsqueeze(0)
            y_hat = y_hat.unsqueeze(0)
            improvements = improvements.unsqueeze(0)

        # Per-target metrics (log first sample)
        target_names = results["model_info"].get("target_names", [])
        for i in range(min(len(target_names), y_orig.shape[-1])):
            target_name = target_names[i] if i < len(target_names) else f"target_{i}"

            logger_instance.log(
                {
                    f"target/{target_name}/original": y_orig[0, i].item(),
                    f"target/{target_name}/designed": y_hat[0, i].item(),
                    f"target/{target_name}/improvement": improvements[0, i].item(),
                }
            )

        # Aggregate metrics
        logger_instance.log(
            {
                "design/mean_improvement": improvements.mean().item(),
                "design/max_improvement": improvements.max().item(),
                "design/min_improvement": improvements.min().item(),
                "design/std_improvement": improvements.std().item(),
                "design/mean_original": y_orig.mean().item(),
                "design/mean_designed": y_hat.mean().item(),
            }
        )

    def _log_visualizations(self, results: dict[str, Any], logger_instance):
        """Create and log visualization plots."""
        # Set up plot styling
        plt.rcParams.update(
            {
                "figure.dpi": 300,
                "savefig.dpi": 300,
                "font.size": 10,
                "axes.titlesize": 12,
                "axes.labelsize": 10,
            }
        )

        # Ledidi history plot
        if results["optimization_history"] is not None:
            self._log_optimization_history(results, logger_instance)

        # Predictions comparison plot
        self._log_predictions_comparison(results, logger_instance)

        # Improvement distribution plot
        self._log_improvement_distribution(results, logger_instance)

    def _log_optimization_history(self, results: dict[str, Any], logger_instance):
        """Log ledidi optimization history."""
        history = results["optimization_history"]

        # Main history plot
        plt.figure(figsize=(8, 5))
        plot_history(history)
        sns.despine(bottom=True, left=True)

        buf = io.StringIO()
        plt.savefig(buf, format="svg", bbox_inches="tight")
        plt.close()

        logger_instance.log({"ledidi/history": wandb.Html(buf.getvalue())})

        # Input vs output loss plot
        if "input_loss" in history and "output_loss" in history:
            scaled_output_loss = np.array(history["output_loss"]) * 10

            plt.figure(figsize=(6, 4))
            plt.plot(history["input_loss"], c="0.7", label="Input Loss", linewidth=2)
            plt.plot(scaled_output_loss, c="0.3", label="Scaled Output Loss", linewidth=2)
            plt.legend()
            plt.xlabel("Iterations")
            plt.ylabel("Loss")
            plt.grid(True, alpha=0.3)
            sns.despine(left=True, bottom=True)

            buf2 = io.StringIO()
            plt.savefig(buf2, format="svg", bbox_inches="tight")
            plt.close()

            logger_instance.log({"ledidi/input_output_loss": wandb.Html(buf2.getvalue())})

    def _log_predictions_comparison(self, results: dict[str, Any], logger_instance):
        """Log predictions comparison plot."""
        y_orig = results["original_predictions"].detach().cpu().numpy()
        y_hat = results["designed_predictions"].detach().cpu().numpy()

        # Handle different shapes
        if len(y_orig.shape) > 1:
            y_orig = y_orig[0]  # Take first sample
            y_hat = y_hat[0]

        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(y_orig))

        ax.plot(x, y_orig, marker="o", label="Original", alpha=0.7, linewidth=2)
        ax.plot(x, y_hat, marker="s", label="Designed", alpha=0.7, linewidth=2)

        ax.set_xlabel("Target Index")
        ax.set_ylabel("Prediction Value")
        ax.set_title("Original vs Designed Predictions")
        ax.legend()
        ax.grid(True, alpha=0.3)
        sns.despine()

        plt.tight_layout()
        logger_instance.log({"predictions/comparison": wandb.Image(fig)})
        plt.close(fig)

    def _log_improvement_distribution(self, results: dict[str, Any], logger_instance):
        """Log improvement distribution plot."""
        improvements = results["improvements"].detach().cpu().numpy()

        if len(improvements.shape) > 1:
            improvements = improvements.flatten()

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.hist(improvements, bins=30, alpha=0.7, edgecolor="black", linewidth=1)
        ax.axvline(
            improvements.mean(), color="red", linestyle="--", label=f"Mean: {improvements.mean():.3f}", linewidth=2
        )
        ax.axvline(0, color="gray", linestyle="-", alpha=0.5, linewidth=1)

        ax.set_xlabel("Improvement (Designed - Original)")
        ax.set_ylabel("Count")
        ax.set_title("Distribution of Improvements")
        ax.legend()
        ax.grid(True, alpha=0.3)
        sns.despine()

        plt.tight_layout()
        logger_instance.log({"improvements/distribution": wandb.Image(fig)})
        plt.close(fig)

    def _log_sequences(self, results: dict[str, Any], logger_instance):
        """Log sequences as FASTA artifact."""
        try:
            # Convert sequences to strings
            orig_seqs = self._tensor_to_sequences(results["original_sequences"])
            designed_seqs = self._tensor_to_sequences(results["designed_sequences"])

            # Create FASTA content
            fasta_content = ""
            for i, (orig, designed) in enumerate(zip(orig_seqs, designed_seqs, strict=False)):
                fasta_content += f">original_{i}\n{orig}\n"
                fasta_content += f">designed_{i}\n{designed}\n"

            # Save as artifact
            fasta_path = "designed_sequences.fasta"
            with open(fasta_path, "w") as f:
                f.write(fasta_content)

            if hasattr(logger_instance, "log_artifact"):
                artifact = wandb.Artifact("designed_sequences", type="sequences")
                artifact.add_file(fasta_path)
                logger_instance.log_artifact(artifact)

        except Exception as e:
            logger.warning(f"Failed to log sequences: {e}")

    def _tensor_to_sequences(self, tensor: torch.Tensor) -> list:
        """Convert one-hot tensor to DNA sequence strings."""
        bases = ["A", "C", "G", "T"]
        sequences = []

        # Handle batch dimension
        if len(tensor.shape) == 3:
            batch_size = tensor.shape[0]
        else:
            tensor = tensor.unsqueeze(0)
            batch_size = 1

        for i in range(batch_size):
            seq_tensor = tensor[i]  # Shape: (4, length)
            indices = seq_tensor.argmax(dim=0).cpu().numpy()
            seq = "".join(bases[idx] for idx in indices)
            sequences.append(seq)

        return sequences
