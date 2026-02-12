"""
Run interpretability analysis on a finetuned checkpoint with Hydra configuration
"""

import os
import random
import hydra
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from omegaconf import DictConfig, OmegaConf

from enhancerdesigner.interpretability import (
    deep_lift_shap,
    marginalize,
    load_model_from_checkpoint,
)
from enhancerdesigner.utils.sequence_encoding import seq_to_one_hot_torch
from enhancerdesigner.utils.logger import setup_logger
from tangermeme.plot import plot_logo

logger = setup_logger(__name__)


def generate_test_sequence(cfg: DictConfig) -> str:
    """Generate a random sequence with embedded motifs."""
    seq_length = cfg.model.seq_length
    
    logger.info(f"Creating test sequence of length {seq_length}...")
    
    # Set seed for reproducibility
    random.seed(cfg.analysis.sequence.random_seed)
    
    # Create random sequence
    nucleotides = ['A', 'C', 'G', 'T']
    sequence = "".join([random.choice(nucleotides) for _ in range(seq_length)])
    
    if cfg.analysis.sequence.embed_motifs:
        sequence_list = list(sequence)
        
        # Insert GATA motifs
        for pos in cfg.analysis.sequence.gata_positions:
            motif = "GATAA"
            for i, base in enumerate(motif):
                if pos + i < len(sequence_list):
                    sequence_list[pos + i] = base
        
        # Insert E-box motifs
        for pos in cfg.analysis.sequence.ebox_positions:
            motif = "CACGTG"
            for i, base in enumerate(motif):
                if pos + i < len(sequence_list):
                    sequence_list[pos + i] = base
        
        sequence = "".join(sequence_list)
    
    logger.info(f"Created test sequence of length {len(sequence)}")
    return sequence


def run_attribution_analysis(model, X: torch.Tensor, cfg: DictConfig, output_dir: Path):
    """Run DeepLIFT/SHAP attribution analysis."""
    logger.info("\n=== Running DeepLIFT/SHAP Attribution ===")
    
    if cfg.device == "cpu":
        logger.info("Note: This will be slow on CPU for Enformer (~several minutes per shuffle)")
    
    # Compute attributions
    attributions = deep_lift_shap(
        model=model,
        X=X,
        target=cfg.analysis.attribution.target,
        n_shuffles=cfg.analysis.attribution.n_shuffles,
        batch_size=cfg.analysis.attribution.batch_size,
        random_state=cfg.analysis.attribution.random_state,
        device=cfg.device
    )
    
    logger.info(f"Attribution shape: {attributions.shape}")
    
    # Find most important positions
    importance = attributions.abs().sum(dim=1)  # Sum across nucleotides
    top_k = cfg.analysis.attribution.visualization.top_k_positions
    top_positions = importance.squeeze(0).topk(top_k).indices
    top_scores = importance.squeeze(0).topk(top_k).values
    
    logger.info(f"Top {top_k} most important positions:")
    for i, (pos, score) in enumerate(zip(top_positions.tolist(), top_scores.tolist())):
        logger.info(f"  {i+1}. Position {pos}: score {score:.6f}")
    
    # Create visualizations if enabled
    if cfg.analysis.attribution.visualization.enabled:
        logger.info("\nCreating attribution plots...")
        
        # Plot a region around the most important position
        most_important_pos = top_positions[0].item()
        window_size = cfg.analysis.attribution.visualization.window_size
        seq_length = cfg.model.seq_length
        start_pos = max(0, most_important_pos - window_size // 2)
        end_pos = min(seq_length, most_important_pos + window_size // 2)
        
        fig, ax = plt.subplots(figsize=(12, 3))
        plot_logo(
            attributions[0].cpu().numpy(),
            ax=ax,
            start=start_pos,
            end=end_pos
        )
        ax.set_xlabel(f"Position (centered on {most_important_pos})")
        ax.set_ylabel("Attribution Score")
        ax.set_title(f"DeepLIFT/SHAP Attributions: Region {start_pos}-{end_pos}")
        plt.tight_layout()
        plot_path = output_dir / "attribution_logo.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved attribution logo plot to {plot_path}")
        
        # Plot the full importance track
        fig, ax = plt.subplots(figsize=(15, 4))
        ax.plot(importance.squeeze(0).cpu().numpy())
        ax.set_xlabel("Position")
        ax.set_ylabel("Importance (sum of abs attributions)")
        ax.set_title("Importance across full sequence")
        # Mark top positions
        for pos in top_positions[:5]:
            ax.axvline(x=pos.item(), color='red', alpha=0.3, linestyle='--')
        plt.tight_layout()
        plot_path = output_dir / "importance_track.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved importance track to {plot_path}")


def run_marginalization_analysis(model, X: torch.Tensor, cfg: DictConfig):
    """Run motif marginalization analysis."""
    logger.info("\n=== Running Motif Marginalization ===")
    
    # Test motifs
    motif_effects = {}
    
    for motif in cfg.analysis.marginalization.motifs:
        logger.info(f"\nTesting motif: {motif}")
        
        # Test motif at center of sequence
        center = cfg.model.seq_length // 2
        
        y_before, y_after = marginalize(
            model=model,
            X=X,
            motif=motif,
            start=center,
            device=cfg.device,
            batch_size=cfg.analysis.marginalization.batch_size
        )
        
        # Compute effects
        effect = (y_after - y_before).mean()
        max_effect = (y_after - y_before).abs().max()
        motif_effects[motif] = effect.item()
        
        logger.info(f"  Mean effect: {effect.item():.6f}")
        logger.info(f"  Max effect: {max_effect.item():.6f}")
    
    # Find and report strongest motif effect
    best_motif = max(motif_effects, key=lambda k: abs(motif_effects[k]))
    logger.info(f"\nStrongest motif effect: {best_motif} ({motif_effects[best_motif]:.6f})")
    
    # Position-specific testing if enabled
    if cfg.analysis.marginalization.position_testing.enabled:
        logger.info("\n=== Testing Motif at Different Positions ===")
        
        # Use first motif for position testing
        test_motif = cfg.analysis.marginalization.motifs[0]
        
        for pos_config in cfg.analysis.marginalization.position_testing.positions:
            # Calculate position from fraction
            pos = int(cfg.model.seq_length * pos_config.fraction)
            
            y_before, y_after = marginalize(
                model=model,
                X=X,
                motif=test_motif,
                start=pos,
                device=cfg.device,
                batch_size=cfg.analysis.marginalization.batch_size
            )
            
            effect = (y_after - y_before).mean()
            logger.info(f"Position {pos_config.name} [at {pos}]: effect = {effect.item():.6f}")


@hydra.main(version_base=None, config_path="../conf", config_name="config_interpret")
def main(cfg: DictConfig):
    """Main interpretability analysis pipeline."""
    logger.info("=== Starting Interpretability Analysis ===")
    logger.info(f"\nConfiguration:\n{OmegaConf.to_yaml(cfg)}")
    
    # Load model
    model = load_model_from_checkpoint(
        cfg.checkpoint,
        cfg.model,
        cfg.device
    )
    
    # Generate test sequence
    sequence = generate_test_sequence(cfg)
    
    # One-hot encode the sequence
    # Use (batch, 4, length) format for tangermeme
    X = seq_to_one_hot_torch(sequence, channels_first=True)  # Shape: (4, length)
    X = X.unsqueeze(0)  # Add batch dimension: (1, 4, length)
    
    logger.info(f"Encoded sequence shape: {X.shape}")
    
    # Create output directory
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Run analyses
    if cfg.analysis.attribution.enabled:
        run_attribution_analysis(model, X, cfg, output_dir)
    if cfg.analysis.marginalization.enabled:
        run_marginalization_analysis(model, X, cfg)
    
    # Summary
    logger.info("\n=== Interpretability Analysis Complete ===")
    logger.info(f"Plots saved to: {output_dir.absolute()}")
    logger.info(f"Configuration saved to: {Path.cwd() / '.hydra/config.yaml'}")
    

if __name__ == "__main__":
    main()
