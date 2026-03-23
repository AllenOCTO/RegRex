"""
Run interpretability analysis on a finetuned checkpoint with Hydra configuration
"""

import os
import random
import gzip
import hydra
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from pyfaidx import Fasta
import pyBigWig

from enhancerdesigner.interpretation import (
    deep_lift_shap,
    marginalize,
    load_model_from_checkpoint,
    analyze_seqlets,
    resolve_targets,
    get_target_info,
    print_target_summary,
    load_genes_from_gtf,
    load_enhancers_from_tsv,
    extract_bigwig_values,
    extract_cell_type_from_bigwig,
    plot_genomic_region,
)
from enhancerdesigner.utils.sequence_encoding import seq_to_one_hot_torch
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.data.zarr_build import bigwig_bins_intervals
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
    """Run DeepLIFT/SHAP attribution analysis for one or more targets."""
    logger.info("\n=== Running DeepLIFT/SHAP Attribution ===")
    
    if cfg.device == "cpu":
        logger.info("Note: This will be slow on CPU for Enformer (~several minutes per shuffle)")
    
    # Resolve which targets to analyze
    target_indices = resolve_targets(
        cfg.analysis.attribution.targets,
        model=model,
        species=cfg.analysis.attribution.get("species", "human")
    )
    
    # Print summary of selected targets
    print_target_summary(
        target_indices,
        species=cfg.analysis.attribution.get("species", "human")
    )
    
    # Get multi-target settings
    multi_cfg = cfg.analysis.attribution.get("multi_target", {})
    save_individual = multi_cfg.get("save_individual", True)
    output_subdir = multi_cfg.get("output_subdir", "by_target")
    aggregate = multi_cfg.get("aggregate", False)
    
    # Create subdirectory for individual results
    by_target_dir = output_dir / output_subdir
    if save_individual:
        by_target_dir.mkdir(parents=True, exist_ok=True)
    
    # Load target metadata once for efficiency
    try:
        from enhancerdesigner.interpretation import load_target_metadata
        target_metadata = load_target_metadata(cfg.analysis.attribution.get("species", "human"))
    except Exception as e:
        logger.warning(f"Could not load target metadata: {e}")
        target_metadata = None
    
    all_attributions = {}
    
    for i, target_idx in enumerate(target_indices):
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing target {target_idx} ({i+1}/{len(target_indices)})")
        logger.info(f"{'='*60}")
        
        # Get target info
        target_info = get_target_info(target_idx, cfg.analysis.attribution.get("species", "human"), target_metadata)
        logger.info(f"Target: {target_info.get('description', f'Index {target_idx}')}")
        
        # Compute attributions
        attributions = deep_lift_shap(
            model=model,
            X=X,
            target=target_idx,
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
        for j, (pos, score) in enumerate(zip(top_positions.tolist(), top_scores.tolist())):
            logger.info(f"  {j+1}. Position {pos}: score {score:.6f}")
        
        # Save individual results
        if save_individual:
            save_path = by_target_dir / f"attributions_target_{target_idx}.pt"
            torch.save({
                'attributions': attributions,
                'importance': importance,
                'target_idx': target_idx,
                'target_info': target_info,
            }, save_path)
            logger.info(f"Saved to {save_path}")
            all_attributions[target_idx] = save_path
        else:
            all_attributions[target_idx] = attributions
        
        # Create visualizations for first target or if only one target
        if i == 0 or len(target_indices) == 1:
            create_attribution_visualizations(
                attributions, importance, target_idx, target_info, cfg, output_dir
            )
        
        # Free memory between targets
        if cfg.device == "cuda":
            torch.cuda.empty_cache()
    
    # Aggregate statistics if requested and we kept attributions in memory
    if aggregate and not save_individual and len(target_indices) > 1:
        logger.info("\n=== Computing Aggregate Statistics ===")
        
        attr_stack = torch.stack(list(all_attributions.values()))
        mean_attr = attr_stack.mean(dim=0)
        std_attr = attr_stack.std(dim=0)
        max_attr = attr_stack.max(dim=0).values
        
        torch.save({
            'mean': mean_attr,
            'std': std_attr,
            'max': max_attr,
            'target_indices': target_indices,
        }, output_dir / "attributions_aggregate.pt")
        
        logger.info("Saved aggregate statistics")
    
    # Return first target's attributions for compatibility with seqlets analysis
    if len(target_indices) > 0:
        first_target = target_indices[0]
        if isinstance(all_attributions[first_target], Path):
            # Load from disk
            return torch.load(all_attributions[first_target])['attributions']
        else:
            return all_attributions[first_target]
    
    return None


def create_attribution_visualizations(
    attributions: torch.Tensor,
    importance: torch.Tensor,
    target_idx: int,
    target_info: dict,
    cfg: DictConfig,
    output_dir: Path
):
    """Create and save attribution visualizations."""
    if not cfg.analysis.attribution.visualization.enabled:
        return
    
    logger.info("\nCreating attribution plots...")
    
    # Get top position
    top_k = cfg.analysis.attribution.visualization.top_k_positions
    top_positions = importance.squeeze(0).topk(top_k).indices
    most_important_pos = top_positions[0].item()
    
    # Plot a region around the most important position
    window_size = cfg.analysis.attribution.visualization.window_size
    seq_length = cfg.model.seq_length
    start_pos = max(0, most_important_pos - window_size // 2)
    end_pos = min(seq_length, most_important_pos + window_size // 2)
    
    target_desc = target_info.get('description', f'Target {target_idx}')
    
    fig, ax = plt.subplots(figsize=(12, 3))
    plot_logo(
        attributions[0].cpu().numpy(),
        ax=ax,
        start=start_pos,
        end=end_pos
    )
    ax.set_xlabel(f"Position (centered on {most_important_pos})")
    ax.set_ylabel("Attribution Score")
    ax.set_title(f"DeepLIFT/SHAP Attributions: Region {start_pos}-{end_pos}\n{target_desc}")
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
    ax.set_title(f"Importance across full sequence\n{target_desc}")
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


def run_seqlets_analysis(X: torch.Tensor, attributions: torch.Tensor, cfg: DictConfig, output_dir: Path):
    """Run seqlets analysis on attributions."""
    logger.info("\n=== Running Seqlets Analysis ===")
    
    # Convert tensors to the expected format for seqlets analysis
    # X_seq should be (batch, length, features) and X_attr should be (batch, length, features)
    X_seq = X.permute(0, 2, 1)  # (1, 4, length) -> (1, length, 4)
    X_attr = attributions.permute(0, 2, 1)  # (1, 4, length) -> (1, length, 4)
    
    logger.info(f"Sequence shape for seqlets: {X_seq.shape}")
    logger.info(f"Attributions shape for seqlets: {X_attr.shape}")
    
    # Run seqlets analysis
    if cfg.analysis.seqlets.motifs_file is not None:
        logger.info(f"Using motifs file: {cfg.analysis.seqlets.motifs_file}")
        seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
            X_seq, X_attr, cfg.analysis.seqlets.motifs_file
        )
        logger.info(f"Found {len(seqlets)} seqlets")
        
        # Log motif annotations
        if motif_idxs is not None and len(motif_idxs) > 0:
            logger.info("\nSeqlet-to-motif matches:")
            for i, (motif_idx, pval) in enumerate(zip(motif_idxs, motif_pvalues)):
                if i < cfg.analysis.seqlets.visualization.top_k_seqlets:
                    logger.info(f"  Seqlet {i}: Motif {motif_idx}, p-value {pval:.2e}")
    else:
        logger.info("No motifs file provided, running seqlets without motif annotation")
        from tangermeme.seqlet import recursive_seqlets
        seqlets = recursive_seqlets(X_attr.sum(dim=2))  # Sum across features
        logger.info(f"Found {len(seqlets)} seqlets")
    
    # Report top seqlets
    if len(seqlets) > 0:
        logger.info(f"\nTop {min(cfg.analysis.seqlets.visualization.top_k_seqlets, len(seqlets))} seqlets:")
        # Seqlets is a pandas DataFrame with columns: example, start, end
        for i in range(min(cfg.analysis.seqlets.visualization.top_k_seqlets, len(seqlets))):
            row = seqlets.iloc[i]
            start = int(row['start'])
            end = int(row['end'])
            logger.info(f"  {i+1}. Position {start}-{end} (length: {end-start})")
        
        # Create visualizations if enabled
        if cfg.analysis.seqlets.visualization.enabled:
            logger.info("\nCreating seqlet visualizations...")
            
            # Plot top seqlets
            n_plots = min(cfg.analysis.seqlets.visualization.plot_top_n, len(seqlets))
            for i in range(n_plots):
                row = seqlets.iloc[i]
                start = int(row['start'])
                end = int(row['end'])
                
                # Extract the attribution region
                fig, ax = plt.subplots(figsize=(10, 3))
                plot_logo(
                    attributions[0].cpu().numpy(),
                    ax=ax,
                    start=start,
                    end=end
                )
                ax.set_xlabel("Position")
                ax.set_ylabel("Attribution Score")
                ax.set_title(f"Seqlet {i+1}: Position {start}-{end}")
                plt.tight_layout()
                plot_path = output_dir / f"seqlet_{i+1}.png"
                plt.savefig(plot_path, dpi=150, bbox_inches='tight')
                plt.close()
                logger.info(f"Saved seqlet {i+1} plot to {plot_path}")
    else:
        logger.info("No seqlets found")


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
    attributions = None
    if cfg.analysis.attribution.enabled:
        attributions = run_attribution_analysis(model, X, cfg, output_dir)
    if cfg.analysis.marginalization.enabled:
        run_marginalization_analysis(model, X, cfg)
    if cfg.analysis.seqlets.enabled:
        if attributions is None:
            # Need to compute attributions for seqlets analysis
            logger.info("Computing attributions for seqlets analysis...")
            # Use first target from targets configuration
            target_indices = resolve_targets(
                cfg.analysis.attribution.targets,
                model=model,
                species=cfg.analysis.attribution.get("species", "human")
            )
            first_target = target_indices[0] if target_indices else 0
            logger.info(f"Using target {first_target} for seqlets analysis")
            
            attributions = deep_lift_shap(
                model=model,
                X=X,
                target=first_target,
                n_shuffles=cfg.analysis.attribution.n_shuffles,
                batch_size=cfg.analysis.attribution.batch_size,
                random_state=cfg.analysis.attribution.random_state,
                device=cfg.device
            )
        run_seqlets_analysis(X, attributions, cfg, output_dir)
    
    # Summary
def run_genomic_region_analysis(model, cfg: DictConfig, output_dir: Path):
    """Run analysis on a specific genomic region with annotations.
    
    Args:
        model: Loaded model
        cfg: Configuration object
        output_dir: Output directory for plots
    """
    logger.info("\n=== Running Genomic Region Analysis ===")
    
    region_cfg = cfg.analysis.region
    chrom = region_cfg.chromosome
    start = region_cfg.start
    end = region_cfg.end
    
    logger.info(f"Region: {chrom}:{start:,}-{end:,} ({end-start:,} bp)")
    
    # Validate region length
    expected_length = cfg.model.seq_length
    actual_length = end - start
    if actual_length != expected_length:
        raise ValueError(
            f"Region length must be exactly {expected_length} bp for this model, "
            f"but got {actual_length} bp. Adjust end position to {start + expected_length}"
        )
    
    # Load sequence from FASTA
    logger.info(f"Loading sequence from {cfg.analysis.annotations.fasta_file}")
    fasta = Fasta(cfg.analysis.annotations.fasta_file)
    sequence = str(fasta[chrom][start:end]).upper()
    logger.info(f"Extracted sequence of length {len(sequence)}")
    
    # Encode sequence
    X = seq_to_one_hot_torch(sequence, channels_first=True)
    X = X.unsqueeze(0)  # Add batch dimension: (1, 4, length)
    logger.info(f"Encoded sequence shape: {X.shape}")
    
    # Run model prediction
    logger.info("Running model prediction...")
    model.eval()
    with torch.no_grad():
        predictions = model(X.to(cfg.device))
        if isinstance(predictions, dict):
            predictions = predictions['human']  # Handle multi-species models
        predictions = predictions.cpu().numpy()[0]  # Shape: (n_bins, n_targets)
    
    target_idx = cfg.analysis.attribution.target_index
    pred_for_target = predictions[:, target_idx]
    logger.info(f"Predictions shape: {predictions.shape}, using target index {target_idx}")
    
    # Load target data from BigWig
    target_bw = cfg.analysis.target_data.bigwig_file
    if target_bw is None:
        raise ValueError("target_data.bigwig_file must be specified for genomic region analysis")
    
    logger.info(f"Loading target data from {target_bw}")
    model_bin_size = cfg.model.bin_size
    n_output_bins = cfg.model.output_bins
    
    # Load target data over FULL input region (not just central region)
    # This allows us to show what the target looks like in flanking regions too
    n_input_bins = actual_length // model_bin_size  # 196608 / 128 = 1536 bins
    targets_full = extract_bigwig_values(
        target_bw, chrom, start, end,
        n_input_bins, model_bin_size
    )
    logger.info(f"Loaded target data over full region, shape: {targets_full.shape}")
    
    # Extract cell type from BigWig filename early so we can use it for filtering enhancers
    cell_type = extract_cell_type_from_bigwig(target_bw)
    logger.info(f"Cell type: {cell_type}")
    
    # Compute attributions if enabled
    attributions = None
    if cfg.analysis.attribution.enabled:
        logger.info("Computing attribution scores...")
        attr_tensor = deep_lift_shap(
            model=model,
            X=X,
            target=target_idx,
            n_shuffles=cfg.analysis.attribution.n_shuffles,
            batch_size=cfg.analysis.attribution.batch_size,
            random_state=cfg.analysis.attribution.random_state,
            device=cfg.device
        )
        # Aggregate attributions across nucleotides for line plot
        attributions = attr_tensor[0].abs().sum(dim=0).cpu().numpy()  # Shape: (seq_length,)
        logger.info(f"Computed attributions, shape: {attributions.shape}")
    
    # Load gene annotations
    genes = []
    if cfg.analysis.visualization.show_genes:
        logger.info(f"Loading gene annotations from {cfg.analysis.annotations.gtf_file}")
        genes = load_genes_from_gtf(
            cfg.analysis.annotations.gtf_file,
            chrom, start, end
        )
        logger.info(f"Loaded {len(genes)} genes in region")
    
    # Load enhancers
    enhancers = []
    if cfg.analysis.visualization.show_enhancers and cfg.analysis.annotations.enhancer_bed_file:
        logger.info(f"Loading enhancers from {cfg.analysis.annotations.enhancer_bed_file}")
        enhancers = load_enhancers_from_tsv(
            cfg.analysis.annotations.enhancer_bed_file,
            chrom, start, end,
            cell_type=cell_type
        )
        logger.info(f"Loaded {len(enhancers)} enhancers for {cell_type} in region")
    
    # Load PhyloP conservation scores
    phylop_scores = None
    if cfg.analysis.visualization.show_phylop and cfg.analysis.annotations.phylop_file:
        logger.info(f"Loading PhyloP scores from {cfg.analysis.annotations.phylop_file}")
        # Extract PhyloP over the FULL input region (not just central region)
        # Conservation is independent of model predictions and should span full input
        n_input_bins = actual_length // model_bin_size  # 196608 / 128 = 1536 bins
        phylop_scores = extract_bigwig_values(
            cfg.analysis.annotations.phylop_file,
            chrom, start, end,  # Full region
            n_input_bins, model_bin_size
        )
        logger.info(f"Loaded PhyloP scores over full region, shape: {phylop_scores.shape}")
    
    # Create visualization
    logger.info("Creating genomic region plot...")
    
    plot_genomic_region(
        chrom=chrom,
        start=start,
        end=end,
        predictions=pred_for_target,
        targets_full=targets_full,
        attributions=attributions,
        genes=genes,
        phylop_scores=phylop_scores,
        cfg=cfg,
        output_dir=output_dir,
        cell_type=cell_type,
        enhancers=enhancers
    )
    
    logger.info("\n=== Genomic Region Analysis Complete ===")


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
    
    # Create output directory
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Check if genomic region analysis is requested
    if hasattr(cfg.analysis, 'region') and cfg.analysis.region.enabled:
        run_genomic_region_analysis(model, cfg, output_dir)
        return
    
    # Otherwise, run standard interpretability analysis
    # Generate test sequence
    sequence = generate_test_sequence(cfg)
    
    # One-hot encode the sequence
    # Use (batch, 4, length) format for tangermeme
    X = seq_to_one_hot_torch(sequence, channels_first=True)  # Shape: (4, length)
    X = X.unsqueeze(0)  # Add batch dimension: (1, 4, length)
    
    logger.info(f"Encoded sequence shape: {X.shape}")
    
    # Run analyses
    attributions = None
    if cfg.analysis.attribution.enabled:
        attributions = run_attribution_analysis(model, X, cfg, output_dir)
    if cfg.analysis.marginalization.enabled:
        run_marginalization_analysis(model, X, cfg)
    if cfg.analysis.seqlets.enabled:
        if attributions is None:
            # Need to compute attributions for seqlets analysis
            logger.info("Computing attributions for seqlets analysis...")
            # Use first target from targets configuration
            target_indices = resolve_targets(
                cfg.analysis.attribution.targets,
                model=model,
                species=cfg.analysis.attribution.get("species", "human")
            )
            first_target = target_indices[0] if target_indices else 0
            logger.info(f"Using target {first_target} for seqlets analysis")
            
            attributions = deep_lift_shap(
                model=model,
                X=X,
                target=first_target,
                n_shuffles=cfg.analysis.attribution.n_shuffles,
                batch_size=cfg.analysis.attribution.batch_size,
                random_state=cfg.analysis.attribution.random_state,
                device=cfg.device
            )
        run_seqlets_analysis(X, attributions, cfg, output_dir)
    
    # Summary
    logger.info("\n=== Interpretability Analysis Complete ===")
    logger.info(f"Plots saved to: {output_dir.absolute()}")
    logger.info(f"Configuration saved to: {Path.cwd() / '.hydra/config.yaml'}")
    

if __name__ == "__main__":
    main()
