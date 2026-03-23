"""
Genomic region visualization utilities.

Functions for creating multi-panel plots of genomic regions with
model predictions, targets, attributions, genes, and conservation.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from omegaconf import DictConfig
from matplotlib.lines import Line2D

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def style_track_axis(ax, show_grid=True):
    """Apply consistent styling to track axis.
    
    Args:
        ax: Matplotlib axis object
        show_grid: Whether to show y-axis grid
    """
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(True)
    ax.spines['bottom'].set_visible(False)
    if show_grid:
        ax.grid(axis='y', alpha=0.2, linewidth=0.5)
    ax.tick_params(axis='y', labelsize=8)
    ax.tick_params(axis='x', length=0)


def plot_genomic_region(
    chrom: str,
    start: int,
    end: int,
    predictions: np.ndarray,
    targets_full: np.ndarray,
    attributions: np.ndarray,
    genes: list,
    phylop_scores: np.ndarray,
    cfg: DictConfig,
    output_dir: Path,
    cell_type: str = None,
    enhancers: list = None
):
    """Create a comprehensive multi-panel plot of a genomic region.
    
    Args:
        chrom: Chromosome name
        start: Start position (0-based)
        end: End position (0-based, exclusive)
        predictions: Model predictions, shape (n_bins,) for central region only
        targets_full: Target values from BigWig over full region, shape (n_input_bins,)
        attributions: Attribution scores, shape (seq_length,) - aggregated across nucleotides
        genes: List of gene dictionaries with keys: gene_name, start, end, strand, exons
        phylop_scores: Conservation scores over full region, shape (n_input_bins,)
        cfg: Configuration object
        output_dir: Output directory for saving plots
        cell_type: Cell type name to display (optional)
        enhancers: List of enhancer dictionaries with keys: start, end, gene, celltypes (optional)
        
    Examples:
        >>> plot_genomic_region(
        ...     "chr1", 1000000, 1196608, predictions, targets, attributions,
        ...     genes, phylop, cfg, output_dir
        ... )
    """
    viz_cfg = cfg.analysis.visualization
    
    # Determine which tracks to show
    tracks_to_show = []
    if viz_cfg.show_target:
        tracks_to_show.append('target')
    if viz_cfg.show_prediction:
        tracks_to_show.append('prediction')
    if viz_cfg.show_attribution:
        tracks_to_show.append('attribution')
    if viz_cfg.show_genes and len(genes) > 0:
        tracks_to_show.append('genes')
    if viz_cfg.show_enhancers and enhancers and len(enhancers) > 0:
        tracks_to_show.append('enhancers')
    if viz_cfg.show_phylop and phylop_scores is not None:
        tracks_to_show.append('phylop')
    
    n_tracks = len(tracks_to_show)
    if n_tracks == 0:
        logger.warning("No tracks to display")
        return
    
    # Create figure
    fig_height = viz_cfg.figsize_per_track * n_tracks
    fig, axes = plt.subplots(n_tracks, 1, figsize=(viz_cfg.figsize_width, fig_height), 
                             sharex=True)
    
    if n_tracks == 1:
        axes = [axes]
    
    # Calculate bin positions for plotting
    model_bin_size = cfg.model.bin_size
    n_pred_bins = len(predictions)
    
    # Model crops edges, so predictions are for central region
    input_length = end - start
    output_length = n_pred_bins * model_bin_size
    edge_crop = (input_length - output_length) // 2
    pred_start = start + edge_crop
    pred_end = end - edge_crop
    
    logger.info(f"Coordinate system:")
    logger.info(f"  Full region: {start:,} - {end:,} ({input_length:,} bp)")
    logger.info(f"  Central region: {pred_start:,} - {pred_end:,} ({output_length:,} bp)")
    logger.info(f"  Edge crop: {edge_crop:,} bp on each side")
    
    # For full input length data (targets_full, phylop): 1536 bins
    n_input_bins = input_length // model_bin_size
    logger.info(f"  Full input bins: {n_input_bins} (each {model_bin_size} bp)")
    logger.info(f"  Prediction bins: {n_pred_bins} (each {model_bin_size} bp)")
    
    # Create coordinate arrays for different resolutions
    # Use bin centers for plotting (not edges)
    pred_bin_centers = pred_start + (np.arange(n_pred_bins) + 0.5) * model_bin_size
    input_bin_centers = start + (np.arange(n_input_bins) + 0.5) * model_bin_size
    
    # For attributions (base-pair resolution)
    if attributions is not None:
        attr_positions = np.linspace(start, end, len(attributions))
        logger.info(f"  Attribution positions: {len(attributions)} (bp resolution)")
    
    logger.info(f"Data shapes:")
    logger.info(f"  targets_full: {targets_full.shape}")
    logger.info(f"  predictions: {predictions.shape}")
    if attributions is not None:
        logger.info(f"  attributions: {attributions.shape}")
    if phylop_scores is not None:
        logger.info(f"  phylop_scores: {phylop_scores.shape}")
    
    track_idx = 0
    
    # Plot target track
    if 'target' in tracks_to_show:
        ax = axes[track_idx]
        # Plot target over full input region using bin centers
        ax.fill_between(input_bin_centers, 0, targets_full, color='royalblue', alpha=0.7, linewidth=0)
        ax.set_ylabel('Target', fontsize=10)
        ax.set_ylim(0, np.max(targets_full) * 1.1 if np.max(targets_full) > 0 else 1)
        ax.set_xlim(start, end)  # Explicit xlim
        style_track_axis(ax)
        
        # Grey out flanking regions (outside model prediction region)
        ax.axvspan(start, pred_start, alpha=0.3, color='gray', zorder=10)
        ax.axvspan(pred_end, end, alpha=0.3, color='gray', zorder=10)
        track_idx += 1
    
    # Plot prediction track
    if 'prediction' in tracks_to_show:
        ax = axes[track_idx]
        # Predictions only exist in central region, using bin centers
        ax.fill_between(pred_bin_centers, 0, predictions, color='darkorange', alpha=0.7, linewidth=0)
        ax.set_ylabel('Prediction', fontsize=10)
        ax.set_ylim(0, np.max(predictions) * 1.1 if np.max(predictions) > 0 else 1)
        ax.set_xlim(start, end)  # Explicit xlim
        style_track_axis(ax)
        
        # Grey out flanking regions (no predictions here)
        ax.axvspan(start, pred_start, alpha=0.3, color='gray', zorder=10)
        ax.axvspan(pred_end, end, alpha=0.3, color='gray', zorder=10)
        track_idx += 1
    
    # Plot attribution track  
    if 'attribution' in tracks_to_show:
        ax = axes[track_idx]
        if viz_cfg.attribution_track.plot_type == 'line':
            # Plot as line plot of importance scores
            ax.plot(attr_positions, attributions, color=viz_cfg.attribution_track.color, 
                   linewidth=0.5, alpha=0.8)
            ax.fill_between(attr_positions, 0, attributions, 
                          color=viz_cfg.attribution_track.color, alpha=0.3, linewidth=0)
            ax.set_ylabel('Contribution\nScore', fontsize=10)
            ax.set_xlim(start, end)  # Explicit xlim
            ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
            style_track_axis(ax)
        track_idx += 1
    
    # Plot gene track
    if 'genes' in tracks_to_show:
        ax = axes[track_idx]
        ax.set_xlim(start, end)  # Explicit xlim
        exon_height = 0.6
        intron_height = 0.15
        arrow_width = (end - start) * 0.01  # Arrow size proportional to region
        y_positions = {}  # Track y position for each gene to avoid overlaps
        
        for gene in genes:
            gene_start = max(gene['start'], start)
            gene_end = min(gene['end'], end)
            gene_name = gene['gene_name']
            strand = gene['strand']
            exons = gene.get('exons', [])
            
            # Find a y position that doesn't overlap
            y_pos = 0
            while True:
                overlaps = False
                for placed_start, placed_end, placed_y in y_positions.values():
                    if placed_y == y_pos and not (gene_end < placed_start or gene_start > placed_end):
                        overlaps = True
                        break
                if not overlaps:
                    break
                y_pos += 1
            
            y_positions[gene_name] = (gene_start, gene_end, y_pos)
            
            # Draw gene structure
            color = 'darkgreen' if strand == '+' else 'darkred'
            
            if exons:
                # Draw intron line spanning the whole gene
                ax.plot([gene_start, gene_end], [y_pos, y_pos], 
                       color=color, linewidth=1, alpha=0.5, zorder=1)
                
                # Draw each exon as a rectangle
                for exon_start, exon_end in exons:
                    # Clip exon to visible region
                    visible_start = max(exon_start, start)
                    visible_end = min(exon_end, end)
                    
                    if visible_end > visible_start:
                        rect = mpatches.Rectangle(
                            (visible_start, y_pos - exon_height/2), 
                            visible_end - visible_start, exon_height,
                            linewidth=0.5, edgecolor='black', 
                            facecolor=color, alpha=0.8, zorder=2
                        )
                        ax.add_patch(rect)
                
                # Add directional arrows along the gene
                arrow_spacing = (gene_end - gene_start) / 5  # 5 arrows per gene
                for i in range(5):
                    arrow_x = gene_start + (i + 0.5) * arrow_spacing
                    if start <= arrow_x <= end:
                        if strand == '+':
                            ax.annotate('', xy=(arrow_x + arrow_width/2, y_pos), 
                                      xytext=(arrow_x - arrow_width/2, y_pos),
                                      arrowprops=dict(arrowstyle='->', color=color, 
                                                    lw=1.5, alpha=0.7),
                                      zorder=3)
                        else:
                            ax.annotate('', xy=(arrow_x - arrow_width/2, y_pos), 
                                      xytext=(arrow_x + arrow_width/2, y_pos),
                                      arrowprops=dict(arrowstyle='->', color=color, 
                                                    lw=1.5, alpha=0.7),
                                      zorder=3)
            else:
                # No exons available, draw simple rectangle with arrow
                rect = mpatches.Rectangle((gene_start, y_pos - exon_height/2), 
                                         gene_end - gene_start, exon_height,
                                         linewidth=0.5, edgecolor='black', 
                                         facecolor=color, alpha=0.6, zorder=2)
                ax.add_patch(rect)
                
                # Single arrow in the middle
                arrow_x = (gene_start + gene_end) / 2
                if strand == '+':
                    ax.annotate('', xy=(arrow_x + arrow_width/2, y_pos), 
                              xytext=(arrow_x - arrow_width/2, y_pos),
                              arrowprops=dict(arrowstyle='->', color='white', 
                                            lw=1.5, alpha=0.9),
                              zorder=3)
                else:
                    ax.annotate('', xy=(arrow_x - arrow_width/2, y_pos), 
                              xytext=(arrow_x + arrow_width/2, y_pos),
                              arrowprops=dict(arrowstyle='->', color='white', 
                                            lw=1.5, alpha=0.9),
                              zorder=3)
            
            # Add gene name if enabled
            if viz_cfg.gene_track.show_gene_names:
                display_name = gene_name[:viz_cfg.gene_track.max_gene_name_length]
                gene_center = (gene_start + gene_end) / 2
                # Position text above gene
                ax.text(gene_center, y_pos + exon_height, display_name, 
                       fontsize=viz_cfg.gene_track.font_size,
                       ha='center', va='bottom', weight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                                alpha=0.7, edgecolor='none'))
        
        max_y = max([pos[2] for pos in y_positions.values()]) if y_positions else 0
        ax.set_ylim(-0.5, max_y + 2)
        ax.set_ylabel('Genes', fontsize=10)
        ax.set_yticks([])
        style_track_axis(ax, show_grid=False)
        track_idx += 1
    
    # Plot enhancer track
    if 'enhancers' in tracks_to_show:
        ax = axes[track_idx]
        ax.set_xlim(start, end)  # Explicit xlim
        enh_height = 0.4
        y_positions = {}  # Track y position for each enhancer to avoid overlaps
        
        # Sort enhancers by start position for better layout
        enhancers_sorted = sorted(enhancers, key=lambda x: x['start'])
        
        for enh in enhancers_sorted:
            enh_start = max(enh['start'], start)
            enh_end = min(enh['end'], end)
            enh_gene = enh['gene']
            
            # Find a y position that doesn't overlap (with small margin for spacing)
            margin = 100  # bp margin to prevent visual overlap
            y_pos = 0
            max_iterations = 100
            iteration = 0
            
            while iteration < max_iterations:
                overlaps = False
                for other_id, (placed_start, placed_end, placed_y) in y_positions.items():
                    if placed_y == y_pos:
                        # Check if regions overlap (with margin)
                        if not (enh_end + margin < placed_start or enh_start > placed_end + margin):
                            overlaps = True
                            break
                if not overlaps:
                    break
                y_pos += 1
                iteration += 1
            
            enh_id = f"{enh_start}_{enh_end}_{enh_gene}"
            y_positions[enh_id] = (enh_start, enh_end, y_pos)
            
            # Draw enhancer rectangle
            rect = mpatches.Rectangle((enh_start, y_pos - enh_height/2), 
                                     enh_end - enh_start, enh_height,
                                     linewidth=0.5, edgecolor='black', 
                                     facecolor='orange', alpha=0.7, zorder=2)
            ax.add_patch(rect)
            
            # Add gene name label
            enh_center = (enh_start + enh_end) / 2
            ax.text(enh_center, y_pos, enh_gene, 
                   fontsize=6, ha='center', va='center', 
                   weight='bold', color='black')
        
        max_y = max([pos[2] for pos in y_positions.values()]) if y_positions else 0
        ax.set_ylim(-0.5, max_y + 1.5)
        ax.set_ylabel('Enhancers', fontsize=10)
        ax.set_yticks([])
        style_track_axis(ax, show_grid=False)
        track_idx += 1
    
    # Plot PhyloP conservation
    if 'phylop' in tracks_to_show:
        ax = axes[track_idx]
        # PhyloP should span full input region (like attributions)
        ax.fill_between(input_bin_centers, 0, phylop_scores, color='green', alpha=0.5, linewidth=0)
        ax.plot(input_bin_centers, phylop_scores, color='darkgreen', linewidth=0.5, alpha=0.8)
        ax.set_ylabel('PhyloP\nConservation', fontsize=10)
        ax.set_xlim(start, end)  # Explicit xlim
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        style_track_axis(ax)
        track_idx += 1
    
    # Set x-axis label on bottom track
    axes[-1].set_xlabel(f'{chrom} Position (bp)', fontsize=11)
    axes[-1].set_xlim(start, end)
    
    # Add main title
    region_str = f"{chrom}:{start:,}-{end:,}"
    central_str = f"Model output region: {pred_start:,}-{pred_end:,}"
    
    if cell_type:
        title = f'Genomic Region Analysis: {region_str} | Cell Type: {cell_type}\n{central_str}'
    else:
        title = f'Genomic Region Analysis: {region_str}\n{central_str}'
    
    fig.suptitle(title, fontsize=14, y=0.995, weight='bold')
    
    plt.tight_layout()
    
    # Add continuous vertical lines across all panels to indicate model prediction region
    # These are drawn after tight_layout to span the full figure height
    
    # Convert genomic positions to figure coordinates
    # Use the bottom axis to convert x position, then span full figure height
    x_pred_start_data = pred_start
    x_pred_end_data = pred_end
    
    # Get the axis coordinate for x positions (use first axis as reference)
    ax_bottom = axes[-1]
    
    # Transform from data coordinates to figure coordinates
    # For x: use data coordinates from axes[0]
    # For y: span from 0 to 1 in figure coordinates
    trans_x_data_to_fig = axes[0].transData.transform
    trans_fig = fig.transFigure.inverted().transform
    
    # Get x position in figure coordinates
    x_start_fig = trans_fig(trans_x_data_to_fig([[x_pred_start_data, 0]]))[0][0]
    x_end_fig = trans_fig(trans_x_data_to_fig([[x_pred_end_data, 0]]))[0][0]
    
    # Draw lines spanning full figure height
    line1 = Line2D([x_start_fig, x_start_fig], [0.05, 0.92], 
                   transform=fig.transFigure,
                   color='black', linestyle='--', linewidth=1.5, alpha=0.6, zorder=10)
    line2 = Line2D([x_end_fig, x_end_fig], [0.05, 0.92], 
                   transform=fig.transFigure,
                   color='black', linestyle='--', linewidth=1.5, alpha=0.6, zorder=10)
    
    fig.add_artist(line1)
    fig.add_artist(line2)
    
    # Save figure
    output_path = output_dir / viz_cfg.output_file
    plt.savefig(output_path, dpi=viz_cfg.dpi, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved genomic region plot to {output_path}")
