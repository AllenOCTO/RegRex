import argparse
from pathlib import Path

import numpy as np
import pyBigWig
import torch
from omegaconf import OmegaConf
from pyfaidx import Fasta

from enhancerdesigner.data.zarr_build import bigwig_bins_intervals
from enhancerdesigner.models.lightning_enformer_finetune import EnformerFinetuningModule
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import seq_to_one_hot_torch
from enhancerdesigner.utils.visualize_tracks import create_track_plot

logger = setup_logger(__name__)


def get_targets(
    bigwig_directory: str, cell_types: list[str], chrom: str, start: int, end: int, bin_size: int
) -> np.ndarray:
    """Extract target values from BigWig files for a given genomic region.

    Uses binning approach from zarr creation (bigwig_bins_intervals).

    Args:
        bigwig_directory: Directory containing BigWig files
        cell_types: List of cell type names (e.g., ['B_cell', 'CD8_T_cell'])
        chrom: Chromosome name
        start: Start position (0-based)
        end: End position (0-based, exclusive)
        bin_size: Size of each bin in base pairs

    Returns:
        np.ndarray: Array of shape (n_bins, n_celltypes) with binned target values
    """
    bigwig_dir = Path(bigwig_directory)
    length = end - start
    n_bins = length // bin_size

    if length % bin_size != 0:
        raise ValueError(f"Region length {length} is not divisible by bin_size {bin_size}")

    # Initialize output array
    targets = np.zeros((n_bins, len(cell_types)), dtype=np.float32)

    # Process each cell type
    for i, cell_type in enumerate(cell_types):
        # Convert cell_type name to BigWig filename
        # Expected format: B_cell -> B__cell__All_Coverage.bw
        bw_filename = cell_type.replace("_", "__") + "__All_Coverage.bw"
        bw_path = bigwig_dir / bw_filename

        if not bw_path.exists():
            logger.warning("BigWig file not found: %s", bw_path)
            continue

        # Open BigWig and extract binned values
        bw = pyBigWig.open(str(bw_path))
        try:
            binned_values = bigwig_bins_intervals(
                bw=bw, chrom=chrom, start=start, end=end, T=n_bins, agg_name="mean", require_chrom=False
            )
            targets[:, i] = binned_values
        finally:
            bw.close()

    return targets


def get_sequence(fasta_file: str, chrom: str, start_coordinate: int, seq_length: int = 196608) -> str:
    """Extract a sequence from a FASTA file given a coordinate."""
    fasta = Fasta(fasta_file)
    end_coordinate = start_coordinate + seq_length
    return str(fasta[chrom][start_coordinate:end_coordinate])


if __name__ == "__main__":
    """
    Visualize model predictions vs. targets from BigWig files.

    IMPORTANT: Model output dimensions
    ====================================
    The model uses Enformer architecture which crops edges due to boundary effects:

    - Input length:  196,608 bp (full sequence)
    - Output bins:   896 bins (NOT 1536!)
    - Bin size:      128 bp per bin
    - Output length: 896 × 128 = 114,688 bp (central region only)
    - Edge cropping: (196,608 - 114,688) / 2 = 40,960 bp removed from each side

    This means we must extract BigWig targets from the CENTRAL region only,
    not the full input region. The coordinates are adjusted accordingly.
    """
    parser = argparse.ArgumentParser(description="Visualize model predictions vs BigWig targets")
    parser.add_argument("--checkpoint", required=True, help="Path to Lightning .ckpt checkpoint file")
    parser.add_argument("--fasta", required=True, help="Path to reference genome FASTA file (e.g. hg38.fa)")
    parser.add_argument("--bigwig-dir", required=True, help="Directory containing BigWig files")
    args = parser.parse_args()

    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = args.checkpoint
    fasta_file = args.fasta
    bigwig_directory = args.bigwig_dir

    logger.info("Loading model from checkpoint: %s", checkpoint_path)
    logger.info("Device: %s", device)

    # Load checkpoint manually to fix hyperparameter conflicts
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Get hyperparameters and convert to regular dict to allow modifications
    hparams = checkpoint.get("hyper_parameters", {})
    if isinstance(hparams, dict):
        hparams = OmegaConf.to_container(OmegaConf.create(hparams), resolve=True)

    # Remove conflicting keys from model_config to avoid duplicate arguments
    # The __init__ method passes these explicitly, so they shouldn't be in model_config
    if "model_config" in hparams and isinstance(hparams["model_config"], dict):
        model_config = hparams["model_config"]
        for key in ["target_names", "species_list", "species"]:
            if key in model_config:
                del model_config[key]

    # Create model with fixed hyperparameters
    # model = BaseLightningModule(**hparams)
    # fine tuned model
    model = EnformerFinetuningModule(**hparams)

    # Load state dict
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    model.to(device)

    # Get model configuration
    model_bin_size = int(hparams.get("model_config", {}).get("bin_size", 128))
    model_output_bins = int(hparams.get("model_config", {}).get("output_bins", 896))
    seq_length = int(hparams.get("model_config", {}).get("input_length", 196608))

    # Calculate the output length in bp (central region that model predicts)
    output_length_bp = model_output_bins * model_bin_size

    logger.info("Model bin size: %d", model_bin_size)
    logger.info("Model output bins: %d", model_output_bins)
    logger.info("Input length: %d bp", seq_length)
    logger.info("Output length: %d bp (central region)", output_length_bp)
    logger.info("Cropped edges: %d bp on each side", (seq_length - output_length_bp) // 2)

    # Get target names from model
    model_target_names = None
    if hasattr(model.model, "target_names"):
        model_target_names = model.model.target_names
    elif hasattr(model, "target_names"):
        model_target_names = model.target_names
    elif "target_names" in hparams:
        model_target_names = hparams["target_names"]

    if model_target_names:
        logger.info("Model has %d target tracks", len(model_target_names))

    # Define genomic regions to visualize
    regions = [
        {
            "name": "Variable",
            "chrom": "chr2",
            "start": 90_175_568,
            "end": 90_287_237,
        },
        {
            "name": "FOXO1",
            "chrom": "chr13",
            "start": 40_507_351,
            "end": 40_718_273,
        },
        {
            "name": "CD8A",
            "chrom": "chr2",
            "start": 86_792_711,
            "end": 86_904_380,
        },
        {"name": "MS4A1", "chrom": "chr11", "start": 60_401_270, "end": 60_525_840},
        {"name": "CD2", "chrom": "chr1", "start": 116_529_590, "end": 116_988_741},
    ]

    # Create output directory
    output_dir = Path("prediction_visualizations")
    output_dir.mkdir(exist_ok=True)
    logger.info("Output directory: %s", output_dir.absolute())

    # Process each region
    for region in regions:
        name = region["name"]
        chrom = region["chrom"]
        center = (region["start"] + region["end"]) // 2
        start_coordinate = center - seq_length // 2

        logger.info("Processing region: %s", name)

        sequence = get_sequence(fasta_file, chrom, start_coordinate, seq_length)

        # One-hot encode the sequence
        # EnformerLightningModule expects (batch, length, 4) format
        X = seq_to_one_hot_torch(sequence, channels_first=False)  # Shape: (length, 4)
        X = X.unsqueeze(0)  # Add batch dimension: (1, length, 4)
        X = X.to(device)

        logger.info("Input shape: %s", X.shape)
        assert X.shape == (1, seq_length, 4), f"Expected input shape (1, {seq_length}, 4), got {X.shape}"

        # Get model predictions
        with torch.no_grad():
            output = model(X).cpu().numpy()[0]  # Shape: (n_bins, n_celltypes)

        logger.info("Output shape: %s", output.shape)

        # Verify output shape matches expected bins
        actual_bins = output.shape[0]
        assert actual_bins == model_output_bins, (
            f"Model output has {actual_bins} bins, expected {model_output_bins} from config"
        )

        # ============================================================================
        # CRITICAL: Extract targets from CENTRAL region only (matching model output)
        # ============================================================================
        # The model crops edges, so we must extract BigWig data from the same
        # central region that the model predicts. Using the full input region
        # would cause a shape mismatch (1536 bins vs 896 bins).

        # Calculate the central region coordinates for target extraction
        edge_crop_bp = (seq_length - output_length_bp) // 2
        target_start = start_coordinate + edge_crop_bp
        target_end = target_start + output_length_bp

        logger.info(
            "Extracting targets from central region — full input: %s:%d-%d (%d bp), "
            "central: %s:%d-%d (%d bp), edge crop: %d bp, output bins: %d × %d bp/bin",
            chrom,
            start_coordinate,
            start_coordinate + seq_length,
            seq_length,
            chrom,
            target_start,
            target_end,
            output_length_bp,
            edge_crop_bp,
            model_output_bins,
            model_bin_size,
        )

        # get targets for the same region (central region only, matching model output)
        cell_types_to_viz = ["B_cell", "CD8_T_cell"]  # , "Myeloid_cell", "NK_cell"]

        target = get_targets(
            bigwig_directory=bigwig_directory,
            cell_types=cell_types_to_viz,
            chrom=chrom,
            start=target_start,  # Use central region coordinates
            end=target_end,
            bin_size=model_bin_size,
        )

        logger.info("Target shape: %s", target.shape)

        # ============================================================================
        # VERIFY: Ensure model output and BigWig targets have matching dimensions
        # ============================================================================
        assert target.shape[0] == output.shape[0], (
            f"Shape mismatch! Target bins ({target.shape[0]}) != output bins ({output.shape[0]}). "
            f"Expected {model_output_bins} bins for central {output_length_bp} bp region. "
            f"This indicates the BigWig extraction region doesn't match the model's output region."
        )

        logger.info("Shapes match: %d bins extracted from BigWig files", target.shape[0])

        # Filter output to match the cell types we're visualizing
        if model_target_names and len(model_target_names) == output.shape[1]:
            # Find indices of cell types to visualize in the model's target names
            cell_type_indices = []
            for ct in cell_types_to_viz:
                if ct in model_target_names:
                    cell_type_indices.append(model_target_names.index(ct))
                else:
                    logger.warning("Cell type '%s' not found in model target names", ct)

            if cell_type_indices:
                # Filter output to only include the cell types we have targets for
                output = output[:, cell_type_indices]
                logger.info("Filtered output shape: %s", output.shape)
            else:
                logger.warning("No matching cell types found, using first %d tracks", len(cell_types_to_viz))
                output = output[:, : len(cell_types_to_viz)]
        else:
            # If we can't match by name, just use the first N columns
            logger.info("Using first %d tracks from model output", len(cell_types_to_viz))
            output = output[:, : len(cell_types_to_viz)]

        # Final shape assertions
        assert output.shape == target.shape, (
            f"Final shape mismatch! Output {output.shape} != target {target.shape}. "
            f"After filtering cell types, dimensions should match exactly (bins × cell_types)."
        )

        logger.info("Final shapes match after filtering: %s (predictions) == %s (targets)", output.shape, target.shape)

        celltype_names = cell_types_to_viz

        logger.info("Creating track plot for %d cell types: %s", len(celltype_names), celltype_names)

        # Create title with gene name and coordinates
        title = f"{name} - {chrom}:{target_start:,}-{target_end:,}"

        # Create track plot
        fig = create_track_plot(
            output=output,
            target=target,
            celltype_names=celltype_names,
            sample_idx=0,
            title_prefix=title,
        )

        # Save plot
        output_filename = f"{name.replace(' ', '_').lower()}_predictions.png"
        output_path = output_dir / output_filename
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Saved visualization to: %s", output_path)

    logger.info("All visualizations saved to: %s", output_dir.absolute())
