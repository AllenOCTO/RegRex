"""
Training utilities for batch processing and logging.
"""

import numpy as np
import torch

from enhancerdesigner.training.metrics import MetricsAccumulator
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def center_crop_target(target: torch.Tensor, mask: torch.Tensor, output_length: int):
    """Center crop target and mask to match output length."""
    target_center = target.size(1) // 2
    half_output_len = output_length // 2
    start = target_center - half_output_len
    end = target_center + half_output_len
    return target[:, start:end, :], mask[:, start:end, :]


def process_single_batch(
    batch: dict[str, torch.Tensor],
    model: torch.nn.Module,
    loss_fn,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Process a single-species batch (Mode 1)."""
    seq = batch["seq"].to(device, non_blocking=True)
    target = batch["target"].to(device, non_blocking=True)
    mask = batch["mask"].to(device, non_blocking=True)

    output = model(seq)

    # Center crop if needed
    if output.size(1) < target.size(1):
        target, mask = center_crop_target(target, mask, output.size(1))

    loss = loss_fn(output, target, mask)
    return loss, output, target, mask


def process_multi_batch(
    batch_dict: dict[str, dict[str, torch.Tensor]],
    model: torch.nn.Module,
    loss_fn,
    device: torch.device,
    species_list: list[str],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Process a multi-species batch (Mode 2)."""
    losses = {}
    outputs = {}
    targets = {}
    masks = {}

    for specie in species_list:
        if specie not in batch_dict:
            continue

        batch = batch_dict[specie]
        seq = batch["seq"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)

        output = model(seq)[specie]

        # Center crop if needed
        if output.size(1) < target.size(1):
            target, mask = center_crop_target(target, mask, output.size(1))

        losses[specie] = loss_fn(output, target, mask)
        outputs[specie] = output
        targets[specie] = target
        masks[specie] = mask

    return losses, outputs, targets, masks


def process_multi_batch_all_heads(
    batch_dict: dict[str, dict[str, torch.Tensor]],
    model: torch.nn.Module,
    loss_fn,  # This should be MultiHeadConservationLoss
    device: torch.device,
    species_list: list[str],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Process a multi-species batch using ALL heads (Mode 3)."""
    losses = {}
    outputs = {}  # Will store primary output for each input species
    targets = {}
    masks = {}

    for input_specie in species_list:
        if input_specie not in batch_dict:
            continue

        batch = batch_dict[input_specie]
        seq = batch["seq"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        mask = batch.get("mask", torch.ones_like(target)).to(device, non_blocking=True)

        # Get outputs from ALL heads
        all_outputs = model(seq)  # Dict[species, tensor]

        # Crop all outputs if needed
        for specie in all_outputs:
            if all_outputs[specie].size(1) < target.size(1):
                target_cropped, mask_cropped = center_crop_target(target, mask, all_outputs[specie].size(1))
                break
        else:
            target_cropped, mask_cropped = target, mask

        # Gather similarity scores if available
        similarity_scores = {}
        for output_specie in species_list:
            if output_specie == input_specie:
                continue
            sim_key = f"similarity_{output_specie}"
            if sim_key in batch:
                similarity_scores[output_specie] = batch[sim_key].to(device, non_blocking=True)

        # Let the loss function handle conservation weighting
        losses[input_specie] = loss_fn(
            predictions=all_outputs,
            target=target_cropped,
            mask=mask_cropped,
            input_species=input_specie,
            similarity_scores=similarity_scores if similarity_scores else None,
        )

        # Store primary species output for correlation calculation
        outputs[input_specie] = all_outputs[input_specie]
        targets[input_specie] = target_cropped
        masks[input_specie] = mask_cropped

    return losses, outputs, targets, masks


def process_multi_batch_cross_species(
    # batch_dict: dict[str, dict[str, torch.Tensor]],
    # model: torch.nn.Module,
    # loss_fn,
    # device: torch.device,
    # species_list: list[str],
) -> dict[str, torch.Tensor]:
    """
    Process a multi-species batch with orthologous targets (Mode 4).

    TODO: Implement when data loader provides orthologous targets.

    Each input should have:
    - seq: input sequence
    - targets: dict of targets for all species {species: target tensor}
    - masks: dict of masks for all species {species: mask tensor}
    - similarity_scores: dict of similarity scores to other species {species: score tensor}

    Args:
        batch_dict: Dict mapping species -> batch dict (with orthologous targets)
        model: Model (returns dict of all head outputs)
        loss_fn: CrossSpeciesConservationLoss
        device: Device
        species_list: List of species

    Returns:
        Dict mapping input_species -> loss
    """
    raise NotImplementedError(
        "Mode 4 requires data loader modifications to provide orthologous targets. See zarr_dataset.py for TODOs."
    )

    # Future implementation sketch:
    # losses = {}
    # for input_specie in species_list:
    #     batch = batch_dict[input_specie]
    #     seq = batch["seq"].to(device)
    #
    #     # Get all head outputs
    #     all_outputs = model(seq)
    #
    #     # Get orthologous targets for ALL species
    #     targets = {}
    #     masks = {}
    #     for target_specie in species_list:
    #         targets[target_specie] = batch[f"target_{target_specie}"].to(device)
    #         masks[target_specie] = batch[f"mask_{target_specie}"].to(device)
    #
    #     # Get similarity scores
    #     similarity_scores = {}
    #     for other_specie in species_list:
    #         if other_specie != input_specie:
    #             similarity_scores[other_specie] = batch[f"similarity_{other_specie}"].to(device)
    #
    #     # Loss function handles conservation weighting
    #     losses[input_specie] = loss_fn(
    #         predictions=all_outputs,
    #         targets=targets,
    #         masks=masks,
    #         similarity_scores=similarity_scores,
    #     )
    #
    # return losses


def log_batch(
    batch_idx: int,
    total_batches: int,
    epoch: int,
    metrics: MetricsAccumulator,
    batch_time: float,
    current_batch_size: int,
    wandb_run=None,
    rank: int = 0,
    global_step: int | None = None,
    current_lr: float | None = None,
):
    """Log batch-level metrics."""
    if rank != 0:
        return

    # Calculate throughput for current batch only
    throughput = current_batch_size / batch_time if batch_time > 0 else 0
    avg_losses = metrics.get_average()
    avg_correlations = metrics.get_correlation()

    if isinstance(avg_losses, dict):
        loss_str = " | ".join([f"{k}: {v:.4f}" for k, v in avg_losses.items()])
        # Add correlation info
        if isinstance(avg_correlations, dict):
            corr_str = " | ".join([f"{k}_corr: {v:.3f}" for k, v in avg_correlations.items() if v > 0])
            if corr_str:
                loss_str += " | " + corr_str
    else:
        loss_str = f"Loss: {avg_losses:.4f}"
        if isinstance(avg_correlations, (int, float)) and avg_correlations > 0:
            loss_str += f" | Corr: {avg_correlations:.3f}"

    logger.info(f"Epoch {epoch} [{batch_idx}/{total_batches}] {loss_str} | Throughput: {throughput:.2f} seqs/sec")

    if wandb_run:
        # Calculate global step if not provided
        step = global_step if global_step is not None else (epoch - 1) * total_batches + batch_idx

        log_dict = {
            "train/step": step,
            "train/batch/throughput": throughput,
            "train/batch/time": batch_time,
            "epoch": epoch,
        }
        if current_lr is not None:
            log_dict["train/batch/learning_rate"] = current_lr

        if isinstance(avg_losses, dict):
            for key, value in avg_losses.items():
                metric_name = f"train/batch/loss_{key}"
                log_dict[metric_name] = value
            # Aggregate loss for overall trend
            log_dict["train/batch/loss_total"] = sum(avg_losses.values()) / len(avg_losses)

            # Add correlations
            for key, value in avg_correlations.items():
                if value > 0:  # Only log if we have valid correlations
                    log_dict[f"train/batch/corr_{key}"] = value
        else:
            log_dict["train/batch/loss"] = avg_losses
            if isinstance(avg_correlations, (int, float)) and avg_correlations > 0:
                log_dict["train/batch/correlation"] = avg_correlations

        wandb_run.log(log_dict)


def log_epoch(
    epoch: int,
    metrics: MetricsAccumulator,
    epoch_time: float,
    phase: str = "train",
    wandb_run=None,
    rank: int = 0,
):
    """Log epoch-level metrics."""
    if rank != 0:
        return

    avg_losses = metrics.get_average()
    avg_correlations = metrics.get_correlation()
    throughput = metrics.get_throughput()
    distribution_stats = metrics.get_distribution_stats()

    logger.info(f"Epoch {epoch} {phase.capitalize()} Summary:")

    if isinstance(avg_losses, dict):
        for key, loss in avg_losses.items():
            if key == "total":
                continue
            corr = avg_correlations.get(key, 0.0) if isinstance(avg_correlations, dict) else 0.0
            logger.info(f"  {key} Avg Loss: {loss:.4f} | Corr: {corr:.3f}")

            # Log distribution statistics
            if key in distribution_stats:
                stats = distribution_stats[key]
                logger.info(
                    f"    Pred: mean={stats['pred']['mean']:.3f}, std={stats['pred']['std']:.3f}, "
                    f"range=[{stats['pred']['min']:.3f}, {stats['pred']['max']:.3f}]"
                )
                logger.info(
                    f"    Target: mean={stats['target']['mean']:.3f}, std={stats['target']['std']:.3f}, "
                    f"range=[{stats['target']['min']:.3f}, {stats['target']['max']:.3f}]"
                )

        total_loss = sum(avg_losses.values()) / len(avg_losses)
        total_corr = (
            np.mean(list(avg_correlations.values())) if isinstance(avg_correlations, dict) else avg_correlations
        )
        logger.info(f"  Total Avg Loss: {total_loss:.4f} | Total Avg Corr: {total_corr:.3f}")
    else:
        corr = avg_correlations if isinstance(avg_correlations, (int, float)) else 0.0
        logger.info(f"  Avg Loss: {avg_losses:.4f} | Corr: {corr:.3f}")

        # Log distribution statistics for single species
        if distribution_stats:
            key = list(distribution_stats.keys())[0]
            stats = distribution_stats[key]
            logger.info(
                f"    Pred: mean={stats['pred']['mean']:.3f}, std={stats['pred']['std']:.3f}, "
                f"range=[{stats['pred']['min']:.3f}, {stats['pred']['max']:.3f}]"
            )
            logger.info(
                f"    Target: mean={stats['target']['mean']:.3f}, std={stats['target']['std']:.3f}, "
                f"range=[{stats['target']['min']:.3f}, {stats['target']['max']:.3f}]"
            )

    logger.info(f"  Epoch Time: {epoch_time:.2f}s")
    logger.info(f"  Throughput: {throughput:.2f} seqs/sec")

    if wandb_run:
        prefix = "train/epoch" if phase == "train" else "val"
        log_dict = {
            "epoch": epoch,  # This sets the x-axis value
            f"{prefix}/time": epoch_time,
            f"{prefix}/throughput": throughput,
        }

        if isinstance(avg_losses, dict):
            for key, loss in avg_losses.items():
                log_dict[f"{prefix}/loss_{key}"] = loss
            log_dict[f"{prefix}/loss_total"] = total_loss

            # Log correlations
            for key, corr in avg_correlations.items():
                log_dict[f"{prefix}/corr_{key}"] = corr

            # Log distribution stats
            for key, stats in distribution_stats.items():
                log_dict[f"{prefix}/pred_mean_{key}"] = stats["pred"]["mean"]
                log_dict[f"{prefix}/pred_std_{key}"] = stats["pred"]["std"]
                log_dict[f"{prefix}/target_mean_{key}"] = stats["target"]["mean"]
                log_dict[f"{prefix}/target_std_{key}"] = stats["target"]["std"]
        else:
            log_dict[f"{prefix}/loss"] = avg_losses
            if isinstance(avg_correlations, (int, float)):
                log_dict[f"{prefix}/correlation"] = avg_correlations

            # Log distribution stats for single species
            if distribution_stats:
                key = list(distribution_stats.keys())[0]
                stats = distribution_stats[key]
                log_dict[f"{prefix}/pred_mean"] = stats["pred"]["mean"]
                log_dict[f"{prefix}/pred_std"] = stats["pred"]["std"]
                log_dict[f"{prefix}/target_mean"] = stats["target"]["mean"]
                log_dict[f"{prefix}/target_std"] = stats["target"]["std"]

        wandb_run.log(log_dict)  # WandB should use "epoch" from the dict
