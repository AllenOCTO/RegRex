"""
Training utilities for batch processing and logging.
"""

import torch
import wandb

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
) -> torch.Tensor:
    """Process a single-species batch (Mode 1)."""
    seq = batch["seq"].to(device, non_blocking=True)
    target = batch["target"].to(device, non_blocking=True)
    mask = batch["mask"].to(device, non_blocking=True)

    output = model(seq)

    # Center crop if needed
    if output.size(1) < target.size(1):
        target, mask = center_crop_target(target, mask, output.size(1))

    return loss_fn(output, target, mask)


def process_multi_batch(
    batch_dict: dict[str, dict[str, torch.Tensor]],
    model: torch.nn.Module,
    loss_fn,
    device: torch.device,
    species_list: list[str],
) -> dict[str, torch.Tensor]:
    """Process a multi-species batch (Mode 2)."""
    losses = {}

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

    return losses


def process_multi_batch_all_heads(
    batch_dict: dict[str, dict[str, torch.Tensor]],
    model: torch.nn.Module,
    loss_fn,  # This should be MultiHeadConservationLoss
    device: torch.device,
    species_list: list[str],
) -> dict[str, torch.Tensor]:
    """Process a multi-species batch using ALL heads (Mode 3)."""
    losses = {}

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

    return losses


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
    wandb_run: wandb.WandbRun | None = None,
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

    if isinstance(avg_losses, dict):
        loss_str = " | ".join([f"{k}: {v:.4f}" for k, v in avg_losses.items()])
    else:
        loss_str = f"Loss: {avg_losses:.4f}"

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
        else:
            log_dict["train/batch/loss"] = avg_losses

        wandb_run.log(log_dict)


def log_epoch(
    epoch: int,
    metrics: MetricsAccumulator,
    epoch_time: float,
    phase: str = "train",
    wandb_run: wandb.WandbRun | None = None,
    rank: int = 0,
):
    """Log epoch-level metrics."""
    if rank != 0:
        return

    avg_losses = metrics.get_average()
    throughput = metrics.get_throughput()

    logger.info(f"Epoch {epoch} {phase.capitalize()} Summary:")

    if isinstance(avg_losses, dict):
        for key, loss in avg_losses.items():
            logger.info(f"  {key} Avg Loss: {loss:.4f}")
        total_loss = sum(avg_losses.values()) / len(avg_losses)
        logger.info(f"  Total Avg Loss: {total_loss:.4f}")
    else:
        logger.info(f"  Avg Loss: {avg_losses:.4f}")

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
        else:
            log_dict[f"{prefix}/loss"] = avg_losses

        wandb_run.log(log_dict)  # WandB should use "epoch" from the dict
