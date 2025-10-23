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
    seq = batch["seq"].to(device, non_blocking=True)  # B (batch), L (seq len), C (n cell types)
    target = batch["target"].to(device, non_blocking=True)  # B, L, C
    mask = batch["mask"].to(device, non_blocking=True)  # B, L, C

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

    # Get overall metrics (aggregated across celltypes)
    overall_metrics = metrics.get_metrics(aggregation="overall")

    # Format log string
    if isinstance(overall_metrics, dict) and len(overall_metrics) > 1:
        # Multi-species
        loss_str = " | ".join(
            [f"{k}: loss={v['loss']:.4f}, corr={v['correlation']:.3f}" for k, v in overall_metrics.items()]
        )
    elif isinstance(overall_metrics, dict) and len(overall_metrics) == 1:
        # Single species
        k = list(overall_metrics.keys())[0]
        v = overall_metrics[k]
        loss_str = f"Loss: {v['loss']:.4f} | Corr: {v['correlation']:.3f}"
    else:
        loss_str = "No metrics"

    logger.info(f"Epoch {epoch} [{batch_idx}/{total_batches}] {loss_str} | Throughput: {throughput:.2f} seqs/sec")

    if wandb_run:
        step = global_step if global_step is not None else (epoch - 1) * total_batches + batch_idx

        log_dict = {
            "train/step": step,
            "train/batch/throughput": throughput,
            "train/batch/time": batch_time,
        }

        if current_lr is not None:
            log_dict["train/batch/learning_rate"] = current_lr

        # Log overall metrics
        if isinstance(overall_metrics, dict):
            for key, value in overall_metrics.items():
                log_dict[f"train/batch/loss/{key}"] = value["loss"]
                log_dict[f"train/batch/corr/{key}"] = value["correlation"]

            # Aggregate across species if multi-species
            if len(overall_metrics) > 1:
                avg_loss = np.mean([v["loss"] for v in overall_metrics.values()])
                avg_corr = np.mean([v["correlation"] for v in overall_metrics.values()])
                log_dict["train/batch/loss/total"] = avg_loss
                log_dict["train/batch/corr/total"] = avg_corr

        wandb_run.log(log_dict)


def log_epoch(
    epoch: int,
    metrics: MetricsAccumulator,
    epoch_time: float,
    phase: str = "train",
    wandb_run=None,
    rank: int = 0,
    celltype_names: list[str] | dict[str, list[str]] = None,
    log_per_celltype: bool = False,
):
    """Log epoch-level metrics."""
    if rank != 0:
        return

    # Get overall metrics
    overall_metrics = metrics.get_metrics(aggregation="overall")
    distribution_stats = metrics.get_distribution_stats()
    throughput = metrics.get_throughput()

    logger.info(f"Epoch {epoch} {phase.capitalize()} Summary:")

    # Log overall metrics
    if isinstance(overall_metrics, dict):
        for key, value in overall_metrics.items():
            logger.info(f"  {key}: Loss={value['loss']:.4f}, Corr={value['correlation']:.3f}")

            # Log distribution stats
            if key in distribution_stats:
                stats = distribution_stats[key]
                logger.info(f"    Pred range: [{stats['pred']['min']:.3f}, {stats['pred']['max']:.3f}]")
                logger.info(f"    Target range: [{stats['target']['min']:.3f}, {stats['target']['max']:.3f}]")

        # Total average across species
        if len(overall_metrics) > 1:
            avg_loss = np.mean([v["loss"] for v in overall_metrics.values()])
            avg_corr = np.mean([v["correlation"] for v in overall_metrics.values()])
            logger.info(f"  Total Average: Loss={avg_loss:.4f}, Corr={avg_corr:.3f}")

    logger.info(f"  Epoch Time: {epoch_time:.2f}s")
    logger.info(f"  Throughput: {throughput:.2f} seqs/sec")

    # Optionally log per-celltype metrics
    if log_per_celltype and celltype_names:
        logger.info("  Per-Cell-Type Metrics:")
        celltype_metrics = metrics.get_metrics(aggregation="celltype")
        for key, value in celltype_metrics.items():
            logger.info(f"    {key}:")
            # Get celltype names for this key/species
            if isinstance(celltype_names, dict):
                current_celltype_names = celltype_names.get(key, [])
            else:
                # For single species, celltype_names is a list and key should match the single species
                current_celltype_names = celltype_names if celltype_names else []

            n_random = 5  # show 5 random celltypes if too many
            if len(current_celltype_names) > n_random:
                import random

                selected_indices = sorted(random.sample(range(len(current_celltype_names)), n_random))
                for i in selected_indices:
                    name = current_celltype_names[i]

                    logger.info(f"      {name}: Corr={value['correlation'][i]:.3f}")
                logger.info(f"      ... ({len(current_celltype_names) - n_random} more celltypes)")
            else:
                for i, name in enumerate(current_celltype_names):
                    logger.info(f"      {name}: Corr={value['correlation'][i]:.3f}")

    if wandb_run:
        prefix = "train/epoch" if phase == "train" else "val/epoch"
        log_dict = {
            "epoch": epoch,
            f"{prefix}/time": epoch_time,
            f"{prefix}/throughput": throughput,
        }

        # Log overall metrics
        if isinstance(overall_metrics, dict):
            for key, value in overall_metrics.items():
                log_dict[f"{prefix}/loss/{key}/total"] = value["loss"]
                log_dict[f"{prefix}/corr/{key}/total"] = value["correlation"]

            if len(overall_metrics) > 1:
                avg_loss = np.mean([v["loss"] for v in overall_metrics.values()])
                avg_corr = np.mean([v["correlation"] for v in overall_metrics.values()])
                log_dict[f"{prefix}/loss/total"] = avg_loss
                log_dict[f"{prefix}/corr/total"] = avg_corr

        # Optionally log per-celltype metrics to wandb
        if log_per_celltype and celltype_names:
            celltype_metrics = metrics.get_metrics(aggregation="celltype")
            for key, value in celltype_metrics.items():
                # Get celltype names for this key/species
                if isinstance(celltype_names, dict):
                    current_celltype_names = celltype_names.get(key, [])
                else:
                    # For single species, celltype_names is a list and key should match the single species
                    current_celltype_names = celltype_names if celltype_names else []

                for i, name in enumerate(current_celltype_names):
                    log_dict[f"{prefix}/corr/{key}/{name}"] = value["correlation"][i]

        wandb_run.log(log_dict)
