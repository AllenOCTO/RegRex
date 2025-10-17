"""
Multi-mode Enformer training with DDP support.

Supports:
- Single-specie training
- Multi-specie with multi-head (no conservation weighting)
- Multi-specie with multi-head + conservation weighting

Usage:
    # Single GPU:
    python enhancerdesigner/train.py experiment=single_specie

    # Multi-GPU (4 GPUs):
    torchrun --nproc_per_node=4 enhancerdesigner/train.py experiment=multi_specie

    # With conservation weighting:
    python enhancerdesigner/train.py experiment=multi_specie_conservation
"""

import os
import time
from pathlib import Path

import hydra
import torch
import torch.distributed as dist
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

from enhancerdesigner.data.zarr_dataset import (
    create_multispecie_random_dataloader,
    create_single_specie_dataloader,
)
from enhancerdesigner.losses import (
    aggregate_multispecie_losses,
    create_loss_fn,
)
from enhancerdesigner.models.enformer_wrapper import create_model
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.versioning import log_version_info

# Load environment variables
load_dotenv()

# Wandb
try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

# Setup logger
logger = setup_logger(__name__, level="DEBUG")


def setup_ddp():
    """Initialize DDP. Returns (rank, world_size, local_rank, is_distributed)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])

        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

        return rank, world_size, local_rank, True
    else:
        return 0, 1, 0, False


def cleanup_ddp(is_distributed):
    """Clean up DDP."""
    if is_distributed:
        dist.destroy_process_group()


def train_epoch_single_specie(
    model,
    loader,
    loss_fn,
    optimizer,
    device,
    rank,
    epoch,
    log_interval=10,
    wandb_run=None,
):
    """Train one epoch for single-specie mode."""
    model.train()

    total_loss = 0
    total_samples = 0
    epoch_start = time.time()

    for batch_idx, batch in enumerate(loader):
        batch_start = time.time()

        # Move to device
        seq = batch["seq"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)

        # Forward pass
        optimizer.zero_grad()
        output = model(seq)

        # Compute loss
        loss = loss_fn(output, target, mask)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Accumulate stats
        batch_size = seq.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        # Logging
        if rank == 0 and (batch_idx % log_interval == 0):
            batch_time = time.time() - batch_start
            throughput = batch_size / batch_time

            logger.info(
                f"Epoch {epoch} [{batch_idx}/{len(loader)}] "
                f"Loss: {loss.item():.4f} | "
                f"Throughput: {throughput:.2f} seqs/sec"
            )

            if wandb_run:
                wandb_run.log(
                    {
                        "train/loss_step": loss.item(),
                        "train/throughput": throughput,
                        "epoch": epoch,
                        "batch_idx": batch_idx,
                    }
                )

    epoch_time = time.time() - epoch_start
    avg_loss = total_loss / total_samples

    if rank == 0:
        logger.info(f"Epoch {epoch} Summary:")
        logger.info(f"  Avg Loss: {avg_loss:.4f}")
        logger.info(f"  Epoch Time: {epoch_time:.2f}s")
        logger.info(f"  Throughput: {total_samples / epoch_time:.2f} seqs/sec")

        if wandb_run:
            wandb_run.log(
                {
                    "train/loss_epoch": avg_loss,
                    "train/epoch_time": epoch_time,
                    "epoch": epoch,
                }
            )

    return avg_loss


def train_epoch_multispecie(
    model,
    loader,
    loss_fn,
    optimizer,
    device,
    rank,
    epoch,
    species_list,
    use_conservation_weighting=False,
    log_interval=10,
    wandb_run=None,
):
    """Train one epoch for multi-specie mode."""
    model.train()

    total_losses = dict.fromkeys(species_list, 0.0)
    total_samples = dict.fromkeys(species_list, 0)
    epoch_start = time.time()

    for batch_idx, bundled_batch in enumerate(loader):
        batch_start = time.time()

        optimizer.zero_grad()

        # Process each specie
        specie_losses = {}

        for specie in species_list:
            if specie not in bundled_batch:
                continue

            batch = bundled_batch[specie]

            # Move to device
            seq = batch["seq"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            # Forward pass
            output = model(seq)[specie]  # Get specie-specific head output

            # Compute loss (with or without conservation weighting)
            if use_conservation_weighting and "similarity" in batch:
                similarity = batch["similarity"].to(device, non_blocking=True)
                loss = loss_fn(output, target, mask, similarity)
            else:
                loss = loss_fn(output, target, mask)

            specie_losses[specie] = loss

            # Accumulate stats
            batch_size = seq.size(0)
            total_losses[specie] += loss.item() * batch_size
            total_samples[specie] += batch_size

        # Aggregate losses across species
        total_loss = aggregate_multispecie_losses(specie_losses, strategy="mean")

        # Backward pass
        total_loss.backward()
        optimizer.step()

        # Logging
        if rank == 0 and (batch_idx % log_interval == 0):
            batch_time = time.time() - batch_start
            total_batch_size = sum(total_samples.values())
            throughput = total_batch_size / batch_time if total_batch_size > 0 else 0

            loss_str = " | ".join([f"{s}: {l.item():.4f}" for s, l in specie_losses.items()])
            logger.info(
                f"Epoch {epoch} [{batch_idx}/{len(loader)}] "
                f"{loss_str} | Total: {total_loss.item():.4f} | "
                f"Throughput: {throughput:.2f} seqs/sec"
            )

            if wandb_run:
                log_dict = {
                    "train/loss_total_step": total_loss.item(),
                    "train/throughput": throughput,
                    "epoch": epoch,
                }
                for specie, loss in specie_losses.items():
                    log_dict[f"train/loss_{specie}_step"] = loss.item()
                wandb_run.log(log_dict)

    epoch_time = time.time() - epoch_start

    # Compute average losses per specie
    avg_losses = {}
    for specie in species_list:
        if total_samples[specie] > 0:
            avg_losses[specie] = total_losses[specie] / total_samples[specie]

    avg_total_loss = sum(avg_losses.values()) / len(avg_losses) if avg_losses else 0

    if rank == 0:
        logger.info(f"Epoch {epoch} Summary:")
        for specie, loss in avg_losses.items():
            logger.info(f"  {specie} Avg Loss: {loss:.4f}")
        logger.info(f"  Total Avg Loss: {avg_total_loss:.4f}")
        logger.info(f"  Epoch Time: {epoch_time:.2f}s")

        if wandb_run:
            log_dict = {
                "train/loss_total_epoch": avg_total_loss,
                "train/epoch_time": epoch_time,
                "epoch": epoch,
            }
            for specie, loss in avg_losses.items():
                log_dict[f"train/loss_{specie}_epoch"] = loss
            wandb_run.log(log_dict)

    return avg_total_loss


@torch.no_grad()
def validate_single_specie(model, loader, loss_fn, device, rank, wandb_run=None):
    """Validate for single-specie mode."""
    model.eval()

    total_loss = 0
    total_samples = 0

    for batch in loader:
        seq = batch["seq"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)

        output = model(seq)
        loss = loss_fn(output, target, mask)

        batch_size = seq.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    avg_loss = total_loss / total_samples

    if rank == 0:
        logger.info(f"Validation Loss: {avg_loss:.4f}")

        if wandb_run:
            wandb_run.log({"val/loss": avg_loss})

    return avg_loss


@torch.no_grad()
def validate_multispecie(
    model,
    loader,
    loss_fn,
    device,
    rank,
    species_list,
    use_conservation_weighting=False,
    wandb_run=None,
):
    """Validate for multi-specie mode."""
    model.eval()

    total_losses = dict.fromkeys(species_list, 0.0)
    total_samples = dict.fromkeys(species_list, 0)

    for bundled_batch in loader:
        for specie in species_list:
            if specie not in bundled_batch:
                continue

            batch = bundled_batch[specie]

            seq = batch["seq"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            output = model(seq)[specie]

            if use_conservation_weighting and "similarity" in batch:
                similarity = batch["similarity"].to(device, non_blocking=True)
                loss = loss_fn(output, target, mask, similarity)
            else:
                loss = loss_fn(output, target, mask)

            batch_size = seq.size(0)
            total_losses[specie] += loss.item() * batch_size
            total_samples[specie] += batch_size

    # Compute averages
    avg_losses = {}
    for specie in species_list:
        if total_samples[specie] > 0:
            avg_losses[specie] = total_losses[specie] / total_samples[specie]

    avg_total_loss = sum(avg_losses.values()) / len(avg_losses) if avg_losses else 0

    if rank == 0:
        logger.info("Validation Summary:")
        for specie, loss in avg_losses.items():
            logger.info(f"  {specie}: {loss:.4f}")
        logger.info(f"  Total: {avg_total_loss:.4f}")

        if wandb_run:
            log_dict = {"val/loss_total": avg_total_loss}
            for specie, loss in avg_losses.items():
                log_dict[f"val/loss_{specie}"] = loss
            wandb_run.log(log_dict)

    return avg_total_loss


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    # Setup DDP
    rank, world_size, local_rank, is_distributed = setup_ddp()

    # Determine experiment mode
    experiment_mode = cfg.experiment.mode  # "single_specie" or "multi_specie"
    species_list = cfg.experiment.species if isinstance(cfg.experiment.species, list) else [cfg.experiment.species]
    use_conservation = cfg.experiment.get("use_conservation_weighting", False)

    # Initialize wandb (rank 0 only)
    wandb_run = None
    if rank == 0 and cfg.wandb.enabled and WANDB_AVAILABLE:
        wandb_api_key = os.getenv("WANDB_API_KEY")
        if not wandb_api_key:
            logger.warning("WANDB_API_KEY not found. WandB disabled.")
        else:
            wandb.login(key=wandb_api_key)

            exp_name = f"{experiment_mode}_{'_'.join(species_list)}"
            if use_conservation:
                exp_name += "_conservation"

            wandb_kwargs = {
                "project": cfg.wandb.project,
                "config": OmegaConf.to_container(cfg, resolve=True),
                "name": exp_name,
            }

            if cfg.wandb.get("entity"):
                wandb_kwargs["entity"] = cfg.wandb.entity

            wandb_run = wandb.init(**wandb_kwargs)
            logger.info(f"WandB initialized: {wandb_run.url}")

    # Log version info
    if rank == 0:
        log_version_info(logger, wandb_run)
        logger.info("=" * 80)
        logger.info("Training Configuration:")
        logger.info(OmegaConf.to_yaml(cfg))
        logger.info("=" * 80)
        logger.info(f"Experiment: {experiment_mode}")
        logger.info(f"Species: {species_list}")
        logger.info(f"Conservation weighting: {use_conservation}")
        logger.info(f"DDP: rank={rank}, world_size={world_size}, distributed={is_distributed}")

    device = torch.device(f"cuda:{local_rank}")

    # Create dataloaders based on mode
    if experiment_mode == "single_specie":
        assert len(species_list) == 1, "Single specie mode requires exactly one specie"
        specie = species_list[0]

        train_loader = create_single_specie_dataloader(
            zarr_root=Path(cfg.data.zarr_root),
            index_dir=Path(cfg.data.index_dir),
            split="train",
            specie=specie,
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            shuffle=True,
            ddp=is_distributed,
            rank=rank,
            world_size=world_size,
        )

        val_loader = create_single_specie_dataloader(
            zarr_root=Path(cfg.data.zarr_root),
            index_dir=Path(cfg.data.index_dir),
            split="val",
            specie=specie,
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            shuffle=False,
            ddp=is_distributed,
            rank=rank,
            world_size=world_size,
        )

    elif experiment_mode == "multi_specie":
        train_loader = create_multispecie_random_dataloader(
            zarr_root=Path(cfg.data.zarr_root),
            index_dir=Path(cfg.data.index_dir),
            split="train",
            species_list=species_list,
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            shuffle=True,
            ddp=is_distributed,
            rank=rank,
            world_size=world_size,
            seed=cfg.data.get("seed", 42),
        )

        val_loader = create_multispecie_random_dataloader(
            zarr_root=Path(cfg.data.zarr_root),
            index_dir=Path(cfg.data.index_dir),
            split="val",
            species_list=species_list,
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            shuffle=False,
            ddp=is_distributed,
            rank=rank,
            world_size=world_size,
            seed=cfg.data.get("seed", 42),
        )

    else:
        raise ValueError(f"Unknown experiment mode: {experiment_mode}")

    if rank == 0:
        logger.info("Dataloaders created:")
        logger.info(f"  Train: {len(train_loader)} batches")
        logger.info(f"  Val: {len(val_loader)} batches")

    # Create loss function
    loss_fn = create_loss_fn(
        loss_type=cfg.train.loss_type,
        use_conservation_weighting=use_conservation,
        weight_mode=cfg.train.get("conservation_weight_mode", "adaptive"),
        threshold=cfg.train.get("conservation_threshold", 60.0),
        temperature=cfg.train.get("conservation_temperature", 10.0),
    )

    if rank == 0:
        logger.info(f"Loss function: {loss_fn.__class__.__name__}")

    # Create model
    model = create_model(
        num_tracks=cfg.model.num_tracks,
        dim=cfg.model.dim,
        depth=cfg.model.depth,
        heads=cfg.model.heads,
        target_length=cfg.model.target_length,
        dropout_rate=cfg.model.dropout_rate,
        use_checkpointing=cfg.model.use_checkpointing,
    )
    model = model.to(device)

    # Wrap with DDP
    if is_distributed:
        model = DDP(model, device_ids=[local_rank])

    if rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info("Model created:")
        logger.info(f"  Total params: {total_params:,}")
        logger.info(f"  Trainable params: {trainable_params:,}")

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.train.learning_rate,
        betas=(cfg.train.beta1, cfg.train.beta2),
        eps=cfg.train.eps,
    )

    if rank == 0:
        logger.info(f"Optimizer: Adam (lr={cfg.train.learning_rate})")
        logger.info("Starting training...")

    # Training loop
    for epoch in range(1, cfg.train.num_epochs + 1):
        # Set epoch for distributed sampler
        if is_distributed:
            train_loader.sampler.set_epoch(epoch)
            if hasattr(train_loader, "dataset") and hasattr(train_loader.dataset, "set_epoch"):
                train_loader.dataset.set_epoch(epoch)

        # Train
        if experiment_mode == "single_specie":
            train_loss = train_epoch_single_specie(
                model,
                train_loader,
                loss_fn,
                optimizer,
                device,
                rank,
                epoch,
                log_interval=cfg.train.log_interval,
                wandb_run=wandb_run,
            )
        else:
            train_loss = train_epoch_multispecie(
                model,
                train_loader,
                loss_fn,
                optimizer,
                device,
                rank,
                epoch,
                species_list,
                use_conservation_weighting=use_conservation,
                log_interval=cfg.train.log_interval,
                wandb_run=wandb_run,
            )

        # Validate
        if experiment_mode == "single_specie":
            val_loss = validate_single_specie(
                model,
                val_loader,
                loss_fn,
                device,
                rank,
                wandb_run,
            )
        else:
            val_loss = validate_multispecie(
                model,
                val_loader,
                loss_fn,
                device,
                rank,
                species_list,
                use_conservation_weighting=use_conservation,
                wandb_run=wandb_run,
            )

        # Save checkpoint (rank 0 only)
        if rank == 0 and epoch % cfg.train.save_every == 0:
            checkpoint_dir = Path(cfg.train.checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            checkpoint_path = checkpoint_dir / f"checkpoint_epoch{epoch}.pt"

            model_state = model.module.state_dict() if is_distributed else model.state_dict()

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model_state,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "config": OmegaConf.to_container(cfg, resolve=True),
                },
                checkpoint_path,
            )

            logger.info(f"Saved checkpoint to {checkpoint_path}")

    # Cleanup
    cleanup_ddp(is_distributed)

    if rank == 0:
        logger.info("Training complete!")
        if wandb_run:
            wandb_run.finish()


if __name__ == "__main__":
    main()
