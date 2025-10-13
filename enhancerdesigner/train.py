"""
Single-species Enformer training with DDP support.

Usage:
    # Single GPU:
    python enhancerdesigner/train.py

    # Multi-GPU (4 GPUs):
    torchrun --nproc_per_node=4 enhancerdesigner/train.py

    # Multi-node (2 nodes, 8 GPUs total):
    # Node 0:
    torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=<node0_ip> --master_port=29500 enhancerdesigner/train.py
    # Node 1:
    torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=<node0_ip> --master_port=29500 enhancerdesigner/train.py
"""

import os
import time
from pathlib import Path

import hydra
import torch
import torch.distributed as dist
from dotenv import load_dotenv
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

from enhancerdesigner.data.zarr_dataset import create_dataloader
from enhancerdesigner.models.enformer_wrapper import create_model
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.versioning import log_version_info

# Load environment variables from .env // should make env file a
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
    """Initialize DDP. Returns (rank, world_size, is_distributed)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        # Running with torchrun
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])

        # Initialize process group
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

        return rank, world_size, local_rank, True
    else:
        # Single GPU
        return 0, 1, 0, False


def cleanup_ddp(is_distributed):
    """Clean up DDP."""
    if is_distributed:
        dist.destroy_process_group()


def train_epoch(model, loader, optimizer, device, rank, epoch, log_interval=10, wandb_run=None):
    """Train for one epoch."""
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
        loss = model(seq, target=target, mask=mask)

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
                f"Throughput: {throughput:.2f} seqs/sec | "
                f"Batch time: {batch_time:.2f}s"
            )

            if wandb_run:
                wandb_run.log(
                    {
                        "train/loss_step": loss.item(),
                        "train/throughput": throughput,
                        "epoch": epoch,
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


@torch.no_grad()
def validate(model, loader, device, rank, wandb_run=None):
    """Validate model."""
    model.eval()

    total_loss = 0
    total_samples = 0

    for batch in loader:
        seq = batch["seq"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)

        loss = model(seq, target=target, mask=mask)

        batch_size = seq.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    avg_loss = total_loss / total_samples

    if rank == 0:
        logger.info(f"Validation Loss: {avg_loss:.4f}")

        if wandb_run:
            wandb_run.log({"val/loss": avg_loss})

    return avg_loss


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    # Setup DDP
    rank, world_size, local_rank, is_distributed = setup_ddp()
    logger.debug(f"species type: {type(cfg.data.species)}, value: {cfg.data.species}, repr: {repr(cfg.data.species)}")
    # Get species (handle list or string)
    if isinstance(cfg.data.species, (list, tuple, ListConfig)):
        species = cfg.data.species[0]
    else:
        species = cfg.data.species
    logger.debug(f"Extracted species type: {type(species)}, value: {species}, repr: {repr(species)}")
    # Initialize wandb (rank 0 only)
    wandb_run = None
    if rank == 0 and cfg.wandb.enabled and WANDB_AVAILABLE:
        # Get API key from environment
        wandb_api_key = os.getenv("WANDB_API_KEY")
        if not wandb_api_key:
            logger.warning("WANDB_API_KEY not found in environment. WandB disabled.")
        else:
            # Login with API key
            wandb.login(key=wandb_api_key)

            # Prepare wandb config
            wandb_kwargs = {
                "project": cfg.wandb.project,
                "config": OmegaConf.to_container(cfg, resolve=True),
                "name": f"enformer_{species}",  # Use extracted species string
            }

            # Add entity (team) if specified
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
        logger.info(f"DDP Info: rank={rank}, world_size={world_size}, distributed={is_distributed}")

    # Add this temporarily in train.py around line 220
    logger.debug(f"species type: {type(species)}, value: {species}, repr: {repr(species)}")
    # Device
    device = torch.device(f"cuda:{local_rank}")

    # Create dataloaders (species already extracted above)
    train_loader = create_dataloader(
        zarr_root=Path(cfg.data.zarr_root),
        index_dir=Path(cfg.data.index_dir),
        split="train",
        species=species,  # Use the species extracted earlier
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        shuffle=True,
        ddp=is_distributed,
        rank=rank,
        world_size=world_size,
    )

    val_loader = create_dataloader(
        zarr_root=Path(cfg.data.zarr_root),
        index_dir=Path(cfg.data.index_dir),
        split="val",
        species=species,  # Use the species extracted earlier
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        shuffle=False,
        ddp=is_distributed,
        rank=rank,
        world_size=world_size,
    )

    if rank == 0:
        logger.info("Dataloaders created:")
        logger.info(f"  Species: {species}")
        logger.info(f"  Train: {len(train_loader)} batches")
        logger.info(f"  Val: {len(val_loader)} batches")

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
        # Set epoch for DistributedSampler (for proper shuffling)
        if is_distributed:
            train_loader.sampler.set_epoch(epoch)

        # Train
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            rank,
            epoch,
            log_interval=cfg.train.log_interval,
            wandb_run=wandb_run,
        )

        # Validate
        val_loss = validate(model, val_loader, device, rank, wandb_run)

        # Save checkpoint (rank 0 only)
        if rank == 0 and epoch % cfg.train.save_every == 0:
            checkpoint_dir = Path(cfg.train.checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            checkpoint_path = checkpoint_dir / f"checkpoint_epoch{epoch}.pt"

            # Save model state (unwrap DDP if needed)
            model_state = model.module.state_dict() if is_distributed else model.state_dict()

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model_state,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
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
