"""
Multi-mode Enformer training with DDP support.

Usage:
    # Single GPU:
    python enhancerdesigner/train.py experiment=single_specie

    # Multi-GPU (4 GPUs):
    torchrun --nproc_per_node=4 enhancerdesigner/train.py experiment=multi_specie
"""

import os
from pathlib import Path

import hydra
import torch
import torch.distributed as dist
from dotenv import load_dotenv
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR

from enhancerdesigner.data.zarr_dataset import (
    create_multispecie_random_dataloader,
    create_single_specie_dataloader,
)
from enhancerdesigner.losses import create_loss_fn
from enhancerdesigner.models.enformer_wrapper import create_model
from enhancerdesigner.training.trainer import SequenceToFunctionTrainer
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

# Suppress Hydra full error output for non-rank-0 processes
if "RANK" in os.environ and int(os.environ["RANK"]) != 0:
    os.environ["HYDRA_FULL_ERROR"] = "0"

latin_to_common = {"Homo_sapiens": "human", "Callithrix_jacchus": "marmoset", "Macaca_mulatta": "macaque"}


def species_str(species):
    if isinstance(species, (list, ListConfig)):
        return "_".join(sorted(latin_to_common.get(s, s) for s in species))

    return latin_to_common.get(species, species)


OmegaConf.register_new_resolver("species_str", species_str)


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


def get_warmup_scheduler(optimizer, num_warmup_steps):
    """Linear warmup scheduler matching Enformer's approach."""

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return 1.0

    return LambdaLR(optimizer, lr_lambda)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    # Setup DDP
    rank, world_size, local_rank, is_distributed = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")

    # Parse experiment config
    experiment_mode = cfg.experiment.mode
    # Handle Hydra's ListConfig or regular list/string for species # alt I can run isinstance(cfg.experiment.species, ListConfig)
    if hasattr(cfg.experiment.species, "__iter__") and not isinstance(cfg.experiment.species, str):
        # It's a list-like object (including Hydra's ListConfig)
        species_list = list(cfg.experiment.species)
    else:
        # It's a single species (string)
        species_list = [cfg.experiment.species]
    # sort species list for consistency
    species_list = sorted(species_list)

    # Initialize WandB (rank 0 only) - will be set up after checkpoint loading
    wandb_run = None
    wandb_run_id = None

    # Log version info
    if rank == 0:
        log_version_info(logger, wandb_run)
        logger.info("=" * 80)
        logger.info("Training Configuration:")
        logger.info(OmegaConf.to_yaml(cfg))
        logger.info("=" * 80)
        logger.info(f"Experiment: {experiment_mode}")
        logger.info(f"Species: {species_list}")
        logger.info(f"DDP: rank={rank}, world_size={world_size}, distributed={is_distributed}")

    # Create dataloaders
    if experiment_mode == "single":
        assert len(species_list) == 1, "Single mode requires exactly one species"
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
            drop_last=cfg.data.get("drop_last", False),
            pin_memory=cfg.data.get("pin_memory", True),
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
            drop_last=cfg.data.get("drop_last", False),
            pin_memory=cfg.data.get("pin_memory", True),
        )

    elif experiment_mode == "multi" or experiment_mode == "multi_all_heads":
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
            drop_last=cfg.data.get("drop_last", False),
            pin_memory=cfg.data.get("pin_memory", True),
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
            drop_last=cfg.data.get("drop_last", False),
            pin_memory=cfg.data.get("pin_memory", True),
        )
    elif experiment_mode == "multi_cross_species":
        # TODO: here we need each sequence to have targets from equivalent regions in all available species; needs the data loader to be reworked
        msg = "multi_cross_species mode not implemented yet."
        logger.error(msg)
        raise NotImplementedError(msg)
    else:
        msg = f"Unknown experiment mode: {experiment_mode}"
        logger.error(msg)
        raise ValueError(msg)

    if rank == 0:
        logger.info("Dataloaders created:")
        logger.info(f"  Train: {len(train_loader)} batches")
        logger.info(f"  Val: {len(val_loader)} batches")

    # Create loss function
    loss_fn = create_loss_fn(
        loss_type=cfg.train.loss_type,
        conservation_weight_mode=None
        if experiment_mode in ["single", "multi"]
        else cfg.train.get("conservation_weight_mode", "adaptive"),
        conservation_threshold=None
        if experiment_mode in ["single", "multi"]
        else cfg.train.get("conservation_threshold", 60.0),
        conservation_temperature=None
        if experiment_mode in ["single", "multi"]
        else cfg.train.get("conservation_temperature", 10.0),
    )

    if rank == 0:
        logger.info(f"Loss function: {loss_fn.__class__.__name__}")

    # Create model
    model = create_model(
        target_names=train_loader.celltype_names,
        species_list=species_list,
        **cfg.model,
    )
    # check if target names are not empty
    if (
        not model.target_names
        or (isinstance(model.target_names, dict) and all(len(v) == 0 for v in model.target_names.values()))
        or (isinstance(model.target_names, list) and len(model.target_names) == 0)
    ):
        msg = "Model target names are empty. Check if dataloader is providing cell type names correctly."
        logger.error(msg)
        raise ValueError(msg)
    model = model.to(device)

    # log output heads info to wandb (before DDP wrapping)
    if rank == 0 and wandb_run:
        wandb_run.config.update({"model_output_heads": model.output_heads})

    # Wrap with DDP
    if is_distributed:
        model = DDP(model, device_ids=[local_rank])

    # do the batch_size calculation
    if is_distributed:
        effective_batch_size_per_specie = cfg.data.batch_size * world_size
        total_samples_per_step = effective_batch_size_per_specie * len(species_list)

    else:
        effective_batch_size_per_specie = cfg.data.batch_size
        total_samples_per_step = effective_batch_size_per_specie * len(species_list)

    if rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        # add those to wandb config
        if wandb_run:
            wandb_run.config.update(
                {
                    "model_total_params": total_params,
                    "model_trainable_params": trainable_params,
                    "effective_batch_size_per_specie": effective_batch_size_per_specie,
                    "total_samples_per_step": total_samples_per_step,
                }
            )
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

    # Scheduler
    num_warmup_steps = cfg.train.get("num_warmup_steps", 5000)
    scheduler = get_warmup_scheduler(optimizer, num_warmup_steps)

    if rank == 0:
        logger.info(f"Optimizer: Adam (lr={cfg.train.learning_rate}, warmup_steps={num_warmup_steps})")

    use_amp = cfg.train.get("use_amp", False)
    # Create trainer
    trainer = SequenceToFunctionTrainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        rank=rank,
        mode=experiment_mode,
        species_list=species_list,
        is_distributed=is_distributed,
        scheduler=scheduler,
        use_amp=use_amp,
        max_grad_norm=cfg.train.get("max_grad_norm", 0.2),
    )

    # Initialize training state variables
    global_step = 0
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    start_epoch = 1

    # Load checkpoint if specified
    if cfg.train.get("resume_from_checkpoint"):
        checkpoint_path = Path(cfg.train.resume_from_checkpoint)
        if checkpoint_path.exists():
            if rank == 0:
                logger.info(f"Resuming training from checkpoint: {checkpoint_path}")

            try:
                training_state = trainer.load_checkpoint(checkpoint_path)
                start_epoch = training_state["epoch"] + 1  # Start from next epoch
                global_step = training_state["global_step"]
                best_val_loss = training_state["best_val_loss"]
                best_epoch = training_state["best_epoch"]
                epochs_without_improvement = training_state["epochs_without_improvement"]
                wandb_run_id = training_state["wandb_run_id"]  # Get W&B run ID for resuming

                if rank == 0:
                    logger.info(f"Resuming training from epoch {start_epoch}")
                    logger.info(f"Previous best validation loss: {best_val_loss:.6f} (epoch {best_epoch})")
                    if wandb_run_id:
                        logger.info(f"Will resume W&B run: {wandb_run_id}")

            except Exception as e:
                if rank == 0:
                    logger.error(f"Failed to load checkpoint: {e}")
                    logger.info("Starting training from scratch")
                # Reset to default values
                global_step = 0
                best_val_loss = float("inf")
                best_epoch = -1
                epochs_without_improvement = 0
                start_epoch = 1
                wandb_run_id = None
        else:
            if rank == 0:
                logger.warning(f"Checkpoint path does not exist: {checkpoint_path}")
                logger.info("Starting training from scratch")

    # Initialize wandb (rank 0 only)
    if rank == 0 and cfg.wandb.enabled and WANDB_AVAILABLE:
        wandb_api_key = os.getenv("WANDB_API_KEY")
        if not wandb_api_key:
            logger.warning("WANDB_API_KEY not found. WandB disabled.")
        else:
            wandb.login(key=wandb_api_key)
            if cfg.experiment.get("name"):
                exp_name = cfg.experiment.name
            else:
                exp_name = experiment_mode

            exp_name = f"{exp_name}_{'_'.join(species_list)}"
            wandb_kwargs = {
                "project": cfg.wandb.project,
                "config": OmegaConf.to_container(cfg, resolve=True),
                "name": exp_name,
                "dir": cfg.wandb.get("log_dir", "."),
            }
            if cfg.wandb.get("entity"):
                wandb_kwargs["entity"] = cfg.wandb.entity

            # Resume existing run if we have a run ID, otherwise start new
            if wandb_run_id:
                wandb_kwargs["id"] = wandb_run_id
                wandb_kwargs["resume"] = "must"  # Must resume (fail if run doesn't exist)
                logger.info(f"Resuming W&B run: {wandb_run_id}")
            else:
                logger.info("Starting new W&B run")

            try:
                wandb_run = wandb.init(**wandb_kwargs)
                if not wandb_run_id:
                    # Save the new run ID for future checkpoints
                    wandb_run_id = wandb_run.id
                    logger.info(f"New W&B run created: {wandb_run_id}")

                # Step series (x-axes) - safe to call multiple times
                wandb.define_metric("epoch")  # for epoch-level summaries
                wandb.define_metric("train/step")  # for batch-level training logs

                # Batch-level metrics
                wandb.define_metric("train/batch/*", step_metric="train/step")

                # Epoch-level metrics
                wandb.define_metric("train/epoch/*", step_metric="epoch")
                wandb.define_metric("val/epoch/*", step_metric="epoch")
                wandb.define_metric("best_*", step_metric="epoch")

            except Exception as e:
                logger.error(f"Failed to initialize W&B: {e}")
                if wandb_run_id:
                    logger.error("Failed to resume W&B run, continuing without W&B")
                wandb_run = None
                wandb_run_id = None

    early_stopping_cfg = cfg.train.get("early_stopping", {})
    early_stopping_enabled = early_stopping_cfg.get("enabled", False)
    patience = early_stopping_cfg.get("patience", 10)
    min_delta = early_stopping_cfg.get("min_delta", 0.0001)

    if rank == 0:
        logger.info("Starting training...")
        logger.info(f"Training will run from epoch {start_epoch} to {cfg.train.num_epochs}")

    # Training loop
    for epoch in range(start_epoch, cfg.train.num_epochs + 1):
        # Set epoch for distributed sampler
        if is_distributed:
            train_loader.sampler.set_epoch(epoch)
            if hasattr(train_loader, "dataset") and hasattr(train_loader.dataset, "set_epoch"):
                train_loader.dataset.set_epoch(epoch)

        # Train
        train_loss, global_step = trainer.train_epoch(
            train_loader,
            epoch,
            log_interval=cfg.train.log_interval,
            wandb_run=wandb_run,
            global_step=global_step,
        )

        # Validate
        val_loss = trainer.validate(val_loader, epoch, wandb_run=wandb_run)

        # Check if this is the best model (any improvement, no matter how small)
        is_best = val_loss < best_val_loss
        # Check if improvement is significant enough to reset early stopping counter
        significant_improvement = val_loss < (best_val_loss - min_delta)

        # Update best values across all ranks for consistency
        if is_best:
            best_val_loss = val_loss
            best_epoch = epoch

        # Early stopping counter (only reset on significant improvement)
        if significant_improvement:
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if rank == 0:
            # Save regular checkpoint
            if epoch % cfg.train.save_every == 0:
                checkpoint_path = Path(cfg.train.checkpoint_dir) / f"checkpoint_epoch{epoch}.pt"
                trainer.save_checkpoint(
                    epoch=epoch,
                    checkpoint_path=checkpoint_path,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    config=OmegaConf.to_container(cfg, resolve=True),
                    is_best=False,
                    global_step=global_step,
                    best_val_loss=best_val_loss,
                    best_epoch=best_epoch,
                    epochs_without_improvement=epochs_without_improvement,
                    wandb_run_id=wandb_run_id,
                )

            # Save best checkpoint (any improvement)
            if is_best:
                best_checkpoint_path = Path(cfg.train.checkpoint_dir) / "best.pt"
                trainer.save_checkpoint(
                    epoch=epoch,
                    checkpoint_path=best_checkpoint_path,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    config=OmegaConf.to_container(cfg, resolve=True),
                    is_best=True,
                    global_step=global_step,
                    best_val_loss=best_val_loss,
                    best_epoch=best_epoch,
                    epochs_without_improvement=epochs_without_improvement,
                    wandb_run_id=wandb_run_id,
                )
                logger.info(f"New best validation loss: {val_loss:.6f} at epoch {epoch}")
                logger.info(f"Best checkpoint saved as: {best_checkpoint_path}")

                # Log to wandb
                if wandb_run:
                    wandb_run.log(
                        {
                            "best_val_loss": best_val_loss,
                            "best_epoch": best_epoch,
                        },
                        step=global_step,
                    )

            # Log early stopping progress
            if not significant_improvement:
                logger.info(
                    f"No significant improvement for {epochs_without_improvement} epoch(s). Best: {best_val_loss:.6f}"
                )

        # Early stopping check - needs to be synchronized across all ranks
        should_stop = torch.tensor(0, dtype=torch.int, device=device)
        if rank == 0:
            if early_stopping_enabled and epochs_without_improvement >= patience:
                should_stop = torch.tensor(1, dtype=torch.int, device=device)
                logger.info(f"Early stopping triggered after {epoch} epochs")
                logger.info(f"Best validation loss: {best_val_loss:.6f} at epoch {best_epoch}")
                if wandb_run:
                    wandb_run.log(
                        {
                            "early_stopped": True,
                            "early_stop_epoch": epoch,
                        },
                        step=global_step,
                    )

        # Broadcast early stopping decision to all ranks
        if is_distributed:
            dist.broadcast(should_stop, 0)

        if should_stop.item() == 1:
            break
    # Cleanup
    cleanup_ddp(is_distributed)

    if rank == 0:
        logger.info("Training complete!")
        logger.info(f"Best validation loss: {best_val_loss:.6f} (epoch {best_epoch})")
        logger.info(f"Best model saved as: {Path(cfg.train.checkpoint_dir) / 'best.pt'}")
        if wandb_run:
            # Log final summary to wandb
            wandb_run.log(
                {
                    "training_complete": True,
                    "final_best_val_loss": best_val_loss,
                    "final_best_epoch": best_epoch,
                }
            )
            wandb_run.finish()


if __name__ == "__main__":
    main()
