#!/usr/bin/env python3
"""
Utility script to inspect checkpoint files.

Usage:
    # Show basic checkpoint info
    python scripts/inspect_checkpoint.py checkpoints/checkpoint_epoch10.pt

    # Show detailed info including model structure
    python scripts/inspect_checkpoint.py checkpoints/best.pt --detailed
"""

import argparse
import sys
from pathlib import Path

import torch


def format_size(num_params):
    """Format parameter count in human readable format."""
    if num_params >= 1_000_000:
        return f"{num_params / 1_000_000:.2f}M"
    elif num_params >= 1_000:
        return f"{num_params / 1_000:.2f}K"
    else:
        return str(num_params)


def inspect_checkpoint(checkpoint_path: Path, detailed: bool = False):
    """Inspect a checkpoint file and print information."""

    if not checkpoint_path.exists():
        print(f"Error: Checkpoint file does not exist: {checkpoint_path}")
        return False

    try:
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        print(f"Checkpoint: {checkpoint_path}")
        print("=" * 60)

        # Basic info
        print("Training State:")
        print(f"  Epoch: {checkpoint.get('epoch', 'Unknown')}")
        print(f"  Global Step: {checkpoint.get('global_step', 'Unknown')}")
        print(f"  Train Loss: {checkpoint.get('train_loss', 'Unknown')}")
        print(f"  Val Loss: {checkpoint.get('val_loss', 'Unknown')}")
        print(f"  Best Val Loss: {checkpoint.get('best_val_loss', 'Unknown')}")
        print(f"  Best Epoch: {checkpoint.get('best_epoch', 'Unknown')}")
        print(f"  Epochs w/o Improvement: {checkpoint.get('epochs_without_improvement', 'Unknown')}")

        # Model info
        if "model_state_dict" in checkpoint:
            model_state = checkpoint["model_state_dict"]
            total_params = sum(p.numel() for p in model_state.values())
            print("\nModel:")
            print(f"  Total Parameters: {format_size(total_params)} ({total_params:,})")
            print(f"  State Dict Keys: {len(model_state)}")

            if detailed:
                print("\nModel Architecture (top-level modules):")
                # Group by top-level module
                modules = {}
                for key in model_state.keys():
                    if "." in key:
                        module = key.split(".")[0]
                    else:
                        module = key
                    if module not in modules:
                        modules[module] = 0
                    modules[module] += model_state[key].numel()

                for module, params in sorted(modules.items()):
                    print(f"    {module}: {format_size(params)} parameters")

        # Optimizer info
        if "optimizer_state_dict" in checkpoint and checkpoint["optimizer_state_dict"] is not None:
            opt_state = checkpoint["optimizer_state_dict"]
            print("\nOptimizer:")
            print(f"  State groups: {len(opt_state.get('state', {}))}")
            print(f"  Parameter groups: {len(opt_state.get('param_groups', []))}")
            if opt_state.get("param_groups"):
                lr = opt_state["param_groups"][0].get("lr", "Unknown")
                print(f"  Learning Rate: {lr}")

        # Scheduler info
        if "scheduler_state_dict" in checkpoint and checkpoint["scheduler_state_dict"] is not None:
            print("\nScheduler: Present")

        # Mixed precision info
        if "scaler_state_dict" in checkpoint and checkpoint["scaler_state_dict"] is not None:
            scaler_state = checkpoint["scaler_state_dict"]
            print("\nMixed Precision Scaler:")
            print(f"  Scale: {scaler_state.get('_scale', 'Unknown')}")
            print(f"  Growth Factor: {scaler_state.get('_growth_factor', 'Unknown')}")

        # W&B info
        wandb_run_id = checkpoint.get("wandb_run_id")
        if wandb_run_id:
            print("\nWeights & Biases:")
            print(f"  Run ID: {wandb_run_id}")

        # Config info
        if "config" in checkpoint and checkpoint["config"] is not None:
            config = checkpoint["config"]
            print("\nConfiguration:")
            print(f"  Experiment Mode: {config.get('experiment', {}).get('mode', 'Unknown')}")
            print(f"  Species: {config.get('experiment', {}).get('species', 'Unknown')}")
            print(f"  Batch Size: {config.get('data', {}).get('batch_size', 'Unknown')}")
            print(f"  Learning Rate: {config.get('train', {}).get('learning_rate', 'Unknown')}")
            print(f"  Loss Type: {config.get('train', {}).get('loss_type', 'Unknown')}")

        print("\n" + "=" * 60)
        return True

    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Inspect checkpoint files")
    parser.add_argument("checkpoint", type=str, help="Path to checkpoint file to inspect")
    parser.add_argument(
        "--detailed", "-d", action="store_true", help="Show detailed information including model structure"
    )

    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)

    success = inspect_checkpoint(checkpoint_path, detailed=args.detailed)

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
