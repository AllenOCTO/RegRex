import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR

from regrex.plotting import publication_style

# Import your schedulers
from regrex.training.schedulers.linear_warmup_cosine import LinearWarmupCosineAnnealingLR
from regrex.training.schedulers.linear_warmup_linear_decay import LinearWarmupScheduler


def simulate_scheduler(scheduler_class, scheduler_kwargs, optimizer_lr, total_steps):
    """
    Simulate a learning rate scheduler.

    Args:
        scheduler_class: The scheduler class or function
        scheduler_kwargs: Dict of kwargs for the scheduler
        optimizer_lr: Initial learning rate
        total_steps: Total number of steps to simulate

    Returns:
        List of learning rates at each step
    """
    # Create a dummy model and optimizer
    dummy_param = torch.nn.Parameter(torch.zeros(1))
    optimizer = AdamW([dummy_param], lr=optimizer_lr)

    # Create scheduler
    scheduler = scheduler_class(optimizer=optimizer, **scheduler_kwargs)

    # Collect learning rates
    lrs = []
    for _step in range(total_steps):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    return lrs


def plot_lr_schedules(configs, total_epochs, steps_per_epoch, optimizer_lr=5e-4, figsize=(14, 8)):
    """
    Plot multiple learning rate schedules.

    Args:
        configs: List of dicts with 'name', 'scheduler_class', and 'scheduler_kwargs'
        total_epochs: Number of epochs to simulate
        steps_per_epoch: Steps per epoch
        optimizer_lr: Initial learning rate
        figsize: Figure size
    """
    total_steps = total_epochs * steps_per_epoch

    with publication_style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    for config in configs:
        lrs = simulate_scheduler(config["scheduler_class"], config["scheduler_kwargs"], optimizer_lr, total_steps)

        steps = np.arange(len(lrs))
        epochs = steps / steps_per_epoch

        # Plot by step
        ax1.plot(steps, lrs, label=config["name"], alpha=0.8)

        # Plot by epoch
        ax2.plot(epochs, lrs, label=config["name"], alpha=0.8)

    # Configure step plot
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Learning Rate")
    ax1.set_title("Learning Rate Schedule (by step)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Configure epoch plot
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Learning Rate")
    ax2.set_title("Learning Rate Schedule (by epoch)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


# Define your configurations
if __name__ == "__main__":
    # Training settings
    TOTAL_EPOCHS = 25
    STEPS_PER_EPOCH = 900
    INITIAL_LR = 5e-4
    WARMUP_EPOCHS = 3
    WARMUP_STEPS = WARMUP_EPOCHS * STEPS_PER_EPOCH
    TOTAL_STEPS = TOTAL_EPOCHS * STEPS_PER_EPOCH

    configs = [
        {
            "name": "Linear Warmup + Cosine Annealing",
            "scheduler_class": LinearWarmupCosineAnnealingLR,
            "scheduler_kwargs": {
                "warmup_steps": WARMUP_STEPS,
                "total_steps": TOTAL_STEPS,
                "min_lr_ratio": 0.0,
            },
        },
        {
            "name": "Linear Warmup + Linear Decay",
            "scheduler_class": LinearWarmupScheduler,
            "scheduler_kwargs": {
                "warmup_steps": WARMUP_STEPS,
                "total_steps": TOTAL_STEPS,
                "min_lr_ratio": 0.0,
            },
        },
        {
            "name": "Linear Warmup",
            "scheduler_class": LinearLR,
            "scheduler_kwargs": {
                "start_factor": 0.0001,
                "end_factor": 1.0,
                "total_iters": WARMUP_STEPS,
            },
        },
        {
            "name": "Cosine Annealing",
            "scheduler_class": CosineAnnealingLR,
            "scheduler_kwargs": {
                "T_max": TOTAL_STEPS,
                "eta_min": 0,
            },
        },
    ]

    # Plot
    fig = plot_lr_schedules(configs, TOTAL_EPOCHS, STEPS_PER_EPOCH, INITIAL_LR)
    plt.savefig("lr_schedule_comparison.png", dpi=300, bbox_inches="tight")
    plt.show()

    # Print some statistics
    print("\nTraining Configuration:")
    print(f"  Total epochs: {TOTAL_EPOCHS}")
    print(f"  Steps per epoch: {STEPS_PER_EPOCH}")
    print(f"  Total steps: {TOTAL_STEPS}")
    print(f"  Initial LR: {INITIAL_LR}")
    print(f"  Warmup steps: {WARMUP_STEPS} ({WARMUP_STEPS / STEPS_PER_EPOCH:.2f} epochs)")

    print("\nFinal learning rates:")
    for config in configs:
        lrs = simulate_scheduler(config["scheduler_class"], config["scheduler_kwargs"], INITIAL_LR, TOTAL_STEPS)
        print(f"  {config['name']}: {lrs[-1]:.2e}")
