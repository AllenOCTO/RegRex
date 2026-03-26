"""Linear-warmup + cosine-annealing learning rate schedule."""

import torch
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR


class LinearWarmupCosineAnnealingLR:
    """
    Linear warmup followed by cosine annealing using PyTorch built-ins.
    Wrapper for Hydra compatibility.
    """

    def __new__(  # type: ignore[misc]
        cls,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        constant_steps: int,
        total_steps: int,
        end_cosine_ratio: float = 0.01,
        start_factor_linear: float = 0.01,
        end_factor_linear: float = 1.0,
    ) -> SequentialLR:
        """Build a SequentialLR: linear warmup → constant → cosine annealing.

        Args:
            optimizer: Wrapped optimizer.
            warmup_steps: Steps for linear ramp-up.
            constant_steps: Steps at peak LR before cosine decay.
            total_steps: Total training steps.
            end_cosine_ratio: Minimum LR as a fraction of peak LR.
            start_factor_linear: Starting LR multiplier for warmup.
            end_factor_linear: Ending LR multiplier after warmup.

        Returns:
            Configured ``SequentialLR`` scheduler.
        """
        base_lr = optimizer.defaults["lr"]

        # linear increase from start_factor_linear * base_lr to end_factor_linear * base_lr
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=start_factor_linear,
            end_factor=end_factor_linear,
            total_iters=warmup_steps,
        )

        # update optimizer lr to the end of warmup value
        for param_group in optimizer.param_groups:
            param_group["lr"] = base_lr * end_factor_linear
        optimizer.defaults["lr"] = base_lr * end_factor_linear

        constant_scheduler = ConstantLR(
            optimizer,
            factor=1.0,
            total_iters=constant_steps,
        )

        cosine_steps = total_steps - warmup_steps - constant_steps
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=cosine_steps,
            eta_min=end_cosine_ratio * optimizer.defaults["lr"],
        )

        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, constant_scheduler, cosine_scheduler],
            milestones=[warmup_steps, warmup_steps + constant_steps],
        )

        return scheduler
