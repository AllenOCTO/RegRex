"""Linear-warmup + linear-decay learning rate schedule."""

from torch.optim.lr_scheduler import LinearLR, SequentialLR


class LinearWarmupLinearDecayLR:
    """Wrapper for linear warmup scheduler followed by linear decay"""

    def __new__(  # type: ignore[misc]
        cls,
        optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.0,
        start_factor_linear: float = 0.01,
        end_factor_linear: float = 1.0,
    ) -> SequentialLR:
        """Build a SequentialLR: linear warmup → linear decay.

        Args:
            optimizer (torch.optim.Optimizer): Wrapped optimizer.
            warmup_steps: Steps for linear ramp-up.
            total_steps: Total training steps.
            min_lr_ratio: Minimum LR as a fraction of peak LR at end of decay.
            start_factor_linear: Starting LR multiplier for warmup.
            end_factor_linear: Ending LR multiplier after warmup.

        Returns:
            Configured ``SequentialLR`` scheduler.
        """
        base_lr = optimizer.defaults["lr"]
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=start_factor_linear,
            end_factor=end_factor_linear,
            total_iters=warmup_steps,
        )

        # update optimizer's base lr to the warmed-up lr
        for param_group in optimizer.param_groups:
            param_group["lr"] = base_lr * end_factor_linear
        optimizer.defaults["lr"] = base_lr * end_factor_linear

        decay_steps = total_steps - warmup_steps
        decay_scheduler = LinearLR(
            optimizer,
            start_factor=1.0,  # since we updated the base lr, we start from 100% of it
            end_factor=min_lr_ratio,
            total_iters=decay_steps,
        )

        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, decay_scheduler],
            milestones=[warmup_steps],
        )

        return scheduler
