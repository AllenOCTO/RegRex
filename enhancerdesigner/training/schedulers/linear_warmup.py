from torch.optim.lr_scheduler import LinearLR, SequentialLR


class LinearWarmupScheduler:
    """Wrapper for linear warmup scheduler that's Hydra-compatible."""

    def __new__(
        cls,
        optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.0,
        start_factor_linear: float = 0.01,
        end_factor_linear: float = 1.0,
    ):
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=start_factor_linear,
            end_factor=end_factor_linear,
            total_iters=warmup_steps,
        )

        decay_steps = total_steps - warmup_steps
        decay_scheduler = LinearLR(
            optimizer,
            start_factor=end_factor_linear,
            end_factor=min_lr_ratio,
            total_iters=decay_steps,
        )

        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, decay_scheduler],
            milestones=[warmup_steps],
        )

        return scheduler
