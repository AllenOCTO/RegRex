from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR


class LinearWarmupCosineAnnealingLR:
    """
    Linear warmup followed by cosine annealing using PyTorch built-ins.
    Wrapper for Hydra compatibility.
    """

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

        cosine_steps = total_steps - warmup_steps
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=cosine_steps,
            eta_min=min_lr_ratio * optimizer.defaults["lr"],
        )

        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps],
        )

        return scheduler
