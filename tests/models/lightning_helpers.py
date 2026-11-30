"""Helpers for driving BaseLightningModule hooks without a Trainer."""

from types import SimpleNamespace

from regrex.models.lightning_module import BaseLightningModule


def end_train_epoch(module: BaseLightningModule) -> None:
    """Run the train-epoch-end hook in one process, where the cross-rank sum is the identity.

    Per-target training metrics are logged only here, so a test that calls ``training_step``
    directly ends the epoch to see them.
    """
    module._trainer = SimpleNamespace(strategy=SimpleNamespace(reduce=lambda tensor, reduce_op: tensor))
    try:
        module.on_train_epoch_end()
    finally:
        module._trainer = None
