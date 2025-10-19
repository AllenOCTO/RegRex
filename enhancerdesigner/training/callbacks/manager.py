"""
Training callbacks for metrics tracking and logging.
"""

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class CallbackManager:
    """Manages multiple callbacks during training."""

    def __init__(self, callbacks=None):
        self.callbacks = callbacks or []

    def on_train_batch_end(self, batch_idx, outputs, batch):
        """Called at the end of each training batch."""
        for callback in self.callbacks:
            if hasattr(callback, "on_train_batch_end"):
                callback.on_train_batch_end(batch_idx, outputs, batch)

    def on_train_epoch_end(self, epoch, logs):
        """Called at the end of training epoch."""
        for callback in self.callbacks:
            if hasattr(callback, "on_train_epoch_end"):
                callback.on_train_epoch_end(epoch, logs)

    def on_validation_batch_end(self, batch_idx, outputs, batch):
        """Called at the end of each validation batch."""
        for callback in self.callbacks:
            if hasattr(callback, "on_validation_batch_end"):
                callback.on_validation_batch_end(batch_idx, outputs, batch)

    def on_validation_epoch_end(self, epoch, logs):
        """Called at the end of validation epoch."""
        for callback in self.callbacks:
            if hasattr(callback, "on_validation_epoch_end"):
                callback.on_validation_epoch_end(epoch, logs)
