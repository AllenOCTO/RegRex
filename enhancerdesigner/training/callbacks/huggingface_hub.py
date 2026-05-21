"""Lightning callback for pushing the best checkpoint to HuggingFace Hub."""

import lightning as L

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class HuggingFaceHubCallback(L.Callback):
    """Push the best model checkpoint to HuggingFace Hub at the end of training.

    Parameters
    ----------
    repo_id : str
        HuggingFace repository ID (e.g. ``"org/model-name"``).
    private : bool
        Whether to create a private repository.
    description : str or None
        Optional description for the model card.
    tags : list of str or None
        Additional tags for the model card.
    create_model_card : bool
        Whether to generate and upload a model card.
    """

    def __init__(
        self,
        repo_id: str,
        *,
        private: bool = True,
        description: str | None = None,
        tags: list[str] | None = None,
        create_model_card: bool = True,
    ):
        super().__init__()
        self.repo_id = repo_id
        self.private = private
        self.description = description
        self.tags = tags
        self.create_model_card = create_model_card

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Push best checkpoint to HuggingFace Hub after training completes."""
        from lightning.pytorch.callbacks import ModelCheckpoint

        checkpoint_callback = trainer.checkpoint_callback
        if not isinstance(checkpoint_callback, ModelCheckpoint):
            logger.warning("No checkpoint callback found, skipping HuggingFace Hub push")
            return

        best_model_path = checkpoint_callback.best_model_path
        if not best_model_path:
            logger.warning("No best model path available, skipping HuggingFace Hub push")
            return

        logger.info(f"Pushing best checkpoint to HuggingFace Hub: {self.repo_id}")

        from enhancerdesigner.hub.push import push_to_hub

        # Extract numeric metrics from trainer
        metrics: dict[str, float] | None = None
        if trainer.callback_metrics:
            metrics = {
                k: v.item() if hasattr(v, "item") else float(v)
                for k, v in trainer.callback_metrics.items()
                if isinstance(v, (int, float)) or hasattr(v, "item")
            }

        try:
            url = push_to_hub(
                checkpoint_path=best_model_path,
                repo_id=self.repo_id,
                private=self.private,
                description=self.description,
                tags=self.tags,
                metrics=metrics or None,
                create_model_card=self.create_model_card,
            )
            logger.info(f"Model pushed successfully: {url}")
        except Exception as e:
            logger.error(f"Failed to push model to HuggingFace Hub: {e}")
            raise
