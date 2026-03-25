# Create test script: scripts/test_finetuning_setup.py
"""Test finetuning setup without training."""
import hydra
from omegaconf import DictConfig

@hydra.main(version_base=None, config_path="../conf", config_name="config_finetune")
def test_setup(cfg: DictConfig):
    from enhancerdesigner.models.lightning_module import BaseLightningModule
    
    # Mock target names
    target_names = [f"track_{i}" for i in range(10)]
    
    print("Testing finetuning model setup...")
    print(f"Pretrained: {cfg.finetuning.pretrained_model}")
    print(f"Adapter: {cfg.finetuning.adapter}")
    print(f"Freezing: {cfg.finetuning.freezing}")
    
    model = BaseLightningModule(
        mode=cfg.mode,
        species="Homo_sapiens",
        target_names=target_names,
        model_config=cfg.get("model_config", {}),
        optimizer_config=cfg.optimizer,
        scheduler_config=cfg.scheduler,
        loss_fn_config=cfg.loss,
        learning_rate=cfg.learning_rate,
        train_metrics_config=cfg.metrics.train_metrics,
        val_metrics_config=cfg.metrics.val_metrics,
        finetuning_config=cfg.get("finetuning"),
    )
    
    print(f"\n✓ Model created: {type(model.model).__name__}")
    print(f"✓ Num tracks: {model.model.num_tracks}")
    
    # Check which params are frozen
    total = sum(p.numel() for p in model.parameters())
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = total - frozen
    
    print(f"\n✓ Parameters:")
    print(f"  Total: {total:,}")
    print(f"  Frozen: {frozen:,} ({100*frozen/total:.1f}%)")
    print(f"  Trainable: {trainable:,} ({100*trainable/total:.1f}%)")

if __name__ == "__main__":
    test_setup()
