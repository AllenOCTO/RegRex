import hydra
from omegaconf import DictConfig
import torch
from torch.utils.data import DataLoader
from enhancerdesigner.data.zarr_dataset import ZarrSingleSpecies
from enhancerdesigner.models.enformer_wrap import EnformerMultiWrap  # from earlier
from enhancerdesigner.losses import poisson_loss


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    ds = ZarrSingleSpecies(cfg.data.zarr_root, cfg.data.species[0], cfg.data.target_length)
    dl = DataLoader(ds, batch_size=cfg.data.batch_size, shuffle=True, num_workers=cfg.data.num_workers)
    # build a minimal 1-head model sized to your F
    import zarr

    F = zarr.open_group(cfg.data.zarr_root, mode="r")[cfg.data.species[0]]["target"].shape[-1]
    model = EnformerMultiWrap(
        enformer_kwargs=dict(
            dim=cfg.model.dim,
            depth=cfg.model.depth,
            heads=cfg.model.heads,
            output_heads={},
            target_length=cfg.model.target_length,
            use_checkpointing=cfg.model.use_checkpointing,
            use_tf_gamma=cfg.model.use_tf_gamma,
            attn_dim_key=cfg.model.attn_dim_key,
            attn_dropout=cfg.model.attn_dropout,
            pos_dropout=cfg.model.pos_dropout,
            dropout_rate=cfg.model.dropout_rate,
            num_downsamples=cfg.model.num_downsamples,
            dim_divisible_by=cfg.model.dim_divisible_by,
        ),
        active_heads={"single": int(F)},
        mode="single_head_per_species",
        target_length=cfg.model.target_length,
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.optimizer.lr)
    for step, batch in enumerate(dl):
        out = model.step(batch)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        opt.step()
        if step % cfg.train.log_interval == 0:
            print(f"step {step} loss {out['loss'].item():.4f}")
        if step > 10:
            break


if __name__ == "__main__":
    main()
