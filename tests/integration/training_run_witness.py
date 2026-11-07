"""Observe one ``Training.run`` from the inside: a fit probe callback and a DDP rank script.

``FitProbe`` is added to a run through the public override hook
(``+callbacks.fit_probe._target_=tests.integration.training_run_witness.FitProbe``). It records
what the rank it runs on observed: placement, precision, the sample indices of every batch, the
loss and gradients of every step, and the network's parameters and buffers at fit start and at the
end of training (before the best checkpoint is restored). The acceptance tests read those files;
the probe asserts nothing itself, so the public path under test is not altered.

Run as ``python -m tests.integration.training_run_witness`` the module is the rank script of the
distributed acceptance case: it trains a reduced-width Enformer through ``Training.run`` with the
packaged ``trainer=ddp`` setup on ``--world-size`` devices and writes what the rank ends with.
Lightning launches the other ranks by re-running this same command, which is how a user's own
training script runs under ``trainer.devices=2``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import lightning as L
import torch
import torch.distributed as dist

PROBE_FILE = "probe-rank{rank}.json"
RESULT_FILE = "result-rank{rank}.json"
TENSOR_FILE = "tensors-rank{rank}.pt"
MODEL_CONFIG = "tiny_enformer"
TRACKS = ("track_c", "track_a", "track_b")  # unsorted, to expose reordering
INPUT_LENGTH, OUTPUT_BINS = 2048, 8


def network_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Parameters and buffers by first name, copied to the CPU (aliased submodules appear once)."""
    return {n: t.detach().to("cpu", copy=True) for n, t in [*module.named_parameters(), *module.named_buffers()]}


def _float(value: Any) -> float:
    return float(value.detach().float().cpu()) if isinstance(value, torch.Tensor) else float(value)


class FitProbe(L.Callback):
    """Record one rank's observations of a fit under ``output_dir``; see the module docstring.

    ``latest`` is the most recently constructed probe, for a test that runs the fit in-process and
    reads the recorded tensors from memory (``save_tensors=False`` then skips the ``.pt`` file).
    """

    latest: FitProbe | None = None

    def __init__(self, output_dir: str, save_tensors: bool = True) -> None:
        self.output_dir = Path(output_dir)
        self.save_tensors = save_tensors
        FitProbe.latest = self
        self.record: dict[str, Any] = {"train_batches": [], "val_batches": [], "losses": [], "grad_steps": []}
        self.tensors: dict[str, Any] = {"grads": []}

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        device = pl_module.device
        self.record.update(
            pid=os.getpid(),
            global_rank=trainer.global_rank,
            local_rank=trainer.local_rank,
            world_size=trainer.world_size,
            num_devices=trainer.num_devices,
            device=str(device),
            device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            strategy=type(trainer.strategy).__name__,
            precision=trainer.precision,
            backend=dist.get_backend() if dist.is_available() and dist.is_initialized() else None,
            network=type(pl_module.model).__name__,
        )
        self.tensors["state_start"] = network_state(pl_module.model)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def on_train_batch_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule, batch: Any, batch_idx: int
    ) -> None:
        self.record["train_batches"].append(batch["index"].tolist())

    def on_validation_batch_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        if not trainer.sanity_checking:
            self.record["val_batches"].append(batch["index"].tolist())

    def on_after_backward(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        # Under DDP the gradients are already all-reduced here, before the optimizer step.
        grads = {
            n: p.grad.detach().to("cpu", copy=True) for n, p in pl_module.model.named_parameters() if p.grad is not None
        }
        self.tensors["grads"].append(grads)
        self.record["grad_steps"].append(
            {
                "with_grad": sorted(grads),
                "finite": all(bool(torch.isfinite(g).all()) for g in grads.values()),
                "norm": float(torch.sqrt(sum(g.float().pow(2).sum() for g in grads.values()))) if grads else 0.0,
            }
        )

    def on_train_batch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        self.record["losses"].append(_float(loss))

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        # After the last optimizer step and the final validation, before the best checkpoint is restored.
        self.tensors["state_end"] = network_state(pl_module.model)
        self.record["global_step"] = trainer.global_step
        self.record["current_epoch"] = trainer.current_epoch
        device = pl_module.device
        self.record["peak_memory_mb"] = (
            torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
        )
        rank = trainer.global_rank
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.save_tensors:
            torch.save(self.tensors, self.output_dir / TENSOR_FILE.format(rank=rank))
        (self.output_dir / PROBE_FILE.format(rank=rank)).write_text(json.dumps(self.record, indent=1), encoding="utf-8")


def probe_overrides(output_dir: Path) -> list[str]:
    """Hydra overrides that add a ``FitProbe`` writing under ``output_dir`` to a ``Training``."""
    return [f"+callbacks.fit_probe._target_={__name__}.FitProbe", f"+callbacks.fit_probe.output_dir='{output_dir}'"]


def main(argv: list[str] | None = None) -> None:
    """One rank of the distributed acceptance fit; see the module docstring."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--store", required=True, help="Zarr store with a `fold_0` split")
    parser.add_argument("--conf", required=True, help=f"config directory holding model/{MODEL_CONFIG}.yaml")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--val-start", required=True, type=int, help="first validation row of the store")
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--cpu", action="store_true", help="Gloo ranks on the CPU in fp32 instead of CUDA ranks")
    args = parser.parse_args(argv)

    import regrex as rr
    import regrex.experiments as rexp

    out = args.output_dir
    data = rr.Data(args.store).select(species="human").split("fold_0")
    model = rr.Model(MODEL_CONFIG, config_dirs=[args.conf])
    overrides = [
        "~logger",
        "trainer=ddp",  # the packaged DDP setup: DDPStrategy, bf16-mixed, accelerator auto
        f"trainer.devices={args.world_size}",
        *(("trainer.accelerator=cpu", "trainer.precision=32") if args.cpu else ()),
        "trainer.enable_progress_bar=false",
        "trainer.enable_model_summary=false",
        "data.pin_memory=false",
        "matmul_precision=null",
        "callbacks.correlation_heatmap=null",
        "callbacks.visualize_tracks=null",
        *probe_overrides(out / "probe"),
    ]
    training = rexp.Training(
        model=model,
        data=data,
        task="profile_regression",
        max_epochs=1,
        batch_size=4,
        learning_rate=1e-3,
        num_workers=0,
        augment=[],
        output_dir=out / "run",
        config_dirs=[args.conf],
        overrides=overrides,
    )
    result = training.run()

    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    module, reloaded = model.module, result.load_model("best").module
    val = torch.as_tensor(data.seq()[args.val_start :])
    module.eval()
    reloaded.eval()
    with torch.no_grad():
        predictions, reloaded_predictions = module(val), reloaded(val)
    torch.save(
        {
            "state_final": network_state(module),
            "predictions": predictions,
            "reloaded_predictions": reloaded_predictions,
        },
        out / f"final-rank{rank}.pt",
    )
    record = {
        "pid": os.getpid(),
        "rank": rank,
        "world_size": dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1,
        "metrics": {name: _float(value) for name, value in result.metrics.items()},
        "loss": dict(result.config["loss"]),
        "best_checkpoint": str(result.best_checkpoint),
        "last_checkpoint": None if result.last_checkpoint is None else str(result.last_checkpoint),
        "artifacts": sorted(result.artifacts),
        "network": type(module).__name__,
        "target_names": list(module.target_names),
        "input_length": module.input_length,
        "output_bins": module.output_bins,
        "model_device": str(next(module.parameters()).device),
    }
    (out / RESULT_FILE.format(rank=rank)).write_text(json.dumps(record, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
