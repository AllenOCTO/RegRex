"""Saturation mutagenesis task."""

import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from enhancerdesigner.data.base import BaseSequenceData
from enhancerdesigner.inference_tasks._common import resolve_target_name
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def run_saturation_mutagenesis(
    model: BaseModel,
    seq_data: BaseSequenceData,
    cfg: DictConfig,
    output_dir: Path,
) -> None:
    """Run in-silico saturation mutagenesis (ISM) via tangermeme.

    For each sequence, every possible single-nucleotide substitution is
    evaluated and the per-position importance score is derived. Results are
    saved as .npy arrays and sequence logo plots.

    Args:
        model: Model implementing BaseModel.
        seq_data: Encoded sequences and optional metadata.
        cfg: Full inference config.
        output_dir: Directory for saved outputs.
    """
    from tangermeme.plot import plot_logo
    from tangermeme.saturation_mutagenesis import saturation_mutagenesis

    from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

    ism_cfg = cfg.saturation_mutagenesis
    target_idx = ism_cfg.get("target_idx", 0)
    n = min(ism_cfg.get("n_sequences", len(seq_data)), len(seq_data))
    batch_size = ism_cfg.get("batch_size", 8)
    hypothetical = ism_cfg.get("hypothetical", True)
    verbose = ism_cfg.get("verbose", True)
    device = str(seq_data.device)
    species = cfg.get("species", None)

    target_name = resolve_target_name(target_idx, getattr(model, "target_names", None), species)

    sequences = seq_data.integer_encoded[:n].to(device)
    onehot = indices_to_onehot(sequences).permute(0, 2, 1).to(device)  # (N, 4, L)

    seq_len = onehot.shape[2]
    ism_start, ism_end = _resolve_ism_window(ism_cfg, seq_len)

    logger.info("Running saturation mutagenesis on %d sequences (target %s: %s)", n, target_idx, target_name)

    wrapped = _ISMWrapper(model, target_idx, species).to(device)
    wrapped.eval()

    # Multi-GPU setup
    ism_devices = _resolve_devices(ism_cfg, device)
    if len(ism_devices) > 1:
        logger.info("Multi-GPU ISM: distributing %d sequences across %s", n, ism_devices)

    wrapped_per_device = {d: copy.deepcopy(wrapped).to(d).eval() for d in ism_devices}

    save_npy = ism_cfg.get("save_npy", True)
    save_logo = ism_cfg.get("save_logo", True)
    plot_region = ism_cfg.get("plot_region", None)

    def _ism_single(seq_idx: int, dev: str) -> tuple[int, torch.Tensor]:
        seq_oh = onehot[seq_idx : seq_idx + 1].to(dev)
        with torch.no_grad():
            a = saturation_mutagenesis(
                wrapped_per_device[dev],
                seq_oh,
                start=ism_start,
                end=ism_end,
                batch_size=batch_size,
                hypothetical=hypothetical,
                verbose=False,
                device=dev,
            )
        return seq_idx, a.cpu()[0]  # (4, L_window)

    results: dict[int, torch.Tensor] = {}
    with ThreadPoolExecutor(max_workers=len(ism_devices)) as pool:
        futures = {pool.submit(_ism_single, i, ism_devices[i % len(ism_devices)]): i for i in range(n)}
        with tqdm(total=n, desc="ISM sequences", disable=not verbose) as pbar:
            for fut in as_completed(futures):
                seq_idx, attr_i = fut.result()
                results[seq_idx] = attr_i
                pbar.update(1)

    for i in range(n):
        attr_i = results[i]  # (4, L_window)

        if save_npy:
            npy_path = output_dir / f"saturation_mutagenesis_{i}.npy"
            np.save(str(npy_path), attr_i.numpy().T)
            logger.info("Saved ISM scores for sequence %d to %s", i, npy_path)

        if save_logo:
            _save_ism_logo(attr_i, i, target_name, plot_region, output_dir, plot_logo, dpi=cfg.plot.dpi)

    logger.info("Saturation mutagenesis complete (%d sequences)", n)


def _resolve_ism_window(ism_cfg, seq_len: int) -> tuple[int, int]:
    """Resolve ISM window start/end from config."""
    cfg_start = ism_cfg.get("start", None)
    cfg_end = ism_cfg.get("end", None)
    if cfg_start is None and cfg_end is None:
        centre = seq_len // 2
        return max(0, centre - 5), min(seq_len, centre + 5)
    return (
        int(cfg_start) if cfg_start is not None else 0,
        int(cfg_end) if cfg_end is not None else -1,
    )


def _resolve_devices(ism_cfg, device: str) -> list[str]:
    """Resolve which devices to use for ISM."""
    cfg_devices = ism_cfg.get("devices", None)
    if cfg_devices is not None:
        return list(cfg_devices)
    if device.startswith("cuda") and torch.cuda.device_count() > 1:
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    return [device]


def _save_ism_logo(attr_i, i, target_name, plot_region, output_dir, plot_logo, *, dpi: int) -> None:
    """Save ISM sequence logo plot."""
    from tangermeme.plot import plot_logo as _plot_logo

    if plot_region is not None:
        start_bp, end_bp = int(plot_region[0]), int(plot_region[1])
        logo_slice = attr_i[:, start_bp:end_bp]
    else:
        logo_slice = attr_i

    fig, ax = plt.subplots(figsize=(max(10, logo_slice.shape[1] // 50), 3))
    _plot_logo(logo_slice, ax=ax)
    ax.set_title(f"ISM — sequence {i} — {target_name}", fontsize=11)
    ax.set_xlabel("Position (bp)")
    ax.set_ylabel("ISM score")
    fig.tight_layout()
    png_path = output_dir / f"saturation_mutagenesis_{i}.png"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved ISM logo for sequence %d to %s", i, png_path)


class _ISMWrapper(torch.nn.Module):
    """Wrapper for tangermeme saturation_mutagenesis compatibility."""

    def __init__(self, inner: BaseModel, ti: int, sp: str | None) -> None:
        super().__init__()
        self.inner = inner
        self.ti = ti
        self.sp = sp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 4, L) channels-first from tangermeme
        x_cl = x.permute(0, 2, 1)  # → (B, L, 4) channels-last
        out = self.inner.forward_onehot(x_cl, self.sp)
        if isinstance(out, dict):
            out = out[self.sp]
        return out.sum(dim=1)[:, self.ti : self.ti + 1]  # (B, 1)
