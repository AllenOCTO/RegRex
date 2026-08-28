"""On-device target-processing application inside the batch processors.

Verifies that a per-species pipeline is applied after targets reach the device, that
``target_pipeline=None`` is a behavioral no-op, that masked bins are preserved through
the transform, and that each species gets its own pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from regrex.data.target_processing import TargetPipeline
from regrex.data.target_transforms import BorzoiSquashedScale, SoftClipParams
from regrex.training.batch_utils import process_finetune_batch, process_multi_batch, process_single_batch
from regrex.utils.sequence_encoding import NUM_BASES

DEVICE = torch.device("cpu")
BIN_SIZE = 32


def _scale_pipeline(track_names: Sequence[str], scale_start: float, scale_end: float) -> TargetPipeline:
    """A per-track Borzoi squashed-scale pipeline with a track-varying scale."""
    c = len(track_names)
    params = SoftClipParams(
        clip=torch.full((c,), 64.0, dtype=torch.float64),
        clip_soft=torch.full((c,), 8.0, dtype=torch.float64),
        scale=torch.linspace(scale_start, scale_end, c, dtype=torch.float64),
        power=torch.ones(c, dtype=torch.float64),
        sum_stat=("mean",) * c,
        track_names=tuple(track_names),
    )
    return TargetPipeline([BorzoiSquashedScale(params)])


class _TinyModel(torch.nn.Module):
    """Minimal model returning a fixed-shape output; multi-species returns a dict."""

    def __init__(self, output_bins: int, num_tracks: int, species: list[str] | None = None) -> None:
        super().__init__()
        self.output_bins = output_bins
        self.num_tracks = num_tracks
        self.bin_size = BIN_SIZE
        self._species = species
        self.target_names = [f"t{i}" for i in range(num_tracks)]
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, seq: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        out = torch.zeros(seq.size(0), self.output_bins, self.num_tracks) + self.p
        if self._species is None:
            return out
        return {sp: out.clone() for sp in self._species}


class _TinyFinetuneModel(torch.nn.Module):
    """Minimal HeadAdapterWrapper-compatible model that records its loss target."""

    def __init__(self, output_bins: int, num_tracks: int) -> None:
        super().__init__()
        self.output_bins = output_bins
        self.num_tracks = num_tracks
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.loss_target: torch.Tensor | None = None

    def forward(self, seq: torch.Tensor, target: torch.Tensor | None = None) -> torch.Tensor:
        if target is not None:
            self.loss_target = target.detach().clone()
            return target.mean() + self.p
        return torch.zeros(seq.size(0), self.output_bins, self.num_tracks, device=seq.device) + self.p


def _single_batch(bins: int, tracks: int, with_mask: bool = False) -> dict[str, torch.Tensor]:
    length = bins * BIN_SIZE
    batch: dict[str, torch.Tensor] = {
        "seq": torch.randint(0, NUM_BASES, (2, length)),
        "target": torch.rand(2, bins, tracks) * 40.0,
        "content_mask": torch.ones(2, length, dtype=torch.bool),
    }
    if with_mask:
        batch["target_mask"] = torch.ones(2, bins, dtype=torch.bool)
    return batch


def test_null_pipeline_is_behavioral_noop() -> None:
    """target_pipeline=None leaves targets and masks identical to the raw path."""
    model = _TinyModel(output_bins=8, num_tracks=3)
    loss = torch.nn.PoissonNLLLoss(log_input=False)
    batch = _single_batch(bins=8, tracks=3, with_mask=True)

    _, _, target, mask = process_single_batch(batch, model, loss, DEVICE, target_pipeline=None)

    torch.testing.assert_close(target, batch["target"], rtol=0.0, atol=0.0)
    expected_mask = batch["target_mask"].unsqueeze(-1).expand(2, 8, 3)
    torch.testing.assert_close(mask, expected_mask.bool())


def test_pipeline_transforms_single_batch_target() -> None:
    """A pipeline transforms the returned target; the null path does not."""
    model = _TinyModel(output_bins=8, num_tracks=3)
    loss = torch.nn.PoissonNLLLoss(log_input=False)
    batch = _single_batch(bins=8, tracks=3, with_mask=True)
    pipeline = _scale_pipeline(model.target_names, 0.5, 1.5)

    _, _, target, _ = process_single_batch(batch, model, loss, DEVICE, target_pipeline=pipeline)

    torch.testing.assert_close(target, pipeline.forward(batch["target"]), rtol=0.0, atol=0.0)
    assert not torch.allclose(target, batch["target"])


def test_masked_bins_preserved_through_single_batch() -> None:
    """Invalid bins keep their source fill value; valid bins are transformed."""
    model = _TinyModel(output_bins=8, num_tracks=3)
    loss = torch.nn.PoissonNLLLoss(log_input=False)
    batch = _single_batch(bins=8, tracks=3, with_mask=True)
    valid = batch["target_mask"].clone()
    valid[0, 1] = False
    valid[1, 6] = False
    batch["target_mask"] = valid
    sentinel = -99.0
    batch["target"][~valid] = sentinel
    raw = batch["target"].clone()
    pipeline = _scale_pipeline(model.target_names, 0.5, 1.5)

    _, _, target, _ = process_single_batch(batch, model, loss, DEVICE, target_pipeline=pipeline)

    torch.testing.assert_close(target[~valid], raw[~valid], rtol=0.0, atol=0.0)
    # forward is elementwise; transform a non-negative copy to get the expected valid bins.
    clean = raw.clone()
    clean[~valid] = 0.0
    torch.testing.assert_close(target[valid], pipeline.forward(clean)[valid], rtol=0.0, atol=0.0)


def test_pipeline_transforms_finetune_loss_and_metric_targets() -> None:
    """The internal-loss path and returned metric target share transformed values."""
    bins = 8
    tracks = 3
    model = _TinyFinetuneModel(output_bins=bins, num_tracks=tracks)
    batch = _single_batch(bins=bins, tracks=tracks, with_mask=True)
    batch["seq"] = torch.randint(0, NUM_BASES, (2, bins * 128))
    batch["content_mask"] = torch.ones_like(batch["seq"], dtype=torch.bool)
    valid = batch["target_mask"]
    valid[0, 2] = False
    sentinel = -99.0
    batch["target"][~valid] = sentinel
    raw = batch["target"].clone()
    pipeline = _scale_pipeline([f"t{i}" for i in range(tracks)], 0.5, 1.5)

    loss, _, target, _ = process_finetune_batch(
        batch,
        model,
        torch.nn.PoissonNLLLoss(log_input=False),
        DEVICE,
        target_pipeline=pipeline,
    )

    assert model.loss_target is not None
    torch.testing.assert_close(model.loss_target, target)
    torch.testing.assert_close(loss, target.mean())
    torch.testing.assert_close(target[~valid], raw[~valid], rtol=0.0, atol=0.0)


def test_per_species_pipelines_are_applied_independently() -> None:
    """Each species is transformed by its own pipeline; unlisted species stay raw."""
    species = ["human", "mouse", "rat"]
    model = _TinyModel(output_bins=8, num_tracks=3, species=species)
    loss = torch.nn.PoissonNLLLoss(log_input=False)

    batch_dict = {sp: _single_batch(bins=8, tracks=3) for sp in species}
    raw = {sp: batch_dict[sp]["target"].clone() for sp in species}

    human_pipeline = _scale_pipeline(model.target_names, 0.5, 1.5)
    mouse_pipeline = _scale_pipeline(model.target_names, 2.0, 3.0)
    # "rat" intentionally has no pipeline.
    pipelines = {"human": human_pipeline, "mouse": mouse_pipeline}

    _, _, targets, _ = process_multi_batch(batch_dict, model, loss, DEVICE, species, target_pipelines=pipelines)

    torch.testing.assert_close(targets["human"], human_pipeline.forward(raw["human"]), rtol=0.0, atol=0.0)
    torch.testing.assert_close(targets["mouse"], mouse_pipeline.forward(raw["mouse"]), rtol=0.0, atol=0.0)
    torch.testing.assert_close(targets["rat"], raw["rat"], rtol=0.0, atol=0.0)
    # Distinct pipelines produce distinct target spaces for the same raw input.
    assert not torch.allclose(human_pipeline.forward(raw["human"]), mouse_pipeline.forward(raw["human"]))
