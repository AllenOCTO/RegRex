"""Validation plots must use the same mask-aware predictions as loss and metrics."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from regrex.models.base import ModelConstraints
from regrex.training.batch_utils import process_multi_batch, process_single_batch
from regrex.training.callbacks.visualize_tracks import VisualizeTracksCallback
from regrex.utils.sequence_encoding import N_INDEX, PADDING_INDEX
from tests.data.test_target_alignment import ProfileStub
from tests.training.test_checkpoint_resume import _selected_module


@pytest.mark.parametrize("mask_source", ["explicit", "fallback", "all"])
@pytest.mark.parametrize("autocast", [False, True])
def test_plot_predictions_match_validation_step(mask_source, autocast):
    module = _selected_module(["C", "A"]).eval()
    with torch.no_grad():
        module.model.base_model.first_conv.weight.fill_(1.0)
        module.model.base_model.output_linear.weight.fill_(1.0)
        module.model.base_model.output_linear.bias.zero_()
    seq = torch.zeros(1, 16, dtype=torch.long)
    mask = torch.ones_like(seq, dtype=torch.bool)
    if mask_source != "all":
        mask[:, :4] = False
        mask[:, -4:] = False
        seq[~mask] = N_INDEX if mask_source == "explicit" else PADDING_INDEX
    batch = {"seq": seq, "target": torch.arange(3.0).view(1, 3, 1).expand(1, 3, 2)}
    if mask_source != "fallback":
        batch["content_mask"] = mask

    # Record the actual metric inputs from validation_step, rather than a separate forward.
    metric = _RecordingMetric()
    module.val_metrics.append(metric)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast), patch.object(module, "log"):
        module.validation_step(batch, 0)
    trainer = SimpleNamespace(current_epoch=0)
    callback = VisualizeTracksCallback(n_samples=1)
    callback.on_validation_epoch_start(trainer, module)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        callback.on_validation_batch_end(trainer, module, None, batch, 0)
    sample = callback.sample_data[0]
    torch.testing.assert_close(torch.from_numpy(sample["output"]), metric.predictions[0].float())
    torch.testing.assert_close(torch.from_numpy(sample["target"]), metric.targets[0])
    torch.testing.assert_close(torch.from_numpy(sample["mask"]), metric.masks[0])
    if mask_source != "all":
        assert not torch.allclose(metric.predictions.float(), module(seq))


class _RecordingMetric(torch.nn.Module):
    def update(self, predictions, targets, mask):
        self.predictions = predictions.detach().clone()
        self.targets = targets.detach().clone()
        self.masks = mask.detach().clone()


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("aligned", [False, True])
def test_plot_uses_training_coordinate_contract(multi, aligned):
    model = ProfileStub(output_bins=4, multi=multi)
    module = SimpleNamespace(
        mode="multi-species" if multi else "single-species",
        species=["human"],
        device=torch.device("cpu"),
        model=model,
    )
    batch = {
        "seq": torch.zeros(1, 2048, dtype=torch.long),
        "content_mask": torch.ones(1, 2048, dtype=torch.bool),
        "target": torch.arange(14.0).reshape(1, 7, 2),
        "target_coordinates": torch.tensor([[2048, 512, 1408, 128] if aligned else [2048, 576, 1472, 128]]),
    }
    trainer = SimpleNamespace(current_epoch=0)
    callback = VisualizeTracksCallback(n_samples=1)
    callback.on_validation_epoch_start(trainer, module)
    if not aligned:
        with pytest.raises(ValueError, match="bin origins"):
            callback.on_validation_batch_end(trainer, module, None, {"human": batch} if multi else batch, 0)
        return
    callback.on_validation_batch_end(trainer, module, None, {"human": batch} if multi else batch, 0)
    samples = callback.sample_data["human"] if multi else callback.sample_data
    torch.testing.assert_close(torch.from_numpy(samples[0]["target"]), batch["target"][0, 2:6])


class _SpeciesModel(torch.nn.Module):
    consumes_content_mask = True
    constraints = ModelConstraints("scalar", bin_size=1)
    bin_size = 1

    def forward(self, seq, content_mask=None):
        from regrex.models.pooling import masked_mean

        values = seq.float().unsqueeze(-1)
        out = (
            values.mean(dim=1, keepdim=True)
            if content_mask is None
            else masked_mean(values, content_mask.unsqueeze(-1), dim=1, keepdim=True)
        )
        return {"human": out, "mouse": out * 2}


class _SpeciesModule(torch.nn.Module):
    mode = "multi-species"
    species = ["human", "mouse"]
    device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.model = _SpeciesModel()

    def forward(self, seq):
        return self.model(seq)


def test_multispecies_plot_predictions_match_batch_processor():
    module = _SpeciesModule().eval()
    batch = {
        sp: {
            "seq": torch.tensor([[N_INDEX, 1, 1, N_INDEX]]),
            "content_mask": torch.tensor([[False, True, True, False]]),
            "target": torch.arange(3.0).view(1, 3, 1),
        }
        for sp in module.species
    }
    _, outputs, targets, _ = process_multi_batch(batch, module.model, torch.nn.MSELoss(), module.device, module.species)
    trainer = SimpleNamespace(current_epoch=0)
    callback = VisualizeTracksCallback(n_samples=1)
    callback.on_validation_epoch_start(trainer, module)
    callback.on_validation_batch_end(trainer, module, None, batch, 0)
    for sp in module.species:
        sample = callback.sample_data[sp][0]
        torch.testing.assert_close(torch.from_numpy(sample["output"]), outputs[sp][0])
        torch.testing.assert_close(torch.from_numpy(sample["target"]), targets[sp][0])


def test_plot_and_validation_reject_invalid_mask_shape():
    module = _selected_module(["C", "A"]).eval()
    batch = {
        "seq": torch.zeros(1, 16, dtype=torch.long),
        "target": torch.ones(1, 1, 2),
        "content_mask": torch.ones(1, 8, dtype=torch.bool),
    }
    trainer = SimpleNamespace(current_epoch=0)
    callback = VisualizeTracksCallback(n_samples=1)
    callback.on_validation_epoch_start(trainer, module)
    with pytest.raises(ValueError, match="content_mask shape"):
        process_single_batch(batch, module.model, module.loss_fn, module.device)
    with pytest.raises(ValueError, match="content_mask shape"):
        callback.on_validation_batch_end(trainer, module, None, batch, 0)


@pytest.mark.parametrize("mode", ["single-species", "multi-species"])
def test_plot_rejects_output_type_inconsistent_with_species_mode(mode: str) -> None:
    module = SimpleNamespace(
        mode=mode,
        species=["human"],
        device=torch.device("cpu"),
        model=_SpeciesModel() if mode == "single-species" else torch.nn.Identity(),
    )
    batch = {
        "seq": torch.zeros(1, 4, dtype=torch.long),
        "target": torch.ones(1, 1, 1),
        "content_mask": torch.ones(1, 4, dtype=torch.bool),
    }
    trainer = SimpleNamespace(current_epoch=0)
    callback = VisualizeTracksCallback(n_samples=1)
    callback.on_validation_epoch_start(trainer, module)
    if mode == "single-species":
        with pytest.raises(AssertionError, match="Single-species model must return a tensor"):
            callback.on_validation_batch_end(trainer, module, None, batch, 0)
    else:
        with pytest.raises(AssertionError, match="Multi-species model must return a species-keyed mapping"):
            callback.on_validation_batch_end(trainer, module, None, {"human": batch}, 0)
