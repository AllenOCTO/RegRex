"""Execution checks use the loaded facts and the same supervised targets as the loss."""

from types import SimpleNamespace

import pytest
import torch

from regrex._config.requirements import RuleResult
from regrex.data.loading.augmentations import ReverseComplement
from regrex.training.batch_utils import process_single_batch
from regrex.training.execution import _batch_checks, _BatchContract, _finite_nonnegative, _require_built_fit
from tests.data.test_augmentations import _dataset


def test_unknown_deferred_requirement_is_not_silently_dropped():
    composition = SimpleNamespace(
        results=(RuleResult("requires.future", "UNKNOWN", "Needs a validator", cause="deferred"),),
        obligations=(),
    )
    with pytest.raises(NotImplementedError, match="requires.future"):
        _batch_checks(composition)


@pytest.mark.parametrize("outcome", ["FAIL", "UNKNOWN"])
def test_built_task_requirement_must_pass_even_when_binding_passes(outcome):
    composition = SimpleNamespace(
        rebind=lambda: SimpleNamespace(results=(RuleResult("binding.output_bins", "PASS", "Matches"),)),
        recheck=lambda: (RuleResult("requires.model.output", outcome, "Not a verified profile model"),),
    )
    with pytest.raises(ValueError, match="requires.model.output"):
        _require_built_fit(composition)


def test_fit_start_verifies_pairing_used_to_swap_target_channels():
    augmentation = ReverseComplement(p=1.0)
    source = _dataset(strand_pair=[1, 0, 2])

    class Dataset:
        input_length = source.input_length
        targets = source.targets
        specie_group = source.specie_group
        augmentations = [augmentation]
        species = "human"
        celltype_names = ["t_plus", "t_minus", "t_dot"]

        def __len__(self):
            return 1

    trainer = SimpleNamespace(datamodule=SimpleNamespace(train_dataset=Dataset(), val_dataset=Dataset()))
    module = SimpleNamespace(model=SimpleNamespace(target_names=list(Dataset.celltype_names)))
    _BatchContract({}, {}, strand_pairing=True).on_fit_start(trainer, module)
    target = torch.arange(12).reshape(4, 3)
    result = augmentation({"seq": torch.tensor([0, 1, 2, 3]), "target": target})
    torch.testing.assert_close(result["target"], target.flip(0)[:, [1, 0, 2]])


@pytest.mark.parametrize(
    "names", [["t_minus", "t_plus", "t_dot"], ["t_plus", "t_minus"], {"mouse": ["t_plus", "t_minus", "t_dot"]}]
)
def test_fit_start_requires_the_loaded_tracks_to_be_the_model_targets_in_order(names):
    class Dataset:
        species = "human"
        celltype_names = ["t_plus", "t_minus", "t_dot"]

        def __len__(self):
            return 1

    trainer = SimpleNamespace(datamodule=SimpleNamespace(train_dataset=Dataset(), val_dataset=Dataset()))
    module = SimpleNamespace(model=SimpleNamespace(target_names=names))
    with pytest.raises(ValueError, match=r"binding\.target_names"):
        _BatchContract({}, {}).on_fit_start(trainer, module)
    module.model.target_names = {"human": list(Dataset.celltype_names)}
    _BatchContract({}, {}).on_fit_start(trainer, module)  # species-keyed names resolve to the loaded species


class _Profile(torch.nn.Module):
    output_bins = 2
    bin_size = 2

    def forward(self, seq):
        return torch.ones(seq.size(0), self.output_bins, 2, device=seq.device)


@pytest.mark.parametrize("hook", ["on_train_batch_start", "on_validation_batch_start"])
@pytest.mark.parametrize("value", [float("nan"), -1.0])
@pytest.mark.parametrize("supervised", [False, True])
@pytest.mark.parametrize("crop_target", [False, True])
def test_content_mask_fallback_matches_loss_supervision(hook, value, supervised, crop_target):
    # The scored region is the central four bases, not the full eight-base input.
    batch = {
        "seq": torch.zeros(1, 8, dtype=torch.long),
        "content_mask": torch.tensor([[False, False, False, False, True, True, False, False]]),
        "target": torch.ones(1, 2, 2),
    }
    batch["target"][0, int(supervised), 0] = value
    if crop_target:
        flank = torch.full((1, 1, 2), float("nan"))
        batch["target"] = torch.cat((flank, batch["target"], flank), dim=1)
    model = _Profile()
    contract = _BatchContract({"targets.finite_nonnegative": _finite_nonnegative}, {})
    check = getattr(contract, hook)
    if supervised:
        with pytest.raises(ValueError, match="targets.finite_nonnegative"):
            check(None, SimpleNamespace(model=model), batch, 0)
    else:
        check(None, SimpleNamespace(model=model), batch, 0)
        loss, _, _, mask = process_single_batch(batch, model, torch.nn.MSELoss(), torch.device("cpu"))
        assert torch.isfinite(loss)
        torch.testing.assert_close(mask[:, :, 0], torch.tensor([[False, True]]))


def test_validation_crops_targets_and_requires_both_target_mask_and_content():
    """Explicit assay validity excludes a NaN bin; input support excludes a bin over fill."""
    batch = {
        "seq": torch.zeros(1, 8, dtype=torch.long),
        "content_mask": torch.ones(1, 8, dtype=torch.bool),
        "target": torch.tensor([[[float("nan"), -1.0], [1.0, 2.0], [float("nan"), -1.0], [-1.0, -1.0]]]),
        "target_mask": torch.tensor([[True, True, False, True]]),
    }
    model = _Profile()
    contract = _BatchContract({"targets.finite_nonnegative": _finite_nonnegative}, {})
    contract.on_train_batch_start(None, SimpleNamespace(model=model), batch, 0)
    loss, _, _, mask = process_single_batch(batch, model, torch.nn.MSELoss(), torch.device("cpu"))
    assert torch.isfinite(loss)
    torch.testing.assert_close(mask[:, :, 0], torch.tensor([[True, False]]))

    # The store marks bin 1 valid, but its input is all fill: no content supports it.
    batch["content_mask"][:, 2:4] = False
    contract.on_train_batch_start(None, SimpleNamespace(model=model), batch, 0)  # nothing left to check
    _, _, _, mask = process_single_batch(batch, model, torch.nn.MSELoss(), torch.device("cpu"))
    assert not mask.any()
