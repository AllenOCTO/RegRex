"""Input support for pooled and binned predictions follows recorded geometry, not shape or bases."""

import lightning as L
import pytest
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Sampler

from regrex.losses.poisson_multinomial import PoissonMultinomial
from regrex.models.dilated_cnn import DilatedCNN
from regrex.models.lightning_module import BaseLightningModule
from regrex.training.batch_utils import (
    compute_masked_loss,
    prepare_targets,
    process_single_batch,
    supervised_weighted_mean,
    support_mask_from_content,
)
from regrex.training.metrics import MulticlassAUROCMetric, PearsonCorrAcrossBatchPerTarget
from regrex.utils.sequence_encoding import N_INDEX, PADDING_INDEX

# Eight positions 0..7. A one-bin crop of eight 1 bp bins selects position 3
# (``center_crop_bins_to_bp(8, 1, 1) == (3, 4)``). ``X`` is content, ``.`` is fill.
CENTRE = 3
POSITIONS = {
    "right fill, centre content XXXX....": "XXXX....",
    "left fill, centre fill     ....XXXX": "....XXXX",
    "centre base only           ...X....": "...X....",
    "first base only            X.......": "X.......",
    "all fill                   ........": "........",
}
SCALAR_SUPPORT = {name: "X" in pattern for name, pattern in POSITIONS.items()}
ONE_BIN_PROFILE_SUPPORT = {name: pattern[CENTRE] == "X" for name, pattern in POSITIONS.items()}


def content(pattern: str) -> torch.Tensor:
    return torch.tensor([[c == "X" for c in pattern]])


def supervised(pattern: str, geometry, *, output_bins: int = 1, target_mask=None) -> torch.Tensor:
    target = torch.zeros(1, output_bins, 2)
    _, mask = prepare_targets(
        target, target_mask, content(pattern), output_bins=output_bins, bin_size=1, output_geometry=geometry
    )
    assert mask.shape == target.shape and mask.dtype == torch.bool and mask.is_contiguous()
    return mask[0, :, 0]


@pytest.mark.parametrize("name", list(POSITIONS))
def test_pooled_scalar_is_supported_by_any_content(name):
    assert bool(supervised(POSITIONS[name], "scalar")) is SCALAR_SUPPORT[name]


@pytest.mark.parametrize("name", list(POSITIONS))
def test_one_bin_profile_is_supported_by_its_own_bin(name):
    """A one-bin profile at ``bin_size=1`` covers its own central base only; it is not a pooled scalar."""
    assert bool(supervised(POSITIONS[name], "profile")) is ONE_BIN_PROFILE_SUPPORT[name]


def test_one_bin_output_without_declared_geometry_is_refused():
    with pytest.raises(ValueError, match="ModelConstraints"):
        supervised("XXXXXXXX", None)


def test_multi_bin_output_without_declared_geometry_keeps_the_profile_rule():
    torch.testing.assert_close(supervised("XXXX....", None, output_bins=2), torch.tensor([True, False]))  # bins 3, 4


def test_scalar_geometry_predicts_one_bin():
    with pytest.raises(ValueError, match="output_bins=2"):
        support_mask_from_content(content("XXXXXXXX"), output_bins=2, bin_size=1, output_geometry="scalar")


def test_support_comes_from_recorded_geometry_not_nucleotides():
    """The same bases are fill or content depending only on the recorded mask."""
    model = _tiny_dilated_cnn()
    seq = torch.full((1, 16), N_INDEX, dtype=torch.long)  # biological N everywhere
    batch = {"seq": seq, "target": torch.ones(1, 1, 2), "content_mask": torch.ones(1, 16, dtype=torch.bool)}
    *_, mask = process_single_batch(batch, model, torch.nn.MSELoss(), torch.device("cpu"))
    assert mask.all()
    batch["content_mask"] = torch.zeros(1, 16, dtype=torch.bool)
    *_, mask = process_single_batch(batch, model, torch.nn.MSELoss(), torch.device("cpu"))
    assert not mask.any()
    batch["seq"] = torch.full((1, 16), PADDING_INDEX, dtype=torch.long)
    batch["content_mask"] = torch.ones(1, 16, dtype=torch.bool)
    *_, mask = process_single_batch(batch, model, torch.nn.MSELoss(), torch.device("cpu"))
    assert mask.all()


def test_assay_validity_and_input_support_are_both_required():
    valid, invalid = torch.tensor([[True]]), torch.tensor([[False]])
    assert bool(supervised("XXXX....", "scalar", target_mask=valid))
    assert not bool(supervised("XXXX....", "scalar", target_mask=invalid))  # the store marks the value invalid
    assert not bool(supervised("........", "scalar", target_mask=valid))  # nothing supports the valid value


def test_real_pooled_model_loss_covers_exactly_the_supported_rows():
    """Through the real DilatedCNN: rows with fill at the centre are supervised, an all-fill NaN row is not."""
    model = _tiny_dilated_cnn()
    patterns = ["XXXXXXXXXXXXXXXX", "XXXXXXXX........", "........XXXXXXXX", "............XXXX", "................"]
    expected_rows = torch.tensor([True, True, True, True, False])  # by hand: any content, not the centre base
    content_mask = torch.cat([content(p) for p in patterns])
    seq = torch.randint(0, 4, (5, 16))
    target = torch.arange(10, dtype=torch.float32).reshape(5, 1, 2)
    target[4] = float("nan")  # the all-fill row carries an invalid value and must never reach the loss
    batch = {"seq": seq, "target": target, "content_mask": content_mask}
    loss, output, _, mask = process_single_batch(batch, model, torch.nn.MSELoss(), torch.device("cpu"))
    torch.testing.assert_close(mask[:, 0, 0], expected_rows)
    with torch.no_grad():
        prediction = model(seq, content_mask=content_mask)
    torch.testing.assert_close(output, prediction)
    expected = ((prediction - target)[expected_rows] ** 2).mean()
    torch.testing.assert_close(loss, expected)
    centre = torch.tensor([p[7] == "X" for p in patterns])  # center_crop_bins_to_bp(16, 1, 1) == (7, 8)
    assert not torch.isclose(((prediction - target)[centre] ** 2).mean(), expected)
    # Support is a fact about the data, but every supervised row here must also be one the
    # model can see: changing a content base moves its prediction. (DilatedCNN crops its
    # receptive-field margin before pooling and refuses rows whose content lies only there;
    # see test_content_hidden_in_the_cropped_margin_is_refused.)
    for row in torch.nonzero(expected_rows).flatten().tolist():
        mutated = seq.clone()
        base = patterns[row].index("X") + patterns[row].count("X") // 2
        mutated[row, base] = (mutated[row, base] + 1) % 4
        with torch.no_grad():
            moved = model(mutated, content_mask=content_mask)[row]
        assert not torch.allclose(moved, prediction[row]), f"row {row} prediction ignores its content"


def test_batch_with_nothing_supervised_contributes_zero_loss(caplog):
    """An all-fill batch marked valid by the store yields a finite zero loss, not NaN."""
    model = _tiny_dilated_cnn().train()
    batch = {
        "seq": torch.randint(0, 4, (2, 16)),
        "target": torch.ones(2, 1, 2),
        "content_mask": torch.zeros(2, 16, dtype=torch.bool),
        "target_mask": torch.ones(2, 1, dtype=torch.bool),
    }
    with caplog.at_level("WARNING"):
        loss, _, _, mask = process_single_batch(batch, model, torch.nn.MSELoss(), torch.device("cpu"))
    assert not mask.any()
    torch.testing.assert_close(loss, torch.tensor(0.0))
    assert loss.requires_grad, "the zero loss must keep the graph so every rank steps"
    loss.backward()
    assert "No supervised values in this batch" in caplog.text


def test_nothing_supervised_stays_zero_with_non_finite_predictions():
    """The zero-loss fallback must not read excluded predictions: NaN * 0 would be NaN."""
    output = torch.full((2, 4, 1), float("nan"), requires_grad=True)
    mask = torch.zeros(2, 4, 1, dtype=torch.bool)
    loss = compute_masked_loss(torch.nn.MSELoss(), output, torch.zeros(2, 4, 1), mask)
    torch.testing.assert_close(loss, torch.tensor(0.0))
    loss.backward()
    assert output.grad is not None and torch.isfinite(output.grad).all()


def test_logged_multi_species_loss_is_weighted_by_supervised_count():
    """8 human values at loss 1 and 2 mouse values at loss 5 average to 1.8, not 3."""
    losses = {"human": torch.tensor(1.0), "mouse": torch.tensor(5.0)}
    torch.testing.assert_close(supervised_weighted_mean(losses, {"human": 8, "mouse": 2}), torch.tensor(1.8))
    torch.testing.assert_close(supervised_weighted_mean(losses, {"human": 0, "mouse": 0}), torch.tensor(0.0))


@pytest.mark.parametrize("prefix", ["train", "val"])
@pytest.mark.parametrize("coefficient", [0.0, 0.2])
def test_multi_species_step_adds_regularization_once_without_changing_data_loss_logs(monkeypatch, prefix, coefficient):
    import regrex.models.lightning_module as lightning_module

    module = BaseLightningModule(
        mode="single-species",
        species="test",
        target_names=["a", "b"],
        model_config={},
        optimizer_config={},
        scheduler_config=None,
        loss_fn_config=None,
        learning_rate=1e-3,
        train_metrics_config=[],
        val_metrics_config=[],
        network=_tiny_dilated_cnn(),
        loss_fn=torch.nn.MSELoss(),
        regularization_config={"l2": {"kernels": coefficient}},
    )
    module.val_metrics_per_species = torch.nn.ModuleDict(
        {"human": torch.nn.ModuleList(), "mouse": torch.nn.ModuleList()}
    )
    module.species = ["human", "mouse"]
    module.train_metrics_per_species = torch.nn.ModuleDict(
        {"human": torch.nn.ModuleList(), "mouse": torch.nn.ModuleList()}
    )
    penalty = module.regularization(module.model)
    masks = {"human": torch.ones(8, 1, 1, dtype=torch.bool), "mouse": torch.ones(2, 1, 1, dtype=torch.bool)}
    canned = ({"human": torch.tensor(1.0), "mouse": torch.tensor(5.0)}, {}, {}, masks)
    monkeypatch.setattr(lightning_module, "process_multi_batch", lambda *args: canned)
    logged: dict[str, tuple[torch.Tensor, int]] = {}
    monkeypatch.setattr(module, "log", lambda name, value, **kw: logged.__setitem__(name, (value, kw["batch_size"])))
    returned = module._multi_species_step({}, prefix)
    torch.testing.assert_close(returned, torch.tensor(3.0) + penalty)
    torch.testing.assert_close(logged[f"{prefix}__regularization_loss"][0], penalty)
    value, weight = logged[f"{prefix}__loss"]
    torch.testing.assert_close(value, torch.tensor(1.8))
    assert weight == 10
    assert logged[f"{prefix}__loss__human"][1] == 8 and logged[f"{prefix}__loss__mouse"][1] == 2
    if coefficient:
        returned.backward()
        kernel = module.model.first_conv.weight
        torch.testing.assert_close(kernel.grad, 2 * coefficient * kernel)


@pytest.mark.parametrize("prefix", ["train", "val"])
def test_single_species_objective_keeps_data_loss_and_penalty_separate(monkeypatch, prefix):
    model = _tiny_dilated_cnn()
    module = BaseLightningModule(
        mode="single-species",
        species="test",
        target_names=["a", "b"],
        model_config={},
        optimizer_config={},
        scheduler_config=None,
        loss_fn_config=None,
        learning_rate=1e-3,
        train_metrics_config=[],
        val_metrics_config=[],
        network=model,
        loss_fn=torch.nn.MSELoss(),
        regularization_config={"l2": {"kernels": 0.2}},
    )
    batch = {
        "seq": torch.zeros(2, 16, dtype=torch.long),
        "target": torch.ones(2, 1, 2),
        "content_mask": torch.ones(2, 16, dtype=torch.bool),
    }
    data_loss, *_ = process_single_batch(batch, model, module.loss_fn, torch.device("cpu"))
    penalty = module.regularization(model)
    expected_gradients = torch.autograd.grad(data_loss + penalty, tuple(model.parameters()))
    logged = {}
    monkeypatch.setattr(module, "log", lambda name, value, **kw: logged.__setitem__(name, value))
    result = module.training_step(batch, 0) if prefix == "train" else module.validation_step(batch, 0)
    torch.testing.assert_close(logged[f"{prefix}__loss"], data_loss)
    torch.testing.assert_close(logged[f"{prefix}__regularization_loss"], penalty)
    torch.testing.assert_close(result, data_loss + penalty)
    result.backward()
    for parameter, expected in zip(model.parameters(), expected_gradients, strict=True):
        torch.testing.assert_close(parameter.grad, expected)


def test_excluded_invalid_targets_do_not_poison_a_structured_loss():
    """A structure-aware loss receives the full window; excluded NaN targets must not reach its arithmetic."""
    output = torch.rand(1, 4, 1, requires_grad=True)
    target = torch.tensor([[[1.0], [2.0], [float("nan")], [3.0]]])
    mask = torch.tensor([[[True], [True], [False], [True]]])
    loss = compute_masked_loss(PoissonMultinomial(), output, target, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert output.grad is not None and torch.isfinite(output.grad).all()


def test_excluded_invalid_predictions_do_not_poison_a_structured_loss():
    """A model may leave excluded bins undefined; such predictions must not reach the loss arithmetic."""
    output = torch.tensor([[[0.5], [1.5], [float("nan")], [2.5]]], requires_grad=True)
    target = torch.tensor([[[1.0], [2.0], [0.0], [3.0]]])
    mask = torch.tensor([[[True], [True], [False], [True]]])
    loss = compute_masked_loss(PoissonMultinomial(), output, target, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert output.grad is not None and torch.isfinite(output.grad).all()


def test_content_hidden_in_the_cropped_margin_is_refused():
    """The tiny DilatedCNN crops two bases per side; content only there is supported by the data yet invisible."""
    model = _tiny_dilated_cnn()
    content_mask = torch.cat([content(p) for p in ["XX..............", "XXX.............", "................"]])
    seq = torch.randint(0, 4, (3, 16))
    with pytest.raises(ValueError, match=r"Rows \[0\] have content only in the receptive-field margin"):
        model(seq, content_mask=content_mask)
    model(seq[1:], content_mask=content_mask[1:])  # a visible row and an all-fill row both pass


class _Rows(Dataset):
    def __init__(self, seq: torch.Tensor, target: torch.Tensor, content_mask: torch.Tensor) -> None:
        self.seq, self.target, self.content_mask = seq, target, content_mask

    def __len__(self) -> int:
        return self.seq.size(0)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"seq": self.seq[i], "target": self.target[i], "content_mask": self.content_mask[i]}


class _EveryOtherRowForThisRank(Sampler):
    """Rank ``r`` of two draws rows ``r, r + 2, ...``; resolved at iteration time, inside the rank."""

    def __init__(self, n: int) -> None:
        self.n = n

    def __iter__(self):
        return iter(range(dist.get_rank(), self.n, 2))

    def __len__(self) -> int:
        return self.n // 2


def test_epoch_validation_loss_is_the_mean_over_supervised_values_not_rows():
    """Three batches of 8 rows: fully supervised, 2 supervised + 6 fill, all fill. Lightning must weight
    them 16 : 4 : 0 (supervised values), not 8 : 8 : 8 (rows)."""
    model = _tiny_dilated_cnn()
    patterns = ["XXXXXXXXXXXXXXXX"] * 8 + ["XXXXXXXX........"] * 2 + ["................"] * 14
    content_mask = torch.cat([content(p) for p in patterns])
    torch.manual_seed(1)
    seq = torch.randint(0, 4, (24, 16))
    target = torch.randn(24, 1, 2)
    supported = content_mask.any(dim=1)
    with torch.no_grad():
        squared_error = (model(seq, content_mask=content_mask) - target) ** 2
    expected = squared_error[supported].mean()
    per_batch = torch.stack([squared_error[i : i + 8][supported[i : i + 8]].mean() for i in (0, 8)])
    row_weighted = per_batch.sum() / 3  # equal batch weights; the all-fill batch contributes a zero loss
    assert not torch.isclose(expected, row_weighted), "test data must separate the two weightings"

    module = BaseLightningModule(
        mode="single-species",
        species="test",
        target_names=["a", "b"],
        model_config={},
        optimizer_config={},
        scheduler_config=None,
        loss_fn_config=None,
        learning_rate=1e-3,
        train_metrics_config=[],
        val_metrics_config=[],
        network=model,
        loss_fn=torch.nn.MSELoss(),
    )
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    (result,) = trainer.validate(
        module, dataloaders=DataLoader(_Rows(seq, target, content_mask), batch_size=8), verbose=False
    )
    torch.testing.assert_close(torch.tensor(result["val__loss"]), expected)


def _tiny_dilated_cnn() -> DilatedCNN:
    torch.manual_seed(0)
    return DilatedCNN(
        input_length=16,
        num_classes=2,
        target_names=["a", "b"],
        output_bins=1,
        first_conv_filters=2,
        first_conv_filter_size=3,
        first_conv_pool=None,
        first_conv_activation=None,
        first_conv_normalization=None,
        first_conv_dropout=None,
        n_dil_layers=1,
        num_filters=2,
        filter_size=3,
        activation=None,
        normalization=None,
        dropout=None,
        output_activation=None,
        dense_bias=True,
    ).eval()


def test_epoch_train_metric_is_weighted_by_supervised_rows_not_batch_rows():
    """Two training batches of 8 rows: fully supervised, then 2 supervised + 6 all-fill. The per-batch
    metric covers only supervised rows, so Lightning must weight the batches 8 : 2, not 8 : 8."""
    model = _tiny_dilated_cnn()
    patterns = ["XXXXXXXXXXXXXXXX"] * 8 + ["XXXXXXXX........"] * 2 + ["................"] * 6
    content_mask = torch.cat([content(p) for p in patterns])
    torch.manual_seed(3)
    seq = torch.randint(0, 4, (16, 16))
    target = torch.randn(16, 1, 2)
    supported = content_mask.any(dim=1)
    with torch.no_grad():
        pred = model(seq, content_mask=content_mask)

    def batch_value(lo: int, hi: int) -> torch.Tensor:
        metric = PearsonCorrAcrossBatchPerTarget()
        keep = supported[lo:hi]
        metric.update(pred[lo:hi][keep], target[lo:hi][keep])
        return metric.compute().mean()

    first, second = batch_value(0, 8), batch_value(8, 16)
    expected = (8 * first + 2 * second) / 10
    row_weighted = (first + second) / 2
    assert not torch.isclose(expected, row_weighted), "test data must separate the two weightings"

    module = BaseLightningModule(
        mode="single-species",
        species="test",
        target_names=["a", "b"],
        model_config={},
        optimizer_config={"_target_": "torch.optim.AdamW"},
        scheduler_config=None,
        loss_fn_config=None,
        learning_rate=0.0,  # keeps the weights fixed, so the offline per-batch values apply
        train_metrics_config=[{"_target_": "regrex.training.metrics.PearsonCorrAcrossBatchPerTarget"}],
        val_metrics_config=[],
        network=model,
        loss_fn=torch.nn.MSELoss(),
    )
    before = {k: v.clone() for k, v in model.state_dict().items()}
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, train_dataloaders=DataLoader(_Rows(seq, target, content_mask), batch_size=8))
    for name, value in before.items():
        torch.testing.assert_close(model.state_dict()[name], value, msg=name)
    torch.testing.assert_close(trainer.callback_metrics["train__corr_epoch"], expected)


def test_all_excluded_train_batch_logs_zero_weight_without_nan_or_missing_classes():
    """Two training batches of 8 rows: fully supervised, then all-fill. The second has weight 0 in the
    epoch mean, so its undefined AUROC must not reach the accumulator as NaN, and a per-class metric
    must still log every class instead of failing on the second one."""
    model = _tiny_dilated_cnn()
    patterns = ["XXXXXXXXXXXXXXXX"] * 8 + ["................"] * 8
    content_mask = torch.cat([content(p) for p in patterns])
    torch.manual_seed(3)
    seq = torch.randint(0, 4, (16, 16))
    target = torch.nn.functional.one_hot(torch.tensor([0, 1] * 8), 2).unsqueeze(1).float()
    with torch.no_grad():
        pred = model(seq, content_mask=content_mask)
    reference = MulticlassAUROCMetric(num_classes=2, average=None)
    reference.update(pred[:8], target[:8])
    expected = reference.compute()  # (2,) from the supervised batch alone
    assert torch.isfinite(expected).all()

    module = BaseLightningModule(
        mode="single-species",
        species="test",
        target_names=["a", "b"],
        model_config={},
        optimizer_config={"_target_": "torch.optim.AdamW"},
        scheduler_config=None,
        loss_fn_config=None,
        learning_rate=0.0,  # keeps the weights fixed, so the offline reference applies
        train_metrics_config=[
            {"_target_": "regrex.training.metrics.MulticlassAUROCMetric", "num_classes": 2, "average": None}
        ],
        val_metrics_config=[],
        network=model,
        loss_fn=torch.nn.MSELoss(),
    )
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, train_dataloaders=DataLoader(_Rows(seq, target, content_mask), batch_size=8))
    logged = trainer.callback_metrics
    torch.testing.assert_close(logged["train__auroc__a_epoch"], expected[0])
    torch.testing.assert_close(logged["train__auroc__b_epoch"], expected[1])
    torch.testing.assert_close(logged["train__auroc_epoch"], expected.mean())


@pytest.mark.slow
def test_ddp_rank_without_supervised_rows_keeps_the_synced_step_and_epoch_values():
    """Two CPU ranks: rank 0 draws the 8 supervised rows, rank 1 the 8 all-fill rows. ``compute()`` already
    synchronises the ranks, so the empty rank holds the group's AUROC; the logged step value (mean over
    ranks) and the epoch values (weight 0 on the empty rank) must all equal the supervised rows alone."""
    model = _tiny_dilated_cnn()
    patterns = ["XXXXXXXXXXXXXXXX", "................"] * 8  # even rows supervised, odd rows all fill
    content_mask = torch.cat([content(p) for p in patterns])
    torch.manual_seed(3)
    seq = torch.randint(0, 4, (16, 16))
    target = torch.nn.functional.one_hot(torch.tensor([0, 0, 1, 1] * 4), 2).unsqueeze(1).float()
    with torch.no_grad():
        pred = model(seq, content_mask=content_mask)
    reference = MulticlassAUROCMetric(num_classes=2, average=None)
    reference.update(pred[0::2], target[0::2])
    expected = reference.compute()  # (2,) from the supervised rows alone
    assert torch.isfinite(expected).all()

    module = BaseLightningModule(
        mode="single-species",
        species="test",
        target_names=["a", "b"],
        model_config={},
        optimizer_config={"_target_": "torch.optim.AdamW"},
        scheduler_config=None,
        loss_fn_config=None,
        learning_rate=0.0,
        train_metrics_config=[
            {"_target_": "regrex.training.metrics.MulticlassAUROCMetric", "num_classes": 2, "average": None}
        ],
        val_metrics_config=[],
        network=model,
        loss_fn=torch.nn.MSELoss(),
    )
    trainer = L.Trainer(
        accelerator="cpu",
        devices=2,
        strategy="ddp_spawn",
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        use_distributed_sampler=False,  # Lightning's sampler shuffles rows across ranks
    )
    loader = DataLoader(_Rows(seq, target, content_mask), batch_size=8, sampler=_EveryOtherRowForThisRank(16))
    trainer.fit(module, train_dataloaders=loader)
    logged = trainer.callback_metrics
    for suffix in ("step", "epoch"):  # at 9c861aa0 the step values were half the reference
        torch.testing.assert_close(logged[f"train__auroc_{suffix}"], expected.mean(), msg=suffix)
    # Per-target values are logged per epoch only, after one reduction of their weighted sums.
    assert "train__auroc__a_step" not in logged
    torch.testing.assert_close(logged["train__auroc__a_epoch"], expected[0])
    torch.testing.assert_close(logged["train__auroc__b_epoch"], expected[1])
