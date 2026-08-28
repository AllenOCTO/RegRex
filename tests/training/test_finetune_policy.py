"""Tests for the fine-tuning policy: parameter freezing *and* module train/eval modes."""

import copy

import lightning as L
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from regrex.models.lightning_module import BaseLightningModule
from regrex.training.finetune_policy import FinetunePolicy, build_policy

INPUT_DIM = 4
NUM_TRACKS = 1


class _TinyFinetuneModel(nn.Module):
    """Backbone (BatchNorm + Dropout) plus a replaceable head, with named groups."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(INPUT_DIM, INPUT_DIM),
            nn.BatchNorm1d(INPUT_DIM),
            nn.Dropout(p=0.5),
        )
        self.head = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(INPUT_DIM, NUM_TRACKS))

    @property
    def target_names(self) -> list[str]:
        return ["track_0"]

    @property
    def backbone_norm(self) -> nn.BatchNorm1d:
        return self.backbone[1]

    @property
    def backbone_dropout(self) -> nn.Dropout:
        return self.backbone[2]

    @property
    def head_dropout(self) -> nn.Dropout:
        return self.head[0]

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        return {"backbone": ["backbone"], "backbone_norm": ["backbone.1"], "head": ["head"]}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class _HeadlessModel(nn.Module):
    """Model whose freezing_structure exposes no head group."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Linear(INPUT_DIM, NUM_TRACKS)

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        return {"backbone": ["backbone"]}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class _PolicyLit(BaseLightningModule):
    """Exercises the production policy hooks without the full finetuning build path."""

    def __init__(self, model: nn.Module, policy: FinetunePolicy) -> None:
        L.LightningModule.__init__(self)
        self.model = model
        self._finetune_policy = None
        self.learning_rate = 1e-2
        self.mode = "single-species"
        self.val_metrics = nn.ModuleList()
        self.mode_log: list[dict[str, bool]] = []
        self.set_finetune_policy(policy)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        x, y = batch
        if batch_idx == 0:
            self.mode_log.append(
                {
                    "backbone_norm": self.model.backbone_norm.training,
                    "backbone_dropout": self.model.backbone_dropout.training,
                    "head_dropout": self.model.head_dropout.training,
                }
            )
        return F.mse_loss(self.model(x), y)

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        x, y = batch
        return F.mse_loss(self.model(x), y)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam((p for p in self.parameters() if p.requires_grad), lr=self.learning_rate)


def _loader() -> DataLoader:
    torch.manual_seed(0)
    return DataLoader(TensorDataset(torch.randn(16, INPUT_DIM), torch.randn(16, NUM_TRACKS)), batch_size=4)


def _trainer(max_epochs: int, with_validation: bool = False) -> L.Trainer:
    return L.Trainer(
        max_epochs=max_epochs,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=1 if with_validation else 0,
    )


def _fit(policy: FinetunePolicy, max_epochs: int = 1, with_validation: bool = False) -> _PolicyLit:
    torch.manual_seed(0)
    module = _PolicyLit(_TinyFinetuneModel(), policy)
    loader = _loader()
    val_loader = _loader() if with_validation else None
    _trainer(max_epochs, with_validation).fit(module, loader, val_loader)
    return module


class TestPolicyParsing:
    def test_head_only_defaults_to_head_group(self) -> None:
        assert FinetunePolicy(mode="head_only").effective_trainable_groups == ("head",)

    def test_custom_requires_a_group_specification(self) -> None:
        with pytest.raises(ValueError, match="requires trainable_groups or frozen_groups"):
            FinetunePolicy(mode="custom")

    def test_custom_trainable_groups_override_frozen_groups(self) -> None:
        model = _TinyFinetuneModel()
        policy = FinetunePolicy(mode="custom", trainable_groups=("head",), frozen_groups=("backbone",))

        policy.resolve(model).apply()

        assert all(p.requires_grad for p in model.head.parameters())
        assert not any(p.requires_grad for p in model.backbone.parameters())

    def test_unknown_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown fine-tuning policy mode"):
            FinetunePolicy(mode="probe")  # type: ignore[arg-type]

    def test_from_config_rejects_legacy_keys(self) -> None:
        with pytest.raises(ValueError, match="legacy freezing keys"):
            FinetunePolicy.from_config({"mode": "custom", "unfreeze_groups": ["head"]})

    def test_build_policy_prefers_policy_block(self) -> None:
        policy = build_policy({"policy": {"mode": "full"}})
        assert policy.mode == "full"

    def test_build_policy_rejects_policy_and_legacy_freezing(self) -> None:
        with pytest.raises(ValueError, match="both set"):
            build_policy({"policy": {"mode": "full"}, "freezing": {"unfreeze_groups": ["head"]}})

    def test_build_policy_without_any_config_is_full(self) -> None:
        assert build_policy({}).mode == "full"


class TestLegacyFreezingConfig:
    def test_unfreeze_groups_preserve_requires_grad(self, caplog: pytest.LogCaptureFixture) -> None:
        model = _TinyFinetuneModel()
        with caplog.at_level("WARNING"):
            policy = build_policy({"freezing": {"unfreeze_groups": ["head"]}})
        assert "deprecated" in caplog.text
        policy.resolve(model).apply()
        assert all(not p.requires_grad for p in model.backbone.parameters())
        assert all(p.requires_grad for p in model.head.parameters())

    def test_freeze_groups_preserve_requires_grad(self) -> None:
        model = _TinyFinetuneModel()
        build_policy({"freezing": {"freeze_groups": ["backbone"]}}).resolve(model).apply()
        assert all(not p.requires_grad for p in model.backbone.parameters())
        assert all(p.requires_grad for p in model.head.parameters())

    def test_empty_freeze_groups_map_to_full(self) -> None:
        assert build_policy({"freezing": {"freeze_groups": []}}).mode == "full"


class TestPolicyResolution:
    def test_head_only_requires_a_head_group(self) -> None:
        with pytest.raises(ValueError, match="does not define"):
            FinetunePolicy(mode="head_only").resolve(_HeadlessModel())

    def test_head_only_requires_freezing_structure(self) -> None:
        with pytest.raises(ValueError, match="no freezing_structure"):
            FinetunePolicy(mode="head_only").resolve(nn.Linear(INPUT_DIM, NUM_TRACKS))

    def test_head_only_rejects_parameterless_head(self) -> None:
        class _NoParamHead(_TinyFinetuneModel):
            @property
            def freezing_structure(self) -> dict[str, list[str]]:
                return {"backbone": ["backbone"], "head": ["head.0"]}  # Dropout only

        with pytest.raises(ValueError, match="no trainable parameters"):
            FinetunePolicy(mode="head_only").resolve(_NoParamHead())

    def test_head_only_requires_grad_mask(self) -> None:
        model = _TinyFinetuneModel()
        FinetunePolicy(mode="head_only").resolve(model).apply()
        assert [p.requires_grad for p in model.backbone.parameters()] == [False, False, False, False]
        assert all(p.requires_grad for p in model.head.parameters())

    def test_describe_mentions_modes_and_batchnorm(self) -> None:
        description = FinetunePolicy(mode="head_only").resolve(_TinyFinetuneModel()).describe()
        assert "head_only" in description
        assert "eval()" in description
        assert "BatchNorm adaptation disabled" in description

    def test_additional_trainable_groups_widen_policy(self) -> None:
        widened = FinetunePolicy(mode="head_only").with_additional_trainable_groups(["backbone"])
        assert widened.mode == "custom"
        assert set(widened.trainable_groups) == {"head", "backbone"}
        model = _TinyFinetuneModel()
        widened.resolve(model).apply()
        assert all(p.requires_grad for p in model.parameters())

    def test_additional_group_overrides_a_broader_frozen_group(self) -> None:
        model = _TinyFinetuneModel()
        policy = FinetunePolicy(mode="custom", frozen_groups=("backbone",))

        widened = policy.with_additional_trainable_groups(["backbone_norm"])
        widened.resolve(model).apply()

        assert all(p.requires_grad for p in model.backbone_norm.parameters())
        assert not any(p.requires_grad for p in model.backbone[0].parameters())


class TestLightningLifecycle:
    def test_frozen_backbone_batchnorm_stats_unchanged_after_epoch(self) -> None:
        torch.manual_seed(0)
        module = _PolicyLit(_TinyFinetuneModel(), FinetunePolicy(mode="head_only"))
        before = copy.deepcopy(module.model.backbone_norm.running_mean)
        head_before = copy.deepcopy(module.model.head[1].weight)
        _trainer(1).fit(module, _loader())
        torch.testing.assert_close(module.model.backbone_norm.running_mean, before)
        assert module.model.backbone_norm.num_batches_tracked.item() == 0
        assert not torch.equal(module.model.head[1].weight, head_before)

    def test_dropout_inactive_in_frozen_backbone_active_in_head(self) -> None:
        module = _fit(FinetunePolicy(mode="head_only"))
        assert module.mode_log[0] == {
            "backbone_norm": False,
            "backbone_dropout": False,
            "head_dropout": True,
        }

    def test_modes_survive_multiple_epochs(self) -> None:
        module = _fit(FinetunePolicy(mode="head_only"), max_epochs=3)
        assert len(module.mode_log) == 3
        assert all(entry == module.mode_log[0] for entry in module.mode_log)
        assert module.model.backbone_norm.num_batches_tracked.item() == 0

    def test_validation_restores_training_modes_next_epoch(self) -> None:
        module = _fit(FinetunePolicy(mode="head_only"), max_epochs=2, with_validation=True)
        assert module.mode_log[-1] == {
            "backbone_norm": False,
            "backbone_dropout": False,
            "head_dropout": True,
        }
        assert module.model.backbone_norm.num_batches_tracked.item() == 0

    def test_full_policy_keeps_every_module_in_train_mode(self) -> None:
        torch.manual_seed(0)
        module = _PolicyLit(_TinyFinetuneModel(), FinetunePolicy(mode="full"))
        before = copy.deepcopy(module.model.backbone_norm.running_mean)
        _trainer(1).fit(module, _loader())
        assert module.mode_log[0] == {
            "backbone_norm": True,
            "backbone_dropout": True,
            "head_dropout": True,
        }
        assert not torch.equal(module.model.backbone_norm.running_mean, before)
        assert all(p.requires_grad for p in module.model.parameters())

    def test_explicit_batchnorm_adaptation_updates_frozen_stats(self) -> None:
        torch.manual_seed(0)
        module = _PolicyLit(_TinyFinetuneModel(), FinetunePolicy(mode="head_only", adapt_batchnorm=True))
        before = copy.deepcopy(module.model.backbone_norm.running_mean)
        _trainer(1).fit(module, _loader())
        assert not torch.equal(module.model.backbone_norm.running_mean, before)
        assert all(not p.requires_grad for p in module.model.backbone.parameters())
        assert module.mode_log[0]["backbone_dropout"] is False
        assert module.mode_log[0]["backbone_norm"] is True
