"""Focused tests for the training vertical slice: runner/CLI parity, TrainingExperiment
config composition and override precedence, preview (no fit / no weight load), live-object
serialization reporting, and :class:`TrainingResult`.
"""

from __future__ import annotations

import json

import lightning as L
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from regrex.experiments.compose import compose_experiment_config
from regrex.experiments.identity import compute_experiment_id, resolve_config_for_identity
from regrex.experiments.provenance import resolve_run_config
from regrex.experiments.training import FINETUNE_PRESETS, TrainingExperiment
from regrex.training.runner import (
    TrainingResult,
    _apply_injected_finetune_policy,
    run_training,
)


class _TinyModel(L.LightningModule):
    """Minimal Lightning module standing in for a real (adapter-wrapped) model."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    def training_step(self, batch, _batch_idx):
        x, y = batch
        loss = F.mse_loss(self(x), y)
        self.log("train__loss", loss)
        return loss

    def validation_step(self, batch, _batch_idx):
        x, y = batch
        loss = F.mse_loss(self(x), y)
        self.log("val__loss", loss)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)


class _TinyDataset:
    celltype_names = ["track_a", "track_b"]

    def __len__(self) -> int:
        return 8


class _TinyDataModule(L.LightningDataModule):
    """Minimal datamodule exposing exactly what ``run_training`` reads from a datamodule."""

    def __init__(self) -> None:
        super().__init__()
        self.train_dataset = _TinyDataset()
        self.val_dataset = _TinyDataset()
        self.test_dataset = None

    def setup(self, stage: str | None = None) -> None:  # noqa: ARG002
        return

    def train_dataloader(self):
        return DataLoader(TensorDataset(torch.randn(8, 4), torch.randn(8, 1)), batch_size=4)

    def val_dataloader(self):
        return DataLoader(TensorDataset(torch.randn(8, 4), torch.randn(8, 1)), batch_size=4)

    def test_dataloader(self):
        return None


#: Fast, hermetic overrides shared by tests that actually run ``trainer.fit``: single CPU
#: epoch, no W&B/plotting callbacks, and provenance/checkpoints under the test's tmp dir
#: (via the ``HYDRA_OUTPUT_DIR`` env var set by the ``monkeypatch`` fixture in each test).
# ``None``-valued keys must go through ``extra_overrides`` (raw ``key=null`` strings) --
# ``overrides`` treats a ``None`` value as "omit the override, keep the composed default".
_FAST_FIT_OVERRIDES: dict[str, object] = {
    "trainer.max_epochs": 1,
    "trainer.accelerator": "cpu",
    "trainer.devices": 1,
    "trainer.precision": "32-true",
    "trainer.enable_progress_bar": False,
}
_FAST_FIT_EXTRA_OVERRIDES: list[str] = [
    "~logger",
    "~callbacks@callbacks.early_stopping",
    "~callbacks@callbacks.correlation_heatmap",
    "~callbacks@callbacks.visualize_tracks",
]


class TestTrainingExperimentComposition:
    """``.train`` / ``.finetune`` compose the same config as raw ``compose_experiment_config``."""

    def test_train_matches_raw_compose(self) -> None:
        experiment = TrainingExperiment.train(model="dilated_cnn", name="parity_train")
        expected = compose_experiment_config("config_train", {"model": "dilated_cnn", "name": "parity_train"})
        assert experiment.config.model._target_ == expected.model._target_
        assert experiment.config.name == expected.name == "parity_train"

    def test_finetune_preset_selects_config_name(self) -> None:
        experiment = TrainingExperiment.finetune(preset="borzoi", name="parity_finetune")
        expected = compose_experiment_config("config_finetune_borzoi", {"name": "parity_finetune"})
        assert experiment.config.finetuning.adapter.model_type == expected.finetuning.adapter.model_type == "borzoi"

    def test_finetune_unknown_preset_raises(self) -> None:
        import pytest

        with pytest.raises(ValueError, match="Unknown fine-tuning preset"):
            TrainingExperiment.finetune(preset="not-a-real-preset")

    def test_finetune_head_and_adapter_are_mutually_exclusive(self) -> None:
        import pytest

        with pytest.raises(ValueError, match="at most one of 'head' or 'adapter'"):
            TrainingExperiment.finetune(head={"num_tracks": 3}, adapter={"num_tracks": 3})

    def test_all_presets_compose(self) -> None:
        for preset in FINETUNE_PRESETS:
            experiment = TrainingExperiment.finetune(preset=preset, name=f"compose_{preset}")
            assert experiment.config.name == f"compose_{preset}"

    def test_each_composed_experiment_keeps_its_own_output_directory(self) -> None:
        first = TrainingExperiment.train(model="dilated_cnn", name="first_experiment")
        second = TrainingExperiment.train(model="dilated_cnn", name="second_experiment")

        assert "first_experiment" in first.output_dir.parts
        assert "second_experiment" in second.output_dir.parts
        assert first.output_dir != second.output_dir


class TestOverridePrecedence:
    """``None`` keeps the composed default; ``overrides``/``extra_overrides`` win over kwargs."""

    def test_none_keeps_composed_default(self) -> None:
        default_policy = compose_experiment_config("config_finetune_borzoi", {"name": "x"}).finetuning.policy.mode
        experiment = TrainingExperiment.finetune(preset="borzoi", policy=None, name="x")
        assert experiment.config.finetuning.policy.mode == default_policy

    def test_policy_keyword_overrides_default(self) -> None:
        experiment = TrainingExperiment.finetune(preset="borzoi", policy="full", name="x")
        assert experiment.config.finetuning.policy.mode == "full"

    def test_adapter_kwarg_maps_onto_finetuning_adapter(self) -> None:
        experiment = TrainingExperiment.finetune(preset="borzoi", adapter={"num_tracks": 7}, name="x")
        assert experiment.config.finetuning.adapter.num_tracks == 7

    def test_none_adapter_value_keeps_composed_default(self) -> None:
        experiment = TrainingExperiment.finetune(preset="borzoi", adapter={"num_tracks": None}, name="x")
        assert experiment.config.finetuning.adapter.get("num_tracks") is None

    def test_head_kwarg_is_an_alias_for_adapter(self) -> None:
        experiment = TrainingExperiment.finetune(preset="borzoi", head={"num_tracks": 9}, name="x")
        assert experiment.config.finetuning.adapter.num_tracks == 9

    @pytest.mark.parametrize("keyword", ["head", "adapter"])
    @pytest.mark.parametrize("prefix", ["", "++"])
    @pytest.mark.parametrize("field,initial,override", [("num_tracks", 7, 11), ("model_type", "enformer", "borzoi")])
    def test_overrides_win_over_adapter_keywords(self, keyword, prefix, field, initial, override) -> None:
        experiment = TrainingExperiment.finetune(
            preset="borzoi",
            name="x",
            **{keyword: {field: initial}},
            overrides={f"{prefix}finetuning.adapter.{field}": override},
        )
        assert experiment.config.finetuning.adapter[field] == override

    @pytest.mark.parametrize("keyword", ["head", "adapter"])
    def test_extra_overrides_win_over_adapter_keywords_and_mapping(self, keyword) -> None:
        experiment = TrainingExperiment.finetune(
            preset="borzoi",
            name="x",
            **{keyword: {"num_tracks": 7}},
            overrides={"++finetuning.adapter.num_tracks": 11},
            extra_overrides=["++finetuning.adapter.num_tracks=13"],
        )
        assert experiment.config.finetuning.adapter.num_tracks == 13

    def test_overrides_win_over_keyword_arguments(self) -> None:
        experiment = TrainingExperiment.train(model="dilated_cnn", name="x", overrides={"model": "enformer"})
        assert experiment.config.name == "x"
        assert "Enformer" in experiment.config.model._target_ or "enformer" in experiment.config.model._target_.lower()

    def test_extra_overrides_win_over_everything(self) -> None:
        experiment = TrainingExperiment.train(
            model="dilated_cnn",
            name="x",
            overrides={"seed": 1},
            extra_overrides=["seed=999"],
        )
        assert experiment.config.seed == 999


class TestPreviewMetadataOnly:
    """``preview()`` never fits and never loads pretrained weights."""

    def test_preview_does_not_call_run_training(self, monkeypatch) -> None:
        experiment = TrainingExperiment.finetune(preset="borzoi", name="preview_only")

        def _boom(*_args, **_kwargs):
            raise AssertionError("preview() must not run training")

        monkeypatch.setattr("regrex.experiments.training.run_training", _boom)
        preview = experiment.preview()
        assert preview.experiment_id == experiment.experiment_id

    def test_preview_does_not_instantiate_pretrained_model(self, monkeypatch) -> None:
        experiment = TrainingExperiment.finetune(preset="borzoi", name="preview_only_2")

        def _boom(*_args, **_kwargs):
            raise AssertionError("preview() must not load a pretrained checkpoint")

        monkeypatch.setattr("hydra.utils.instantiate", _boom)
        preview = experiment.preview()
        assert "preview_only_2" in preview.output_dir.parts

    def test_preview_reports_resolved_choices_and_estimated_work(self) -> None:
        experiment = TrainingExperiment.train(model="dilated_cnn", name="preview_choices")
        preview = experiment.preview()
        assert preview.resolved_choices.get("model") == "dilated_cnn"
        assert "n_epochs" in preview.estimated_work


class TestLiveObjectSerialization:
    """Live model/datamodule objects are held outside config and reported as non-serializable."""

    def test_no_live_objects_is_headless_safe(self) -> None:
        experiment = TrainingExperiment.train(model="dilated_cnn", name="headless")
        preview = experiment.preview()
        assert preview.non_serializable == ()
        assert preview.is_headless_safe

    def test_live_model_and_datamodule_are_reported(self) -> None:
        experiment = TrainingExperiment.train(
            model="dilated_cnn",
            name="live_objects",
            model_object=_TinyModel(),
            datamodule_object=_TinyDataModule(),
        )
        preview = experiment.preview()
        names = {finding.name for finding in preview.non_serializable}
        assert names == {"model", "datamodule"}
        assert not preview.is_headless_safe
        # Live objects never leak into the serializable config itself.
        assert "model_object" not in experiment.config
        assert "datamodule_object" not in experiment.config


class TestRunnerAndTrainingResult:
    """``run_training`` (via ``TrainingExperiment.run``) fits and returns a ``TrainingResult``."""

    def test_full_provenance_preserves_operational_fields_without_changing_identity(self) -> None:
        config = OmegaConf.create(
            {
                "seed": 7,
                "data": {"num_workers": 2, "zarr_root": "/data/run.zarr"},
                "logger": {"save_dir": "/output/logs", "tags": ["seed-${seed}"]},
                "checkpoint_path": "/checkpoints/start.ckpt",
                "hydra": {"job": {"num": "???"}, "sweep": {"subdir": "${hydra.job.num}"}},
            }
        )
        identity = compute_experiment_id(resolve_config_for_identity(config))
        recorded = resolve_run_config(config)
        assert recorded["data"] == {"num_workers": 2, "zarr_root": "/data/run.zarr"}
        assert recorded["logger"] == {"save_dir": "/output/logs", "tags": ["seed-7"]}
        assert recorded["checkpoint_path"] == "/checkpoints/start.ckpt"
        assert recorded["hydra"] == {"job": {"num": "???"}, "sweep": {"subdir": "${hydra.job.num}"}}
        config.data.num_workers = 8
        config.logger.save_dir = "/other/logs"
        assert compute_experiment_id(resolve_config_for_identity(config)) == identity
        assert resolve_run_config(config) != recorded

    def test_provenance_does_not_hide_invalid_run_interpolations(self) -> None:
        from omegaconf.errors import InterpolationToMissingValueError

        config = OmegaConf.create({"missing": "???", "learning_rate": "${missing}"})
        with pytest.raises(InterpolationToMissingValueError):
            resolve_run_config(config)

    @pytest.mark.parametrize("configured_tracks", [None, 2, 3])
    def test_facade_adapter_track_count_at_runtime(self, configured_tracks) -> None:
        from regrex.models.lightning_module import BaseLightningModule

        experiment = TrainingExperiment.finetune(
            preset="borzoi",
            adapter={"model_type": "generic", "head_attr_name": "head", "num_tracks": configured_tracks},
        )
        experiment.config.finetuning.pretrained_model = {
            "_target_": "tests.training.test_finetune_policy._TinyFinetuneModel"
        }
        arguments = {
            "mode": "single-species",
            "species": "human",
            "target_names": ["track_a", "track_b"],
            "model_config": {},
            "optimizer_config": {"_target_": "torch.optim.Adam"},
            "scheduler_config": {},
            "loss_fn_config": {"_target_": "torch.nn.MSELoss"},
            "learning_rate": 1e-3,
            "train_metrics_config": [],
            "val_metrics_config": [],
            "finetuning_config": experiment.config.finetuning,
        }
        if configured_tracks == 3:
            with pytest.raises(ValueError, match="num_tracks=3.*2 dataset target names"):
                BaseLightningModule(**arguments)
            return

        module = BaseLightningModule(**arguments)
        prediction = module.model(torch.randn(4, 4))
        assert prediction.shape == (4, 2)
        prediction.sum().backward()
        assert module.model.base_model.head.weight.grad is not None
        assert module.model.target_names == ["track_a", "track_b"]

    @pytest.mark.parametrize("injected", [False, True])
    def test_incomplete_two_stage_rejected_by_shared_runner(self, injected) -> None:
        config = OmegaConf.create({"two_stage": {"enabled": True}, "finetuning": {}})

        with pytest.raises(ValueError, match="second_stage_lr"):
            run_training(config, model=_TinyModel() if injected else None)

    def test_two_stage_rejects_injected_model_before_initialization(self, monkeypatch) -> None:
        config = OmegaConf.create(
            {"two_stage": {"enabled": True, "second_stage_lr": 1e-4, "second_stage_epochs": 2}, "finetuning": {}}
        )

        def unexpected_call(*args, **kwargs):
            pytest.fail("Injected two-stage models must be rejected before initialization")

        monkeypatch.setattr("regrex.training.runner.resolve_output_dir", unexpected_call)
        with pytest.raises(ValueError, match="config-built model.*injected models"):
            run_training(config, model=_TinyModel())

    def test_custom_injected_model_policy_hook(self) -> None:
        class PolicyModel(_TinyModel):
            def set_finetune_policy(self, policy):
                self.policy = policy

        model = PolicyModel()
        _apply_injected_finetune_policy(model, OmegaConf.create({"policy": {"mode": "full"}}))
        assert model.policy.mode == "full"

    def test_custom_injected_model_requires_policy_hook(self) -> None:
        with pytest.raises(TypeError, match="set_finetune_policy"):
            _apply_injected_finetune_policy(_TinyModel(), OmegaConf.create({"policy": {"mode": "full"}}))

    @pytest.mark.parametrize("mode", ["head_only", "full", "custom"])
    def test_injected_base_policy_survives_checkpoint(self, tmp_path, mode) -> None:
        from tests.training.test_finetune_policy import _CheckpointPolicyLit, _loader, _trainer

        config = {
            "pretrained_model": {"_target_": "tests.training.test_finetune_policy._TinyFinetuneModel"},
            "freezing": {"freeze_groups": []},
        }
        model = _CheckpointPolicyLit(
            mode="single-species",
            species="human",
            target_names=["track_0"],
            model_config={},
            optimizer_config={"_target_": "torch.optim.Adam"},
            scheduler_config={"_target_": "torch.optim.lr_scheduler.StepLR", "step_size": 10},
            loss_fn_config={"_target_": "torch.nn.MSELoss"},
            learning_rate=1e-2,
            train_metrics_config=[],
            val_metrics_config=[],
            finetuning_config=config,
        )
        policy = {"mode": mode}
        if mode == "custom":
            policy.update(trainable_groups=["readout"], freezing_structure={"readout": ["head"]})
        _apply_injected_finetune_policy(model, OmegaConf.create({"policy": policy}))
        trainer = _trainer(1)
        trainer.fit(model, _loader())
        checkpoint = tmp_path / "injected.ckpt"
        trainer.save_checkpoint(checkpoint)

        restored = _CheckpointPolicyLit.load_from_checkpoint(checkpoint, weights_only=True)
        assert restored.finetune_policy.to_dict() == model.finetune_policy.to_dict()
        assert "freezing" not in restored.hparams["finetuning_config"]
        assert restored.hparams["finetuning_config"]["pretrained_model"] == config["pretrained_model"]
        assert "freezing" in config
        assert [parameter.requires_grad for parameter in restored.parameters()] == [
            parameter.requires_grad for parameter in model.parameters()
        ]
        restored.train()
        restored.on_train_start()
        assert restored.model.backbone_norm.training is (mode == "full")
        assert restored.model.backbone_dropout.training is (mode == "full")
        assert restored.model.head_dropout.training

    @pytest.mark.parametrize("logger_enabled", [False, True])
    def test_run_training_with_injected_model_and_datamodule(self, tmp_path, monkeypatch, logger_enabled) -> None:
        monkeypatch.setenv("HYDRA_OUTPUT_DIR", str(tmp_path))
        experiment = TrainingExperiment.train(
            model="dilated_cnn",
            name=f"{tmp_path.parent.name}_{tmp_path.name}_tiny_fit",
            overrides={**_FAST_FIT_OVERRIDES, "hydra.run.dir": str(tmp_path / "tiny_fit")},
            extra_overrides=[
                override for override in _FAST_FIT_EXTRA_OVERRIDES if not (logger_enabled and override == "~logger")
            ],
            model_object=_TinyModel(),
            datamodule_object=_TinyDataModule(),
        )
        if logger_enabled:
            experiment.config.logger = {
                "_target_": "lightning.pytorch.loggers.CSVLogger",
                "save_dir": "${hydra:runtime.output_dir}",
                "name": "logs",
                "version": 0,
            }
        result = experiment.run()

        assert isinstance(result, TrainingResult)
        assert result.experiment_id == experiment.experiment_id
        assert result.output_dir.exists()
        assert result.output_dir.is_relative_to(tmp_path)
        assert (result.output_dir / "provenance.json").exists()
        assert "train__loss" in result.metrics or "val__loss" in result.metrics
        recorded = json.loads((result.output_dir / "provenance.json").read_text())["config"]
        assert recorded["data"]["num_workers"] == experiment.config.data.num_workers
        assert recorded["hydra"]["runtime"]["output_dir"] == str(result.output_dir)
        assert recorded["callbacks"]["model_checkpoint"]["dirpath"] == str(result.output_dir / "checkpoints")
        assert all(path.is_relative_to(tmp_path) for path in result.artifacts.values())
        if logger_enabled:
            logged = OmegaConf.load(result.output_dir / "logs" / "version_0" / "hparams.yaml")
            assert logged.logger.save_dir == str(result.output_dir)
            assert logged.callbacks.model_checkpoint.dirpath == str(result.output_dir / "checkpoints")

        assert result.config is not experiment.config
        snapshot = OmegaConf.to_container(result.config, resolve=False)
        TrainingExperiment.train(
            model="dilated_cnn",
            name="second_experiment",
            overrides={"hydra.run.dir": str(tmp_path / "second")},
        )
        experiment.config.seed += 1
        assert result.config.callbacks.model_checkpoint.dirpath == str(result.output_dir / "checkpoints")
        assert result.config.trainer.default_root_dir == str(result.output_dir)
        assert result.config.data.seed == recorded["seed"]
        assert OmegaConf.to_container(result.config, resolve=False) == snapshot

    def test_run_training_direct_matches_experiment_run(self, tmp_path) -> None:
        """``regrex.train``'s adapter and ``TrainingExperiment.run`` call the same runner."""
        cfg = compose_experiment_config(
            "config_train",
            {"model": "dilated_cnn", "name": "tiny_fit_direct", **_FAST_FIT_OVERRIDES},
            extra_overrides=_FAST_FIT_EXTRA_OVERRIDES,
            return_hydra_config=True,
        )
        result = run_training(
            cfg,
            model=_TinyModel(),
            datamodule=_TinyDataModule(),
            output_dir=tmp_path / "tiny_fit_direct",
        )

        assert isinstance(result, TrainingResult)
        assert result.output_dir.exists()
        assert (result.output_dir / "provenance.json").exists()
