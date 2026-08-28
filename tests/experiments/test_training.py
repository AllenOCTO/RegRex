"""Focused tests for the training vertical slice: runner/CLI parity, TrainingExperiment
config composition and override precedence, preview (no fit / no weight load), live-object
serialization reporting, and :class:`TrainingResult`.
"""

from __future__ import annotations

import copy

import lightning as L
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from regrex.data.in_memory import InMemorySequenceDataModule
from regrex.experiments.compose import compose_experiment_config
from regrex.experiments.training import FINETUNE_PRESETS, TrainingExperiment
from regrex.models.base_model_finetune_module import BaseModelFinetuneModule
from regrex.models.dilated_cnn import create_dilated_cnn
from regrex.models.head_adapters import DilatedCNNAdapter
from regrex.training.runner import TrainingResult, run_training
from regrex.utils.sequence_encoding import NUM_BASES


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

    def test_run_training_with_injected_model_and_datamodule(self, tmp_path) -> None:
        experiment = TrainingExperiment.train(
            model="dilated_cnn",
            name=f"{tmp_path.parent.name}_{tmp_path.name}_tiny_fit",
            overrides=_FAST_FIT_OVERRIDES,
            extra_overrides=_FAST_FIT_EXTRA_OVERRIDES,
            model_object=_TinyModel(),
            datamodule_object=_TinyDataModule(),
        )
        result = experiment.run()

        assert isinstance(result, TrainingResult)
        assert result.experiment_id == experiment.experiment_id
        assert result.output_dir.exists()
        assert (result.output_dir / "provenance.json").exists()
        assert "train__loss" in result.metrics or "val__loss" in result.metrics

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


class TestLiveBaseModelFinetuningPath:
    """A live BaseModel plus in-memory tensors can flow through ``TrainingExperiment.finetune``."""

    def test_finetune_with_live_base_model_and_tensor_datamodule(self, tmp_path) -> None:
        torch.manual_seed(0)

        seq_len = 32
        source_tracks = ["source_a", "source_b"]
        target_tracks = ["target_a", "target_b", "target_c"]

        pretrained = create_dilated_cnn(
            target_names=source_tracks,
            seq_len=seq_len,
            output_length=1,
            first_conv_filters=8,
            first_conv_filter_size=5,
            first_conv_pool=None,
            first_conv_activation={"_target_": "torch.nn.ReLU"},
            first_conv_normalization=None,
            first_conv_dropout=None,
            n_dil_layers=2,
            num_filters=8,
            filter_size=3,
            activation={"_target_": "torch.nn.ReLU"},
            normalization=None,
            dropout=None,
            output_activation=None,
            dense_bias=True,
        )

        sequences = torch.randint(0, NUM_BASES, (24, seq_len))
        with torch.no_grad():
            source_out = pretrained(sequences)
        projection = torch.randn(len(source_tracks), len(target_tracks))
        targets = source_out @ projection

        train_sequences, val_sequences = sequences[:16], sequences[16:]
        train_targets, val_targets = targets[:16], targets[16:]
        train_mask = torch.ones_like(train_sequences, dtype=torch.bool)
        val_mask = torch.ones_like(val_sequences, dtype=torch.bool)

        frozen = DilatedCNNAdapter(copy.deepcopy(pretrained), num_tracks=len(target_tracks))
        training_module = BaseModelFinetuneModule(
            frozen,
            loss_fn=nn.MSELoss(),
            learning_rate=1e-2,
        )
        datamodule = InMemorySequenceDataModule(
            train_sequences=train_sequences,
            train_targets=train_targets,
            target_names=target_tracks,
            val_sequences=val_sequences,
            val_targets=val_targets,
            train_content_mask=train_mask,
            val_content_mask=val_mask,
            batch_size=8,
            shuffle=True,
        )

        experiment = TrainingExperiment.finetune(
            preset="dilated_cnn",
            policy="head_only",
            adapter={"num_tracks": len(target_tracks)},
            name=f"{tmp_path.parent.name}_{tmp_path.name}_synthetic_live_path",
            model_object=training_module,
            datamodule_object=datamodule,
            overrides=_FAST_FIT_OVERRIDES,
            extra_overrides=_FAST_FIT_EXTRA_OVERRIDES,
        )

        preview = experiment.preview()
        assert not preview.is_headless_safe
        assert {finding.name for finding in preview.non_serializable} == {"model", "datamodule"}

        result = experiment.run()

        assert isinstance(result, TrainingResult)
        assert training_module.finetune_policy is not None
        assert training_module.finetune_policy.mode == "head_only"
        assert training_module.finetune_policy.trainable_groups == ("head",)
        assert result.output_dir.exists()
        assert (result.output_dir / "provenance.json").exists()
        assert "train__loss" in result.metrics or "val__loss" in result.metrics

    def test_in_memory_data_rejects_target_track_mismatch(self) -> None:
        sequences = torch.zeros((2, 8), dtype=torch.long)
        targets = torch.zeros((2, 1, 2))

        with pytest.raises(ValueError, match="targets carry 2 tracks"):
            InMemorySequenceDataModule(
                train_sequences=sequences,
                train_targets=targets,
                target_names=["only_one"],
            )

    def test_in_memory_data_requires_complete_validation_split(self) -> None:
        sequences = torch.zeros((2, 8), dtype=torch.long)
        targets = torch.zeros((2, 1, 1))

        with pytest.raises(ValueError, match="provided together"):
            InMemorySequenceDataModule(
                train_sequences=sequences,
                train_targets=targets,
                target_names=["target"],
                val_sequences=sequences,
            )

    def test_in_memory_data_rejects_mask_without_split(self) -> None:
        sequences = torch.zeros((2, 8), dtype=torch.long)
        targets = torch.zeros((2, 1, 1))

        with pytest.raises(ValueError, match="val_content_mask requires"):
            InMemorySequenceDataModule(
                train_sequences=sequences,
                train_targets=targets,
                target_names=["target"],
                val_content_mask=torch.ones_like(sequences, dtype=torch.bool),
            )

    def test_in_memory_data_rejects_non_integer_sequences(self) -> None:
        with pytest.raises(TypeError, match="torch.int64"):
            InMemorySequenceDataModule(
                train_sequences=torch.zeros((2, 8)),
                train_targets=torch.zeros((2, 1, 1)),
                target_names=["target"],
            )
