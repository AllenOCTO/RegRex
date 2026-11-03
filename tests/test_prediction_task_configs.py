"""Native prediction-task composition and recipe invariants."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from regrex.train import _instantiate_callbacks

CONF = Path(__file__).resolve().parents[1] / "conf"
TASKS = {
    "profile_regression": ("poisson", "profile_regression"),
    "profile_regression_multinomial": ("poisson_multinomial", "profile_regression"),
    "peak_regression": ("cosinemselogloss", "scalar_regression"),
    "peak_regression_poisson": ("poisson", "scalar_regression"),
    "mpra_regression": ("mse", "scalar_regression"),
    "sequence_classification": ("cross_entropy", "classification_multiclass"),
}
CALLERS = {
    "config_train": "profile_regression",
    "config_finetune": "profile_regression",
    "config_finetune_alphagenome": "profile_regression",
    "config_finetune_borzoi": "profile_regression_multinomial",
    "config_finetune_specific": "peak_regression",
    "config_finetune_dilated_cnn": "peak_regression_poisson",
    "config_finetune_alphagenome_mpra": "mpra_regression",
    "config_finetune_classification_dilated_cnn": "sequence_classification",
}
DIAGNOSTICS = ["correlation_heatmap", "visualize_tracks"]
SCALAR = {"output_bins": 1}
PROFILE = {"target_kind": ["counts", "continuous"], "output_bins": {"min": 2}}
UNSTRANDED_RC = {"reverse_complement": {"stranded": False}}
REQUIRES = {
    "peak_regression": ({"target_kind": ["continuous", "counts"], **SCALAR}, "scalar", UNSTRANDED_RC),
    "peak_regression_poisson": ({"target_kind": ["counts", "continuous"], **SCALAR}, "scalar", UNSTRANDED_RC),
    "profile_regression": (PROFILE, "profile", {"reverse_complement": {"stranded": [False, True]}}),
    "profile_regression_multinomial": (PROFILE, "profile", {"reverse_complement": {"stranded": [False, True]}}),
    "mpra_regression": ({"target_kind": ["continuous"], **SCALAR}, "scalar", {"reverse_complement": False}),
    "sequence_classification": (
        {"target_kind": ["categorical"], **SCALAR, "num_tracks": {"min": 2}, "class_axis": "tracks"},
        "scalar",
        UNSTRANDED_RC,
    ),
}


@pytest.mark.parametrize("task", TASKS)
def test_task_discovery_and_bindings(task: str) -> None:
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        assert GlobalHydra.instance().config_loader().get_group_options("task") == sorted(TASKS)
        cfg = compose(config_name=None, overrides=[f"+task={task}", "+seed=37"])
    loss, metrics = TASKS[task]
    assert cfg.loss == OmegaConf.load(CONF / "loss" / f"{loss}.yaml")
    assert cfg.metrics == OmegaConf.load(CONF / "metrics" / f"{metrics}.yaml")
    assert cfg.task.name == task
    assert cfg.task.target_array == "target"
    data, output, augment = REQUIRES[task]
    assert set(cfg.task) == {"name", "target_array", "requires"}
    assert cfg.task.requires == {"data": data, "model": {"output": output}, "augment": augment}
    if task in ("mpra_regression", "sequence_classification"):
        assert "callbacks" not in cfg
    else:
        assert list(cfg.callbacks) == DIAGNOSTICS
        assert cfg.callbacks.visualize_tracks.seed == 37


@pytest.mark.parametrize(("config_name", "task"), CALLERS.items())
def test_caller_callback_order(config_name: str, task: str) -> None:
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = compose(config_name=config_name)
    expected = ["model_checkpoint", "early_stopping"]
    if task != "mpra_regression":
        expected.insert(0, "learning_rate_monitor")
    if task not in ("mpra_regression", "sequence_classification"):
        expected += DIAGNOSTICS
    assert cfg.task.name == task
    assert list(cfg.callbacks) == expected
    assert cfg.callbacks.model_checkpoint.monitor == "val__loss"
    assert cfg.callbacks.early_stopping.monitor == "val__loss"
    if task == "mpra_regression":
        assert cfg.callbacks.model_checkpoint.save_top_k == 1
        assert cfg.callbacks.model_checkpoint.save_last is False
        assert cfg.callbacks.early_stopping.patience == 5


@pytest.mark.parametrize("task", ["mpra_regression", "sequence_classification"])
def test_task_override_removes_diagnostics(task: str) -> None:
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = compose(config_name="config_train", overrides=[f"task={task}"])
    assert list(cfg.callbacks) == ["learning_rate_monitor", "model_checkpoint", "early_stopping"]


def test_building_block_and_callback_overrides() -> None:
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = compose(
            config_name="config_train",
            overrides=[
                "task=peak_regression",
                "loss=mse",
                "loss.reduction=sum",
                "metrics=profile_regression",
                "callbacks@callbacks.correlation_heatmap=correlation_heatmap",
                "callbacks.correlation_heatmap.log_every_n_epochs=3",
                "callbacks.visualize_tracks=null",
                "callbacks.model_checkpoint.save_top_k=2",
            ],
        )
    assert cfg.loss == {"_target_": "torch.nn.MSELoss", "reduction": "sum"}
    assert cfg.metrics == OmegaConf.load(CONF / "metrics" / "profile_regression.yaml")
    assert cfg.callbacks.correlation_heatmap.log_every_n_epochs == 3
    assert cfg.callbacks.model_checkpoint.save_top_k == 2
    assert cfg.callbacks.visualize_tracks is None
    callbacks = _instantiate_callbacks(
        OmegaConf.create(
            {
                "callbacks": {
                    "learning_rate_monitor": cfg.callbacks.learning_rate_monitor,
                    "visualize_tracks": cfg.callbacks.visualize_tracks,
                    "early_stopping": cfg.callbacks.early_stopping,
                }
            }
        )
    )
    assert [type(callback).__name__ for callback in callbacks] == ["LearningRateMonitor", "EarlyStopping"]


def test_scalar_scientific_parameters_and_metric_order() -> None:
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        peak = compose(config_name="config_finetune_specific")
        profile = compose(config_name="config_finetune_borzoi")
    assert peak.loss.max_weight == 1.0
    assert peak.loss.multiplier == 1000.0
    assert profile.loss.total_weight == 0.2
    assert [metric._target_.rsplit(".", 1)[-1] for metric in peak.metrics.train_metrics] == [
        "PearsonCorrAcrossBatchPerTarget",
        "MaskedCosineSimilarity",
    ]
    assert [metric._target_.rsplit(".", 1)[-1] for metric in peak.metrics.val_metrics] == [
        "MaskedMeanAbsoluteError",
        "MaskedMeanSquaredError",
        "MaskedCosineSimilarity",
        "PearsonCorrAcrossBatchPerTarget",
        "PearsonCorrAcrossBatchPerTarget",
        "ConcordanceCorrelationCoefficient",
        "ZeroPenaltyMetric",
    ]
    assert peak.metrics.val_metrics[4].log_transform is True
    assert peak.metrics.val_metrics[6].zero_threshold == 0.2
