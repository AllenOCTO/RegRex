"""Training entrypoint preflight checks and callback construction."""

import pytest
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from omegaconf import OmegaConf

from regrex.train import _instantiate_callbacks, _validate_two_stage_config, main
from regrex.training.runner import run_training


@pytest.mark.parametrize("finetuning", [None, {"policy": {"mode": "head_only"}}])
def test_invalid_two_stage_request_fails_before_initialization(monkeypatch, finetuning):
    def unexpected_call(*args, **kwargs):
        pytest.fail("Training initialization must not run for invalid options")

    monkeypatch.setattr("regrex.train.load_dotenv", unexpected_call)
    config = OmegaConf.create({"two_stage": {"enabled": True}, "finetuning": finetuning})

    with pytest.raises(ValueError, match="finetuning config|second_stage_lr"):
        main(config)


@pytest.mark.parametrize("config", [{}, {"two_stage": None}, {"two_stage": {"enabled": False}}])
def test_single_stage_request_is_allowed(config):
    _validate_two_stage_config(OmegaConf.create(config), is_finetuning=False)


@pytest.mark.parametrize(
    "options,error",
    [
        ({"second_stage_epochs": 2}, "second_stage_lr"),
        ({"second_stage_lr": 1e-4}, "second_stage_epochs"),
        ({"second_stage_lr": 0, "second_stage_epochs": 2}, "positive"),
        ({"second_stage_lr": 1e-4, "second_stage_epochs": 0}, "positive"),
    ],
)
def test_invalid_stage_two_settings(options, error):
    config = OmegaConf.create({"two_stage": {"enabled": True, **options}})
    with pytest.raises(ValueError, match=error):
        _validate_two_stage_config(config, is_finetuning=True)


def test_complete_two_stage_request_is_allowed():
    config = OmegaConf.create({"two_stage": {"enabled": True, "second_stage_lr": 1e-4, "second_stage_epochs": 2}})
    _validate_two_stage_config(config, is_finetuning=True)


@pytest.mark.parametrize("subdir", [None, "stage2"])
def test_callbacks_keep_configured_checkpoint_directory(tmp_path, subdir):
    config = OmegaConf.create(
        {
            "callbacks": {
                "model_checkpoint": {
                    "_target_": "lightning.pytorch.callbacks.ModelCheckpoint",
                    "dirpath": str(tmp_path / "ckpts"),
                    "monitor": "val_loss",
                },
                "lr_monitor": {
                    "_target_": "lightning.pytorch.callbacks.LearningRateMonitor",
                    "logging_interval": "step",
                },
                "disabled": None,
            }
        }
    )

    callbacks = _instantiate_callbacks(config, ckpt_subdir=subdir)

    assert len(callbacks) == 2
    assert isinstance(callbacks[0], ModelCheckpoint)
    expected = tmp_path / "ckpts" / subdir if subdir else tmp_path / "ckpts"
    assert callbacks[0].dirpath == str(expected)
    assert isinstance(callbacks[1], LearningRateMonitor)
    assert config.callbacks.model_checkpoint.dirpath == str(tmp_path / "ckpts")
    assert _instantiate_callbacks(config, ckpt_subdir=subdir)[0] is not callbacks[0]


def test_no_callbacks_returns_empty_list():
    assert _instantiate_callbacks(OmegaConf.create({})) == []


@pytest.mark.parametrize("enabled", [False, True])
def test_runner_routes_stage_two_and_evaluation(mocker, tmp_path, enabled):
    config = OmegaConf.create(
        {
            "finetuning": {"policy": {"mode": "head_only"}},
            "two_stage": {
                "enabled": enabled,
                "second_stage_lr": 1e-4,
                "second_stage_epochs": 2,
                "unfreeze_groups": ["backbone"],
            },
            "data": {"species": "human", "batch_size": 4},
            "trainer": {},
            "optimizer": {},
            "scheduler": {},
            "loss": {},
            "metrics": {"train_metrics": [], "val_metrics": []},
            "mode": "single-species",
            "learning_rate": 1e-3,
            "seed": 0,
            "matmul_precision": None,
        }
    )
    dataset = mocker.MagicMock(celltype_names=["track_0"])
    datamodule = mocker.Mock(train_dataset=dataset, val_dataset=None, test_dataset=None)
    stage1_trainer = mocker.Mock()
    stage1_trainer.checkpoint_callback.best_model_path = "best-probe.ckpt"
    stage1_trainer.checkpoint_callback.last_model_path = ""
    stage1_trainer.callback_metrics = {"val__loss": 2.0}
    stage2_trainer = mocker.Mock()
    stage2_trainer.checkpoint_callback.best_model_path = "stage2/best.ckpt"
    stage2_trainer.checkpoint_callback.last_model_path = "stage2/last.ckpt"
    stage2_trainer.callback_metrics = {"val__loss": 1.0}
    module_class = mocker.patch("regrex.training.runner.BaseLightningModule")
    stage1_model = module_class.return_value
    stage2_model = mocker.Mock()
    instantiate = mocker.patch(
        "regrex.training.runner.hydra.utils.instantiate", side_effect=[datamodule, stage1_trainer, stage2_trainer]
    )
    callbacks = mocker.patch("regrex.training.runner._instantiate_callbacks", side_effect=[["stage1"], ["stage2"]])
    mocker.patch("regrex.training.runner.L.seed_everything")
    mocker.patch("regrex.training.runner.resolve_ckpt_path", return_value=None)
    mocker.patch("regrex.training.runner.setup_logger_with_wandb_resume", return_value=False)
    evaluate = mocker.patch("regrex.training.runner._run_inloop_test")

    def second_stage(**kwargs):
        return stage2_model, kwargs["make_trainer"](kwargs["second_stage_epochs"])

    transition = mocker.patch("regrex.training.runner.run_second_stage", side_effect=second_stage)
    result = run_training(config, output_dir=tmp_path)

    stage1_trainer.fit.assert_called_once_with(model=stage1_model, datamodule=datamodule, ckpt_path=None)
    if enabled:
        transition.assert_called_once()
        passed = transition.call_args.kwargs
        assert passed["stage1_best_ckpt"] == "best-probe.ckpt"
        assert passed["module_class"] is module_class
        assert passed["second_stage_lr"] == 1e-4
        assert passed["second_stage_epochs"] == 2
        assert passed["unfreeze_groups"] == ["backbone"]
        assert passed["datamodule"] is datamodule
        callbacks.assert_called_with(config, ckpt_subdir="stage2")
        instantiate.assert_called_with(config.trainer, callbacks=["stage2"], logger=False, max_epochs=2)
        evaluate.assert_called_once_with(stage2_trainer, stage2_model, datamodule)
        assert result.best_ckpt_path == "stage2/best.ckpt"
        assert result.last_ckpt_path == "stage2/last.ckpt"
        assert result.metrics == {"val__loss": 1.0}
        assert str(result.artifacts["best_checkpoint"]) == "stage2/best.ckpt"
    else:
        transition.assert_not_called()
        callbacks.assert_called_once_with(config)
        evaluate.assert_called_once_with(stage1_trainer, stage1_model, datamodule)
        assert result.best_ckpt_path == "best-probe.ckpt"
        assert result.last_ckpt_path is None
        assert result.metrics == {"val__loss": 2.0}
    assert result.artifacts["provenance"].is_file()


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_delegates_to_shared_runner(mocker, enabled):
    config = OmegaConf.create(
        {
            "finetuning": {"policy": {"mode": "head_only"}},
            "two_stage": {"enabled": enabled, "second_stage_lr": 1e-4, "second_stage_epochs": 2},
        }
    )
    run = mocker.patch("regrex.train.run_training")
    mocker.patch("regrex.train.load_dotenv")

    assert main(config) is run.return_value
    run.assert_called_once_with(config)
