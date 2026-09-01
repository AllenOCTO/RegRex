"""Unit tests for checkpoint path resolution and W&B run continuity."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import lightning as L
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from regrex.models.lightning_module import BaseLightningModule
from regrex.training.checkpoint_utils import (
    apply_warm_start,
    get_wandb_run_id,
    load_checkpoint_hparams,
    resolve_ckpt_path,
    save_wandb_run_id,
    setup_logger_with_wandb_resume,
)


def _selected_module(names):
    """Small real frozen-backbone probe with selectable learned output rows."""
    source_config = {
        "_target_": "regrex.models.dilated_cnn.create_dilated_cnn",
        "target_names": ["A", "B", "C"],
        "input_length": 16,
        "output_bins": 1,
        "first_conv_filters": 4,
        "first_conv_filter_size": 3,
        "first_conv_pool": None,
        "first_conv_activation": None,
        "first_conv_normalization": None,
        "first_conv_dropout": None,
        "n_dil_layers": 0,
        "num_filters": 4,
        "filter_size": 3,
        "activation": None,
        "normalization": None,
        "dropout": None,
        "output_activation": None,
        "dense_bias": True,
    }
    return BaseLightningModule(
        mode="single-species",
        species="human",
        target_names=names,
        model_config={},
        optimizer_config={"_target_": "torch.optim.Adam"},
        scheduler_config={"_target_": "torch.optim.lr_scheduler.StepLR", "step_size": 10},
        loss_fn_config={"_target_": "torch.nn.MSELoss"},
        learning_rate=1e-3,
        train_metrics_config=[],
        val_metrics_config=[],
        finetuning_config={
            "pretrained_model": source_config,
            "output_tracks": names,
            "freezing": {"unfreeze_groups": ["head"]},
        },
        input_length=16,
    )


def _resume_trainer():
    return L.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )


@pytest.fixture
def selected_checkpoint(tmp_path):
    module = _selected_module(["C", "A"])
    loader = DataLoader(
        [
            {
                "seq": torch.zeros(16, dtype=torch.long),
                "target": torch.ones(1, 2),
                "content_mask": torch.ones(16, dtype=torch.bool),
            }
        ],
        batch_size=1,
    )
    trainer = _resume_trainer()
    trainer.fit(module, train_dataloaders=loader)
    path = tmp_path / "last.ckpt"
    trainer.save_checkpoint(path)
    return path, module, loader, trainer.optimizers[0].state_dict()


@pytest.mark.parametrize("names", [["A", "C"], ["B", "A"]])
def test_trainer_resume_rejects_changed_output_identities(selected_checkpoint, names):
    path, _, loader, _ = selected_checkpoint
    module = _selected_module(names)
    before = {key: value.clone() for key, value in module.state_dict().items()}
    with patch.object(module, "load_state_dict", wraps=module.load_state_dict) as load_weights:
        with patch.object(torch.optim.Adam, "load_state_dict") as load_optimizer:
            with pytest.raises(ValueError, match="target_names.*same order"):
                _resume_trainer().fit(module, train_dataloaders=loader, ckpt_path=path)
            load_weights.assert_not_called()
            load_optimizer.assert_not_called()
    for key, value in module.state_dict().items():
        torch.testing.assert_close(value, before[key])


def test_trainer_resume_preserves_matching_outputs_and_adam_state(selected_checkpoint):
    path, saved_module, loader, saved_optimizer = selected_checkpoint
    module = _selected_module(["C", "A"])
    trainer = _resume_trainer()
    trainer.fit(module, train_dataloaders=loader, ckpt_path=path)
    assert trainer.global_step == 1
    assert module.model.target_names == ["C", "A"]
    for key, value in module.state_dict().items():
        torch.testing.assert_close(value, saved_module.state_dict()[key])
    restored_optimizer = trainer.optimizers[0].state_dict()
    assert saved_optimizer["state"]
    for param, state in saved_optimizer["state"].items():
        for key, value in state.items():
            torch.testing.assert_close(restored_optimizer["state"][param][key], value)


def test_selected_checkpoint_reloads_for_explicit_adaptation(selected_checkpoint):
    from regrex.models.head_builder import select_outputs

    path, saved_module, _, _ = selected_checkpoint
    loaded = BaseLightningModule.load_from_checkpoint(path)
    adapted, _ = select_outputs(loaded.model, ["A", "C"])
    seq = torch.zeros(1, 16, dtype=torch.long)
    torch.testing.assert_close(adapted(seq), saved_module(seq)[..., [1, 0]])
    assert not loaded.configure_optimizers()["optimizer"].state


@pytest.mark.parametrize(
    "saved_names",
    [None, {"human": ["A", "C"], "mouse": ["M"]}, {"human": ["C", "A"]}],
)
def test_checkpoint_names_require_metadata_and_matching_species(saved_names):
    module = SimpleNamespace(model=SimpleNamespace(target_names={"human": ["C", "A"], "mouse": ["M"]}))
    with pytest.raises(ValueError, match="target_names.*same order"):
        BaseLightningModule.on_load_checkpoint(module, {"hyper_parameters": {"target_names": saved_names}})


def test_checkpoint_names_allow_matching_species_regardless_of_mapping_order():
    module = SimpleNamespace(model=SimpleNamespace(target_names={"human": ["C", "A"], "mouse": ["M"]}))
    BaseLightningModule.on_load_checkpoint(
        module, {"hyper_parameters": {"target_names": {"mouse": ["M"], "human": ["C", "A"]}}}
    )


def test_load_checkpoint_hparams(tmp_path):
    """Checkpoint metadata can be read without restoring trainer state."""
    checkpoint_path = tmp_path / "model.ckpt"
    expected = {"species": ["human", "mouse"], "target_names": {"human": ["track"]}}
    torch.save({"hyper_parameters": expected, "state_dict": {}}, checkpoint_path)

    assert load_checkpoint_hparams(checkpoint_path) == expected


def test_apply_warm_start_loads_weights_only(tmp_path):
    """Warm start copies parameters from a Lightning state dict."""
    source = torch.nn.Linear(2, 1)
    target = torch.nn.Linear(2, 1)
    checkpoint_path = tmp_path / "model.ckpt"
    torch.save({"state_dict": source.state_dict()}, checkpoint_path)

    apply_warm_start(target, checkpoint_path)

    torch.testing.assert_close(target.weight, source.weight)
    torch.testing.assert_close(target.bias, source.bias)


@pytest.fixture
def run_dir(tmp_path):
    """Patch ``_get_run_dir`` to return ``tmp_path`` so the helpers run without
    a real Hydra context."""
    with patch(
        "regrex.training.checkpoint_utils._get_run_dir",
        return_value=tmp_path,
    ):
        yield tmp_path


# ---------------------------------------------------------------------------
# resolve_ckpt_path
# ---------------------------------------------------------------------------


def test_auto_resume_when_last_ckpt_exists(run_dir):
    """resolve_ckpt_path returns the resolved absolute last.ckpt path when it exists."""
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir()
    last_ckpt = ckpt_dir / "last.ckpt"
    last_ckpt.touch()

    cfg = OmegaConf.create({"resume_from_checkpoint": None})
    result = resolve_ckpt_path(cfg)
    assert result == str(last_ckpt.resolve())


def test_no_auto_resume_when_no_last_ckpt(run_dir):
    """resolve_ckpt_path returns None when no last.ckpt is present."""
    cfg = OmegaConf.create({"resume_from_checkpoint": None})
    assert resolve_ckpt_path(cfg) is None


def test_explicit_checkpoint_overrides_auto_resume(run_dir):
    """Explicit resume_from_checkpoint is resolved to an absolute path."""
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "last.ckpt").touch()

    explicit = str(run_dir / "my_checkpoint.ckpt")
    cfg = OmegaConf.create({"resume_from_checkpoint": explicit})
    result = resolve_ckpt_path(cfg)
    assert result == str((run_dir / "my_checkpoint.ckpt").resolve())


def test_no_auto_resume_when_missing_key(run_dir):
    """resolve_ckpt_path returns None when resume_from_checkpoint key absent."""
    cfg = OmegaConf.create({})
    assert resolve_ckpt_path(cfg) is None


def test_resolve_ckpt_path_returns_absolute_path(run_dir):
    """resolve_ckpt_path always returns an absolute path string, never relative."""
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "last.ckpt").touch()

    cfg = OmegaConf.create({"resume_from_checkpoint": None})
    result = resolve_ckpt_path(cfg)
    assert result is not None
    assert Path(result).is_absolute()


def test_auto_resume_from_custom_dirpath(run_dir, tmp_path):
    """resolve_ckpt_path finds last.ckpt in callbacks.model_checkpoint.dirpath."""
    custom_dir = tmp_path / "custom_checkpoints"
    custom_dir.mkdir()
    last_ckpt = custom_dir / "last.ckpt"
    last_ckpt.touch()

    cfg = OmegaConf.create(
        {
            "resume_from_checkpoint": None,
            "callbacks": {"model_checkpoint": {"dirpath": str(custom_dir)}},
        }
    )
    result = resolve_ckpt_path(cfg)
    assert result == str(last_ckpt.resolve())


def test_custom_dirpath_no_last_ckpt_falls_through(run_dir, tmp_path):
    """When custom dirpath has no last.ckpt, falls through to hydra dir."""
    custom_dir = tmp_path / "custom_checkpoints"
    custom_dir.mkdir()

    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir()
    hydra_last = ckpt_dir / "last.ckpt"
    hydra_last.touch()

    cfg = OmegaConf.create(
        {
            "resume_from_checkpoint": None,
            "callbacks": {"model_checkpoint": {"dirpath": str(custom_dir)}},
        }
    )
    result = resolve_ckpt_path(cfg)
    assert result == str(hydra_last.resolve())


@pytest.mark.parametrize("blank_dirpath", ["", "   ", "\n\t"])
def test_custom_dirpath_ignores_blank_value(run_dir, blank_dirpath):
    """Blank custom dirpath is ignored to avoid resolving from current directory."""
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir()
    hydra_last = ckpt_dir / "last.ckpt"
    hydra_last.touch()

    cfg = OmegaConf.create(
        {
            "resume_from_checkpoint": None,
            "callbacks": {"model_checkpoint": {"dirpath": blank_dirpath}},
        }
    )
    result = resolve_ckpt_path(cfg)
    assert result == str(hydra_last.resolve())


def test_custom_dirpath_expands_user_home(run_dir, tmp_path, monkeypatch):
    """Tilde custom dirpath is expanded before looking for last.ckpt."""
    home_dir = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("USERPROFILE", str(home_dir))

    custom_dir = home_dir / "custom_checkpoints"
    custom_dir.mkdir(parents=True)
    last_ckpt = custom_dir / "last.ckpt"
    last_ckpt.touch()

    cfg = OmegaConf.create(
        {
            "resume_from_checkpoint": None,
            "callbacks": {"model_checkpoint": {"dirpath": "~/custom_checkpoints"}},
        }
    )
    result = resolve_ckpt_path(cfg)
    assert result == str(last_ckpt.resolve())


# ---------------------------------------------------------------------------
# W&B run ID persistence
# ---------------------------------------------------------------------------


def test_save_and_get_wandb_run_id(tmp_path):
    """save_wandb_run_id writes the file; get_wandb_run_id reads it back."""
    run_id = "abc123xyz"
    save_wandb_run_id(tmp_path, run_id)

    loaded = get_wandb_run_id(tmp_path)
    assert loaded == run_id


def test_save_wandb_run_id_creates_directory(tmp_path):
    """save_wandb_run_id creates the directory if it doesn't exist."""
    deep_dir = tmp_path / "a" / "b" / "c"
    assert not deep_dir.exists()
    save_wandb_run_id(deep_dir, "run42")
    assert (deep_dir / "wandb_run_id.txt").exists()


def test_get_wandb_run_id_missing_returns_none(tmp_path):
    """get_wandb_run_id returns None when the file does not exist."""
    assert get_wandb_run_id(tmp_path) is None


def test_get_wandb_run_id_strips_whitespace(tmp_path):
    """Trailing newlines in the file are stripped."""
    (tmp_path / "wandb_run_id.txt").write_text("run_id_with_newline\n")
    assert get_wandb_run_id(tmp_path) == "run_id_with_newline"


# ---------------------------------------------------------------------------
# setup_logger_with_wandb_resume
# ---------------------------------------------------------------------------


def test_setup_logger_returns_none_when_no_logger_key(run_dir):
    """setup_logger_with_wandb_resume returns None when cfg.logger is absent."""
    cfg = OmegaConf.create({})
    assert setup_logger_with_wandb_resume(cfg) is None


def test_setup_logger_resumes_wandb_run(run_dir):
    """When wandb_run_id.txt exists, the WandbLogger is created with id and resume."""
    run_id = "existing_run_42"
    save_wandb_run_id(run_dir, run_id)

    cfg = OmegaConf.create(
        {
            "logger": {
                "_target_": "lightning.pytorch.loggers.WandbLogger",
            },
        }
    )

    mock_logger = MagicMock()
    mock_logger.experiment.id = run_id

    with patch("regrex.training.checkpoint_utils.hydra.utils.instantiate", return_value=mock_logger) as mock_inst:
        result = setup_logger_with_wandb_resume(cfg)

    # Verify instantiate was called with resume kwargs
    call_kwargs = mock_inst.call_args
    assert call_kwargs.kwargs.get("id") == run_id
    assert call_kwargs.kwargs.get("resume") == "allow"
    assert result is mock_logger


def test_setup_logger_fresh_run_ignores_saved_run_id(run_dir):
    """``resume=False`` starts a new W&B run even when wandb_run_id.txt exists."""
    save_wandb_run_id(run_dir, "existing_run_42")
    cfg = OmegaConf.create({"logger": {"_target_": "lightning.pytorch.loggers.WandbLogger"}})
    mock_logger = MagicMock()
    mock_logger.experiment.id = "fresh_run_7"

    with patch("regrex.training.checkpoint_utils.hydra.utils.instantiate", return_value=mock_logger) as mock_inst:
        result = setup_logger_with_wandb_resume(cfg, resume=False)

    assert "id" not in mock_inst.call_args.kwargs and "resume" not in mock_inst.call_args.kwargs
    assert result is mock_logger
    assert get_wandb_run_id(run_dir) == "fresh_run_7"  # the new run's ID replaces the stale one


def test_setup_logger_saves_run_id_for_new_run(run_dir):
    """For a fresh W&B run, the run ID is persisted to wandb_run_id.txt."""
    cfg = OmegaConf.create(
        {
            "logger": {
                "_target_": "lightning.pytorch.loggers.WandbLogger",
            },
        }
    )

    new_run_id = "new_run_99"
    mock_logger = MagicMock()
    mock_logger.experiment.id = new_run_id

    with patch("regrex.training.checkpoint_utils.hydra.utils.instantiate", return_value=mock_logger):
        setup_logger_with_wandb_resume(cfg)

    assert get_wandb_run_id(run_dir) == new_run_id


def test_setup_logger_saves_callable_run_id(run_dir):
    """Callable W&B run IDs are resolved before persistence."""
    cfg = OmegaConf.create({"logger": {"_target_": "lightning.pytorch.loggers.WandbLogger"}})
    mock_logger = MagicMock()
    mock_logger.experiment.id = lambda: "callable_run_id"

    with patch("regrex.training.checkpoint_utils.hydra.utils.instantiate", return_value=mock_logger):
        setup_logger_with_wandb_resume(cfg)

    assert get_wandb_run_id(run_dir) == "callable_run_id"


def test_setup_logger_no_resume_args_for_fresh_run(run_dir):
    """For a fresh W&B run (no wandb_run_id.txt), no id/resume args are passed."""
    cfg = OmegaConf.create(
        {
            "logger": {
                "_target_": "lightning.pytorch.loggers.WandbLogger",
            },
        }
    )

    mock_logger = MagicMock()
    mock_logger.experiment.id = "brand_new"

    with patch("regrex.training.checkpoint_utils.hydra.utils.instantiate", return_value=mock_logger) as mock_inst:
        setup_logger_with_wandb_resume(cfg)

    call_kwargs = mock_inst.call_args
    assert "id" not in (call_kwargs.kwargs or {})
    assert "resume" not in (call_kwargs.kwargs or {})


def test_setup_logger_non_wandb_ignores_run_id_file(run_dir):
    """When wandb_run_id.txt exists but logger is not WandbLogger, id/resume
    are not passed and the run ID file is not written."""
    run_id = "stale_wandb_run"
    save_wandb_run_id(run_dir, run_id)

    cfg = OmegaConf.create(
        {
            "logger": {
                "_target_": "lightning.pytorch.loggers.CSVLogger",
            },
        }
    )

    mock_logger = MagicMock()

    with patch("regrex.training.checkpoint_utils.hydra.utils.instantiate", return_value=mock_logger) as mock_inst:
        result = setup_logger_with_wandb_resume(cfg)

    # id/resume must not be forwarded to a non-W&B logger
    call_kwargs = mock_inst.call_args
    assert "id" not in (call_kwargs.kwargs or {})
    assert "resume" not in (call_kwargs.kwargs or {})
    assert result is mock_logger

    # The pre-existing run ID file must not be overwritten with a new value
    assert get_wandb_run_id(run_dir) == run_id
