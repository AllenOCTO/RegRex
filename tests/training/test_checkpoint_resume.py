"""Unit tests for checkpoint path resolution and W&B run continuity."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from omegaconf import OmegaConf

from regrex.training.checkpoint_utils import (
    get_wandb_run_id,
    resolve_ckpt_path,
    save_wandb_run_id,
    setup_logger_with_wandb_resume,
)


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


@pytest.mark.parametrize("resume", [False, True])
def test_setup_logger_resolves_composed_config_with_unset_hydra_metadata(run_dir, resume):
    run_id = "composed_run"
    if resume:
        save_wandb_run_id(run_dir, run_id)
    cfg = OmegaConf.create(
        {
            "seed": 7,
            "hydra": {
                "runtime": {"output_dir": str(run_dir)},
                "job": {"num": "???"},
                "sweep": {"subdir": "${hydra.job.num}"},
            },
            "logger": {
                "_target_": "lightning.pytorch.loggers.WandbLogger",
                "save_dir": "${hydra.runtime.output_dir}",
            },
            "data": {"num_workers": 2, "seed": "${seed}"},
        }
    )
    mock_logger = MagicMock()
    mock_logger.experiment.id = run_id

    with patch("regrex.training.checkpoint_utils.hydra.utils.instantiate", return_value=mock_logger) as instantiate:
        assert setup_logger_with_wandb_resume(cfg) is mock_logger

    mock_logger.log_hyperparams.assert_called_once()
    logged = mock_logger.log_hyperparams.call_args.args[0]
    assert logged["logger"]["save_dir"] == str(run_dir)
    assert logged["data"] == {"num_workers": 2, "seed": 7}
    assert logged["hydra"]["sweep"]["subdir"] == "${hydra.job.num}"
    assert (instantiate.call_args.kwargs.get("resume") == "allow") is resume
    assert get_wandb_run_id(run_dir) == run_id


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
