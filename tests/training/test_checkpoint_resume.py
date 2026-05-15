"""Unit tests for checkpoint path resolution and W&B run continuity."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from omegaconf import OmegaConf

from enhancerdesigner.training.checkpoint_utils import (
    get_wandb_run_id,
    resolve_ckpt_path,
    save_wandb_run_id,
    setup_logger_with_wandb_resume,
)

# ---------------------------------------------------------------------------
# Stable checkpoint directory
# ---------------------------------------------------------------------------


def test_checkpoint_dir_contains_no_timestamp(tmp_path):
    """The stable checkpoint_dir must not contain a per-launch timestamp.

    The actual Hydra resolver is not exercised here; we just verify that the
    *value* stored in cfg.checkpoint_dir doesn't include the timestamp
    placeholder that the run directory uses.
    """
    cfg = OmegaConf.create(
        {
            "checkpoint_dir": str(tmp_path / "hydraruns" / "myrun" / "human" / "checkpoints"),
            "resume_from_checkpoint": None,
        }
    )
    # The stable path must not contain a date/time fragment.
    assert "${now:" not in cfg.checkpoint_dir
    assert "2024-" not in cfg.checkpoint_dir


# ---------------------------------------------------------------------------
# resolve_ckpt_path
# ---------------------------------------------------------------------------


def test_auto_resume_when_last_ckpt_exists(tmp_path):
    """resolve_ckpt_path returns the resolved absolute last.ckpt path when it exists."""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    last_ckpt = ckpt_dir / "last.ckpt"
    last_ckpt.touch()

    cfg = OmegaConf.create(
        {
            "checkpoint_dir": str(ckpt_dir),
            "resume_from_checkpoint": None,
        }
    )
    result = resolve_ckpt_path(cfg)
    assert result == str(last_ckpt.resolve())


def test_no_auto_resume_when_no_last_ckpt(tmp_path):
    """resolve_ckpt_path returns None when no last.ckpt is present."""
    cfg = OmegaConf.create(
        {
            "checkpoint_dir": str(tmp_path / "checkpoints"),
            "resume_from_checkpoint": None,
        }
    )
    assert resolve_ckpt_path(cfg) is None


def test_explicit_checkpoint_overrides_auto_resume(tmp_path):
    """Explicit resume_from_checkpoint is resolved to an absolute path."""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "last.ckpt").touch()

    explicit = str(tmp_path / "my_checkpoint.ckpt")
    cfg = OmegaConf.create(
        {
            "checkpoint_dir": str(ckpt_dir),
            "resume_from_checkpoint": explicit,
        }
    )
    result = resolve_ckpt_path(cfg)
    assert result == str((tmp_path / "my_checkpoint.ckpt").resolve())


def test_no_auto_resume_when_missing_key(tmp_path):
    """resolve_ckpt_path returns None when resume_from_checkpoint key absent."""
    cfg = OmegaConf.create({"checkpoint_dir": str(tmp_path / "checkpoints")})
    assert resolve_ckpt_path(cfg) is None


def test_resolve_ckpt_path_returns_absolute_path(tmp_path):
    """resolve_ckpt_path always returns an absolute path string, never relative."""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "last.ckpt").touch()

    cfg = OmegaConf.create(
        {
            "checkpoint_dir": str(ckpt_dir),
            "resume_from_checkpoint": None,
        }
    )
    result = resolve_ckpt_path(cfg)
    assert result is not None
    assert Path(result).is_absolute()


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


def test_setup_logger_returns_none_when_no_logger_key(tmp_path):
    """setup_logger_with_wandb_resume returns None when cfg.logger is absent."""
    cfg = OmegaConf.create({"checkpoint_dir": str(tmp_path)})
    assert setup_logger_with_wandb_resume(cfg) is None


def test_setup_logger_resumes_wandb_run(tmp_path):
    """When wandb_run_id.txt exists, the WandbLogger is created with id and resume."""
    run_id = "existing_run_42"
    save_wandb_run_id(tmp_path, run_id)

    cfg = OmegaConf.create(
        {
            "checkpoint_dir": str(tmp_path),
            "logger": {
                "_target_": "lightning.pytorch.loggers.WandbLogger",
            },
        }
    )

    mock_logger = MagicMock()
    mock_logger.experiment.id = run_id

    with patch(
        "enhancerdesigner.training.checkpoint_utils.hydra.utils.instantiate", return_value=mock_logger
    ) as mock_inst:
        result = setup_logger_with_wandb_resume(cfg)

    # Verify instantiate was called with resume kwargs
    call_kwargs = mock_inst.call_args
    assert call_kwargs.kwargs.get("id") == run_id
    assert call_kwargs.kwargs.get("resume") == "allow"
    assert result is mock_logger


def test_setup_logger_saves_run_id_for_new_run(tmp_path):
    """For a fresh W&B run, the run ID is persisted to wandb_run_id.txt."""
    cfg = OmegaConf.create(
        {
            "checkpoint_dir": str(tmp_path),
            "logger": {
                "_target_": "lightning.pytorch.loggers.WandbLogger",
            },
        }
    )

    new_run_id = "new_run_99"
    mock_logger = MagicMock()
    mock_logger.experiment.id = new_run_id

    with patch("enhancerdesigner.training.checkpoint_utils.hydra.utils.instantiate", return_value=mock_logger):
        setup_logger_with_wandb_resume(cfg)

    assert get_wandb_run_id(tmp_path) == new_run_id


def test_setup_logger_no_resume_args_for_fresh_run(tmp_path):
    """For a fresh W&B run (no wandb_run_id.txt), no id/resume args are passed."""
    cfg = OmegaConf.create(
        {
            "checkpoint_dir": str(tmp_path),
            "logger": {
                "_target_": "lightning.pytorch.loggers.WandbLogger",
            },
        }
    )

    mock_logger = MagicMock()
    mock_logger.experiment.id = "brand_new"

    with patch(
        "enhancerdesigner.training.checkpoint_utils.hydra.utils.instantiate", return_value=mock_logger
    ) as mock_inst:
        setup_logger_with_wandb_resume(cfg)

    call_kwargs = mock_inst.call_args
    assert "id" not in (call_kwargs.kwargs or {})
    assert "resume" not in (call_kwargs.kwargs or {})


def test_setup_logger_non_wandb_ignores_run_id_file(tmp_path):
    """When wandb_run_id.txt exists but logger is not WandbLogger, id/resume
    are not passed and the run ID file is not written."""
    run_id = "stale_wandb_run"
    save_wandb_run_id(tmp_path, run_id)

    cfg = OmegaConf.create(
        {
            "checkpoint_dir": str(tmp_path),
            "logger": {
                "_target_": "lightning.pytorch.loggers.CSVLogger",
            },
        }
    )

    mock_logger = MagicMock()

    with patch(
        "enhancerdesigner.training.checkpoint_utils.hydra.utils.instantiate", return_value=mock_logger
    ) as mock_inst:
        result = setup_logger_with_wandb_resume(cfg)

    # id/resume must not be forwarded to a non-W&B logger
    call_kwargs = mock_inst.call_args
    assert "id" not in (call_kwargs.kwargs or {})
    assert "resume" not in (call_kwargs.kwargs or {})
    assert result is mock_logger

    # The pre-existing run ID file must not be overwritten with a new value
    assert get_wandb_run_id(tmp_path) == run_id
