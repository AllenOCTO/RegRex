"""Track code version for reproducibility."""

import subprocess

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def get_git_info() -> dict:
    """Get current git commit, branch, and dirty status."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()

        branch = (
            subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )

        # Check if repo is dirty
        dirty = subprocess.call(["git", "diff-index", "--quiet", "HEAD"], stderr=subprocess.DEVNULL) != 0

        return {
            "commit": commit,
            "branch": branch,
            "dirty": dirty,
        }
    except Exception:
        return {
            "commit": "unknown",
            "branch": "unknown",
            "dirty": False,
        }


def log_version_info(logger, wandb_run=None):
    """Log git version info to logger and wandb."""
    git_info = get_git_info()

    logger.info("=" * 80)
    logger.info("Code Version Info:")
    logger.info(f"  Git commit: {git_info['commit'][:8]}")
    logger.info(f"  Git branch: {git_info['branch']}")
    logger.info(f"  Dirty repo: {git_info['dirty']}")
    logger.info("=" * 80)

    if wandb_run:
        wandb_run.config.update(
            {
                "git_commit": git_info["commit"],
                "git_branch": git_info["branch"],
                "git_dirty": git_info["dirty"],
            }
        )

    return git_info
