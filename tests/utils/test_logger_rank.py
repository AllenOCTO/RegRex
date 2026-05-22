"""Test that setup_logger respects LOCAL_RANK for multi-GPU suppression."""

import logging

import pytest

from enhancerdesigner.utils.logger import setup_logger


@pytest.fixture(autouse=True)
def _clean_loggers():
    """Remove test loggers between tests so setup_logger creates fresh ones."""
    yield
    for name in ("rank0_test", "rank1_test", "rank_unset_test"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.filters.clear()


def test_rank0_logs_at_info(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "0")
    logger = setup_logger("rank0_test")
    assert logger.level <= logging.INFO


def test_non_rank0_suppressed_to_warning(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "3")
    logger = setup_logger("rank1_test")
    assert logger.level >= logging.WARNING


def test_no_rank_env_logs_at_info(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    logger = setup_logger("rank_unset_test")
    assert logger.level <= logging.INFO
