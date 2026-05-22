"""Test that setup_logger respects LOCAL_RANK for multi-GPU suppression."""

import logging

import pytest

from enhancerdesigner.utils.logger import setup_logger


@pytest.fixture(autouse=True)
def _clean_loggers():
    """Remove test loggers between tests so setup_logger creates fresh ones."""
    yield
    for name in ("rank0_test", "rank1_test", "rank_unset_test"):
        lgr = logging.getLogger(name)
        lgr.handlers.clear()
        lgr.filters.clear()
        lgr.setLevel(logging.NOTSET)


def test_rank0_logs_at_info(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "0")
    logger = setup_logger("rank0_test")
    assert logger.level <= logging.INFO


def test_non_rank0_suppressed_to_warning(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "3")
    logger = setup_logger("rank1_test")
    assert logger.level >= logging.WARNING


def test_non_rank0_respects_higher_level(monkeypatch):
    """If caller requests ERROR, non-rank-0 should not lower to WARNING."""
    monkeypatch.setenv("LOCAL_RANK", "2")
    logger = setup_logger("rank1_test", level="ERROR")
    assert logger.level >= logging.ERROR


def test_invalid_local_rank_defaults_to_requested_level(monkeypatch):
    """Non-integer LOCAL_RANK should not crash, just use requested level."""
    monkeypatch.setenv("LOCAL_RANK", "")
    logger = setup_logger("rank_unset_test")
    assert logger.level <= logging.INFO


def test_no_rank_env_logs_at_info(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    logger = setup_logger("rank_unset_test")
    assert logger.level <= logging.INFO
