"""Tests for output-directory resolution with and without an active Hydra runtime."""

from datetime import datetime
from pathlib import Path

import pytest

from regrex.experiments.paths import resolve_output_dir


class TestResolveOutputDir:
    def test_builds_name_date_time_layout_without_hydra_runtime(self, monkeypatch):
        monkeypatch.delenv("HYDRA_OUTPUT_DIR", raising=False)
        now = datetime(2024, 1, 2, 3, 4, 5)
        result = resolve_output_dir({"name": "my_run"}, now=now)
        assert result == Path("hydraruns/my_run/2024-01-02/03-04-05")

    def test_honors_hydra_output_dir_env(self, monkeypatch):
        monkeypatch.setenv("HYDRA_OUTPUT_DIR", "custom_root")
        now = datetime(2024, 1, 2, 3, 4, 5)
        result = resolve_output_dir({"name": "my_run"}, now=now)
        assert str(result) == "custom_root/my_run/2024-01-02/03-04-05"

    def test_missing_name_raises_outside_hydra_runtime(self):
        with pytest.raises(KeyError):
            resolve_output_dir({})
