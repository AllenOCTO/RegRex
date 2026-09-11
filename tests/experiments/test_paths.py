"""Tests for output-directory resolution with and without an active Hydra runtime."""

from datetime import datetime
from pathlib import Path

import pytest
from hydra.core.hydra_config import HydraConfig

from regrex.experiments.compose import compose_experiment_config
from regrex.experiments.paths import resolve_output_dir


class TestResolveOutputDir:
    def test_composed_training_requires_name(self, monkeypatch):
        monkeypatch.setattr(HydraConfig.instance(), "cfg", None)
        config = compose_experiment_config("config_train")

        with pytest.raises(KeyError, match="name"):
            resolve_output_dir(config)

    @pytest.mark.parametrize(
        "config_name,overrides,directory",
        [("config_evaluate", {}, "eval"), ("config_train", {"name": "example"}, "example")],
    )
    def test_composed_config_preserves_run_directory(self, monkeypatch, config_name, overrides, directory):
        monkeypatch.setattr(HydraConfig.instance(), "cfg", None)
        monkeypatch.delenv("HYDRA_OUTPUT_DIR", raising=False)
        config = compose_experiment_config(config_name, overrides)

        result = resolve_output_dir(config, now=datetime(2024, 1, 2, 3, 4, 5))

        assert result == Path("hydraruns") / directory
        assert not HydraConfig.initialized()

    def test_builds_name_date_time_layout_without_hydra_runtime(self, monkeypatch):
        monkeypatch.delenv("HYDRA_OUTPUT_DIR", raising=False)
        now = datetime(2024, 1, 2, 3, 4, 5)
        result = resolve_output_dir({"name": "my_run"}, now=now)
        assert result == Path("hydraruns/my_run/2024-01-02/03-04-05")

    def test_composed_directory_wins_over_unrelated_hydra_runtime(self, monkeypatch):
        config = compose_experiment_config("config_evaluate")
        monkeypatch.setattr("regrex.experiments.paths._hydra_runtime_output_dir", lambda: Path("unrelated"))

        assert resolve_output_dir(config) == Path("hydraruns/eval")

    def test_composed_directory_override_preserves_timestamp_template(self, monkeypatch):
        monkeypatch.setenv("HYDRA_OUTPUT_DIR", "custom_root")
        config = compose_experiment_config(
            "config_train",
            {
                "name": "example",
                "hydra.run.dir": "${oc.env:HYDRA_OUTPUT_DIR,hydraruns}/${name}/${now:%Y-%m-%d}",
            },
        )

        assert resolve_output_dir(config, now=datetime(2024, 1, 2)) == Path("custom_root/example/2024-01-02")

    def test_honors_hydra_output_dir_env(self, monkeypatch):
        monkeypatch.setenv("HYDRA_OUTPUT_DIR", "custom_root")
        now = datetime(2024, 1, 2, 3, 4, 5)
        result = resolve_output_dir({"name": "my_run"}, now=now)
        assert str(result) == "custom_root/my_run/2024-01-02/03-04-05"

    def test_missing_name_raises_outside_hydra_runtime(self):
        with pytest.raises(KeyError):
            resolve_output_dir({})

    def test_uses_literal_configured_hydra_run_dir_without_name(self):
        result = resolve_output_dir({"hydra": {"run": {"dir": "hydraruns/eval"}}})
        assert result == Path("hydraruns/eval")

    def test_resolves_supported_hydra_run_dir_interpolations(self, monkeypatch):
        monkeypatch.setenv("HYDRA_OUTPUT_DIR", "custom_root")
        now = datetime(2024, 1, 2, 3, 4, 5)
        config = {
            "name": "my_run",
            "hydra": {"run": {"dir": "${oc.env:HYDRA_OUTPUT_DIR,hydraruns}/${name}/${now:%Y-%m-%d}/${now:%H-%M-%S}"}},
        }

        result = resolve_output_dir(config, now=now)

        assert result == Path("custom_root/my_run/2024-01-02/03-04-05")
